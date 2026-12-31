"""Put the series of a batch side by side without empty places, so that a step computes less.

A step of four machines fills narrow machines up to the widest one, and a memory of two pieces
up to the longest. In the runs with a memory half of all tokens held nothing. Here several
windows share one row of places, and several memories one row of places and pieces; masks keep
them apart. Every series gets the answer it got before, up to rounding.

All of it is worked out on the processor, beside the drawing, so the card never has to wait for
a question like "is any place empty".
"""

import math
from collections.abc import Callable

import torch

from physics_tower.model import FINE, first_patch, who_answers
from physics_tower.response import tables

ROWS_ONLY = ("paired", "plain")  # facts of a window that the packed step does not use


def bins(widths: list[int], room: int) -> list[tuple[int, int]]:
    """Return ``(bin, first place)`` of every window: the widest first, into the fullest bin that has room."""
    left: list[int] = []
    out = [(0, 0)] * len(widths)
    for i in sorted(range(len(widths)), key=lambda i: -widths[i]):
        fits = [(r, b) for b, r in enumerate(left) if r >= widths[i]]
        b = min(fits)[1] if fits else len(left)
        if not fits:
            left.append(room)
        out[i] = b, room - left[b]
        left[b] -= widths[i]
    return out


def sheets(sizes: list[tuple[int, int]], wide: int, long: int) -> list[tuple[int, int, int]]:
    """Return ``(sheet, first place, first piece)`` of rectangles ``(series, pieces)`` on sheets of ``(wide, long)``.

    The largest first; each lies where it leaves the least empty room before it.
    """
    tops: list[list[int]] = []  # per sheet and place: pieces already taken
    out = [(0, 0, 0)] * len(sizes)
    for i in sorted(range(len(sizes)), key=lambda i: (-sizes[i][0], -sizes[i][1])):
        n, k = sizes[i]
        best = None
        for s, top in enumerate(tops):
            for a in range(wide - n + 1):
                part = top[a : a + n]
                t = max(part)
                if t + k <= long:
                    lost = n * t - sum(part)
                    if best is None or (lost, s, a) < best[:3]:
                        best = lost, s, a, t
        if best is None:
            tops.append([0] * wide)
            best = 0, len(tops) - 1, 0, 0
        _, s, a, t = best
        tops[s][a : a + n] = [t + k] * n
        out[i] = s, a, t
    return out


WIDER = (1, 1.25, 1.5, 1.75, 2, 2.33, 2.67, 3)  # widths that are tried, in widest windows; attention is a small part of a step


def tightest(lay: Callable, widest: int) -> tuple[int, list]:
    """Return the width with the fewest places, and what ``lay(width)`` gives for it.

    ``lay`` returns the number of places and the plan.
    """
    tried = [(*lay(w), w) for w in sorted({math.ceil(widest * x) for x in WIDER})]
    _, plan, wide = min(tried, key=lambda x: (x[0], x[2]))
    return wide, plan


def lay_bins(widths: list[int], wide: int) -> tuple[int, list]:
    """Return the places of ``bins``, and it."""
    plan = bins(widths, wide)
    return (max((b for b, _ in plan), default=0) + 1) * wide, plan


def lay_sheets(sizes: list[tuple[int, int]], wide: int, long: int) -> tuple[int, list]:
    """Return the cells of ``sheets``, and it."""
    plan = sheets(sizes, wide, long)
    return (max(s for s, *_ in plan) + 1) * wide * long, plan


def pack(batch: dict) -> dict:
    """Return the batch with its series side by side, for ``Lpm.encode_packed``.

    ``packed`` ``(B', V')``: the number of the window in every place, -1: empty. The other
    entries of a window keep their names with ``(B', V')`` in front, also ``step_s``. ``read``
    ``(B', V', K)``: which cell of the sheets holds a piece of the series, -1: none. A cell is
    one piece of one series; ``cell_*``: its memory, series, piece and age and where it lies.
    ``sheet_line``: cells that see each other along time, ``sheet_group``: across the series.
    """
    valid = batch["valid"]
    b, v = valid.shape
    rows = [torch.nonzero(x).flatten().tolist() for x in valid]
    used = [i for i in range(b) if rows[i]]
    widths = [len(rows[i]) for i in used]
    room, where = tightest(lambda w: lay_bins(widths, w), max(widths, default=1))
    nb = max((w[0] for w in where), default=0) + 1
    take, owner = torch.full((nb, room), -1), torch.full((nb, room), -1)
    for i, (s, a) in zip(used, where, strict=True):
        n = len(rows[i])
        take[s, a : a + n] = torch.tensor(rows[i]) + i * v
        owner[s, a : a + n] = i
    flat, there = take.clamp(min=0), take >= 0
    out = {k: x for k, x in batch.items() if not torch.is_tensor(x)}
    for k, x in batch.items():
        if not torch.is_tensor(x) or k in ROWS_ONLY or k.startswith("mem_"):
            continue
        out[k] = x[owner.clamp(min=0)] if k == "step_s" else x.flatten(0, 1)[flat]
    out["valid"], out["packed"] = there, owner
    for k in ("seen", "loss_where", "free_where", "told"):
        if k in out:
            out[k] = out[k] & there.view(nb, room, *[1] * (out[k].dim() - 2))
    out["reads_at"], out["gives_at"] = tables(*who_answers(out))
    if "mem_values" not in batch:
        return out
    return out | pack_memory(batch, take, owner)


def pack_memory(batch: dict, take: torch.Tensor, owner: torch.Tensor) -> dict:
    """Return the entries of ``pack`` that belong to the memories."""
    seen, valid = batch["mem_seen"], batch["mem_valid"]
    m, v, k, _ = seen.shape
    some = seen.any(-1)  # (M, V, K)
    has, known = some.any(1), some.any(-1) & valid
    of = torch.where(owner >= 0, batch["mem_of"][owner.clamp(min=0)], -1)
    asked = set(of[of >= 0].tolist())
    series = [torch.nonzero(x).flatten() for x in valid]
    strips = [i for i in range(m) if i in asked and bool(has[i].any()) and len(series[i])]
    out = {x: batch[x] for x in ("mem_values", "mem_seen", "mem_role", "mem_names", "mem_step")}
    if not strips:
        return out | {"read": torch.full((*owner.shape, 0), -1)}
    pieces = {i: torch.nonzero(has[i]).flatten() for i in strips}
    for i in strips:  # those of one long past lie together, though nothing depends on it
        pieces[i] = pieces[i][torch.sort(batch["mem_age"][i][pieces[i]], stable=True)[1]]
    size = [(len(series[i]), len(pieces[i])) for i in strips]
    long = max(q for _, q in size)
    wide, where = tightest(lambda w: lay_sheets(size, w, long), max(n for n, _ in size))
    ns = max(w[0] for w in where) + 1
    group = torch.full((ns, wide, long), -1)
    line = -1 - torch.arange(ns * wide * long).view(ns, wide, long)  # an empty cell sees itself
    cell = torch.full((m, v, k), -1)
    numbers = torch.arange(ns * wide * long).view(ns, wide, long)
    lists: list[tuple] = []
    for i, (s, a, t) in zip(strips, where, strict=True):
        n, q = len(series[i]), len(pieces[i])
        here = slice(a, a + n), slice(t, t + q)
        group[s][here] = i
        age = batch["mem_age"][i][pieces[i]]
        line[s][here] = torch.where(age > 0, i * (k + 1), i * (k + 1) + 1 + pieces[i])[None]
        cell[i, series[i][:, None], pieces[i][None]] = numbers[s][here]
        lists.append((torch.full((n * q,), i), series[i].repeat_interleave(q), pieces[i].repeat(n),
                      age.repeat(n), numbers[s][here].flatten()))  # fmt: skip
    names = ("cell_memory", "cell_series", "cell_piece", "cell_age", "cell_at")
    out |= {x: torch.cat(y) for x, y in zip(names, zip(*lists, strict=True), strict=True)}
    slot = take.clamp(min=0) % v
    on = (of >= 0) & known[of.clamp(min=0), slot] & (take >= 0)
    read = torch.where(on[..., None], cell[of.clamp(min=0), slot], -1)
    order = (read < 0).to(torch.int8).argsort(stable=True, dim=-1)  # the pieces that are there first
    read = read.gather(-1, order)[..., : max(1, int((read >= 0).sum(-1).max()))]
    return out | {"read": read, "slot_memory": of, "slot_series": slot, "slot_known": on,
                  "sheet_line": line, "sheet_group": group.transpose(1, 2)}  # fmt: skip


def patches_of(first: int, p: int, now: int, large: int) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Return where the tokens of a window begin, their places in time, and how many are large.

    All in patches. ``first``: the first one with something in it, ``p``: all, ``now``: those of
    the past that is older than the newest ``FINE`` rows, ``large``: patches in a large one, 0: none. A large
    one lies at its middle, so every distance is the true one.
    """
    edge = now
    if not large or first >= edge:
        begin = torch.arange(first, p)
        return begin, (begin - first).float(), 0
    n = -(-(edge - first) // large)
    old = edge - large * torch.arange(n, 0, -1)
    place = torch.cat([old + (large - 1) / 2, torch.arange(edge, p).float()]) - int(old[0])
    return torch.cat([old, torch.arange(edge, p)]), place, n


def pack_long(batch: dict, patch: int, coarse: int = 0) -> dict:
    """Return the batch with one series in every row and its tokens on sheets, for ``Lpm.encode_long``.

    A window is a rectangle of its series and the patches it has (``first_patch``); several lie
    on one sheet, beside or behind each other. ``cell_*``: series, patch, place counted from
    the first patch of the window, and where the token lies. ``window``: which one a series is of. ``coarse``: rows per patch behind
    the newest ``FINE``, 0: ``patch`` everywhere; ``fine_at``, ``coarse_at``: which tokens are which.
    """
    valid, p = batch["valid"], batch["values"].shape[-1] // patch
    first = first_patch(batch, patch)
    b, v = valid.shape
    rows = [torch.nonzero(x).flatten() for x in valid]
    used = [i for i in range(b) if len(rows[i])]
    take = torch.cat([rows[i] + i * v for i in used])
    of = torch.cat([torch.full((len(rows[i]),), i) for i in used])
    out = {k: x for k, x in batch.items() if not torch.is_tensor(x)} | {"window": of}
    for k, x in batch.items():
        if torch.is_tensor(x) and k not in (*ROWS_ONLY, "free_where") and not k.startswith("mem_"):
            out[k] = x[of] if k == "step_s" else x.flatten(0, 1)[take][:, None]
    out["reads_at"], out["gives_at"] = tables(*who_answers(out))
    if coarse and batch["context"] > FINE and (batch["context"] - FINE) % coarse:
        raise ValueError(f"behind the newest {FINE} rows the past is a multiple of {coarse}")
    cut = [patches_of(int(first[i]), p, (batch["context"] - FINE) // patch, coarse // patch) for i in used]
    size = [(len(rows[i]), len(x[0])) for i, x in zip(used, cut, strict=True)]
    long = max(q for _, q in size)
    wide, where = tightest(lambda w: lay_sheets(size, w, long), max(n for n, _ in size))
    ns = max(w[0] for w in where) + 1
    group = torch.full((ns, wide, long), -1)
    line = -1 - torch.arange(ns * wide * long).view(ns, wide, long)
    numbers = torch.arange(ns * wide * long).view(ns, wide, long)
    lists, begin = [], 0
    for i, (n, q), (s, a, t), (at, place, old) in zip(used, size, where, cut, strict=True):
        here = slice(a, a + n), slice(t, t + q)
        group[s][here] = line[s][here] = i
        large = (torch.arange(q) < old).repeat(n)
        lists.append((torch.arange(begin, begin + n).repeat_interleave(q), at.repeat(n), place.repeat(n), numbers[s][here].flatten(), large))
        begin += n
    names = ("cell_series", "cell_patch", "cell_place", "cell_at", "large")
    out |= {x: torch.cat(y) for x, y in zip(names, zip(*lists, strict=True), strict=True)}
    if coarse:
        out["fine_at"], out["coarse_at"] = (torch.nonzero(x).flatten() for x in (~out["large"], out["large"]))
    del out["large"]
    future = torch.nonzero(out["cell_patch"] >= p - batch["n_future"]).flatten()
    return out | {"future_at": future, "gone": first[of], "sheet_line": line, "sheet_group": group.transpose(1, 2)}


def tokens(batch: dict, patch: int) -> tuple[int, int]:
    """Return how many tokens of windows and of memories a packed step computes."""
    if "cell_patch" in batch:
        return batch["sheet_line"].numel(), 0
    memory = batch["sheet_line"].numel() * batch["mem_values"].shape[-1] // patch if "sheet_line" in batch else 0
    return batch["valid"].numel() * batch["values"].shape[-1] // patch, memory
