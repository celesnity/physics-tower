"""The tower: a series tokenizer, alternating time and group attention, a quantile head.

A window holds ``V`` named series of ``T = P * patch`` steps, ``P`` patches of which the
last ``n_future`` lie in the future. Every (series, patch) pair is one token. Values that
are unknown (the future of a forecast series, a masked patch, a gap) are zero with a
missing flag. Controls and other known-future series keep their future values: a what-if
query changes those values and reads the forecast.

Token = patch map of the instance-scaled values and their missing flags (Moirai 2.0
single patch and missing indicator) + the level and spread of the series (the absolute
level is lost when a window is scaled) + a role embedding (forecast or known future) +
an embedding of the channel name words + the step time + a future-patch flag.

Blocks alternate: even blocks attend along the patches of one series (rotary over the
patch index), odd blocks attend across the series of one patch step (Chronos-2 group
attention, no position). The blocks are ``PhysicalBlock`` (pre-norm, QK-norm, gated MLP,
zero-init outputs). The head gives nine monotone quantiles of every step of every patch,
in the scaled units of each series.
"""

import math
import zlib
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn
from torch.utils.checkpoint import checkpoint

from physics_tower.block import PhysicalBlock
from physics_tower.copying import last_cycle
from physics_tower.near import STEPS, last_steps, start_share
from physics_tower.response import Response, tables

LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
FORECAST, KNOWN = 0, 1  # roles: values to predict in the future, values known ahead
COPY_START = -3.0  # a new tower copies 5 %: enough for a gradient, too little to harm
SCALE_FLOOR = 1e-3  # relative floor of a series spread (a flat series)
Z_CLIP = 50.0  # scaled values beyond this are clipped (sensor spikes)
SHORT_CUTS = True  # no mask where nothing is masked, no turning by zero: same numbers, faster


KEPT = 53  # bytes per token, block and unit of width that a compiled step keeps: 6.1 GB for a long run at 22,528 tokens
BASE_GB = 0.9  # weights, their two averages, gradients, and what the compiler and the card hold
COMPUTE_AGAIN = True  # tower with a memory, in training: keep no inner values of the memory's blocks, compute them again on the way back
FINE = 512  # newest rows that stay in patches of ``patch`` when older ones are read in larger ones (``coarse``)
LEAST = 256  # rows of past that every window has as tokens, also where they are missing
COARSE = ("coarse_in.0.weight", "coarse_in.0.bias", "coarse_in.2.weight", "coarse_in.2.bias", "coarse_recent.weight")  # no part without them
RESPONSE = tuple(f"response.{k}" for k in ("sensor.weight", "sensor.bias", "command.weight", "command.bias", "out", "read.weight", "read.bias", "trust.weight", "trust.bias", "mend.weight", "mend.bias"))
NEW = ("recent_in.weight", "other", "nothing", "machine_in.weight", "age_in.weight")  # weights of the memory; zero in an older tower


@dataclass(frozen=True)
class LpmConfig:
    """Shape of a tower; saved beside the weights (``lpm.json``)."""

    width: int = 384
    heads: int = 6
    head_dim: int = 64
    ffn: int = 1536
    blocks: int = 12
    patch: int = 16
    name_buckets: int = 4096
    max_name_words: int = 8
    rotary_base: float = 10000.0
    predictor_blocks: int = 0  # latent predictor (0: none)
    scale_rule: str = "offset"  # "offset" (versions 1 and 2) or "step", see series_scale
    zero_names: bool = False  # start the name table at zero: an unknown word adds nothing
    split: int = 0  # blocks that never see a future command (0: no split), see encode_two
    fitted: int = 0  # steps of past for the fitted model's forecast (0: no such input)
    base: bool = False  # the head corrects the fitted forecast (or the last value)
    averages: tuple = ()  # slow averages of the commands as inputs, lengths in steps
    causal: bool = False  # a step sees the past and earlier future steps, never later ones
    untold: bool = False  # a command without a plan has a role of its own
    copy: bool = False  # the last cycle of a series as an input and as an answer, see copying
    near: int = 0  # steps ahead that get the last recorded steps directly, see near
    refs: bool = False  # the window may read a machine memory, see remember
    recent: bool = False  # one past of any length: patches also in the units of its last rows, see lately
    coarse: int = 0  # rows per patch behind the newest ``FINE`` (0: ``patch`` everywhere)
    cycle: int = 0  # longest cycle in steps that ``copy`` looks for (0: 288)

    response: int = 0  # rows of the impulse responses from commands to sensors (0: none), see response

    def to_dict(self) -> dict:
        """Return the fields as a dict."""
        return asdict(self)


def name_words(name: str, buckets: int, limit: int) -> list[int]:
    """Return the bucket ids (1..buckets-1) of the lowercase words of a channel name.

    Words split at non-alphanumerics and at lower-to-upper case changes; the hash is
    ``crc32`` so ids are the same on every machine.
    """
    spaced = "".join(
        f" {c}" if c.isupper() and i and name[i - 1].islower() else c
        for i, c in enumerate(name)
    )
    words = [
        w for w in "".join(c if c.isalnum() else " " for c in spaced).lower().split()
    ]
    ids = [zlib.crc32(w.encode()) % (buckets - 1) + 1 for w in words][:limit]
    return ids + [0] * (limit - len(ids))


def first_patch(batch: dict, patch: int) -> torch.Tensor:
    """Return the first patch ``(B,)`` of every window that holds a value or is asked for, at most the start of the last ``LEAST`` rows."""
    now = batch["context"]
    some = batch["seen"][..., :now]
    if "loss_where" in batch:  # hidden on purpose
        some = some | batch["loss_where"][..., :now]
    some = (some & batch["valid"][..., None]).any(1).view(len(some), -1, patch).any(-1)
    first = torch.where(some.any(-1), some.to(torch.uint8).argmax(-1), some.shape[-1])
    return first.clamp(max=(now - LEAST) // patch)


def flat_scale(loc: torch.Tensor) -> torch.Tensor:
    """Return the spread given to a series that never moves."""
    return SCALE_FLOOR + SCALE_FLOOR * loc.abs()


def _step_scale(v: torch.Tensor, seen: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the mean and the larger of the spread and the smallest recorded step."""
    s = seen.float()
    count = s.sum(-1).clamp(min=1)
    low = torch.where(seen, v, torch.inf).amin(-1)
    high = torch.where(seen, v, -torch.inf).amax(-1)
    low = torch.where(torch.isfinite(low), low, torch.zeros_like(low))
    above = torch.where(seen, v - low[..., None], torch.zeros_like(v))
    mean = above.sum(-1) / count  # above the lowest value: exact on a large offset
    spread = ((((above - mean[..., None]) ** 2) * s).sum(-1) / count).sqrt()
    jump = (v[..., 1:] - v[..., :-1]).abs()
    jump = torch.where(seen[..., 1:] & seen[..., :-1] & (jump > 0), jump, torch.inf)
    step = jump.amin(-1)
    step = torch.where(torch.isfinite(step), step, torch.zeros_like(step))
    loc = low + mean
    moves = high > low
    return loc, torch.where(moves, torch.maximum(spread, step), flat_scale(loc))


def _free_scale(v: torch.Tensor, seen: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return mean and spread of the seen values without any absolute floor.

    Other units change both by the same factor. A series that stands still gets 1 % of its
    level as its spread, and 1 when it stands at zero.
    """
    s = seen.double()
    count = s.sum(-1).clamp(min=1)
    x = v.double()
    loc = (x * s).sum(-1) / count
    spread = ((((x - loc[..., None]) ** 2) * s).sum(-1) / count).sqrt()
    level = loc.abs()
    still = torch.where(level > 0, 0.01 * level, torch.ones_like(level))
    scale = torch.where(spread > 1e-6 * level, spread, still)
    return loc.to(v.dtype), torch.where(scale > 0, scale, torch.ones_like(scale)).to(v.dtype)


def series_scale(
    values: torch.Tensor, seen: torch.Tensor, context: int, rule: str = "offset"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(loc, scale)`` ``(B, V)``: mean and spread of the seen context values.

    Rule ``offset`` adds 0.1 % of the mean to the spread, so a small change on a large
    offset nearly vanishes. Rule ``step`` does not: the spread is at least the smallest
    recorded step, and only a series that never moves falls back on its level.
    """
    if rule == "step":
        return _step_scale(values[..., :context], seen[..., :context])
    if rule == "free":
        return _free_scale(values[..., :context], seen[..., :context])
    v, s = values[..., :context], seen[..., :context].float()
    count = s.sum(-1).clamp(min=1)
    loc = (v * s).sum(-1) / count
    var = (((v - loc[..., None]) ** 2) * s).sum(-1) / count
    scale = var.sqrt().clamp(min=SCALE_FLOOR) + SCALE_FLOOR * loc.abs()
    return loc, scale


def slow_averages(z: torch.Tensor, seen: torch.Tensor, lengths: tuple) -> torch.Tensor:
    """Return exponential averages ``(B, V, K, T)`` of the seen values up to every step.

    Missing values are skipped, so where nothing more is seen the last average stays.
    """
    t = torch.arange(z.shape[-1], device=z.device)
    age = (t[:, None] - t[None]).float()
    out, w = [], seen.float()
    for n in lengths:
        k = torch.where(age >= 0, torch.exp(-age.clamp(min=0) / n), 0.0).T
        out.append(((z * w).float() @ k) / (w @ k).clamp(min=1e-30) * (w.cumsum(-1) > 0))
    return torch.stack(out, 2).to(z.dtype)


def _rotary(positions: torch.Tensor, dim: int, base: float) -> tuple[torch.Tensor, ...]:
    """Return ``(cos, sin)`` ``(1, N, dim)`` of positions ``(N,)``, ``(B, N, dim)`` of ``(B, N)``."""
    inv = 1.0 / base ** (torch.arange(0, dim, 2, device=positions.device).float() / dim)
    freqs = positions.float()[..., None] * inv
    emb = torch.cat([freqs, freqs], -1)
    emb = emb[None] if positions.dim() == 1 else emb
    return emb.cos(), emb.sin()


class Lpm(nn.Module):
    """Tokenizer, alternating time and group blocks, nine-quantile head."""

    def __init__(self, config: LpmConfig) -> None:
        """Build every part; output maps of the blocks and the head start at zero."""
        super().__init__()
        self.config = c = config
        self.patch_in = nn.Sequential(
            nn.Linear(2 * c.patch, c.width), nn.SiLU(), nn.Linear(c.width, c.width)
        )
        self.level_in = nn.Linear(2, c.width)
        self.role = nn.Embedding(3 if c.untold else 2, c.width)
        self.future = nn.Embedding(2, c.width)
        self.names = nn.EmbeddingBag(c.name_buckets, c.width, mode="mean", padding_idx=0)
        if c.zero_names:
            nn.init.zeros_(self.names.weight)
        self.step_in = nn.Linear(1, c.width)
        self.blocks = nn.ModuleList(
            PhysicalBlock(c.width, c.heads, c.head_dim, c.ffn) for _ in range(c.blocks)
        )
        self.norm = nn.RMSNorm(c.width, eps=1e-6)
        if c.split:
            if not 0 < c.split < c.blocks or c.split % 2:
                raise ValueError("split is an even number of blocks below blocks")
            # scale and shift of the command's own tokens, one map per later block
            self.film_norm = nn.RMSNorm(c.width, eps=1e-6)
            self.film = nn.ModuleList(
                nn.Linear(c.width, 2 * c.width) for _ in range(c.blocks - c.split)
            )
            for m in self.film:
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)
        if c.fitted:  # values of a patch, a flag and two check errors, see with_fit
            self.fitted_in = nn.Linear(c.patch + 3, c.width, bias=False)
            nn.init.zeros_(self.fitted_in.weight)
        if c.averages:  # slow averages of a command over a patch; starts at zero
            self.averages_in = nn.Linear(len(c.averages) * c.patch, c.width, bias=False)
            nn.init.zeros_(self.averages_in.weight)
        if c.copy:  # the copied patch and its facts; how much of the answer is the copy
            self.copy_in = nn.Linear(c.patch + 3, c.width, bias=False)
            nn.init.zeros_(self.copy_in.weight)
            self.copy_gate = nn.Linear(c.width + 3, c.patch)
            nn.init.zeros_(self.copy_gate.weight)
            nn.init.constant_(self.copy_gate.bias, COPY_START)
        if c.near:
            if c.near % c.patch:
                raise ValueError("near is a multiple of the patch")
            self.near_in = nn.Linear(STEPS + 1, c.width, bias=False)  # into the future tokens
            nn.init.zeros_(self.near_in.weight)
            self.near_steps = nn.Linear(STEPS + 1, c.width)
            self.near_state = nn.Linear(c.width, c.width, bias=False)
            self.near_out = nn.Linear(c.width, c.patch)
            nn.init.zeros_(self.near_out.weight)
            nn.init.zeros_(self.near_out.bias)
            self.near_gate = nn.Linear(c.width, c.patch)
            nn.init.zeros_(self.near_gate.weight)
            nn.init.zeros_(self.near_gate.bias)
            self.near_start = nn.Parameter(start_share(c.near).view(-1, c.patch))
        if c.base:  # how far to trust the base, from its two errors on the past; starts at 1
            self.trust = nn.Linear(2, 1)
            nn.init.zeros_(self.trust.weight)
            nn.init.zeros_(self.trust.bias)
        # latent predictor: alternating blocks with zero output maps, so a new
        # predictor returns its input (the latent ``z`` plus a learned change)
        self.predictor = nn.ModuleList(
            PhysicalBlock(c.width, c.heads, c.head_dim, c.ffn)
            for _ in range(c.predictor_blocks)
        )
        self.head = nn.Linear(c.width, c.patch * len(LEVELS))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        if c.recent:
            self.recent_in = nn.Linear(c.patch + 2, c.width, bias=False)  # see lately
            nn.init.zeros_(self.recent_in.weight)
        if c.coarse:  # all values of a large patch, a projection of its own
            if not c.recent or c.coarse % c.patch or FINE % c.coarse:
                raise ValueError("coarse patches belong to a long past and hold whole patches")
            self.coarse_in = nn.Sequential(nn.Linear(2 * c.coarse, c.width), nn.SiLU(), nn.Linear(c.width, c.width))
            self.coarse_recent = nn.Linear(c.coarse + 2, c.width, bias=False)
            nn.init.zeros_(self.coarse_recent.weight)
        if c.refs:  # last, so that every other weight starts as in a tower without memory
            if c.split:
                raise ValueError("a split tower has no machine memory")
            self.other = nn.Parameter(torch.zeros(c.width))  # mark "other recording"
            self.nothing = nn.Parameter(torch.zeros(c.width))  # there is no memory
            self.machine_in = nn.Linear(c.patch + 2, c.width, bias=False)  # see beside
            nn.init.zeros_(self.machine_in.weight)
            self.age_in = nn.Linear(3, c.width, bias=False)  # how far back a piece lies
            nn.init.zeros_(self.age_in.weight)

        if c.response:  # after everything else, for the same reason
            if c.split or c.predictor_blocks:
                raise ValueError("a split tower or one with a latent predictor has no path of single rows")
            self.response = Response(c.width, c.response)

    def load_old(self, state: dict) -> None:
        """Load weights; those of a tower without memory leave the parts of the memory at zero."""
        gone = self.load_state_dict(state, strict=False)
        if gone.unexpected_keys or set(gone.missing_keys) - set(NEW) - set(COARSE) - set(RESPONSE):
            raise RuntimeError(f"weights do not fit: {gone}")

    def remember(self, batch: dict) -> dict | None:
        """Return the machine memory: keys and values of every time block for every piece.

        ``mem_values`` and ``mem_seen`` ``(M, V, K, C)``: ``K`` pieces of ``M`` machines, a
        piece without any seen value is no piece. ``mem_role``, ``mem_names``, ``mem_valid``
        ``(M, V, ...)`` and ``mem_step`` ``(M,)`` as in a window. No piece ever sees a window.

        ``mem_age`` ``(M, K)``: 0 for a piece of another recording. These pass the blocks one by
        one, positions counted anew in each, so neither order nor number matter. An age of 1, 2,
        ...: the piece ends so many lengths of a piece, less one, before the window begins.
        These lie at their true distance from the window and see each other along time, as one
        long past would. Level and spread come from all pieces.

        One memory serves any number of windows: put it into their batches as ``memory``, with
        ``mem_of`` ``(B,)`` (-1: none).
        """
        c = self.config
        x, seen = batch["mem_values"], batch["mem_seen"]
        m, v, k, t = x.shape
        has = seen.any(-1).any(1)  # (M, K)
        if not bool(has.any()):
            return None
        flat = seen.reshape(m, v, k * t)
        loc, scale = series_scale(x.reshape(m, v, k * t), flat, k * t, c.scale_rule)
        age = batch["mem_age"] if "mem_age" in batch else torch.zeros_like(has, dtype=torch.long)
        p, parts = t // c.patch, []  # (memory, piece) and what every block along time gave

        def run(of: torch.Tensor, x: torch.Tensor, seen: torch.Tensor, mark: torch.Tensor, **how: torch.Tensor) -> list:
            role, give = batch["mem_role"][of], []
            one = {"values": x, "seen": seen, "role": role, "n_future": 0, "told": role == KNOWN,
                   "names": batch["mem_names"][of], "step_s": batch["mem_step"][of]}  # fmt: skip
            h = self.tokens(one, loc[of], scale[of]) + mark
            self._mix(self.blocks, h, batch["mem_valid"][of], give=give, **how)
            return give

        of, piece = torch.nonzero(has & (age == 0), as_tuple=True)
        if len(of):
            give = run(of, x[of, :, piece], seen[of, :, piece], self.other)
            parts.append((of, piece, [[y.view(len(of), v, *y.shape[1:]) for y in kv] for kv in give]))
        near = has & (age > 0)
        rows = torch.nonzero(near.any(1)).flatten()
        if len(rows):
            on, back = near[rows], age[rows]
            where = (torch.arange(p, device=x.device) - p * back[..., None]).flatten(1)  # (R, K * P)
            far = back.clamp(min=1).to(x.dtype)
            told = torch.stack([torch.ones_like(far), 1 / far, torch.log2(far) / 3], -1)
            mark = self.age_in(told).repeat_interleave(p, 1)[:, None]  # (R, 1, K * P, width)
            give = run(rows, x[rows].flatten(2), (seen[rows] & on[:, None, :, None]).flatten(2), mark,
                       at=where, there=on.repeat_interleave(p, 1))  # fmt: skip
            i, piece = torch.nonzero(on, as_tuple=True)
            cut = lambda y: y.view(len(rows), v, y.shape[1], k, p, y.shape[-1])[i, :, :, piece]  # noqa: E731
            parts.append((rows[i], piece, [[cut(y) for y in kv] for kv in give]))
        kept = []
        for block in range(len(parts[0][2])):  # to (M, V, heads, K * P, head_dim)
            both = []
            for kv in range(2):
                first = parts[0][2][block][kv]
                full = first.new_zeros(m, k, *first.shape[1:])
                for of, piece, got in parts:
                    full = full.index_put((of, piece), got[block][kv].to(full.dtype))
                both.append(full.permute(0, 2, 3, 1, 4, 5).flatten(3, 4))
            kept.append(tuple(both))
        known = flat.any(-1) & batch["mem_valid"]  # (M, V)
        at = has.repeat_interleave(p, 1)  # (M, K * P)
        return {"kept": kept, "loc": loc, "scale": scale, "known": known, "at": at}

    def gone(self, batch: dict) -> torch.Tensor | None:
        """Return how many patches ``(B,)`` at the start of every window hold nothing, None: no past longer than ``LEAST``.

        They are no tokens: a window of 300 rows in a batch of 2,048 gets the answer it gets
        alone. The last ``LEAST`` rows are always tokens, as in a tower of 256 steps.
        """
        c, now = self.config, batch["context"]
        if not c.recent or now <= LEAST:
            return None
        return first_patch(batch, c.patch)

    def lately(self, batch: dict, loc: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """Return every patch in the units of the last ``LEAST`` rows of its series, with these units ``(B, V, P, patch + 2)``.

        Level and spread are those of the whole past, so a signal that was large long ago is
        nearly flat now. Two numbers alone could not bring its shape back. A series without a
        value in the last rows gives zeros.
        """
        c, now = self.config, batch["context"]
        last = slice(max(0, now - LEAST), now)
        values, seen = batch["values"], batch["seen"]
        there = seen[..., last]
        mid, size = series_scale(values[..., last], there, LEAST, c.scale_rule)
        z = ((values - mid[..., None]) / size[..., None]).clamp(-Z_CLIP, Z_CLIP)
        z = torch.where(seen, z, torch.zeros_like(z)).view(*values.shape[:2], -1, c.patch)
        lies = torch.stack([torch.asinh((mid - loc) / scale), torch.log(size / scale)], -1)
        return torch.cat([z, lies[:, :, None].expand(*z.shape[:3], 2)], -1) * there.any(-1)[..., None, None]

    def encode_long(self, batch: dict, room: float = math.inf) -> dict:
        """Return what ``encode`` does for a batch of ``packing.pack_long``: every row is one series.

        A token is computed only for the patches a window has. The states of the others are zero.
        """
        c = self.config
        if c.split or c.fitted or c.causal or c.averages or c.refs or len(self.predictor):
            raise ValueError("such a tower has no long past")
        loc, scale = self.scales(batch)
        values, seen = batch["values"], batch["seen"]
        n, _, t = values.shape
        p, ahead = t // c.patch, batch["n_future"]
        z = ((values - loc[..., None]) / scale[..., None]).clamp(-Z_CLIP, Z_CLIP)
        z = torch.where(seen, z, torch.zeros_like(z))
        patches = torch.cat([z.view(n, p, c.patch), seen.float().view(n, p, c.patch)], -1)
        of, at = batch["cell_series"], batch["cell_patch"]
        level = torch.stack([torch.asinh(loc), torch.log(scale)], -1)
        if c.scale_rule == "free":
            level = torch.stack([torch.asinh(loc / scale), torch.zeros_like(loc)], -1)
        role = batch["role"]
        if c.untold:
            role = torch.where((role == KNOWN) & ~batch["told"], 2, role)
        step = torch.log10(batch["step_s"].clamp(min=1e-3))
        about = self.level_in(level)[:, 0] + self.role(role)[:, 0] + self.names(batch["names"][:, 0]) + self.step_in(step[:, None])
        lately = self.lately(batch, loc, scale)[:, 0] if c.recent else None
        some = batch["fine_at"] if c.coarse else slice(None)
        tok = self.patch_in(patches[of[some], at[some]])
        if c.recent:
            tok = tok + self.recent_in(lately[of[some], at[some]])
        if c.coarse:
            whole = tok.new_zeros(len(of), c.width).index_copy(0, some, tok)
            large, k = batch["coarse_at"], c.coarse // c.patch
            four = of[large][:, None], at[large][:, None] + torch.arange(k, device=at.device)
            x = patches[four].view(-1, k, 2, c.patch).transpose(1, 2).flatten(1)  # values, then flags
            y = lately[four]
            far = self.coarse_in(x) + self.coarse_recent(torch.cat([y[..., : c.patch].flatten(1), y[:, 0, c.patch :]], -1))
            tok = whole.index_copy(0, large, far.to(whole.dtype))
        tok = tok + about[of] + self.future((at >= p - ahead).long())
        cycle, near = self.cycle(batch, loc, scale), self.near(batch, loc, scale)
        extra = self.with_past(tok.new_zeros(n, 1, ahead, c.width), batch, cycle, near)[:, 0]
        future = batch["future_at"]
        tok = tok.index_add(0, future, extra[of[future], at[future] - (p - ahead)].to(tok.dtype))
        line, group = batch["sheet_line"], batch["sheet_group"]
        s, wide, long = line.shape
        h = tok.new_zeros(s * wide * long, c.width).index_copy(0, batch["cell_at"], tok).view(s, wide, long, -1)
        place = batch["cell_place"]
        turned = _rotary(place.new_zeros(s * wide * long).index_copy(0, batch["cell_at"], place).view(s * wide, long), c.head_dim, c.rotary_base)
        line = line.view(s * wide, long)
        time_mask = (line[:, :, None] == line[:, None])[:, None]
        group = group.reshape(s * long, wide)
        alone = torch.eye(wide, dtype=torch.bool, device=h.device)
        group_mask = ((group[:, :, None] == group[:, None]) & (group >= 0)[:, None] | alone)[:, None]
        one = KEPT * c.width * line.numel() / 1e9
        layers = 0 if BASE_GB + one * len(self.blocks) <= room else min(len(self.blocks), math.ceil((BASE_GB + one * len(self.blocks) - room) / one))
        h, _ = self._packed(h, turned, time_mask, group_mask, again=layers)
        h = self.norm(h.reshape(s * wide * long, -1).index_select(0, batch["cell_at"][some]))  # large patches are read, not forecast
        h = h.new_zeros(n * p, c.width).index_copy(0, of[some] * p + at[some], h).view(n, 1, p, -1)
        return {"h": h, "loc": loc, "scale": scale, "cycle": cycle, "near": near}

    def again(self, windows: int, memory: int, series: int, keys: int, room: float) -> tuple[bool, int]:
        """Return what is computed again on the way back so that a packed step stays under ``room`` GB.

        ``windows``, ``memory``: tokens. First the reading blocks, which copy ``keys`` keys and
        values for each of ``series`` series and are cheap to repeat, then the first blocks of
        the memory, as many as needed.
        """
        c = self.config
        one = KEPT * c.width / 1e9
        reads = len(self.blocks[::2])
        copies = 4 * c.width * series * keys * reads / 1e9  # keys and values in two bytes
        own = BASE_GB + windows * one * len(self.blocks)
        layers = max(1, 2 * reads - 2)  # after the last reading nobody asks the memory
        if own + copies + memory * one * layers <= room:
            return False, 0
        left = room - (own - windows * one * reads) - memory * one * layers
        if left >= 0:
            return True, 0
        return True, min(layers, math.ceil(-left / max(memory * one, 1e-9)))

    def _packed(  # noqa: PLR0913
        self, h: torch.Tensor, turned: tuple, time_mask: torch.Tensor | None, group_mask: torch.Tensor | None,
        kept: list | None = None, read: torch.Tensor | None = None, give: int = 0, again: int = 0,
    ) -> tuple[torch.Tensor, list]:  # fmt: skip
        """Run the blocks on places without empty rows, as ``_mix`` does.

        ``give``: cells per series of a sheet; then it returns the keys and values of every cell
        after each block along time and stops when the last ones are there. ``kept`` and
        ``read``: these, and the cells that every series reads. The first ``again`` blocks are
        computed again on the way back.
        """
        b, v, p, _ = h.shape
        last, out = len(self.blocks) - 2 + len(self.blocks) % 2, []

        def cells(kv: tuple) -> tuple:  # (B * V, heads, L * P, dim) to (B * V * L, heads, P, dim)
            return tuple(y.view(b * v, y.shape[1], give, p // give, -1).transpose(1, 2).flatten(0, 1) for y in kv)

        for i, block in enumerate(self.blocks):
            on = i < again and torch.is_grad_enabled()
            run = (lambda f, *a: checkpoint(f, *a, use_reentrant=False, preserve_rng_state=False, determinism_check="none")) if on else lambda f, *a: f(*a)
            if i % 2:
                x = run(block, h.transpose(1, 2).reshape(b * p, v, -1), None, group_mask)
                h = x.view(b, p, v, -1).transpose(1, 2)
                continue
            x = h.reshape(b * v, p, -1)
            cos_sin = tuple(y.to(x.dtype) for y in turned)
            if give and i == last:
                out.append(cells(block.keys(x, cos_sin)))
                break
            if give:
                x, kv = run(block, x, cos_sin, time_mask, None, True)
                out.append(cells(kv))
            elif kept is not None:

                def reading(x: torch.Tensor, *kv: torch.Tensor, block: nn.Module = block, cos_sin: tuple = cos_sin) -> torch.Tensor:
                    n = read.shape[-1]
                    more = (y.index_select(0, read.flatten()).view(b * v, n, *y.shape[1:]).transpose(1, 2).flatten(2, 3) for y in kv)
                    return block(x, cos_sin, time_mask, tuple(more))

                x = run(reading, x, *kept[i // 2])
            else:
                x = run(block, x, cos_sin, time_mask)
            h = x.view(b, v, p, -1)
        return h, out

    def remember_packed(self, batch: dict, again: int) -> dict | None:
        """Return what ``remember`` does, for the cells of ``packing.pack``."""
        if "sheet_line" not in batch:
            return None
        c = self.config
        x, seen = batch["mem_values"], batch["mem_seen"]
        m, v, k, t = x.shape
        p = t // c.patch
        loc, scale = series_scale(x.reshape(m, v, k * t), seen.reshape(m, v, k * t), k * t, c.scale_rule)
        of, series, age = batch["cell_memory"], batch["cell_series"], batch["cell_age"]
        role = batch["mem_role"][of, series][:, None]
        one = {"values": x[of, series, batch["cell_piece"]][:, None], "seen": seen[of, series, batch["cell_piece"]][:, None],
               "role": role, "told": role == KNOWN, "names": batch["mem_names"][of, series][:, None],
               "step_s": batch["mem_step"][of], "n_future": 0}  # fmt: skip
        far = age.clamp(min=1).to(x.dtype)
        told = self.age_in(torch.stack([torch.ones_like(far), 1 / far, torch.log2(far) / 3], -1))
        mark = torch.where((age > 0)[:, None], told, self.other)[:, None]
        tok = self.tokens(one, loc[of, series][:, None], scale[of, series][:, None])[:, 0] + mark
        line = batch["sheet_line"]
        s, wide, long = line.shape
        h = tok.new_zeros(s * wide * long, p, c.width).index_copy(0, batch["cell_at"], tok)
        at = torch.arange(p, device=x.device) - p * age[:, None]
        at = at.new_zeros(s * wide * long, p).index_copy(0, batch["cell_at"], at)
        line = line.view(s * wide, long).repeat_interleave(p, 1)
        time_mask = (line[:, :, None] == line[:, None])[:, None]
        group = batch["sheet_group"].reshape(s * long, wide).repeat_interleave(p, 0)
        alone = torch.eye(wide, dtype=torch.bool, device=x.device)
        group_mask = ((group[:, :, None] == group[:, None]) & (group >= 0)[:, None] | alone)[:, None]
        turned = _rotary(at.view(s * wide, long * p), c.head_dim, c.rotary_base)
        _, kept = self._packed(h.view(s, wide, long * p, -1), turned, time_mask, group_mask, give=long, again=again)
        return {"kept": kept, "loc": loc, "scale": scale}

    def encode_packed(self, batch: dict, room: float = math.inf) -> dict:
        """Return what ``encode`` does for a batch of ``packing.pack``; ``room``: GB of the card a step may take."""
        c = self.config
        if c.split or c.fitted or c.causal or c.averages or len(self.predictor):
            raise ValueError("such a tower is not packed")
        loc, scale = self.scales(batch)
        h = self.tokens(batch, loc, scale)
        b, v, p, _ = h.shape
        owner, memory, reads = batch["packed"], None, False
        if c.refs:
            sizes = (0, 0)
            if "sheet_line" in batch:
                sizes = batch["sheet_line"].numel() * batch["mem_values"].shape[-1] // c.patch, p + batch["read"].shape[-1] * batch["mem_values"].shape[-1] // c.patch
            reads, layers = self.again(b * v * p, sizes[0], b * v, sizes[1], room)
            memory = self.remember_packed(batch, layers)
            if memory is None:
                h = h + self.nothing
            else:
                of, series = batch["slot_memory"], batch["slot_series"]
                pick = lambda y: y[of.clamp(min=0), series]  # noqa: E731
                h = self._beside(h, batch, pick(memory["loc"]), pick(memory["scale"]), batch["slot_known"], of >= 0, loc, scale)
        cycle, near = self.cycle(batch, loc, scale), self.near(batch, loc, scale)
        h = self.with_past(h, batch, cycle, near)
        alone = torch.eye(v, dtype=torch.bool, device=h.device)
        same = (owner[:, :, None] == owner[:, None]) & (owner >= 0)[:, None] | alone
        group_mask = same[:, None].repeat_interleave(p, 0)[:, None].view(b * p, 1, v, v)
        turned = _rotary(torch.arange(p, device=h.device), c.head_dim, c.rotary_base)
        if memory is None:
            h, _ = self._packed(h, turned, None, group_mask)
        else:
            read = batch["read"].view(b * v, -1)
            q = batch["mem_values"].shape[-1] // c.patch
            there = (read >= 0).repeat_interleave(q, 1)
            there = torch.cat([there.new_ones(b * v, p), there], 1)[:, None, None]
            time_mask = there.expand(b * v, 1, p, -1)
            h, _ = self._packed(h, turned, time_mask, group_mask, memory["kept"], read.clamp(min=0), again=len(self.blocks) * reads)
        return {"h": self.norm(h), "loc": loc, "scale": scale, "cycle": cycle, "near": near}

    def beside(
        self, h: torch.Tensor, batch: dict, memory: dict | None, loc: torch.Tensor, scale: torch.Tensor
    ) -> torch.Tensor:
        """Tell the tokens of the window that it has no memory, or how it lies in its machine.

        The window keeps its own level and spread. A command that stood still in it has hardly
        any spread, so its next move is cut off at ``Z_CLIP`` and its size is lost. Hence every
        patch is also given in the units of the machine, with level and spread of the window in
        these units. The maps start at zero.
        """
        if memory is None:
            return h + self.nothing
        of, on = batch["mem_of"].clamp(min=0), batch["mem_of"] >= 0
        known = memory["known"][of] & on[:, None]
        return self._beside(h, batch, memory["loc"][of], memory["scale"][of], known, on[:, None].expand_as(known), loc, scale)

    def _beside(  # noqa: PLR0913
        self, h: torch.Tensor, batch: dict, mid: torch.Tensor, size: torch.Tensor, known: torch.Tensor,
        on: torch.Tensor, loc: torch.Tensor, scale: torch.Tensor,
    ) -> torch.Tensor:  # fmt: skip
        """Do what ``beside`` says, all ``(B, V)``: level and spread of the machine, is it known, is there a memory."""
        c = self.config
        z = ((batch["values"] - mid[..., None]) / size[..., None]).clamp(-Z_CLIP, Z_CLIP)
        z = torch.where(batch["seen"], z, torch.zeros_like(z)).view(*h.shape[:3], c.patch)
        lies = torch.stack([torch.asinh((loc - mid) / size), torch.log(scale / size)], -1)
        told = torch.cat([z, lies[:, :, None].expand(*h.shape[:3], 2)], -1)
        told = told * known[..., None, None]
        return h + self.machine_in(told) + self.nothing * (~on)[..., None, None]

    def tokens(self, batch: dict, loc: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """Return the tokens ``(B, V, P, width)`` of a batch (see ``forward``)."""
        c = self.config
        values, seen = batch["values"], batch["seen"]
        b, v, t = values.shape
        p = t // c.patch
        z = ((values - loc[..., None]) / scale[..., None]).clamp(-Z_CLIP, Z_CLIP)
        z = torch.where(seen, z, torch.zeros_like(z))
        patches = torch.cat(
            [z.view(b, v, p, c.patch), seen.float().view(b, v, p, c.patch)], -1
        )
        tok = self.patch_in(patches)
        if c.averages:
            slow = slow_averages(z, seen, c.averages)
            slow = slow.view(b, v, len(c.averages), p, c.patch).transpose(2, 3)
            known = (batch["role"] == KNOWN)[..., None, None].to(z.dtype)
            tok = tok + self.averages_in(slow.flatten(-2) * known)
        level = torch.stack([torch.asinh(loc), torch.log(scale)], -1)
        if c.scale_rule == "free":  # the level in spreads: the same in every unit
            level = torch.stack([torch.asinh(loc / scale), torch.zeros_like(loc)], -1)
        tok = tok + self.level_in(level)[:, :, None]
        role = batch["role"]
        if c.untold:
            role = torch.where((role == KNOWN) & ~batch["told"], 2, role)
        tok = tok + self.role(role)[:, :, None]
        names = self.names(batch["names"].reshape(b * v, -1)).view(b, v, 1, -1)
        tok = tok + names
        step = torch.log10(batch["step_s"].clamp(min=1e-3))
        if step.dim() == 2:  # packed: the places of one row belong to several windows
            tok = tok + self.step_in(step[..., None])[:, :, None]
        else:
            tok = tok + self.step_in(step[:, None])[:, None, None]
        is_future = torch.arange(p, device=values.device) >= p - batch["n_future"]
        return tok + self.future(is_future.long())[None, None]

    def with_fit(
        self,
        h: torch.Tensor,
        batch: dict,
        key: str,
        loc: torch.Tensor,
        scale: torch.Tensor,
    ) -> torch.Tensor:
        """Add the fitted model's forecast ``batch[key]`` to the future patches of ``h``.

        The map starts at zero and has no constant: without a forecast nothing is added.
        The check errors tell how well the fitted model did on the past of this window.
        """
        c = self.config
        if not c.fitted or key not in batch:
            return h
        z = ((batch[key] - loc[..., None]) / scale[..., None]).clamp(-Z_CLIP, Z_CLIP)
        z = z.view(*z.shape[:2], -1, c.patch)
        ok = batch["fit_ok"][..., None, None].to(z.dtype)
        check = torch.asinh(batch["fit_check"])[:, :, None].expand(*z.shape[:3], 2)
        extra = self.fitted_in(
            torch.cat([z, torch.ones_like(z[..., :1]), check], -1) * ok
        )
        return h + F.pad(extra, (0, 0, h.shape[2] - extra.shape[2], 0))

    def cycle(
        self, batch: dict, loc: torch.Tensor, scale: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Return the copied last cycle in scaled units ``(B, V, P, patch)`` and its facts."""
        if not self.config.copy or batch["n_future"] < 1:
            return None
        z = ((batch["values"] - loc[..., None]) / scale[..., None]).clamp(-Z_CLIP, Z_CLIP)
        z = torch.where(batch["seen"], z, torch.zeros_like(z))
        gone = batch["gone"] if "gone" in batch else self.gone(batch)
        rows = None if gone is None else batch["context"] - gone * self.config.patch
        copy, facts = last_cycle(z, batch["seen"], batch["context"], self.config.cycle, rows)
        fits = (batch["role"] == FORECAST) & batch["valid"]
        facts = facts * fits[..., None]  # a command is told, not forecast
        copy = (copy * fits[..., None]).view(*copy.shape[:2], -1, self.config.patch)
        return copy, facts[:, :, None].expand(*copy.shape[:3], 3)

    def near(
        self, batch: dict, loc: torch.Tensor, scale: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Return last value, steps before it and flag, in scaled units; no command has one."""
        if not self.config.near or batch["n_future"] < 1:
            return None
        z = ((batch["values"] - loc[..., None]) / scale[..., None]).clamp(-Z_CLIP, Z_CLIP)
        z = torch.where(batch["seen"], z, torch.zeros_like(z))
        last, steps, has = last_steps(z, batch["seen"], batch["context"])
        has = has & (batch["role"] == FORECAST) & batch["valid"]
        return last * has, steps * has[..., None], has

    def _mix(
        self,
        blocks: nn.ModuleList,
        h: torch.Tensor,
        valid: torch.Tensor,
        keep: list | None = None,
        film: list | None = None,
        ahead: int = 0,
        give: list | None = None,
        memory: dict | None = None,
        mem_of: torch.Tensor | None = None,
        at: torch.Tensor | None = None,
        there: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run ``blocks`` on ``h`` (B, V, P, d): even along time, odd across series.

        ``film``: one ``(scale, shift)`` per block, applied to ``h`` before it. ``ahead``:
        future patches at the end, for a causal tower. ``give`` collects keys and values of the
        blocks along time. ``memory``: along time every series also reads its own tokens in the
        pieces of the memory ``mem_of`` of its row. ``at`` ``(B, P)``: positions of the patches if
        not 0, 1, 2, ...; ``there`` ``(B, P)``: which of them are read along time.
        """
        c = self.config
        b, v, p, _ = h.shape
        cos, sin = _rotary(torch.arange(p, device=h.device) if at is None else at, c.head_dim, c.rotary_base)
        if at is not None:
            cos, sin = (y.repeat_interleave(v, 0) for y in (cos, sin))
        none_cos = torch.ones(1, v, c.head_dim, device=h.device)
        none_sin = torch.zeros(1, v, c.head_dim, device=h.device)
        time_mask = torch.ones(1, 1, p, p, dtype=torch.bool, device=h.device)
        if c.causal and ahead:  # the whole past, and of the future only what came before
            at = torch.arange(p, device=h.device)
            time_mask = ((at[None] < p - ahead) | (at[None] <= at[:, None]))[None, None]
        keys = valid[:, None, :].expand(b, p, v).reshape(b * p, 1, 1, v)
        group_mask = keys.expand(b * p, 1, v, v)
        if SHORT_CUTS:
            time_mask = None if not (c.causal and ahead) else time_mask
            group_mask = None if bool(valid.all()) else group_mask
        if there is not None and not bool(there.all()):  # a patch that is not there reads itself
            time_mask = there.repeat_interleave(v, 0)[:, None, None] | torch.eye(p, dtype=torch.bool, device=h.device)
        if memory is not None:
            of, on = mem_of.clamp(min=0), (mem_of >= 0)[:, None, None]
            there = (memory["at"][of][:, None] & memory["known"][of][..., None] & on).view(b * v, 1, 1, -1)
            if time_mask is not None or not bool(there.all()):
                own = torch.ones(1, 1, p, p, dtype=torch.bool, device=h.device) if time_mask is None else time_mask
                time_mask = torch.cat([own.expand(b * v, 1, p, p), there.expand(b * v, 1, p, -1)], -1)
        again = COMPUTE_AGAIN and (give is not None or memory is not None) and torch.is_grad_enabled()
        run = (lambda f, *a: checkpoint(f, *a, use_reentrant=False)) if again else lambda f, *a: f(*a)
        for i, block in enumerate(blocks):
            if film is not None:
                h = h + h * film[i][0] + film[i][1]
            if i % 2 == 0:  # along the patches of one series
                x = h.reshape(b * v, p, -1)
                turned = cos.to(x.dtype), sin.to(x.dtype)
                if memory is not None:

                    def read(x: torch.Tensor, *kept: torch.Tensor, block: nn.Module = block, turned: tuple = turned) -> torch.Tensor:
                        return block(x, turned, time_mask, tuple(y[of].flatten(0, 1) for y in kept))  # one copy per window, not kept

                    x = run(read, x, *memory["kept"][i // 2])
                elif give is not None:
                    x, own_kv = run(block, x, turned, time_mask, None, True)
                    give.append(own_kv)
                else:
                    x = block(x, turned, time_mask)
                h = x.view(b, v, p, -1)
            else:  # across the series of one patch step
                x = h.transpose(1, 2).reshape(b * p, v, -1)
                turn = None if SHORT_CUTS else (none_cos.to(x.dtype), none_sin.to(x.dtype))
                x = run(block, x, turn, group_mask) if give is not None else block(x, turn, group_mask)
                h = x.view(b, p, v, -1).transpose(1, 2)
            if keep is not None:
                keep.append(h)
        return h

    def predict(self, h: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Return the predicted guess of the latents ``(B, V, P, d)`` from ``h``."""
        if not len(self.predictor):
            raise ValueError("this tower has no predictor (predictor_blocks = 0)")
        return self._mix(self.predictor, h, valid)

    def base(self, batch: dict, key: str, loc: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """Return the start ``(B, V, T)`` of the forecast in scaled units, 0 in the past.

        The fitted model's forecast ``batch[key]`` where there is one, else the last seen
        value of the series. The two errors on the past decide how far it is trusted.
        """
        values, now = batch["values"], batch["context"]
        z = ((values - loc[..., None]) / scale[..., None]).clamp(-Z_CLIP, Z_CLIP)
        out = torch.zeros_like(z)
        if now >= values.shape[-1]:
            return out
        seen = batch["seen"][..., :now]
        at = torch.where(seen, torch.arange(now, device=z.device), -1).amax(-1)
        last = z.gather(-1, at.clamp(min=0)[..., None]) * (at >= 0)[..., None]
        start = last.expand(*last.shape[:2], values.shape[-1] - now)
        if self.config.fitted and key in batch:
            fit = ((batch[key] - loc[..., None]) / scale[..., None]).clamp(-Z_CLIP, Z_CLIP)
            errors = torch.asinh(batch["fit_check"]) * batch["fit_ok"][..., None]
            far = 2 * torch.sigmoid(self.trust(errors.to(z.dtype)))  # 0: the last value
            far = far * batch["fit_ok"][..., None]
            start = start + far * (fit.to(z.dtype) - start)
        out[..., now:] = start * (batch["role"] == FORECAST)[..., None]
        return out

    def quantiles(
        self,
        h: torch.Tensor,
        loc: torch.Tensor,
        scale: torch.Tensor,
        base: torch.Tensor | None = None,
        cycle: tuple | None = None,
        near: tuple | None = None,
        ahead: int = 0,
    ) -> dict:
        """Return the nine monotone quantiles of every step decoded from latents ``h``.

        ``base`` ``(B, V, T)``: a forecast in scaled units that the head corrects.
        ``cycle``: the copy and its facts; a learned share moves the middle forecast to it.
        ``near``: see ``near``; the first of the ``ahead`` future patches move to an answer
        that starts at the last value, less with every step.
        """
        c = self.config
        b, v, p, _ = h.shape
        raw = self.head(h).view(b, v, p, c.patch, len(LEVELS))
        mid = raw[..., len(LEVELS) // 2 : len(LEVELS) // 2 + 1]
        steps = F.softplus(raw) * 0.5 + 1e-3  # monotone: the median plus cumulative gaps
        up = torch.cumsum(steps[..., len(LEVELS) // 2 + 1 :], -1)
        down = torch.flip(
            torch.cumsum(torch.flip(steps[..., : len(LEVELS) // 2], [-1]), -1), [-1]
        )
        zq = torch.cat([mid - down, mid, mid + up], -1).reshape(b, v, p * c.patch, -1)
        if base is not None:
            zq = zq + base[..., None]
        if cycle is not None:
            copy, facts = cycle
            n = copy.shape[2]
            state = torch.cat([h[:, :, p - n :], facts.to(h.dtype)], -1)
            share = torch.sigmoid(self.copy_gate(state).float()) * facts[..., 2:]
            mid = zq[:, :, (p - n) * c.patch :, len(LEVELS) // 2].float()
            move = share.flatten(2) * (copy.flatten(2) - mid)
            zq = zq + F.pad(move, ((p - n) * c.patch, 0))[..., None].to(zq.dtype)
        if near is not None:
            last, before, has = near
            n = min(self.near_start.shape[0], ahead)
            state = h[:, :, p - ahead : p - ahead + n]
            told = self.near_steps(torch.cat([before, last[..., None]], -1).to(h.dtype))
            out = self.near_out(F.silu(told[:, :, None] + self.near_state(state))).float()
            share = torch.sigmoid(self.near_gate(state).float() + self.near_start[:n])
            at = (p - ahead) * c.patch
            mid = zq[:, :, at : at + n * c.patch, len(LEVELS) // 2].float()
            goal = last[..., None] + out.flatten(2)
            move = share.flatten(2) * has[..., None] * (goal - mid)
            zq = zq + F.pad(move, (at, (ahead - n) * c.patch))[..., None].to(zq.dtype)
        q = zq * scale[..., None, None] + loc[..., None, None]
        return {"q": q, "zq": zq, "loc": loc, "scale": scale}

    def scales(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(loc, scale)`` of every series: given, or read from the context."""
        rule = self.config.scale_rule
        loc, scale = series_scale(batch["values"], batch["seen"], batch["context"], rule)
        if "loc" in batch:
            given = torch.isfinite(batch["loc"]) & torch.isfinite(batch["scale"])
            loc = torch.where(given, batch["loc"], loc)
            least = batch["scale"].clamp(min=SCALE_FLOOR)
            if rule == "free":
                least = torch.where(batch["scale"] > 0, batch["scale"], torch.ones_like(scale))
            if rule == "step":  # a spread of zero is a flat reference
                least = torch.where(batch["scale"] > 0, batch["scale"], flat_scale(loc))
            scale = torch.where(given, least, scale)
        return loc, scale

    def encode_two(self, batch: dict) -> dict:
        """Return the states of a split tower: ``free`` without the future commands, ``h`` with.

        The first ``split`` blocks read the past only. The later blocks run twice from that
        state. In the second run every future patch of a command whose plan was told is
        scaled and shifted by that plan before each block; attention carries it on. A told
        plan may have missing values, which the token shows: the machine then decides. The
        maps start at zero, so both states are equal before training. The fitted model's
        forecast enters behind the first blocks, each run with its own.
        """
        c = self.config
        loc, scale = self.scales(batch)
        future = (
            torch.arange(batch["seen"].shape[-1], device=loc.device) >= batch["context"]
        )
        known = (batch["role"] == KNOWN)[..., None] & future & batch["seen"]
        past = {**batch, "seen": batch["seen"] & ~known}
        h = self._mix(
            self.blocks[: c.split], self.tokens(past, loc, scale), batch["valid"],
            ahead=batch["n_future"],
        )
        later = self.blocks[c.split :]
        blind = self.with_fit(h, batch, "fit_free", loc, scale)
        free = self.norm(self._mix(later, blind, batch["valid"], ahead=batch["n_future"]))
        told = batch["told"] & batch["valid"]
        if not told.any():
            return {"h": free, "free": free, "loc": loc, "scale": scale}
        on = (told[..., None] & future.view(-1, c.patch).any(-1))[..., None].to(h.dtype)
        plan = self.film_norm(self.tokens(batch, loc, scale))
        film = [[on * x for x in m(plan).chunk(2, -1)] for m in self.film]
        h = self.with_fit(h, batch, "fit", loc, scale)
        h = self.norm(self._mix(later, h, batch["valid"], film=film, ahead=batch["n_future"]))
        return {"h": h, "free": free, "loc": loc, "scale": scale}

    def encode(self, batch: dict) -> dict:
        """Return the final token states ``h`` ``(B, V, P, width)`` and the series scale.

        ``batch``: ``values`` ``(B, V, T)`` float, ``seen`` ``(B, V, T)`` bool (False:
        unknown to the model), ``valid`` ``(B, V)`` bool (False: padded series), ``role``
        ``(B, V)`` long (``FORECAST`` or ``KNOWN``), ``names`` ``(B, V, words)`` long,
        ``step_s`` ``(B,)`` float, ``n_future`` int (future patches at the end) and
        ``context`` int (steps before the future: the scale reads only those).
        Optional ``loc`` and ``scale`` ``(B, V)``: where finite they replace the scale
        read from the window (a reference period, or a series with no seen value).
        Optional, for a tower with ``fitted``: the four arrays of ``fitted.fit_forecast``.
        For a tower with ``split``: ``told`` ``(B, V)`` bool, the commands with a plan.
        For a tower with ``refs``, optional: the pieces of ``remember`` or its result as
        ``memory``, and ``mem_of``. Without them the answer is that of a tower without memory.
        """
        loc, scale = self.scales(batch)
        h = self.with_fit(self.tokens(batch, loc, scale), batch, "fit", loc, scale)
        there, gone = None, self.gone(batch)
        if gone is not None:
            batch = {**batch, "gone": gone}
            there = torch.arange(h.shape[2], device=h.device) >= gone[:, None]
            if bool(there.all()):
                there = None
        if self.config.recent:
            h = h + self.recent_in(self.lately(batch, loc, scale))
        memory = None
        if self.config.refs:
            memory = batch.get("memory") or (self.remember(batch) if "mem_values" in batch else None)
            if memory is not None and not bool((batch["mem_of"] >= 0).any()):
                memory = None
            h = self.beside(h, batch, memory, loc, scale)
        cycle, near = self.cycle(batch, loc, scale), self.near(batch, loc, scale)
        h = self.with_past(h, batch, cycle, near)
        states: list = []
        h = self._mix(self.blocks, h, batch["valid"], states, ahead=batch["n_future"],
                      memory=memory, mem_of=batch.get("mem_of"), there=there)  # fmt: skip
        return {"h": self.norm(h), "loc": loc, "scale": scale, "blocks": states, "cycle": cycle, "near": near}

    def with_past(self, h: torch.Tensor, batch: dict, cycle: tuple | None, near: tuple | None) -> torch.Tensor:
        """Add the copied cycle and the last recorded steps to the future tokens."""
        if cycle:
            extra = self.copy_in(torch.cat(cycle, -1).to(h.dtype) * cycle[1][..., 2:].to(h.dtype))
            h = h + F.pad(extra, (0, 0, h.shape[2] - extra.shape[2], 0))
        if near:
            extra = self.near_in(torch.cat([near[1], near[0][..., None]], -1).to(h.dtype))
            future = torch.arange(h.shape[2], device=h.device) >= h.shape[2] - batch["n_future"]
            h = h + extra[:, :, None] * future[:, None].to(h.dtype)
        return h

    def laid_out(self, batch: dict) -> dict:
        """Return the answer of ``encode_long`` for a batch of whole windows, zero for empty places."""
        from physics_tower.packing import pack_long

        plain = {k: x.cpu() if torch.is_tensor(x) else x for k, x in batch.items() if k not in ("rng",)}
        kind = batch["values"].device
        out = self({k: x.to(kind) if torch.is_tensor(x) else x for k, x in pack_long(plain, self.config.patch, self.config.coarse).items()})
        at, got = torch.nonzero(batch["valid"], as_tuple=True), {}
        for k in ("q", "zq", "loc", "scale", "h"):
            x = out[k][:, 0]
            got[k] = x.new_full((*batch["valid"].shape, *x.shape[1:]), float(k == "scale")).index_put(at, x)
        return got

    def forward(self, batch: dict, latent: bool = False, room: float = math.inf) -> dict:
        """Return quantiles of every step in physical and scaled units (``encode``).

        ``latent`` decodes the latent predictor's guess instead of the encoder state.
        The result also holds the encoder latents ``h``. A split tower also returns
        ``free``, the same quantiles forecast without any future command. ``room``: for a
        packed batch, see ``encode_packed``.
        """
        if self.config.coarse and batch["context"] > FINE and "cell_patch" not in batch:
            return self.laid_out(batch)
        if "packed" in batch or "cell_patch" in batch:
            enc = self.encode_packed(batch, room) if "packed" in batch else self.encode_long(batch, room)
            scale = enc["loc"], enc["scale"]
            start = self.base(batch, "fit", *scale) if self.config.base else None
            return self.answered(self.quantiles(enc["h"], *scale, start, enc["cycle"], enc["near"], batch["n_future"]), enc["h"], batch) | {"h": enc["h"]}
        if self.config.split:
            enc = self.encode_two(batch)
            scale = enc["loc"], enc["scale"]
            start = [self.base(batch, k, *scale) if self.config.base else None
                     for k in ("fit_free", "fit")]  # fmt: skip
            free = self.quantiles(enc["free"], *scale, start[0])
            return self.quantiles(enc["h"], *scale, start[1]) | {"h": enc["h"], "free": free}
        enc = self.encode(batch)
        h = self.predict(enc["h"], batch["valid"]) if latent else enc["h"]
        scale = enc["loc"], enc["scale"]
        start = self.base(batch, "fit", *scale) if self.config.base else None
        out = self.quantiles(h, *scale, start, enc["cycle"], enc["near"], batch["n_future"])
        return self.answered(out, h, batch) | {"h": enc["h"]}

    def response_parts(self, out: dict, h: torch.Tensor, batch: dict) -> tuple:
        """Return the arguments of ``response``: every series of the batch in one long list."""
        p, loc, scale = h.shape[2], out["loc"], out["scale"]
        z = ((batch["values"] - loc[..., None]) / scale[..., None]).clamp(-Z_CLIP, Z_CLIP)
        z = torch.where(batch["seen"], z, torch.zeros_like(z))
        at = (batch["reads_at"], batch["gives_at"]) if "reads_at" in batch else tables(*who_answers(batch))
        return h[:, :, p - batch["n_future"] :].flatten(0, 1), z.flatten(0, 1), batch["seen"].flatten(0, 1), batch["context"], *at

    def answered(self, out: dict, h: torch.Tensor, batch: dict) -> dict:
        """Add the quick answers of the sensors to the told commands to all nine levels, see ``response``.

        Last, behind the copy and the last value: these would take it out of the first rows again.
        """
        c, ahead = self.config, batch["n_future"]
        if not c.response or ahead < 1:
            return out
        b, v, p, _ = h.shape
        d = self.response(*self.response_parts(out, h, batch)).view(b, v, -1, 1)
        scale = out["scale"]
        d = F.pad(d, (0, 0, batch["context"], 0))
        return {**out, "zq": out["zq"] + d, "q": out["q"] + d * scale[..., None, None]}


def who_answers(batch: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return window, is a sensor, is a command with a plan, for every place of a batch in one list."""
    b, v = batch["valid"].shape
    if "window" in batch:  # pack_long: one series in every row
        window = batch["window"][:, None]
    elif "packed" in batch:  # several windows in a row, -1: empty
        window = batch["packed"].clamp(min=0)
    else:
        window = torch.arange(b, device=batch["valid"].device)[:, None].expand(b, v)
    reads = (batch["role"] == FORECAST) & batch["valid"]
    gives = (batch["role"] == KNOWN) & batch["told"] & batch["valid"]
    return window.flatten(), reads.flatten(), gives.flatten()


def pinball(zq: torch.Tensor, truth_z: torch.Tensor, where: torch.Tensor) -> torch.Tensor:
    """Return the mean pinball loss over the nine levels where ``where`` is True."""
    levels = torch.tensor(LEVELS, device=zq.device, dtype=zq.dtype)
    diff = truth_z[..., None] - zq
    loss = torch.maximum(levels * diff, (levels - 1) * diff).mean(-1)
    w = where.float()
    return (loss * w).sum() / w.sum().clamp(min=1)


def parameter_count(model: nn.Module) -> int:
    """Return the number of parameters."""
    return sum(p.numel() for p in model.parameters())


def round_up(steps: int, patch: int) -> int:
    """Return ``steps`` rounded up to whole patches."""
    return int(math.ceil(steps / patch) * patch)
