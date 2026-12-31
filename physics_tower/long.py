"""Long training: passes over the data in place of steps, large steps in small pieces, averaged weights.

``--epochs E``: every row of the data is shown E times on average. A source with a high weight
and few recordings would be shown hundreds of times by then, so ``--most-passes`` caps every
source and ``--least-passes`` lifts those that are hardly seen; what is taken from one goes to
the others in the shares they have. Two folders of the same name are the same recordings cut
in two lengths and share one cap.

``--accumulate A``: a step holds A times ``--batch-size`` windows. ``--token-budget N``: these
are laid into pieces of at most N tokens, whole machines at a time, the largest first, so the
number of windows of a piece follows their size and the card is full at every piece. The
windows of a step are drawn before they are laid out: the budget never decides what is learnt.

Each piece counts by its number of steps with a loss. The mean over the pieces is therefore the
mean over the step, and the gradient is that of one large batch.

``--ema D``: an average of the weights, saved beside them as ``weights-average.pt``.
"""

import argparse
import math
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import numpy as np
import torch

from physics_tower.model import FINE, LpmConfig, first_patch
from physics_tower.packing import pack_long, patches_of

OPTIONS = {"epochs": "0.0", "least_passes": "1.0", "most_passes": "50.0", "accumulate": "1", "token_budget": "0", "ema": "0.0", "branch_from": "None", "branch_steps": "0", "far_limit": "0.0"}  # at rest
DRAWS = 20000  # of a past, for its mean length


# ---------------------------------------------------------------- how long
def rows_of(source) -> int:  # noqa: ANN001
    """Return the rows of a recording."""
    return min(source.states.shape[1] - 1, source.controls.shape[1])


def rows_held(source) -> int:  # noqa: ANN001
    """Return the rows of a source."""
    return len(source.states) * rows_of(source)


def rows_shown(source, args: argparse.Namespace) -> float:  # noqa: ANN001
    """Return how many rows a window of ``--any-past`` shows on average, past and forecast, as ``Source.place_long`` draws them.

    Views with several rows a step and rows of other recordings are not counted.
    """
    return _shown(rows_of(source), args.context, args.horizon, args.patch, args.least_history,
                  (args.random_past_share if args.random_past else 0.0), args.full_share)  # fmt: skip


def _shown(rows: int, context: int, horizon: int, patch: int, least: int, short: float, full: float) -> float:  # noqa: PLR0913
    most = min(context, rows - horizon) // patch * patch
    if most < patch:
        raise ValueError(f"episodes of {rows} steps are too short")
    least = min(least, most)
    even = float(most)
    if most > least:
        at = (np.arange(DRAWS) + 0.5) / DRAWS
        even = float((np.exp(np.log(least) + at * np.log((most + patch) / least)).astype(int) // patch * patch).mean())
    return short * least + (1 - short) * (full * most + (1 - full) * even) + horizon


def plan(sources: list, args: argparse.Namespace, epochs: float, least: float, most: float, named: int | None = None) -> tuple[int, dict]:  # noqa: PLR0913
    """Set the weights of ``sources`` so that the run has ``epochs`` passes; return its steps and the facts.

    A source gets ``c`` times its weight, held between ``least`` and ``most`` passes; ``c`` is
    found by halving. The weights then say how many windows each gets. ``named``: of the first so
    many sources (None: all) two of one name are the same recordings.
    """
    known: dict = {}
    groups: dict = defaultdict(list)
    for i, s in enumerate(sources):
        groups[s.name if named is None or i < named else i].append(i)
    if len(groups) < 2 and most < epochs:
        raise ValueError(f"{epochs} epochs with at most {most} passes a source")
    shown = np.empty(len(sources))
    for i, s in enumerate(sources):
        r = rows_of(s)
        if r not in known:
            known[r] = rows_shown(s, args)
        shown[i] = known[r]
    held = np.array([rows_held(s) for s in sources], float)
    weight = np.array([s.weight for s in sources], float)
    of = np.empty(len(sources), int)
    for k, members in enumerate(groups.values()):
        of[members] = k
    rows = np.zeros(len(groups))
    np.maximum.at(rows, of, held)  # the same recordings cut in two lengths count once
    views = np.bincount(of, weight * shown)  # rows shown for c = 1
    asked = epochs * rows.sum()
    if most * rows.sum() < asked * (1 - 1e-9):
        raise ValueError(f"{epochs} epochs with at most {most} passes a source")
    passes = lambda c: np.clip(c * views / rows, least, most)  # noqa: E731
    low, high = 0.0, float((most * rows / views).max())
    for _ in range(200):
        c = (low + high) / 2
        low, high = (c, high) if (passes(c) * rows).sum() < asked else (low, c)
    got = passes(high)
    windows = weight * (got * rows / views)[of]
    for s, w in zip(sources, windows, strict=True):
        s.weight = float(w)
    a_step = args.batch_size * getattr(args, "accumulate", 1)
    steps = max(1, round(windows.sum() / a_step))
    q = np.quantile(got, [0, 0.25, 0.5, 0.75, 1]).round(2).tolist()
    return steps, {"epochs": epochs, "steps": steps, "windows": round(float(windows.sum())), "windows_a_step": a_step, "rows": int(rows.sum()),
                   "passes_of_the_sources": q, "at_most": int((got >= most * 0.999).sum()), "at_least": int((got <= least * 1.001).sum()), "sources": len(groups)}  # fmt: skip


def marks(epochs: float, every: float, steps: int) -> dict[int, float]:
    """Return the steps after which a tower is kept, and their epochs; the end of the run is saved anyway."""
    if not every:
        return {}
    at = [every * k for k in range(1, math.ceil(epochs / every))]
    return {round(e / epochs * steps): e for e in at if 0 < round(e / epochs * steps) < steps}


# ---------------------------------------------------------------- large steps in small pieces
def draw(sources: list, rng: np.random.Generator, args: argparse.Namespace, config: LpmConfig, max_series: int, dry: bool = False) -> list[dict]:  # noqa: PLR0913
    """Return the windows of a step, one batch for every machine drawn."""
    from physics_tower.train import make_batch  # noqa: PLC0415 (train reads this module)

    small = argparse.Namespace(**{**vars(args), "batch_size": args.batch_size // args.machines})
    return [make_batch(sources, rng, small, config, torch.device("cpu"), max_series, dry) for _ in range(args.machines * args.accumulate)]


def tokens_of(part: dict, config: LpmConfig) -> int:
    """Return how many tokens the windows of a part have, without the empty places of a sheet."""
    patch, large = config.patch, config.coarse // config.patch
    first, p = first_patch(part, patch), part["values"].shape[-1] // patch
    now, series = (part["context"] - FINE) // patch, part["valid"].sum(1)
    return sum(int(n) * len(patches_of(int(f), p, now, large)[0]) for n, f in zip(series, first, strict=True))


def share_pieces(sizes: list[int], budget: int) -> list[list[int]]:
    """Return which parts lie together: the largest first, into the fullest piece that has room."""
    pieces: list[list[int]] = []
    left: list[int] = []
    for i in sorted(range(len(sizes)), key=lambda i: (-sizes[i], i)):
        fits = [(r, k) for k, r in enumerate(left) if r >= sizes[i]]
        if fits:
            k = min(fits)[1]
            pieces[k].append(i)
            left[k] -= sizes[i]
        else:
            pieces.append([i])
            left.append(budget - sizes[i])
    return pieces


def lay(batch: dict, config: LpmConfig) -> dict:
    """Return a batch as the tower computes it."""
    return pack_long(batch, config.patch, config.coarse)


def pieces(sources: list, rng: np.random.Generator, args: argparse.Namespace, config: LpmConfig, max_series: int, dry: bool = False) -> list[dict]:  # noqa: PLR0913
    """Return the pieces of one step; ``cells``: how many values of a piece have a loss."""
    from physics_tower.train import join  # noqa: PLC0415

    parts = draw(sources, rng, args, config, max_series, dry)
    if dry:
        return []
    if args.token_budget:
        groups = share_pieces([tokens_of(p, config) for p in parts], args.token_budget)
    else:
        groups = [list(range(i, i + args.machines)) for i in range(0, len(parts), args.machines)]
    out = [lay(join([parts[i] for i in g], torch.device("cpu")), config) for g in groups]
    return [b | {"cells": int((b["loss_where"] & b["valid"][..., None]).sum())} for b in out]


def flat(step: list[dict]) -> dict:
    """Return the pieces of a step as one dictionary, for ``Feed``."""
    return {f"{i}|{k}": x for i, piece in enumerate(step) for k, x in piece.items()} | {"pieces": len(step)}


def unflat(batch: dict) -> list[dict]:
    """Return what went into ``flat``."""
    out: list[dict] = [{} for _ in range(batch["pieces"])]
    for k, x in batch.items():
        i, bar, name = k.partition("|")
        if bar:
            out[int(i)][name] = x
    return out


def way_back(step: list[dict], loss_of: Callable[[dict], torch.Tensor]) -> torch.Tensor:
    """Add up the gradients of the pieces, each by its share of the values with a loss; return the loss of the step."""
    cells = max(1, sum(b["cells"] for b in step))
    total = None
    for b in step:
        loss = loss_of(b) * (b["cells"] / cells)
        loss.backward()
        total = loss.detach() if total is None else total + loss.detach()
    return total


# ---------------------------------------------------------------- averaged weights
class Average:
    """An exponential average of the weights that forgets quickly while the run is young."""

    def __init__(self, model: torch.nn.Module, keep: float) -> None:
        """Begin with the weights of ``model``."""
        self.keep, self.steps = keep, 0
        self.state = {k: x.detach().clone() for k, x in model.named_parameters()}

    @torch.no_grad()
    def follow(self, model: torch.nn.Module) -> None:
        """Move towards the weights of ``model``."""
        self.steps += 1
        keep = min(self.keep, (1 + self.steps) / (10 + self.steps))
        torch._foreach_lerp_(list(self.state.values()), [p.detach() for p in model.parameters()], 1 - keep)  # noqa: SLF001

    @contextmanager
    def worn_by(self, model: torch.nn.Module) -> Iterator[None]:
        """Give ``model`` the average for a while."""
        own = {k: x.detach().clone() for k, x in model.named_parameters()}
        self._put(model, self.state)
        try:
            yield
        finally:
            self._put(model, own)

    @staticmethod
    @torch.no_grad()
    def _put(model: torch.nn.Module, state: dict) -> None:
        for k, p in model.named_parameters():
            p.copy_(state[k])

    def saved(self) -> dict:
        """Return what ``load`` needs."""
        return {"steps": self.steps, "state": self.state}

    def load(self, kept: dict) -> None:
        """Go on with a saved average."""
        self.steps = kept["steps"]
        for k, x in kept["state"].items():
            self.state[k].copy_(x)


def ratio(rows: dict) -> float:
    """Return the error over that of the last value, the geometric mean over sources of ``evaluate``."""
    return math.exp(float(np.mean([math.log(max(r["mae_z"], 1e-6) / max(r["copy_z"], 1e-6)) for r in rows.values()])))
