r"""Pre-train the tower on folders of machine logs with any sensor set.

Each ``--source DIR@WEIGHT`` is a log folder (see ``logs.py``): its states are series to
forecast, its controls are known-future series. A training window draws a source by
weight, an episode and an offset, then cuts ``context + horizon`` steps.
Objectives (one pinball loss over nine quantiles):

- the future patches of every state series (forecast);
- context patches of the state series hidden at random (``--mask-share``);
- whole observed series are dropped at random (``--drop-series``), so the model meets
  varying channel sets;
- ``--reference-scale-share``: that share of windows is scaled by the mean and spread of
  its episode up to the forecast (a long healthy reference) instead of the window, so a
  level shift is not scaled away. ``--no-reference-until-forecast`` takes the whole
  episode, the steps to be forecast included, which no model in use can know;
- ``--channel-mask-share``: in that share of windows one state series is hidden over the
  whole window and predicted from the others (a virtual sensor), with reference scale;
- ``--jepa-weight`` (latent prediction, LeJEPA recipe without an EMA copy): the same
  model, run without gradient on the window with every value seen, gives target latents;
  the predictor guesses the latents of every hidden patch (future or masked) from the
  encoder state. Loss ``jepa_weight * (MSE + sigreg_weight * SIGReg(seen latents)
  + jepa_decode_weight * pinball(quantile head on the guess))``.

Controls keep their future values (the what-if input), except with
``--command-hide-share``: in that share of windows one or more commands lose their future
and are forecast like a sensor, and in a fifth of those windows they are left out.
With ``--machines N`` the windows of one step come from ``N`` sources, drawn one by one,
instead of one.
``--name-hide-share`` hides all or some channel names in that share of windows.
``--split K`` builds a tower that gives two answers from one past: the first ``K`` blocks
never see a future command, the later ones run without and with it, and every window
trains both (``--free-weight``).
``--fitted STEPS`` adds the forecast of a small linear model, fitted on up to that many
steps of the past of each window (``fitted.py``), as an input; ``--fitted-drop`` leaves it
out in that share of windows.
``--base`` lets the head correct that forecast (or the last value) instead of starting
from the mean of the window. ``--averages 2,8,32`` adds slow averages of the commands.
``--pair-share P``: in that share of the batches of a folder with pairs (``pair`` and
``fork`` in its npz: two episodes that are equal up to step ``fork`` and get other
commands after it) the batch holds such pairs, and ``--pair-weight W`` adds the error of
the difference between the two forecasts.
``--start-from RUN --hold-weight W`` continues a finished run and adds ``W`` times the
distance to that run's quantiles in windows with nothing hidden, so a new skill costs less
on the machines the run already knew.
``--augment NAME@SHARE`` (``augment.py``): that share of the windows of the source folder
``NAME`` is read as another recorder would have kept it: with another step, in other units,
mirrored, with faults in the past, with fewer sensors.

``--refs K`` (``refs.py``, ``Lpm.remember``): a window may read a memory of 1 to ``K`` pieces of
``--context`` steps from other recordings of its machine, read with the view of the window. Only
folders of ``--refs-safe`` and below ``--refs-from`` give experience. ``--refs-before``: in that
share of the windows that begin at least ``--context`` steps after the start of their recording,
whatever the folder, the pieces are the 1 to ``K`` stretches right before the window instead. ``--refs-none``: share of the
windows without; ``--refs-short``: share of the windows with a memory whose own past is cut to 32
to 128 steps, so that the memory is needed; ``--refs-share G``: ``G`` windows of one machine and
one view read one memory; ``--refs-wrong``: the pieces come from another machine, as a control.
The windows themselves are those of the same run without ``--refs``, unless they share.

``--epochs``, ``--accumulate``, ``--token-budget``, ``--ema``: long runs, see ``long.py``. ``--watch K``: the
error of K sources on recordings that are learnt and on others, every ``--watch-every`` steps; ``--log-every``: lines of ``log.jsonl``;
``--keep-epochs 5``: a folder ``epoch-5``, ``epoch-10``, .. each, never replaced.

    python -m physics_tower.train --source data/machine-a@1 \
        --source data/machine-b@1 --steps 20000 --out runs/first

Every ``--eval-every`` steps the run folder gets a checkpoint. A run that was stopped goes
on from it when the same command is given with ``--resume``.
"""

import argparse
import json
import math
import time
import warnings
from ast import literal_eval
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from functools import cached_property
from pathlib import Path

import numpy as np
import torch

from physics_tower import checkpoint, long
from physics_tower.augment import (
    ON_OFF,
    SHORTEST,
    SMALLEST,
    STEPS,
    draw_view,
    fewer_sensors,
    read_piece,
    read_view,
)  # fmt: skip
from physics_tower.block import PhysicalBlock
from physics_tower.feed import Feed
from physics_tower.fitted import fit_forecast
from physics_tower.forecast import CONFIG_FILE, WEIGHTS_FILE
from physics_tower.logs import MANIFEST, file_sha256, read_episodes, read_manifest
from physics_tower.model import (
    FINE,
    FORECAST,
    KNOWN,
    LEAST,
    Z_CLIP,
    Lpm,
    LpmConfig,
    name_words,
    parameter_count,
    pinball,
    series_scale,
)
from physics_tower.packing import pack, pack_long, tokens
from physics_tower.refs import Kin, shared_rows
from physics_tower.sigreg import sigreg

SAFE = Path(__file__).resolve().parents[1] / "safe.json"
MAX_LEFT_OUT = 100  # steps in a row without a finite gradient, then the run stops
LEFT_OUT = 0.2  # of the windows with hidden commands: the commands are left out
SHORT_PAST = (32, 128)  # steps of past left to a window of --refs-short
PIECE_SEEN = 0.25  # least share of values in a piece: some recordings end early
ALL_NAMES = 0.5  # of the windows with hidden names: no name is kept
MADE_UP = ("driven-", "wide-")  # folders of made-up machines: their zero points mean nothing


def read_pairs(folder: Path, split: str) -> np.ndarray:
    """Return ``(N, 3)``: two episodes that are equal up to a step, and that step."""
    with np.load(Path(folder) / f"{split}.npz", allow_pickle=False) as z:
        if "pair" not in z or "fork" not in z:
            return np.empty((0, 3), np.int64)
        pair, fork = z["pair"].astype(np.int64), z["fork"].astype(np.int64)
    a = np.flatnonzero(pair > np.arange(len(pair)))
    return np.stack([a, pair[a], fork[a]], 1)


class Source:
    """The episodes of one log folder, held in memory for random windows."""

    def __init__(
        self, folder: Path, split: str, weight: float, config: LpmConfig, stay: bool = False
    ) -> None:
        """Read the episodes and channel names of one split; ``stay``: leave them on disk."""
        a = read_episodes(folder, split, stay)
        self.name, self.weight, self.step_s = folder.name, weight, a["step_seconds"]
        self.path = folder
        self.states = np.asarray(a["states"], np.float32)  # (E, T + 1, S)
        self.controls = np.asarray(a["controls"], np.float32)  # (E, T, U)
        self.names = a["state_names"] + a["control_names"]
        self.words = np.array(
            [
                name_words(n, config.name_buckets, config.max_name_words)
                for n in self.names
            ]
        )
        self.n_states = len(a["state_names"])
        self.set_reference()
        self.set_range()
        self.pairs = read_pairs(folder, split)

    def set_reference(self) -> None:
        """Compute the statistics of every series over its whole episode."""
        both = np.concatenate([self.states[:, :-1], self.controls], -1)
        with np.errstate(invalid="ignore"):
            self.ref_loc = np.nanmean(both, 1).astype(np.float32)  # (E, V)
            self.ref_scale = np.nanstd(both, 1).astype(np.float32)

    def set_range(self) -> None:
        """Compute middle and half width of the range of every command, over all episodes.

        A plant knows it: a valve goes from 0 to 100 %. Without a range: 1.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            low, high = (f(self.controls, (0, 1)) for f in (np.nanmin, np.nanmax))
        low, high = np.nan_to_num(low), np.nan_to_num(high)
        half = (high - low) / 2
        self.range_loc = ((high + low) / 2).astype(np.float32)
        self.range_scale = np.where(half > 0, half, 1).astype(np.float32)

    @cached_property
    def on_off(self) -> np.ndarray:
        """Return which series only switch: nearly all values at their lowest or highest."""
        out = []
        for x in (self.states, self.controls):
            low, high = (f.reduce(f.reduce(x, 1), 0) for f in (np.fmin, np.fmax))
            ends = ((x == low) | (x == high)).sum((0, 1))
            out.append(ends >= ON_OFF * np.isfinite(x).sum((0, 1)))
        return np.concatenate(out)

    def past_reference(self, episode: int, end: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the mean and spread of every series over the steps before ``end``."""
        with warnings.catch_warnings(), np.errstate(invalid="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)  # a series without values
            parts = [
                (np.nanmean(x, 0), np.nanstd(x, 0))
                for x in (
                    self.states[episode, :end].astype(np.float64),
                    self.controls[episode, :end].astype(np.float64),
                )
            ]
        return tuple(np.concatenate(p) for p in zip(*parts, strict=True))

    def window(
        self, rng: np.random.Generator, total: int, pad: int = 0, dry: bool = False
    ) -> tuple[np.ndarray | None, int, int, int]:
        """Return ``(V, total)`` values (states first), state count, episode, start.

        Up to ``pad`` steps may lie before the episode (NaN, the start is negative). ``dry``:
        draw episode and start, read nothing.
        """
        e = int(rng.integers(len(self.states)))
        length = min(self.states.shape[1] - 1, self.controls.shape[1])
        need = total - pad
        if length < need:
            raise ValueError(f"{self.name}: episodes of {length} steps < window {need}")
        s = int(rng.integers(0, length - need + 1)) - pad
        if dry:
            return None, self.n_states, e, s
        st = self.states[e, max(s, 0) : s + total].T
        ct = self.controls[e, max(s, 0) : s + total].T
        out = np.concatenate([st, ct], 0)
        if s < 0:
            out = np.pad(out, ((0, 0), (-s, 0)), constant_values=np.nan)
        return out, self.n_states, e, s

    def cut(self, episode: int, start: int, total: int) -> np.ndarray:
        """Return ``(V, total)`` values from ``start`` on, NaN before the episode."""
        out = np.full((len(self.names), total), np.nan, np.float32)
        first = max(0, start)
        both = self.states[episode], self.controls[episode]
        out[:, first - start :] = np.concatenate(
            [x[first : start + total] for x in both], -1
        ).T
        return out

    def place(  # noqa: PLR0913 (a window of ``every`` rows per step)
        self, rng: np.random.Generator, context: int, horizon: int, pad: int, every: int
    ) -> tuple[int, int]:
        """Return episode and start of a window, as ``window`` does.

        If the episode is too short for it, more of the past may lie before the episode.
        """
        e = int(rng.integers(len(self.states)))
        length = min(self.states.shape[1] - 1, self.controls.shape[1])
        if (context - pad + horizon) * every > length and every > 1:
            pad = context - context // SHORTEST
        room = length - (context - pad + horizon) * every
        if room < 0:
            raise ValueError(f"{self.name}: episodes of {length} steps < window {length - room}")
        return e, int(rng.integers(0, room + 1)) - pad * every

    def place_long(  # noqa: PLR0913
        self, rng: np.random.Generator, args: argparse.Namespace, patch: int, every: int, short: bool, join: bool = False
    ) -> tuple[int, int, int, int]:
        """Return episode, start, rows of past of a window of ``--any-past``, and rows of other recordings before them.

        The length first, evenly on a log scale from ``--least-history`` up to what a recording
        can hold before a forecast, then a place where it fits. The other way round most places
        would have a short past only. ``short``: the least length. A recording that is too short
        for it gives what it has. ``join``: the length may pass what the recording holds; its own
        rows are drawn in the same way below that length, the rest comes from others.
        """
        e = int(rng.integers(len(self.states)))
        rows = min(self.states.shape[1] - 1, self.controls.shape[1])
        most = min(args.context, rows // every - args.horizon) // patch * patch
        if most < patch:
            raise ValueError(f"{self.name}: episodes of {rows} steps are too short")
        least = min(args.least_history, most)
        even = lambda top: int(np.exp(rng.uniform(np.log(least), np.log(top + patch)))) // patch * patch  # noqa: E731
        older, share = 0, getattr(args, "full_share", 0.0)
        full = share > 0 and rng.random() < share  # all the past there is
        if join:
            whole = args.context if full else max(even(args.context), least + 4 * patch)
            long = min(even(min(most, whole - 4 * patch)), whole - 4 * patch)
            older = whole - long
        else:
            long = least if short or most == least else most if full else even(most)
        now = int(rng.integers(long * every, rows - args.horizon * every + 1))
        return e, now - long * every, long, older

    def steps_that_fit(self, context: int, horizon: int, twins: bool) -> list[int]:
        """Return the rows per step for which an episode, or a pair, is long enough."""
        length = min(self.states.shape[1] - 1, self.controls.shape[1])
        if twins:
            return [k for k in STEPS if len(self.long_pairs(context, horizon, k))]
        return [k for k in STEPS if (context // SHORTEST + horizon) * k <= length]

    def long_pairs(self, context: int, horizon: int, every: int) -> np.ndarray:
        """Return the pairs with a horizon after the fork and, for slow steps, a past."""
        last, fork = min(self.states.shape[1] - 1, self.controls.shape[1]), self.pairs[:, 2]
        past = (every == 1) | (fork >= context // SHORTEST * every)
        return self.pairs[(fork + horizon * every <= last) & past]

    def draw_pair(
        self, rng: np.random.Generator, context: int, horizon: int, every: int = 1
    ) -> tuple[int, int, int] | None:
        """Return two episodes and the start of a window whose past they share.

        The forecast begins at the fork or up to half a horizon before it.
        """
        fit = self.long_pairs(context, horizon, every)
        if not len(fit):
            return None
        a, b, fork = (int(x) for x in fit[rng.integers(len(fit))])
        now = max(fork - int(rng.integers(0, horizon // 2 + 1)) * every, context // 2 * every)
        return a, b, min(now, fork) - context * every

    def past(self, episode: int, end: int, steps: int) -> np.ndarray:
        """Return ``(V, steps)`` values that end before ``end``, NaN before the episode."""
        out = np.full((len(self.names), steps), np.nan, np.float32)
        first = max(0, end - steps)
        parts = self.states[episode, first:end], self.controls[episode, first:end]
        out[:, steps - (end - first) :] = np.concatenate(parts, -1).T
        return out


def to_check(pairs: list[tuple[Path, float]], config: LpmConfig) -> list[Source]:
    """Return the ``val`` recordings of every folder that has some; name the others."""
    has = [(d, w) for d, w in pairs if "val" in read_manifest(d)["files"]]
    if len(has) < len(pairs):
        kept = {d for d, _ in has}
        print("not checked, no val:", *(str(d) for d, _ in pairs if d not in kept), flush=True)
    return [Source(d, "val", w, config) for d, w in has]


def give_experience(sources: list[Source], safe: Path | None, prefixes: list[str], split: str) -> dict:
    """Give every source whose recordings are proven to fit its ``kin``; return the facts.

    ``safe``: the checked list of ``loop/refs`` with the machine of every recording and what it
    shares, and prefixes of folders that hold one machine each; ``prefixes``: more of these.
    Every other folder trains without experience.
    """
    table = json.loads(Path(safe).read_text()) if safe else {"folders": {}, "prefixes": []}
    prefixes = tuple(p.rstrip("/") + "/" for p in [*table["prefixes"], *prefixes])
    with_it = 0.0
    for s in sources:
        n, steps = len(s.states), min(s.states.shape[1] - 1, s.controls.shape[1])
        facts = table["folders"].get(str(s.path), {}).get(split)
        if facts:
            if len(facts["machine"]) != n:
                raise ValueError(f"{s.path}: {n} recordings, the list of safe folders has {len(facts['machine'])}")
            s.kin = Kin(facts["machine"], steps, facts["line"], facts["at"], facts["clash"], read_twins(s.path, split))
        elif f"{s.path}/".startswith(prefixes):

            def find(s: Source = s) -> tuple:
                with np.load(s.path / f"{split}.npz", allow_pickle=False) as z:  # a folder that names its machines is believed
                    machine = z["machine"] if "machine" in z else np.zeros(len(s.states), int)
                return machine, np.argwhere(np.triu(shared_rows(s.states, s.controls), 1)), read_twins(s.path, split)

            s.kin = Kin(np.zeros(n, int), steps, find=find)
        with_it += s.weight * (getattr(s, "kin", None) is not None)
    shapes: dict = {}
    for s in sources:
        shapes.setdefault((s.n_states, s.controls.shape[-1]), []).append(s)
    for s in sources:
        s.alike = shapes[s.n_states, s.controls.shape[-1]]
    return {"folders": sum(getattr(s, "kin", None) is not None for s in sources),
            "share_of_weight": round(with_it / sum(s.weight for s in sources), 3)}  # fmt: skip


def share_out(sources: list[Source], share: float, rows: int) -> dict:
    """Give the folders whose recordings hold ``rows`` rows together ``share`` of the weight; return what there is."""
    long = [min(s.states.shape[1] - 1, s.controls.shape[1]) >= rows for s in sources]
    total = sum(s.weight for s in sources)
    had = sum(s.weight for s, x in zip(sources, long, strict=True) if x)
    if not 0 < had < total:
        raise ValueError(f"{sum(long)} of {len(long)} folders have recordings of {rows} rows: no share can be set")
    for s, x in zip(sources, long, strict=True):
        s.weight *= share * total / had if x else (1 - share) * total / (total - had)
    return {"folders": sum(long), "of": len(long), "share_before": round(had / total, 3), "share": share}


def read_twins(folder: Path, split: str) -> np.ndarray | None:
    """Return the twin of every recording, None for a folder without twins."""
    with np.load(Path(folder) / f"{split}.npz", allow_pickle=False) as z:
        return z["pair"].astype(np.int64) if "pair" in z else None


def other_machine(rng: np.random.Generator, src: Source) -> Source | None:
    """Return a source of the same shape that is surely another machine, for ``--refs-wrong``.

    One machine can have several folders (other time steps), so most names have to differ.
    """
    for _ in range(50):
        s = src.alike[int(rng.integers(len(src.alike)))]
        if s is not src and (s.words != src.words).any(1).mean() > 0.5:
            return s
    return None


GAP = 18  # most missing rows where two recordings meet; the exam leaves out so many


def draw_older(  # noqa: PLR0913
    src: Source, rng: np.random.Generator, episode: int, steps: int, view, tell: dict,  # noqa: ANN001
) -> np.ndarray:  # fmt: skip
    """Return ``(V, steps)`` rows of other recordings of the machine of ``episode``, to stand before its own.

    From the newest to the oldest, one recording behind the other until the rows are full or no
    other one is proven to fit (``Kin``); 1 to ``GAP`` missing rows mark every joint. They are
    read with the view of the window. What cannot be filled is NaN at the start.
    """
    out = np.full((len(src.names), steps), np.nan, np.float32)
    every = view.every if view else 1
    rows = min(src.states.shape[1] - 1, src.controls.shape[1]) // every
    ok, left, picks = src.kin.others(episode), steps, []
    while left > GAP and ok.any():
        e = int(rng.choice(np.flatnonzero(ok)))
        ok &= src.kin.others(e)
        gap = int(rng.integers(1, GAP + 1))
        n = min(left - gap, rows)
        picks.append((e, n, gap, int(rng.integers(n, rows + 1))))
        left -= gap + n
    end = steps
    line = getattr(src.kin, "line", None)
    if line is not None:  # of one log the later recording stands nearer
        order = sorted(range(len(picks)), key=lambda i: -src.kin.at[picks[i][0]])
        same = len({int(line[p[0]]) for p in picks}) == 1
        picks = [picks[i] for i in order] if same else picks
    for e, n, gap, stop in picks:
        end -= gap
        out[:, end - n : end] = read_piece(src, view, tell, e, (stop - n) * every, n, rng)
        end -= n
    return out


def draw_before(  # noqa: PLR0913
    src: Source, rng: np.random.Generator, episode: int, first: int, keep: list[int], view, tell: dict,  # noqa: ANN001
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray] | None:  # fmt: skip
    """Return the 1 to ``refs`` pieces right before row ``first`` of a recording, and their ages.

    No row of the window (from ``first`` on) is in them. The oldest piece may begin before the
    recording if most of it is there.
    """
    long = args.context * (view.every if view else 1)
    count = min(int(rng.integers(1, args.refs + 1)), int(first / long + PIECE_SEEN))
    if getattr(args, "refs_wrong", False):  # as many pieces of the same ages of another machine
        src = other_machine(rng, src)
        if src is None:
            return None
        episode, last = int(rng.integers(len(src.states))), min(src.states.shape[1] - 1, src.controls.shape[1])
        first = min(first, last)
    out, age = np.full((len(keep), args.refs, args.context), np.nan, np.float32), np.zeros(args.refs, np.int64)
    for j in range(1, count + 1):
        x = read_piece(src, view, tell, episode, first - j * long, args.context, rng)[keep]
        if np.isfinite(x).any():
            out[:, j - 1], age[j - 1] = x, j
    return (out, age) if age.any() else None


def draw_memory(  # noqa: PLR0913
    src: Source, rng: np.random.Generator, episodes: list[int], keep: list[int], view, tell: dict,  # noqa: ANN001
    args: argparse.Namespace,
) -> np.ndarray | None:  # fmt: skip
    """Return ``(len(keep), refs, context)`` values of 1 to ``refs`` pieces, NaN where none is.

    ``episodes``: the recordings of all windows that will read them; none of these, no twin and
    no recording with common rows is among the pieces.
    """
    if getattr(src, "kin", None) is None:
        return None
    ok = np.logical_and.reduce([src.kin.others(e) for e in episodes])
    fit, steps = np.flatnonzero(ok), args.context
    count = min(int(rng.integers(1, args.refs + 1)), len(fit))
    if not count:
        return None
    if getattr(args, "refs_wrong", False):
        src = other_machine(rng, src)
        if src is None:
            return None
        fit = np.arange(len(src.states))
    every = view.every if view else 1
    last = min(src.states.shape[1] - 1, src.controls.shape[1]) - steps * every
    out, have = np.full((len(keep), args.refs, steps), np.nan, np.float32), 0
    for e in rng.permutation(fit)[: 4 * count]:
        start = int(rng.integers(0, last + 1)) if last > 0 else last
        x = read_piece(src, view, tell, int(e), start, steps, rng)[keep]
        if np.isfinite(x).mean() < PIECE_SEEN:
            continue
        out[:, have], have = x, have + 1
        if have == count:
            return out
    return out if have else None


def commands_to_hide(
    rng: np.random.Generator, commands: list[int], share: float
) -> tuple[set[int], bool]:
    """Return the commands that lose their future, and whether they are left out."""
    if share <= 0 or not commands or rng.random() >= share:
        return set(), False
    count = int(rng.integers(1, len(commands) + 1))
    chosen = {int(j) for j in rng.choice(commands, count, replace=False)}
    return chosen, bool(rng.random() < LEFT_OUT)


def names_to_hide(rng: np.random.Generator, count: int, share: float) -> np.ndarray:
    """Return which of ``count`` names are hidden: all of them, or a random part."""
    if share <= 0 or rng.random() >= share:
        return np.zeros(count, bool)
    if rng.random() < ALL_NAMES:
        return np.ones(count, bool)
    return rng.random(count) < rng.random()


def block_mask(rng: np.random.Generator, patches: int, share: float) -> np.ndarray:
    """Return the hidden context patches: nothing, or one block of 1 to 8 patches.

    The chance of a block is set so that ``share`` of all patches is hidden on average.
    """
    longest = min(8, patches)
    out = np.zeros(patches, bool)
    if rng.random() < share * patches / ((1 + longest) / 2):
        length = int(rng.integers(1, longest + 1))
        start = int(rng.integers(patches - length + 1))
        out[start : start + length] = True
    return out


def memories(  # noqa: PLR0913 (what the windows of a batch look like)
    src: Source, rng: np.random.Generator, groups: list[dict], args: argparse.Namespace,
    seen: np.ndarray, loss_where: np.ndarray, valid: np.ndarray, role: np.ndarray,
    names: np.ndarray, step_s: np.ndarray,
) -> dict:  # fmt: skip
    """Draw the memories of a batch, see ``Lpm.remember``; cut the past of some windows.

    Every window draws whether it reads the memory of its group (``--refs-none``) and, if it
    does, whether its own past gets short (``--refs-short``).
    """
    b, v, _ = seen.shape
    of, got, first, ages = np.full(b, -1), [], [], []
    patch = getattr(args, "patch", 16)
    for g in groups:
        rows = np.array(g["rows"])
        reads = rows[rng.random(len(rows)) >= args.refs_none]
        if len(rows) == 2 and getattr(args, "refs_share", 1) == 1:  # twins read the same or nothing
            reads = rows if rows[0] in reads else rows[:0]
        if not len(reads):
            continue
        long = args.context * (g["view"].every if g["view"] else 1)
        alone = getattr(args, "refs_share", 1) == 1 and g["start"] >= long  # a whole piece lies before it
        x, age = None, np.zeros(args.refs, np.int64)
        if alone and rng.random() < getattr(args, "refs_before", 0.0):
            both = draw_before(src, rng, g["episodes"][0], g["start"], g["keep"], g["view"], g["tell"], args)
            x, age = both if both else (x, age)
        else:
            x = draw_memory(src, rng, g["episodes"], g["keep"], g["view"], g["tell"], args)
        if x is None:
            continue
        ages.append(age)
        of[reads] = len(got)
        got.append(np.concatenate([x, np.full((v - len(x), *x.shape[1:]), np.nan, np.float32)]))
        first.append(rows[0])
        short = rng.random() < args.refs_short
        length = lambda: int(rng.integers(SHORT_PAST[0] // patch, SHORT_PAST[1] // patch + 1)) * patch  # noqa: E731
        left = length()
        for i in reads:
            if getattr(args, "refs_share", 1) > 1:
                short, left = rng.random() < args.refs_short, length()
            if short:
                cut = max(0, args.context - left)
                seen[i, :, :cut] = False
                loss_where[i, :, :cut] = False
    x = np.stack(got) if got else np.empty((0, v, args.refs, args.context), np.float32)
    ok = np.isfinite(x) & valid[first][..., None, None]
    age = np.stack(ages) if got else np.empty((0, args.refs), np.int64)
    return {"mem_values": np.where(ok, x, 0).astype(np.float32), "mem_seen": ok, "mem_of": of, "mem_age": age, "mem_role": role[first],
            "mem_names": names[first], "mem_valid": valid[first], "mem_step": step_s[first].astype(np.float32)}  # fmt: skip


def make_batch(  # noqa: C901, PLR0913, PLR0915 (one batch of the sampler)
    sources: list[Source],
    rng: np.random.Generator,
    args: argparse.Namespace,
    config: LpmConfig,
    device: torch.device,
    max_series: int,
    dry: bool = False,
) -> dict:
    """Return one training batch from one source.

    ``dry``: only take the draws from ``rng`` that the batch takes, read nothing, return {}.
    """
    w = np.array([s.weight for s in sources])
    src = sources[int(rng.choice(len(sources), p=w / w.sum()))]
    ctx_p = args.context // config.patch
    total = args.context + args.horizon
    pad = args.context - (getattr(args, "least_history", 0) or args.context)
    b, wide = args.batch_size, src.states.shape[-1] + src.controls.shape[-1]
    v = min(max_series, wide)  # no empty places: one batch, one machine kind
    twins = len(getattr(src, "pairs", ())) > 0 and rng.random() < getattr(args, "pair_share", 0.0)
    paired = np.zeros(b, bool)  # row i and row i + 1 share their past
    values = np.zeros((b, v, total), np.float32)
    truth = np.zeros((b, v, total), np.float32)
    seen = np.zeros((b, v, total), bool)
    loss_where = np.zeros((b, v, total), bool)
    free_where = np.zeros((b, v, total), bool)  # the future commands, for a split tower
    valid = np.zeros((b, v), bool)
    role = np.zeros((b, v), np.int64)
    names = np.zeros((b, v, config.max_name_words), np.int64)
    loc = np.full((b, v), np.nan, np.float32)
    scale = np.full((b, v), np.nan, np.float32)
    plain = np.ones(b, bool)  # nothing hidden: commands and names all shown
    until_forecast = getattr(args, "reference_until_forecast", True)
    long = np.full((b, v, config.fitted), np.nan, np.float32)  # past of the fitted model
    no_fit = np.zeros(b, bool)
    told = np.zeros((b, v), bool)
    share = dict(getattr(args, "augment", ())).get(src.name, 0.0)
    viewed, step_s = np.zeros(b, bool), np.full(b, src.step_s)
    n_states, view = src.n_states, None
    free, shortest = config.scale_rule == "free", getattr(args, "random_past", 0)
    refs = getattr(args, "refs", 0)
    together = getattr(args, "refs_share", 1) if refs and getattr(src, "kin", None) is not None else 1
    groups: list[dict] = []  # windows that read one memory
    if getattr(args, "refs", 0):  # draws of its own: the windows stay those without --refs
        side = np.random.default_rng([rng.bit_generator.state["state"]["state"] % 2**63, 1])
    any_past = getattr(args, "any_past", False)
    ctx, short = args.context, False  # rows of past of the window
    twin = state = first = None  # kept from the first window of a pair for the second
    for i in range(b):
        second = twins and i % 2 == 1 and paired[i - 1]
        if second:  # the same draws as its twin, only the episode differs
            ep, start = twin
            win = None if view or dry else src.cut(ep, start, total)
            rng.bit_generator.state = state
        else:
            pair = twins and i % 2 == 0 and i + 1 < b
            follows = together > 1 and i % together > 0  # the view of the window before
            view = view if follows else None
            if not follows and share and rng.random() < share:
                view = draw_view(rng, src.steps_that_fit(args.least_history if any_past else args.context, args.horizon, pair))
            every = view.every if view else 1
            two = src.draw_pair(rng, args.context, args.horizon, every) if pair else None
            if two:
                ep, start = two[0], two[2]
                win = None if view or dry else src.cut(ep, start, total)
                paired[i], twin = True, (two[1], start)
            elif any_past:
                part = getattr(args, "random_past_share", 1.0)
                short = bool(shortest) and (part >= 1 or rng.random() < part)
                join = not short and getattr(src, "kin", None) is not None and rng.random() < getattr(args, "join_share", 0.0)
                aside = np.random.default_rng([rng.bit_generator.state["state"]["state"] % 2**63, 2]) if join else None
                ep, start, own, older = src.place_long(rng, args, config.patch, every, short, join)
                ctx = own + older
                win = None if view or dry else src.cut(ep, start, own + args.horizon)
            elif view:
                ep, start = src.place(rng, args.context, args.horizon, pad, every)
            else:
                win, _, ep, start = src.window(rng, total, pad, dry)
            state = rng.bit_generator.state
        ref = ep if not second else first
        first = ref
        use_ref = rng.random() < args.reference_scale_share
        order = np.arange(wide)
        keep = [k for k in order if k >= n_states or rng.random() >= args.drop_series]
        if not any(k < n_states for k in keep):
            keep = [int(rng.integers(n_states))] + [k for k in keep if k >= n_states]
        if together > 1 and i % together:
            keep = groups[-1]["keep"]
        elif view and view.fewer:
            keep = fewer_sensors(view.seed, keep, n_states)
        keep = keep[:v]
        if refs and not second and i % together == 0:
            groups.append({"keep": keep, "view": view, "tell": {}, "rows": [], "episodes": [], "start": start})
        if refs:
            groups[-1]["rows"].append(i)
            groups[-1]["episodes"].append(ep)
        if not any_past:
            own = ctx
        joined = any_past and older > 0
        tell = groups[-1]["tell"] if refs else {} if joined else None
        states_kept = [j for j, k in enumerate(keep) if k < n_states]
        masked = (
            int(rng.choice(states_kept))
            if len(states_kept) > 1 and rng.random() < args.channel_mask_share
            else -1
        )
        hidden, left_out = commands_to_hide(
            rng,
            [j for j, k in enumerate(keep) if k >= n_states],
            getattr(args, "command_hide_share", 0.0),
        )
        nameless = names_to_hide(rng, len(keep), getattr(args, "name_hide_share", 0.0))
        if together > 1:  # what the memory shows of the series is the same for all its windows
            first_one = groups[-1].setdefault("same", (masked, hidden, left_out, nameless))
            masked, hidden, left_out, nameless = first_one
        plain[i] = not hidden and not nameless.any()
        if config.fitted:
            earlier = None if view or dry else src.past(ep, start + ctx, config.fitted)
            no_fit[i] = rng.random() < args.fitted_drop
        ref_loc, ref_scale = src.ref_loc[ref], src.ref_scale[ref]
        past_only = until_forecast or paired[i] or second
        if dry:
            pass
        elif view:
            win, clean, earlier, ref_loc, ref_scale, turned = read_view(
                src, view, ep, ref, start, own, args.horizon, config.fitted,
                not past_only, keep[masked] if masked >= 0 else -1,
                SMALLEST if config.scale_rule == "offset" else 0.0, tell,
            )  # fmt: skip
            viewed[i], plain[i], step_s[i] = True, False, src.step_s * view.every
            nameless = nameless | turned[keep]
        else:
            clean = win
            if past_only and (use_ref or masked >= 0):
                ref_loc, ref_scale = src.past_reference(ref, start + own)
        if getattr(args, "random_offset", 0.0) and src.name.startswith(MADE_UP) and not view:
            for k in range(n_states):  # another zero point: a level tells nothing
                if rng.random() < args.random_offset and src.ref_scale[ref][k] > 0:
                    far = rng.choice([-1, 1]) * 10 ** rng.uniform(0, 3.5)
                    if dry:
                        continue
                    far = np.float32(far * src.ref_scale[ref][k])
                    win[k], ref_loc = win[k] + far, ref_loc.copy()
                    ref_loc[k] += far
                    if tell is not None:  # the pieces have the zero point of the window
                        tell.setdefault("far", np.zeros(wide))[k] = far
        if joined and not dry:
            before = draw_older(src, aside, ep, older, view, tell)
            win, clean = (np.concatenate([before, y], 1) for y in (win, clean))
        o, n_p = args.context - ctx, ctx // config.patch  # a shorter past lies at the end
        vals, tru, see, los, fre = (x[i, :, o:] for x in (values, truth, seen, loss_where, free_where))
        # a long past has more patches to hide, but not more steps to forecast: the number stays that of LEAST rows
        shut = max(0, ctx - FINE) if config.coarse else 0  # large patches are read, not forecast: none is hidden
        hides = args.mask_share * min(1.0, LEAST / (ctx - shut)) if any_past else args.mask_share
        for j, k in enumerate(keep):
            if j in hidden and left_out:
                continue
            if dry:  # what the lines below take from rng
                if j not in hidden and k < n_states:
                    _ = block_mask(rng, n_p, hides) if getattr(args, "mask_blocks", False) else rng.random(n_p)
                continue
            if use_ref or j == masked:
                loc[i, j], scale[i, j] = ref_loc[k], ref_scale[k]
            if free and k >= n_states:  # a command is measured against its own range
                loc[i, j] = src.range_loc[k - n_states]
                scale[i, j] = src.range_scale[k - n_states]
            vals[j], tru[j] = win[k], clean[k]
            if config.fitted and j != masked:
                long[i, j] = earlier[k]
            valid[i, j] = True
            names[i, j] = 0 if nameless[j] else src.words[k]
            finite = np.isfinite(win[k])
            if j in hidden:  # a command nobody knows ahead: forecast it
                role[i, j] = KNOWN if config.untold else FORECAST
                see[j, :ctx] = finite[:ctx]
                los[j, ctx:] = finite[ctx:]
                continue
            if k >= n_states:  # a control: known over context and future
                role[i, j], told[i, j] = KNOWN, True
                see[j] = finite
                fre[j, ctx:] = finite[ctx:]
                continue
            role[i, j] = FORECAST
            see[j, :ctx] = finite[:ctx]
            hide = (
                block_mask(rng, n_p, hides)
                if getattr(args, "mask_blocks", False)
                else rng.random(n_p) < hides
            )
            hide[: shut // config.patch] = False
            for q in np.flatnonzero(hide):
                see[j, q * config.patch : (q + 1) * config.patch] = False
            if j == masked:  # virtual sensor: no value of this series is seen
                see[j] = False
            los[j] = finite & ~see[j]
            if (use_ref or j == masked) and not np.isfinite(ref_loc[k]):
                los[j] = False  # no value before the forecast, so no scale
            if any_past and j == masked:  # no more steps than in a tower of 256
                los[j, : max(0, ctx - LEAST)] = False
        part = getattr(args, "random_past_share", 1.0)
        if any_past:
            if short:  # as in a tower of 256 steps: down to ``shortest`` of the last ones
                left = int(rng.integers(shortest // config.patch, n_p + 1)) * config.patch
                see[:, : ctx - left] = los[:, : ctx - left] = False
        elif shortest and (part >= 1 or rng.random() < part):  # the tower meets every length of past
            cut = ctx_p - int(rng.integers(shortest // config.patch, ctx_p + 1))
            seen[i, :, : cut * config.patch] = False
            loss_where[i, :, : cut * config.patch] = False
    if dry:
        return {}
    memory = memories(src, side, groups, args, seen, loss_where, valid, role, names, step_s) if getattr(args, "refs", 0) else {}
    if config.scale_rule == "step" or viewed.any():
        given = np.isfinite(loc) & np.isfinite(scale)  # no visible value either: no series
        known = given | seen[..., : args.context].any(-1)
        valid &= known | (config.scale_rule != "step") & ~viewed[:, None]
        loss_where &= valid[..., None]
    fit = {}
    if config.fitted:  # on the processor, beside the training step
        future = np.where(seen, values, np.nan)[..., args.context :]
        parts = (torch.as_tensor(x) for x in (long, future, role))
        fit = fit_forecast(*parts)
        fit["fit_ok"] &= torch.as_tensor(valid & ~no_fit[:, None])
        fit = {k: x.to(device) for k, x in fit.items()}
    values, truth = np.nan_to_num(values), np.nan_to_num(truth)
    t = lambda x, dt: torch.as_tensor(x, dtype=dt, device=device)  # noqa: E731
    memory = {k: torch.as_tensor(x, device=device) for k, x in memory.items()}
    return fit | memory | {
        "values": t(values, torch.float32),
        "seen": t(seen, torch.bool),
        "truth": t(truth, torch.float32),
        "loss_where": t(loss_where, torch.bool),
        "free_where": t(free_where | loss_where, torch.bool),
        "valid": t(valid, torch.bool),
        "told": t(valid & told, torch.bool),
        "plain": t(plain, torch.bool),
        "paired": t(paired, torch.bool),
        "role": t(role, torch.long),
        "names": t(names, torch.long),
        "loc": t(loc, torch.float32),
        "scale": t(scale, torch.float32),
        "step_s": t(step_s, torch.float32),
        "context": args.context,
        "n_future": args.horizon // config.patch,
        "source": src.name,
    }


EMPTY = {"loc": float("nan"), "scale": float("nan")}  # what an empty place holds, else 0


def mixed_batch(  # noqa: PLR0913 (as make_batch)
    sources: list[Source],
    rng: np.random.Generator,
    args: argparse.Namespace,
    config: LpmConfig,
    device: torch.device,
    max_series: int,
    dry: bool = False,
) -> dict:
    """Return one batch whose rows come from ``args.machines`` machines, drawn one by one.

    With one machine a step follows that machine alone. Narrow machines get empty places
    up to the widest; ``valid`` keeps them out of attention and loss.
    """
    n = getattr(args, "machines", 1)
    if n == 1:
        return make_batch(sources, rng, args, config, device, max_series, dry)
    small = argparse.Namespace(**{**vars(args), "batch_size": args.batch_size // n})
    parts = [make_batch(sources, rng, small, config, torch.device("cpu"), max_series, dry) for _ in range(n)]  # fmt: skip
    return {} if dry else join(parts, device)


def join(parts: list[dict], device: torch.device) -> dict:
    """Return the batches of several machines as one."""
    wide = max(p["values"].shape[1] for p in parts)
    out = {k: x for k, x in parts[0].items() if not torch.is_tensor(x)}
    out["source"] = "+".join(p["source"] for p in parts)
    for k, x in parts[0].items():
        if not torch.is_tensor(x):
            continue
        rows, before = [], 0
        for p in parts:
            y = p[k]
            if k == "mem_of":  # number of the memory in the whole batch
                y = torch.where(y >= 0, y + before, y)
                before += len(p["mem_values"])
            if y.dim() > 1 and k != "mem_age":  # (rows, series, ...): fill the series
                more = (y.shape[0], wide - y.shape[1], *y.shape[2:])
                y = torch.cat([y, y.new_full(more, EMPTY.get(k, 0))], 1)
            rows.append(y)
        out[k] = torch.cat(rows).to(device)
    return out


def ahead(make: Callable[[], dict], depth: int = 3) -> Iterator[dict]:
    """Yield ``make()`` for ever, made in order by one second thread, ``depth`` ahead."""
    with ThreadPoolExecutor(1) as pool:
        waiting = deque(pool.submit(make) for _ in range(depth))
        while True:
            waiting.append(pool.submit(make))
            yield waiting.popleft().result()


SIGREG_ROWS = 2048  # seen latents drawn for the SIGReg term


def jepa_terms(  # noqa: PLR0913 (the batch, the encoder output and the targets)
    model: Lpm,
    batch: dict,
    out: dict,
    truth_z: torch.Tensor,
    where: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, dict]:
    """Return the latent prediction loss (prediction, SIGReg, decoded pinball)."""
    b, v, t = batch["values"].shape
    patch = model.config.patch
    with torch.no_grad():  # the target: the same model with every value seen
        seen_all = torch.isfinite(batch["truth"]) & batch["valid"][..., None]
        full = {**batch, "seen": seen_all, "loc": out["loc"].detach(),
                "scale": out["scale"].detach(), "context": t, "n_future": 0}  # fmt: skip
        target = model.encode(full)["h"]
    guess = model.predict(out["h"], batch["valid"])
    hidden = where.view(b, v, t // patch, patch).any(-1)
    mse = ((guess - target) ** 2).mean(-1)[hidden].mean()
    seen = batch["seen"].view(b, v, t // patch, patch).all(-1) & batch["valid"][..., None]
    rows = out["h"][seen]
    if len(rows) > SIGREG_ROWS:
        rows = rows[torch.randperm(len(rows), device=rows.device)[:SIGREG_ROWS]]
    reg = sigreg(rows) if len(rows) > 1 else mse.new_zeros(())
    decoded = model.quantiles(guess, out["loc"], out["scale"])
    dec = pinball(decoded["zq"], truth_z, where)
    total = mse + args.sigreg_weight * reg + args.jepa_decode_weight * dec
    parts = {"jepa_mse": float(mse.detach()), "sigreg": float(reg.detach()),
             "jepa_decode": float(dec.detach())}  # fmt: skip
    return args.jepa_weight * total, parts


def hold_loss(zq: torch.Tensor, old: torch.Tensor, batch: dict) -> torch.Tensor:
    """Return the mean distance to the old tower's quantiles on windows with nothing hidden."""
    where = batch["loss_where"] & batch["valid"][..., None]
    w = (where & batch["plain"][:, None, None]).float()
    return ((zq - old).abs().mean(-1) * w).sum() / w.sum().clamp(min=1)


def pair_loss(zq: torch.Tensor, truth_z: torch.Tensor, batch: dict) -> torch.Tensor:
    """Return the mean error of the difference between the forecasts of two twins.

    The mean of the nine quantiles stands for the forecast. Both twins have the same scale,
    because it is read from the past they share.
    """
    i = torch.nonzero(batch["paired"]).flatten()
    if not len(i):
        return zq.new_zeros(())
    where = batch["loss_where"] & batch["valid"][..., None]
    w = (where[i] & where[i + 1]).float()
    w[..., : batch["context"]] = 0
    mid = zq.mean(-1)
    wrong = (mid[i] - mid[i + 1]) - (truth_z[i] - truth_z[i + 1])
    return (wrong.abs() * w).sum() / w.sum().clamp(min=1)


def quiet_weight(batch: dict, scale: torch.Tensor, most: float, rule: str) -> torch.Tensor:
    """Return ``(B, V, 1)``: how much larger the spread of a series is than that of its last ``LEAST`` rows, 1 to ``most``.

    One spread over a long past makes the error of a series that is quiet now small. With this
    weight it counts as in a tower that sees the last rows only, up to the limit.
    """
    now = batch["context"]
    last = slice(max(0, now - LEAST), now)
    seen = batch["seen"][..., last]
    size = series_scale(batch["values"][..., last], seen, LEAST, rule)[1]
    w = (scale / size).clamp(1.0, most)
    return torch.where(seen.any(-1), w, torch.ones_like(w))[..., None]


def laid(batch: dict) -> bool:
    """Tell whether a batch went through ``packing``."""
    return "packed" in batch or "cell_patch" in batch


CALM = 20.0  # spreads of the past: a value further away is left out of ``loss_calm``


@torch.no_grad()
def calm_loss(zq: torch.Tensor, truth_z: torch.Tensor, where: torch.Tensor) -> torch.Tensor:
    """Return sum and number of the pinball losses of values within ``CALM`` spreads, for the log alone.

    A few recordings jump thousands of their own spreads away. They rule the mean of the loss,
    not its gradient: the pinball loss pulls at every value with the same force.
    """
    near = where & (truth_z.abs() < CALM)
    return torch.stack([pinball(zq.float(), truth_z.float(), near) * near.sum(), near.sum().float()])


def loss_units(zq: torch.Tensor, truth_z: torch.Tensor, args) -> tuple[torch.Tensor, torch.Tensor]:  # noqa: ANN001
    """Return forecast and truth in the units of the loss.

    ``asinh``: as they are near zero, like a logarithm far out. A sensor that stood still in
    the past has a tiny spread, so its first move can be a million spreads away. In the plain
    loss such a window rules the printed value but pulls no harder than any other (the slope
    of the pinball loss is bounded); here it pulls less. The curve only rises, so every
    quantile stays the best answer at its level.
    """
    if args is None or getattr(args, "loss_space", "plain") == "plain":
        return zq, truth_z
    return torch.asinh(zq.float()), torch.asinh(truth_z.float())


class Both:
    """Two optimisers that act as one: Muon for the maps of the blocks, AdamW for every other weight."""

    def __init__(self, *parts: torch.optim.Optimizer) -> None:
        """Keep the parts; their order is that of the saved state."""
        self.parts = parts

    @property
    def param_groups(self) -> list[dict]:
        """Return the groups of all parts."""
        return [g for one in self.parts for g in one.param_groups]

    def step(self) -> None:
        """Take the step of every part."""
        for one in self.parts:
            one.step()

    def zero_grad(self, set_to_none: bool = True) -> None:
        """Forget the gradients of every part."""
        for one in self.parts:
            one.zero_grad(set_to_none=set_to_none)

    def state_dict(self) -> dict:
        """Return the states of the parts."""
        return {"parts": [one.state_dict() for one in self.parts]}

    def load_state_dict(self, state: dict) -> None:
        """Take up saved states."""
        for one, was in zip(self.parts, state["parts"], strict=True):
            one.load_state_dict(was)


def optimiser(model: Lpm, args: argparse.Namespace, fast: bool) -> torch.optim.Optimizer | Both:
    """Return AdamW over all weights or, with ``--optimizer muon``, Muon over the maps of the blocks and AdamW over the rest.

    Query, key and value are three matrices here, each with the rows of all heads; each is one matrix for Muon.
    ``match_rms_adamw``: the step is the rate times 0.2 sqrt(longer side), which makes its root mean square 0.2 rates
    for every shape; the decay is rate times weight decay, as in AdamW.
    """
    plain = {"lr": args.lr, "weight_decay": args.weight_decay, "fused": fast or None}
    if args.optimizer == "adamw":
        return torch.optim.AdamW(model.parameters(), **plain)
    maps = [p for m in model.modules() if isinstance(m, PhysicalBlock) for p in m.parameters() if p.ndim == 2]
    mine = {id(p) for p in maps}
    rest = [p for p in model.parameters() if id(p) not in mine]
    top = args.muon_lr or args.lr
    muon = torch.optim.Muon([{"params": maps, "top": top}], lr=top, weight_decay=args.weight_decay, adjust_lr_fn="match_rms_adamw")
    return Both(muon, torch.optim.AdamW(rest, **plain))


def set_rate(opt: torch.optim.Optimizer | Both, step: int, args: argparse.Namespace) -> None:
    """Give every group its rate at a step: one plan, for the maps of the blocks from ``--muon-lr`` down."""
    for g in opt.param_groups:
        g["lr"] = lr_at(step, args, g.get("top"))


def own_tops(opt: torch.optim.Optimizer | Both, args: argparse.Namespace) -> None:
    """Put the highest rates of this run into an optimiser that came with those of another."""
    for g in opt.param_groups:
        if "top" in g:
            g["top"] = args.muon_lr or args.lr


def is_fast(args: argparse.Namespace, device: torch.device) -> bool:
    """Tell whether the blocks are compiled and AdamW is fused."""
    return args.fast and device.type == "cuda"


def guarded_step(model: Lpm, opt: torch.optim.Optimizer | Both) -> float:
    """Cut the gradient to length 1 and take the step; return its length before.

    A gradient with a value that is not finite is left out: one such step would ruin the
    weights, and the next save would overwrite the last good state.
    """
    length = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
    if not math.isfinite(length):
        return math.nan
    opt.step()
    return length


def gradient_facts(lengths: list[float]) -> dict:
    """Return how long the gradients were since the last check and how many were left out."""
    good = [x for x in lengths if math.isfinite(x)]
    if not good:
        return {"left_out": len(lengths)}
    ten, half, ninety = np.quantile(good, [0.1, 0.5, 0.9])
    return {"p10": round(float(ten), 3), "median": round(float(half), 3),
            "p90": round(float(ninety), 3), "cut": round(float(np.mean(np.array(good) > 1)), 3),
            "left_out": len(lengths) - len(good)}  # fmt: skip


def free_weight(step: int, args: argparse.Namespace) -> float:
    """Return the weight of the answer without commands: a rise over 37 % of the steps."""
    return args.free_weight * min(1.0, step / (0.37 * args.steps))


def step_loss(model: Lpm, batch: dict, args: argparse.Namespace | None = None,
              old: Lpm | None = None, free: float = 0.0, room: float = math.inf,
              facts: bool = True) -> tuple[torch.Tensor, dict]:  # fmt: skip
    """Return the training loss of a batch and the future-only MAE beside copy-last.

    ``old``: a finished tower whose answers are held where nothing is hidden. ``free``:
    weight of the loss of a split tower's answer without future commands. ``room``: GB of the
    card for a packed step. ``facts``: without them the card is not asked before the way back.
    """
    out = model(batch, room=room) if laid(batch) else model(batch)
    truth_z = (batch["truth"] - out["loc"][..., None]) / out["scale"][..., None]
    if model.config.scale_rule == "free":  # as the inputs, so one still sensor rules nothing
        truth_z = truth_z.clamp(-Z_CLIP, Z_CLIP)
    where = batch["loss_where"] & batch["valid"][..., None]
    calm = calm_loss(out["zq"], truth_z, where) if getattr(args, "log_every", 0) else None
    if getattr(args, "far_limit", 0):
        where = where & (truth_z.abs() < args.far_limit)
    zq, told_z = loss_units(out["zq"], truth_z, args)
    most = getattr(args, "loss_recent", 1.0) if args is not None else 1.0
    if most > 1:
        w = quiet_weight(batch, out["scale"], most, model.config.scale_rule)
        zq, told_z = zq * w[..., None], told_z * w
    loss = pinball(zq, told_z, where)
    parts: dict = {} if calm is None else {"calm": calm}
    if args is not None and getattr(args, "pair_weight", 0) > 0 and "paired" in batch:
        apart = pair_loss(zq, told_z, batch)
        loss, parts["pair_loss"] = loss + args.pair_weight * apart, float(apart.detach())
    if args is not None and getattr(args, "jepa_weight", 0) > 0:
        extra, parts = jepa_terms(model, batch, out, truth_z, where, args)
        loss = loss + extra
    if old is not None:
        with torch.no_grad():
            answers = old(batch)["zq"]
        loss = loss + args.hold_weight * hold_loss(out["zq"], answers, batch)
    if model.config.split:
        also = batch["free_where"] & batch["valid"][..., None]
        blind = pinball(out["free"]["zq"], truth_z, also)
        loss, parts["free_loss"] = loss + free * blind, float(blind.detach())
    if not facts:
        return loss, parts
    ctx = batch["context"]
    fut = where[..., ctx:]
    q50 = out["q"][..., ctx:, 4]
    err = (q50 - batch["truth"][..., ctx:]).abs() / out["scale"][..., None]
    last = batch["truth"][..., ctx - 1 : ctx]
    copy = (last - batch["truth"][..., ctx:]).abs() / out["scale"][..., None]
    f = fut.float()
    n = f.sum().clamp(min=1)
    return loss, {
        "mae_z": float((err * f).sum() / n),
        "copy_z": float((copy * f).sum() / n),
        **parts,
    }


def can_pack(args: argparse.Namespace) -> bool:
    """Tell whether a run has nothing that needs whole windows or a tower that is not packed."""
    return not (args.split or args.fitted or args.averages or args.causal or args.jepa_weight
                or args.hold_weight or args.pair_weight or args.pair_share)  # fmt: skip


def way_back(model: Lpm, batch: dict, args: argparse.Namespace, old: Lpm | None, step: int, room: float) -> torch.Tensor:  # noqa: PLR0913
    """Compute the loss of a step and its gradients; return the loss."""
    kind = next(model.parameters()).device.type
    with torch.autocast(kind, dtype=torch.bfloat16, enabled=kind == "cuda"):
        loss, _ = step_loss(model, batch, args, old, free_weight(step, args), room, facts=False)
    loss.backward()
    return loss.detach()


def lr_at(step: int, args: argparse.Namespace, top: float | None = None) -> float:
    """Return the learning rate: linear warm-up to ``top`` (None: ``--lr``), then cosine to 10 %."""
    top = args.lr if top is None else top
    if step < args.warmup:
        return top * (step + 1) / args.warmup
    frac = (step - args.warmup) / max(1, args.steps - args.warmup)
    return top * (0.1 + 0.45 * (1 + math.cos(math.pi * frac)))


@torch.no_grad()
def evaluate(
    model: Lpm,
    sources: list[Source],
    args: argparse.Namespace,
    config: LpmConfig,
    device: torch.device,
    max_series: int,
) -> dict:
    """Return per-source val loss and future MAE (scaled units) on fixed draws.

    Commands, names and the fitted forecast are always shown here, whatever the training
    hides.
    """
    model.eval()
    shown = {"refs": 0, "join_share": 0.0, "augment": [], "random_offset": 0.0, "random_past": 0, "pair_share": 0.0, "command_hide_share": 0.0, "name_hide_share": 0.0, "fitted_drop": 0.0, "far_limit": 0.0}
    args = argparse.Namespace(**{**vars(args), **shown})
    out = {}
    for s in sources:
        rng = np.random.default_rng(1234)
        sums = {"loss": 0.0, "mae_z": 0.0, "copy_z": 0.0, "jepa_mse": 0.0}
        sums |= {"free_loss": 0.0} if config.split else {}
        sums |= {"pair_loss": 0.0} if getattr(args, "pair_weight", 0) else {}
        for _ in range(args.eval_batches):
            if getattr(args, "any_past", False) and getattr(args, "pack", False):
                batch = pack_long(make_batch([s], rng, args, config, torch.device("cpu"), max_series), config.patch, config.coarse)
                batch = {k: x.to(device) if torch.is_tensor(x) else x for k, x in batch.items()}
            else:
                batch = make_batch([s], rng, args, config, device, max_series)
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                loss, extra = step_loss(model, batch, args)
            sums["loss"] += float(loss)
            for k in [k for k in sums if k != "loss"]:
                sums[k] += extra.get(k, 0.0)
        out[s.name] = {k: round(v / args.eval_batches, 4) for k, v in sums.items()}
    model.train()
    return out


def name_share(text: str) -> tuple[str, float]:
    """Return the two parts of ``NAME@SHARE``, share 1 without the second."""
    name, _, share = text.partition("@")
    if not 0 < float(share or 1) <= 1:
        raise argparse.ArgumentTypeError(f"the share of {name} is above 0 and at most 1")
    return name, float(share or 1)


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", action="append", required=True, help="DIR@WEIGHT")
    ap.add_argument("--causal", action="store_true",
                    help="no step sees a later one")  # fmt: skip
    ap.add_argument("--untold", action="store_true",
                    help="a hidden command keeps a role of its own")  # fmt: skip
    ap.add_argument("--copy", action="store_true",
                    help="the last cycle of every series as an input and as an answer")  # fmt: skip
    ap.add_argument("--near", type=int, default=0,
                    help="steps ahead that get the last recorded steps directly (64)")  # fmt: skip
    ap.add_argument("--random-past", type=int, default=0,
                    help="shortest past in steps; every window draws its length up to --context")  # fmt: skip
    ap.add_argument("--random-past-share", type=float, default=1.0,
                    help="share of the windows that --random-past shortens")  # fmt: skip
    ap.add_argument("--random-offset", type=float, default=0.0,
                    help="share of the sensors of made-up machines that get another zero point")  # fmt: skip
    ap.add_argument("--augment", action="append", default=[], type=name_share,
                    help="NAME@SHARE, folder name of a --source and the share of its windows that "
                    "are read as another recorder would have kept them")  # fmt: skip
    ap.add_argument("--save-every", type=int, default=0,
                    help="also write the checkpoint every so many steps, between evaluations; --resume goes on from it")  # fmt: skip
    ap.add_argument("--many-on-disk", action="store_true",
                    help="the folders of --many stay on disk, for more of them than fit into memory")  # fmt: skip
    ap.add_argument("--many", action="append", default=[],
                    help="DIR@WEIGHT, a folder of log folders that share the weight")  # fmt: skip
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--context", type=int, default=256)
    ap.add_argument("--least-history", type=int, default=0,
                    help="forecast from here in an episode on; a missing part of --context is "
                    "padding (0: only whole histories)")  # fmt: skip
    ap.add_argument("--any-past", action="store_true",
                    help="every window draws its past, evenly on a log scale from --least-history to --context")  # fmt: skip
    ap.add_argument("--full-share", type=float, default=0.0,
                    help="share of the windows of --any-past that take all the past there is")  # fmt: skip
    ap.add_argument("--cycle", type=int, default=0,
                    help="longest cycle --copy looks for, in steps (0: 288); a day in minutes is 1440")  # fmt: skip
    ap.add_argument("--coarse", type=int, default=0,
                    help="rows per patch behind the newest 512, 0: --patch everywhere")  # fmt: skip
    ap.add_argument("--join-share", type=float, default=0.0,
                    help="share of the windows of proven folders whose past goes on in other recordings of the machine")  # fmt: skip
    ap.add_argument("--response", type=int, default=0,
                    help="rows of the impulse responses from commands to sensors, 0: no such path")  # fmt: skip
    ap.add_argument("--long-share", type=float, default=0.0,
                    help="share of the batches from folders whose recordings hold --context and --horizon")  # fmt: skip
    ap.add_argument("--loss-recent", type=float, default=1.0,
                    help="a series that was louder long ago counts up to so many times more, see quiet_weight")  # fmt: skip
    ap.add_argument("--horizon", type=int, default=96)
    ap.add_argument("--mask-share", type=float, default=0.15)
    ap.add_argument("--drop-series", type=float, default=0.2)
    ap.add_argument("--reference-scale-share", type=float, default=0.0)
    ap.add_argument("--reference-until-forecast", action=argparse.BooleanOptionalAction, default=True,
                    help="the reference scale reads no step that is to be forecast")  # fmt: skip
    ap.add_argument("--channel-mask-share", type=float, default=0.0)
    ap.add_argument("--command-hide-share", type=float, default=0.0)
    ap.add_argument("--split", type=int, default=0,
                    help="blocks that never see a future command; the later ones run twice, "
                    "without and with it")  # fmt: skip
    ap.add_argument("--free-weight", type=float, default=0.0,
                    help="final weight of the loss without future commands, with --split")  # fmt: skip
    ap.add_argument("--mask-blocks", action="store_true",
                    help="hide one block of context patches instead of single ones")  # fmt: skip
    ap.add_argument("--fitted", type=int, default=0,
                    help="steps of past for the forecast of a fitted linear model as an input")  # fmt: skip
    ap.add_argument(
        "--fitted-drop",
        type=float,
        default=0.2,
        help="share of windows without that input",
    )
    ap.add_argument("--base", action="store_true",
                    help="the head corrects the fitted forecast or the last value")  # fmt: skip
    ap.add_argument("--averages", default="",
                    help="lengths in steps of slow averages of the commands, as 2,8,32")  # fmt: skip
    ap.add_argument("--pair-share", type=float, default=0.0)
    ap.add_argument("--pair-weight", type=float, default=0.0)
    ap.add_argument("--machines", type=int, default=1, help="machines in one step")
    ap.add_argument("--keep-every", type=int, default=0,
                    help="keep the weights every so many steps, 0: only the last")  # fmt: skip
    ap.add_argument("--workers", type=int, default=3, help="processes that draw batches, 0: none")
    ap.add_argument("--pack", action=argparse.BooleanOptionalAction, default=True,
                    help="lay narrow machines and short memories side by side")  # fmt: skip
    ap.add_argument("--room", type=float, default=17.0,
                    help="GB of the card for a packed step; what does not fit is computed again on the way back")  # fmt: skip
    ap.add_argument("--fast", action="store_true", help="compiled blocks, fused optimiser")
    ap.add_argument("--epochs", type=float, default=0.0,
                    help="passes over the data, sets --steps and the weights of the sources, see long.py; 0: --steps")  # fmt: skip
    ap.add_argument("--least-passes", type=float, default=1.0, help="with --epochs: of every source")
    ap.add_argument("--most-passes", type=float, default=50.0, help="with --epochs: of every source")
    ap.add_argument("--accumulate", type=int, default=1, help="times --batch-size windows in one step")
    ap.add_argument("--token-budget", type=int, default=0,
                    help="most tokens computed at once, a step is cut into pieces; 0: pieces of --batch-size windows")  # fmt: skip
    ap.add_argument("--ema", type=float, default=0.0, help="keep of an average of the weights, 0.999; 0: none")
    ap.add_argument("--keep-epochs", type=float, default=0.0,
                    help="with --epochs: keep weights, average and checkpoint every so many epochs, each in a folder of its own; 0: none")  # fmt: skip
    ap.add_argument("--branch-from", type=Path, default=None,
                    help="checkpoint of another run with --epochs, or its folder: a run of --branch-steps begins with its weights, average, optimiser and draws, and a rate of its own")  # fmt: skip
    ap.add_argument("--branch-steps", type=int, default=0, help="steps of a branch")
    ap.add_argument("--far-limit", type=float, default=0.0,
                    help="values further than so many spreads from their past have no loss, 0: all have one")  # fmt: skip
    ap.add_argument("--log-every", type=int, default=0, help="steps between lines of log.jsonl, 0: none")
    ap.add_argument("--watch", type=int, default=0,
                    help="sources whose learnt and other recordings are both scored: does it learn by heart?")  # fmt: skip
    ap.add_argument("--watch-every", type=int, default=5000, help="steps between two looks of --watch")
    ap.add_argument("--loss-space", choices=("plain", "asinh"), default="plain",
                    help="units of the training loss, see loss_units")  # fmt: skip
    ap.add_argument("--refs", type=int, default=0,
                    help="most pieces of other recordings of the machine beside a window, 0: none")  # fmt: skip
    ap.add_argument("--refs-none", type=float, default=0.25, help="share of the windows without")
    ap.add_argument("--refs-before", type=float, default=0.5,
                    help="share of the windows late enough in their recording whose pieces are the rows right before")  # fmt: skip
    ap.add_argument("--refs-short", type=float, default=0.5,
                    help="share of the windows with a memory whose own past is cut to 32 to 128 steps")  # fmt: skip
    ap.add_argument("--refs-share", type=int, default=1,
                    help="windows of one machine and one view that read one memory")  # fmt: skip
    ap.add_argument("--refs-wrong", action="store_true",
                    help="control: the pieces come from another machine of the same shape")  # fmt: skip
    ap.add_argument("--refs-safe", type=Path, default=SAFE if SAFE.is_file() else None,
                    help="checked list of the folders that may give experience")  # fmt: skip
    ap.add_argument("--refs-from", action="append", default=[],
                    help="directory whose folders hold one machine each, beside --refs-safe")  # fmt: skip
    ap.add_argument("--name-hide-share", type=float, default=0.0)
    ap.add_argument("--scale-rule", choices=("offset", "step", "free"), default="offset")
    ap.add_argument("--zero-names", action="store_true",
                    help="start the name table at zero")  # fmt: skip
    ap.add_argument("--predictor-blocks", type=int, default=4)
    ap.add_argument("--jepa-weight", type=float, default=0.0)
    ap.add_argument("--sigreg-weight", type=float, default=0.05)
    ap.add_argument("--jepa-decode-weight", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw",
                    help="muon: torch.optim.Muon for the maps of the blocks, AdamW for the rest")  # fmt: skip
    ap.add_argument("--muon-lr", type=float, default=0.0,
                    help="learning rate of the Muon part, 0: --lr")  # fmt: skip
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-batches", type=int, default=8)
    ap.add_argument("--max-series", type=int, default=16)
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--blocks", type=int, default=12)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--patch", type=int, default=16)
    ap.add_argument(
        "--start-from",
        type=Path,
        help="run folder whose weights the training starts from",
    )
    ap.add_argument("--hold-weight", type=float, default=0.0,
                    help="hold the answers of --start-from on the sources it was trained "
                    "on, in windows with nothing hidden")  # fmt: skip
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--resume",
        action="store_true",
        help="go on from the checkpoint in --out; all other options must stay the same",
    )
    args = ap.parse_args(argv)
    if args.least_history > args.context:
        ap.error("--least-history is at most --context")
    known = {Path(s.split("@")[0]).name for s in args.source}
    if set(dict(args.augment)) - known:
        ap.error(f"--augment names no --source: {sorted(set(dict(args.augment)) - known)}")
    for name in ("context", "horizon"):
        if getattr(args, name) % args.patch:
            ap.error(f"--{name} must be a multiple of --patch")
    if args.start_from and args.zero_names:
        ap.error("--zero-names only acts on new weights, not with --start-from")
    if args.hold_weight and not args.start_from:
        ap.error("--hold-weight needs --start-from")
    if args.split and (args.command_hide_share or args.jepa_weight or args.split % 2):
        ap.error(
            "--split is even and goes without --command-hide-share and --jepa-weight"
        )
    if args.machines < 1 or args.batch_size % args.machines:
        ap.error("--batch-size is a multiple of --machines")
    if not args.any_past and (args.coarse or args.join_share):
        ap.error("--coarse and --join-share need --any-past")
    if args.any_past:
        if args.coarse and ((args.context - FINE) % args.coarse or args.context <= FINE or not args.pack):
            ap.error(f"--coarse goes with --pack and a --context of {FINE} and whole large patches")
        if args.least_history != LEAST or args.context <= LEAST:
            ap.error(f"--any-past goes with --least-history {LEAST} and a longer --context")
        if args.refs or args.split or args.fitted or args.averages or args.causal or args.jepa_weight or args.pair_share or args.hold_weight:
            ap.error("--any-past goes without --refs, --split, --fitted, --averages, --causal, --jepa-weight, --pair-share and --hold-weight")
        if args.random_past > LEAST:
            ap.error(f"--random-past is at most {LEAST} with --any-past")
    if args.response and (args.split or args.jepa_weight or not 0 < args.response < args.context):
        ap.error("--response is shorter than --context and goes without --split and --jepa-weight")
    if not 0 <= args.long_share < 1 or args.loss_recent < 1:
        ap.error("--long-share is below 1, --loss-recent at least 1")
    if args.refs and (args.split or args.context % 32):
        ap.error("--refs goes without --split and with a --context in steps of 32")
    if args.refs_share > 1 and (args.pair_share or args.batch_size // args.machines % args.refs_share):
        ap.error("--refs-share divides the windows of a machine and goes without --pair-share")
    if args.refs_share > 1 and args.random_offset:
        ap.error("--refs-share goes without --random-offset: every window has its own zero point")
    if args.muon_lr and (args.optimizer != "muon" or args.muon_lr < 0):
        ap.error("--muon-lr is above 0 and needs --optimizer muon")
    if args.free_weight and not args.split:
        ap.error("--free-weight needs --split")
    if args.accumulate < 1 or args.token_budget < 0 or not 0 <= args.ema < 1 or args.epochs < 0:
        ap.error("--accumulate is at least 1, --token-budget and --epochs at least 0, --ema below 1")
    if (args.epochs or args.accumulate > 1 or args.token_budget) and not (args.any_past and args.pack):
        ap.error("--epochs, --accumulate and --token-budget need --any-past and --pack")
    if args.keep_epochs < 0 or (args.keep_epochs and not args.epochs):
        ap.error("--keep-epochs is above 0 and needs --epochs")
    if bool(args.branch_from) != bool(args.branch_steps) or args.branch_steps < 0 or (args.branch_from and not args.epochs):
        ap.error("--branch-from and --branch-steps go together, with --epochs")
    if args.far_limit < 0:
        ap.error("--far-limit is at least 0")
    if args.epochs and not args.least_passes <= args.epochs <= args.most_passes:
        ap.error("--epochs lies between --least-passes and --most-passes")
    return args


WHERE = ("out", "resume", "device", "workers", "pack", "room", "log_every", "watch", "watch_every", "keep_epochs")  # where and how fast a run runs, not what it learns


def settings(args: argparse.Namespace) -> dict:
    """Return what must be equal for a run to go on: everything but where it runs."""
    return {k: str(v) for k, v in vars(args).items() if k not in WHERE}


LATER = {"any_past": "False", "cycle": "0", "coarse": "0", "join_share": "0.0", "long_share": "0.0", "loss_recent": "1.0", "full_share": "0.0", "response": "0", "optimizer": "adamw", "muon_lr": "0.0"} | long.OPTIONS  # options of code-21, code-23 and code-25, at rest


def same_run(a: dict, b: dict) -> bool:
    """Compare two ``settings``; the list of safe folders may lie elsewhere if it is the same list.

    An option that older code did not have counts as left at its default.
    """
    if set(a) != set(b):
        a = {k: v for k, v in b.items() if k not in a and v == LATER.get(k)} | a
    files = [Path(x.get("refs_safe", "")) for x in (a, b)]
    if files[0] != files[1] and all(f.is_file() for f in files) and files[0].read_bytes() == files[1].read_bytes():
        a, b = ({k: v for k, v in x.items() if k != "refs_safe"} for x in (a, b))
    return a == b


def describe(args: argparse.Namespace, folders: list[Path], device: torch.device) -> dict:
    """Return what must stay the same when a run goes on: settings, data and device."""
    # a manifest holds the checksums of its data
    data = {f"manifest of {d}": file_sha256(d / MANIFEST) for d in folders}
    return settings(args) | {"device": device.type} | data


def refuse_to_overwrite(path: Path) -> None:
    """Raise if ``path`` is the checkpoint of a run that has steps or files to go."""
    if not path.is_file():
        return
    state = checkpoint.read(path)
    steps_to_go = state["progress"]["step"] < int(state["run"]["steps"])
    if steps_to_go or not path.with_name(CONFIG_FILE).is_file():  # the last file written
        raise FileExistsError(
            f"{path} is of an unfinished run: add --resume to go on, or delete it"
        )


def drawn(state: dict) -> np.random.Generator:
    """Return a generator at ``state``: batches are drawn ahead, so the one of the trainer is further on."""
    rng = np.random.default_rng()
    rng.bit_generator.state = state
    return rng


def piece_loss(model: Lpm, batch: dict, args: argparse.Namespace, room: float, calm: list | None = None) -> torch.Tensor:
    """Return the loss of one piece of a step; ``calm`` gets what ``calm_loss`` says of it."""
    kind = next(model.parameters()).device.type
    with torch.autocast(kind, dtype=torch.bfloat16, enabled=kind == "cuda"):
        loss, parts = step_loss(model, batch, args, room=room, facts=False)
    if calm is not None and "calm" in parts:
        calm.append(parts["calm"])
    return loss


def note(out: Path, line: dict) -> None:
    """Add a line to the log of a run."""
    with (out / "log.jsonl").open("a") as f:
        f.write(json.dumps(line) + "\n")


def keep(folder: Path, model: Lpm, average: long.Average | None, config: LpmConfig, args: argparse.Namespace, step: int, save: Callable[[Path], None]) -> None:  # noqa: PLR0913
    """Write a tower that ``load_lpm`` reads, its average and the checkpoint to go on from; nothing that is there is replaced."""
    if (folder / CONFIG_FILE).exists():
        return
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), folder / WEIGHTS_FILE)
    if average:
        with average.worn_by(model):
            torch.save(model.state_dict(), folder / "weights-average.pt")
    save(folder / checkpoint.CHECKPOINT_FILE)
    meta = {"config": config.to_dict(), "args": {k: str(v) for k, v in vars(args).items()}, "step": step, "complete": False}
    (folder / CONFIG_FILE).write_text(json.dumps(meta, indent=1))  # last: a folder with it is whole


def watch_list(pairs: list[tuple[Path, float]], args: argparse.Namespace, config: LpmConfig) -> list[tuple[Source, Source]]:
    """Return the learnt and the other recordings of ``--watch`` sources, drawn the same way in every run."""
    if not args.watch:
        return []
    has = [d for d, _ in pairs if "val" in read_manifest(d)["files"]]
    some = np.random.default_rng(2026).permutation(len(has))[: args.watch]
    return [tuple(Source(has[i], split, 1.0, config) for split in ("train", "val")) for i in sorted(some)]


def look(model: Lpm, average: long.Average | None, watched: list, args: argparse.Namespace, config: LpmConfig, device: torch.device) -> dict:  # noqa: PLR0913
    """Return the error over that of the last value on learnt and on other recordings of the same folders.

    Both come from ``evaluate``, one source at a time: two folders may share a name.
    """

    def both() -> dict:
        out = {}
        for k, which in enumerate(("learnt", "other")):
            rows = {i: next(iter(evaluate(model, [w[k]], args, config, device, args.max_series).values())) for i, w in enumerate(watched)}
            out[which] = round(long.ratio(rows), 4)
        return out

    out = both()
    if average:
        with average.worn_by(model):
            out |= {f"average_{k}": x for k, x in both().items()}
    return out


def main(argv: list[str] | None = None) -> dict:
    """Train, evaluate on the val splits, save ``weights.pt`` and ``lpm.json``."""
    args = parse(argv)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    config = LpmConfig(
        width=args.width,
        heads=args.heads,
        head_dim=args.width // args.heads,
        ffn=4 * args.width,
        blocks=args.blocks,
        patch=args.patch,
        predictor_blocks=args.predictor_blocks if args.jepa_weight > 0 else 0,
        scale_rule=args.scale_rule,
        zero_names=args.zero_names,
        split=args.split,
        fitted=args.fitted,
        base=args.base,
        averages=tuple(int(x) for x in args.averages.split(",") if x),
        causal=args.causal,
        untold=args.untold,
        copy=args.copy,
        near=args.near,
        refs=args.refs > 0,
        recent=args.any_past,
        coarse=args.coarse,
        response=args.response,
        cycle=args.cycle,
    )
    pairs = [
        (Path(s.split("@")[0]), float(s.split("@")[1]) if "@" in s else 1.0)
        for s in args.source
    ]
    train = [Source(d, "train", w, config) for d, w in pairs]
    val = to_check(pairs, config)
    for s in args.many:  # thousands of small folders: for training only
        root, _, share = s.partition("@")
        found = sorted(p.parent for p in Path(root).glob("*/manifest.json"))
        if not found:
            raise ValueError(f"{root} has no log folders")
        w = float(share or 1) / len(found)
        train += [Source(d, "train", w, config, stay=args.many_on_disk) for d in found]
    if args.long_share:
        print("long recordings", json.dumps(share_out(train, args.long_share, args.context + args.horizon)), flush=True)
    if args.epochs:
        args.steps, facts = long.plan(train, args, args.epochs, args.least_passes, args.most_passes, len(pairs))
        print("plan", json.dumps(facts), flush=True)
        planned = args.steps
        args.steps = args.branch_steps or args.steps
    if args.refs or args.join_share:
        print("experience", json.dumps(give_experience(train, args.refs_safe, args.refs_from, "train")), flush=True)
    model = Lpm(config).to(device)
    if args.start_from:
        saved = args.start_from / WEIGHTS_FILE
        model.load_old(torch.load(saved, map_location=device, weights_only=True))
    old, held = None, set()
    if args.hold_weight:
        old = deepcopy(model).eval().requires_grad_(False)
        meta = json.loads((args.start_from / CONFIG_FILE).read_text())
        held = {Path(s.split("@")[0]).name for s in literal_eval(meta["args"]["source"])}
        print("held sources", sorted(held & {s.name for s in train}))
    fast = is_fast(args, device)
    if fast:  # in place: the names of the weights stay
        torch._dynamo.config.recompile_limit = 64  # with and without mask, memory and kept values: more forms than the usual 8
        for block in model.blocks:
            block.compile(dynamic=True)
    opt = optimiser(model, args, fast)
    args.out.mkdir(parents=True, exist_ok=True)
    print(
        json.dumps(
            {"parameters": parameter_count(model), "sources": [s.name for s in val],
             "folders": len(train)}  # fmt: skip
        )
    )
    average = long.Average(model, args.ema) if args.ema else None
    watched = watch_list(pairs, args, config)
    path = args.out / checkpoint.CHECKPOINT_FILE
    run = describe(args, [d for d, _ in pairs], device)
    progress = {"step": 0, "seconds": 0.0, "left_out": 0, "in_a_row": 0, "history": [], "lengths": [], "resumed": []}
    done = 0
    if args.branch_from:
        branch = args.branch_from / checkpoint.CHECKPOINT_FILE if args.branch_from.is_dir() else args.branch_from
        was = checkpoint.read(branch)
        done = was["progress"]["step"]  # steps of the other run, for the count of epochs
        if not args.resume:
            model.load_state_dict(was["model"])
            if "optimizer" in was:  # a finished run keeps no optimiser: then it begins anew, with --warmup
                opt.load_state_dict(was["optimizer"])
                own_tops(opt, args)
            if "numpy" in was:  # without one the draws follow --seed
                rng.bit_generator.state = was["numpy"]
            if average:
                average.load(was["progress"]["average"])
            print("branch from step", done, flush=True)
        del was
    if args.resume:
        progress = checkpoint.resume(path, run, model, opt, rng)
        if average:
            average.load(progress["average"])
        progress["resumed"] = [*progress["resumed"], progress["step"]]
        print(json.dumps({"resumed_after_step": progress["step"]}), flush=True)
    else:
        refuse_to_overwrite(path)
    history, resumed, first = progress["history"], progress["resumed"], progress["step"]
    lengths: list[float] = list(progress["lengths"])  # of the gradient, before it is cut to 1; NaN: left out

    def draw() -> dict:
        batch = mixed_batch(train, rng, args, config, torch.device("cpu") if packs else device, args.max_series)
        if packs:
            batch = {k: x.to(device) if torch.is_tensor(x) else x for k, x in lay(batch).items()}
        return batch | {"rng": rng.bit_generator.state}  # to draw the next one again

    packs = args.pack and can_pack(args)
    in_pieces = args.accumulate > 1 or args.token_budget > 0
    lay = (lambda b: pack_long(b, config.patch, config.coarse)) if args.any_past else pack
    if in_pieces:

        def make(state: dict, dry: bool) -> tuple[dict | None, dict]:
            rng.bit_generator.state = state
            step = long.pieces(train, rng, args, config, args.max_series, dry)
            return (None if dry else long.flat(step)), rng.bit_generator.state

        def alone() -> Iterator[dict]:
            while True:
                batch, state = make(rng.bit_generator.state, False)
                yield {k: x.to(device) if torch.is_tensor(x) else x for k, x in batch.items()} | {"rng": state}

        batches = Feed(make, rng.bit_generator.state, args.workers, device, places=args.accumulate) if args.workers else alone()
    elif args.workers:

        def make(state: dict, dry: bool) -> tuple[dict | None, dict]:
            rng.bit_generator.state = state
            batch = mixed_batch(train, rng, args, config, torch.device("cpu"), args.max_series, dry)
            return (lay(batch) if packs and not dry else batch), rng.bit_generator.state

        batches = Feed(make, rng.bit_generator.state, args.workers, device)
    else:
        batches = ahead(draw) if args.fitted else iter(draw, None)
    room = args.room if device.type == "cuda" else math.inf
    start = time.time() - progress["seconds"]
    losses, sizes, calm, cells, last = [], [], [], 0, time.time()

    def save(where: Path, step: int, state: dict) -> None:
        """Write all that a run needs to go on after ``step``; ``state``: of the draws after its batch."""
        progress.update(step=step, seconds=time.time() - start, lengths=list(lengths), **({"average": average.saved()} if average else {}))
        checkpoint.save(where, run, progress, model, opt, drawn(state))

    marks = {s - done: e for s, e in long.marks(args.epochs, args.keep_epochs, planned if args.epochs else args.steps).items() if s > done}
    for step in range(first, args.steps):
        set_rate(opt, step, args)
        batch = next(batches)
        parts = long.unflat(batch) if in_pieces else [batch]
        hold = old if not in_pieces and batch["source"] in held else None
        back = lambda room: (long.way_back(parts, lambda b: piece_loss(model, b, args, room, calm)) if in_pieces  # noqa: B023, E731
                             else way_back(model, batch, args, hold, step, room))  # noqa: B023  # fmt: skip
        opt.zero_grad(set_to_none=True)
        had = len(calm)
        try:
            loss = back(room)
        except torch.OutOfMemoryError:  # nothing is lost: the same step again, with less kept
            if not laid(parts[0]):
                raise
            opt.zero_grad(set_to_none=True)
            loss = None
            torch.cuda.empty_cache()
            room = max(room - 2, 2.0)
            del calm[had:]
            print(f"step {step + 1}: out of memory, taken again with nothing kept; from now on {room} GB", flush=True)
            loss = back(0.0)
        lengths.append(guarded_step(model, opt))
        taken = math.isfinite(lengths[-1])
        progress["left_out"] += not taken
        progress["in_a_row"] = 0 if taken else progress["in_a_row"] + 1
        if progress["in_a_row"] >= MAX_LEFT_OUT:
            raise RuntimeError(f"stopped at step {step + 1}: the gradient was not finite for {MAX_LEFT_OUT} steps in a row")
        if average:
            average.follow(model)
        if args.log_every:
            losses.append(loss)
            cells += sum(b.get("cells", 0) for b in parts)
            sizes.append(sum(tokens(b, config.patch)[0] for b in parts) if laid(parts[0]) else 0)
            if (step + 1) % args.log_every == 0 or step + 1 == args.steps:
                now = time.time()
                x = torch.stack(losses).float().cpu()
                note(args.out, {"step": step + 1, "epoch": round((done + step + 1) / planned * args.epochs, 4) if args.epochs else 0.0, "loss": round(float(x.mean()), 5), "loss_median": round(float(x.median()), 5),
                                **({"loss_calm": round(float((c := torch.stack(calm).sum(0).cpu())[0] / c[1].clamp(min=1)), 5), "far_share": round(1 - float(c[1]) / max(1, cells), 7)} if calm else {}),
                                "gradient": round(float(np.nanmedian(lengths[-len(losses):])), 4), "lr": opt.param_groups[0]["lr"], "windows": args.batch_size * args.accumulate,
                                "pieces": len(parts), "tokens": int(np.mean(sizes)), "seconds": round((now - last) / len(losses), 4), "minutes": round((now - start) / 60, 1),
                                "waited": round(getattr(batches, "waited", 0.0), 1)})  # fmt: skip
                losses, sizes, calm, cells, last = [], [], [], 0, now
        if watched and ((step + 1) % args.watch_every == 0 or step + 1 == args.steps):
            note(args.out, {"step": step + 1, "watch": look(model, average, watched, args, config, device)})
            last = time.time()
        evaluated = (step + 1) % args.eval_every == 0 or step + 1 == args.steps
        if evaluated:
            ev = evaluate(model, val, args, config, device, args.max_series)
            row = {
                "step": step + 1,
                "train_loss": round(float(loss), 4),
                "minutes": round((time.time() - start) / 60, 1),
                "steps_left_out": progress["left_out"],  # so far: the gradient was not finite
                "gradient": gradient_facts(lengths),
                "val": ev,
            }
            history.append(row)
            lengths.clear()
            print("eval", json.dumps(row), flush=True)
        if args.keep_every and (step + 1) % args.keep_every == 0 and step + 1 < args.steps:
            torch.save(model.state_dict(), args.out / f"weights-{step + 1}.pt")
        if step + 1 in marks:
            keep(args.out / f"epoch-{marks[step + 1]:g}", model, average, config, args, step + 1, lambda where: save(where, step + 1, batch["rng"]))  # noqa: B023
        if evaluated or (args.save_every and (step + 1) % args.save_every == 0):
            save(path, step + 1, batch["rng"])
    if args.workers:
        print(f"waited {batches.waited:.0f} s for batches", flush=True)
        batches.close()
    batches = None  # ends the second thread
    torch.save(model.state_dict(), args.out / WEIGHTS_FILE)
    if average:
        with average.worn_by(model):
            torch.save(model.state_dict(), args.out / "weights-average.pt")
    meta = {
        "config": config.to_dict(),
        "args": {k: str(v) for k, v in vars(args).items()},
        "parameters": parameter_count(model),
        "history": history,
        "resumed_at": resumed,
        "complete": True,
    }
    (args.out / CONFIG_FILE).write_text(json.dumps(meta, indent=1))
    return meta


if __name__ == "__main__":
    main()
