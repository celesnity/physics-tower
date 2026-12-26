r"""Fit the gate behind a trained tower on folders of machine logs.

Every ``--source DIR@WEIGHT@FAMILY`` is a log folder (see ``logs.py``). Use machines that
the tower was not trained on, or the gate learns to trust it too much. Folders of one kind
of machine should share a family: a folder in a family of ``k`` counts ``1 / sqrt(k)``,
and the shape and the number of steps are picked on whole families that are left out. The
weight is 1 and the family is the folder name when they are not given.

The loss is the log of the mean error over that of the last value, averaged over the
folders. The tower is not changed. Five networks are fitted on all folders and
saved together.

    python -m physics_tower.gate_fit --run runs/first --source data/pump-a@1@pump \
        --source data/pump-b@1@pump --source data/press --out runs/gate.pt
"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from physics_tower.forecast import load_lpm
from physics_tower.gate import (
    AHEAD,
    ANSWERS,
    PAST,
    SHAPES,
    WORST,
    blend,
    gate_inputs,
    moved_back,
    network,
    tower_quantiles,
)
from physics_tower.logs import read_episodes
from physics_tower.model import Lpm

STEPS = (25, 50, 100, 200, 300, 450, 600)  # numbers of steps to pick from
PARTS = 5  # the families are left out in so many parts
STARTS = 5  # networks in a gate
SHARE = 5  # each step sees one in so many rows
SHORT_SHARE, SHORT = 0.25, (48, 128)  # share and length of windows with a short past
LEAST = 1e-6


def draw_windows(folder: Path, split: str, count: int, rng: np.random.Generator) -> dict:
    """Return ``count`` random windows ``(N, V, 352)`` of a log folder and their names."""
    a = read_episodes(folder, split)
    states, controls = a["states"], a["controls"]
    total = PAST + AHEAD
    spare = min(states.shape[1] - 1, controls.shape[1]) - total
    if spare < 0:
        raise ValueError(f"{folder}: episodes are shorter than a window of {total} steps")
    episode = np.resize(rng.permutation(len(states)), count)
    start = rng.integers(0, spare + 1, count)
    x = np.stack(
        [
            np.concatenate([states[e, t : t + total], controls[e, t : t + total]], 1).T
            for e, t in zip(episode, start, strict=True)
        ]
    ).astype(np.float32)
    for i in np.flatnonzero(rng.random(count) < SHORT_SHARE):
        x[i, :, : PAST - rng.integers(SHORT[0], SHORT[1] + 1)] = np.nan
    return {
        "x": x,
        "sensors": states.shape[2],
        "names": a["state_names"] + a["control_names"],
        "step_seconds": a["step_seconds"],
    }


def folder_inputs(tower: Lpm, windows: dict) -> dict[str, np.ndarray]:
    """Run the tower on the windows and on their past; return the inputs of the gate."""
    x, sensors = windows["x"], windows["sensors"]
    now, back = (
        tower_quantiles(tower, v, sensors, windows["names"], windows["step_seconds"])
        for v in (x, moved_back(x))
    )
    return gate_inputs(x, sensors, now, back)


def errors(forecast: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """Return the mean error ``(R,)`` over the seen steps, in spreads of the past."""
    seen = torch.isfinite(truth)
    error = (forecast - torch.nan_to_num(truth)).abs().clamp(max=WORST) * seen
    return error.sum(1) / seen.sum(1).clamp(min=1)


@dataclass(frozen=True)
class Folder:
    """The inputs of one log folder, its family and its weight."""

    inputs: dict[str, np.ndarray]
    family: str
    weight: float = 1.0


class Table:
    """The usable sensors of all folders, one row per window and sensor."""

    def __init__(self, folders: Sequence[Folder]) -> None:
        """Stack the folders; within one, every window and every sensor counts alike."""
        rows: dict[str, list] = {k: [] for k in ("answers", "sight", "truth", "share")}
        for f in folders:
            usable = f.inputs["usable"]
            per = usable.sum(1, keepdims=True)
            share = 1 / np.maximum(per, 1) / max(int((per > 0).sum()), 1)
            rows["share"].append(np.broadcast_to(share, usable.shape)[usable])
            for k in ("answers", "sight", "truth"):
                rows[k].append(f.inputs[k][usable])
        self.answers, self.sight, self.truth, self.share = (
            torch.tensor(np.concatenate(v), dtype=torch.float32) for v in rows.values()
        )
        sizes = torch.tensor([len(v) for v in rows["share"]])
        self.folder = torch.repeat_interleave(torch.arange(len(folders)), sizes)
        families = [f.family for f in folders]
        self.families = families
        self.weight = torch.tensor(
            [f.weight / np.sqrt(families.count(f.family)) for f in folders],
            dtype=torch.float32,
        )
        self.last = self.per_folder(errors(torch.zeros_like(self.truth), self.truth))

    def per_folder(
        self, error: torch.Tensor, rows: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Return the mean error of every folder, or its part that lies in ``rows``."""
        folder, share = self.folder, self.share
        if rows is not None:
            folder, share = folder[rows], share[rows]
        return torch.zeros(len(self.families)).index_add(0, folder, error * share)

    def ratio(self, error: torch.Tensor) -> torch.Tensor:
        """Return the error of every folder over that of the last value."""
        return self.per_folder(error) / self.last.clamp(min=LEAST)

    def judged(self) -> torch.Tensor:
        """Return the weight of every folder in the score, 0 where nothing moves ahead."""
        w = self.weight * (self.last > LEAST)
        if not w.sum() > 0:
            raise ValueError("no folder has both a weight and a sensor that moves")
        return w

    def score(self, ratio: torch.Tensor) -> float:
        """Return the weighted geometric mean of the ratios over the folders."""
        w = self.judged()
        return float(torch.exp((w * ratio.clamp(min=LEAST).log()).sum() / w.sum()))


@dataclass(frozen=True)
class Fitted:
    """One fitted network, the scale of its inputs, and the watched ratios per step."""

    net: torch.nn.Module
    mean: torch.Tensor
    spread: torch.Tensor
    watched: dict[int, torch.Tensor]


def fit(  # noqa: PLR0913 (the data, the setting and what to watch)
    table: Table,
    use: torch.Tensor,
    shape: str,
    steps: int,
    seed: int,
    watch: torch.Tensor | None = None,
) -> Fitted:
    """Fit one network on the folders where ``use`` is True.

    ``watch``: folders whose ratio is read at each of ``STEPS`` on the way.
    """
    torch.manual_seed(seed)
    rows = torch.nonzero(use[table.folder]).flatten()
    if not len(rows):
        raise ValueError("the folders to fit on have no usable sensor")
    seen = table.sight[rows]
    mean, spread = seen.mean((0, 1)), seen.std((0, 1)).clamp(min=0.05)
    scaled = ((table.sight - mean) / spread).clamp(-6, 6)
    net = network(scaled.shape[-1], shape)
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=0.05)
    weight = table.weight * use * (table.last > LEAST)
    if not weight.sum() > 0:
        raise ValueError("no folder to fit on has both a weight and a sensor that moves")
    on = weight > 0
    weight = weight[on] / weight.sum()
    last = errors(torch.zeros_like(table.truth), table.truth)
    watched = {}
    for step in range(1, steps + 1):
        net.train()
        j = rows[torch.randperm(len(rows))[: max(len(rows) // SHARE, 1)]]
        mixed = blend(net(scaled[j]).softmax(-1), table.answers[j])
        base = table.per_folder(last[j], j).clamp(min=LEAST)
        ratio = table.per_folder(errors(mixed, table.truth[j]), j) / base
        ratio = torch.where(ratio > 0, ratio, 1.0)  # a folder without a row in this step
        loss = (weight * ratio[on].log()).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if watch is not None and step in STEPS:
            net.eval()
            k = torch.nonzero(watch[table.folder]).flatten()
            with torch.no_grad():
                mixed = blend(net(scaled[k]).softmax(-1), table.answers[k])
            ahead = table.per_folder(errors(mixed, table.truth[k]), k)
            watched[step] = ahead / table.last.clamp(min=LEAST)
    return Fitted(net.eval(), mean, spread, watched)


def pick_setting(table: Table) -> tuple[float, str, int]:
    """Return score, shape and steps that do best on families left out of the fit."""
    families = sorted(set(table.families))
    if len(families) < 2:  # noqa: PLR2004
        raise ValueError("the gate needs folders of at least two families")
    table.judged()  # refuse before the first fit
    parts = min(PARTS, len(families))
    order = np.random.default_rng(0).permutation(len(families))
    of = {f: int(k) % parts for f, k in zip(families, order, strict=True)}
    part = torch.tensor([of[f] for f in table.families])
    tried = []
    for shape in SHAPES:
        ratio = {s: torch.zeros(len(part)) for s in STEPS}
        for k in range(parts):
            out = part == k
            watched = fit(table, ~out, shape, STEPS[-1], 0, out).watched
            for s in STEPS:
                ratio[s][out] = watched[s][out]
        tried += [(table.score(r), shape, s) for s, r in ratio.items()]
    return min(tried, key=lambda t: t[0])


def fit_gate(folders: Sequence[Folder]) -> dict:
    """Return the state of a fitted gate (``gate.Gate``) and its scores."""
    table = Table(folders)
    score, shape, steps = pick_setting(table)
    everything = torch.ones(len(folders), dtype=torch.bool)
    fits = [fit(table, everything, shape, steps, seed) for seed in range(STARTS)]
    tower = table.score(table.ratio(errors(table.answers[:, 0], table.truth)))
    return {
        "answers": ANSWERS,
        "shape": shape,
        "steps": steps,
        "left_out": score,
        "tower": tower,
        "mu": fits[0].mean,
        "sd": fits[0].spread,
        "nets": [f.net.state_dict() for f in fits],
    }


def read_source(text: str) -> tuple[Path, float, str]:
    """Return folder, weight and family of ``DIR@WEIGHT@FAMILY``."""
    folder, _, rest = text.partition("@")
    weight, _, family = rest.partition("@")
    return Path(folder), float(weight or 1), family or Path(folder).name


def main(argv: list[str] | None = None) -> dict:
    """Fit a gate on log folders and write it to one file."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", type=Path, required=True, help="run folder of the tower")
    ap.add_argument("--source", action="append", required=True, help="DIR@WEIGHT@FAMILY")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--windows", type=int, default=64, help="windows per folder")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu", help="where the tower runs")
    args = ap.parse_args(argv)
    tower = load_lpm(args.run).to(torch.device(args.device)).eval()
    folders = []
    for i, (path, weight, family) in enumerate(map(read_source, args.source)):
        rng = np.random.default_rng([args.seed, i])
        windows = draw_windows(path, args.split, args.windows, rng)
        folders.append(Folder(folder_inputs(tower, windows), family, weight))
    state = fit_gate(folders)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, args.out)
    told = ("shape", "steps", "left_out", "tower")
    print(json.dumps({k: state[k] for k in told}))
    return state


if __name__ == "__main__":
    main()
