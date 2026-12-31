"""A small gate behind a trained tower: when to trust it, and what to answer instead.

For every sensor there are five answers: the middle forecast of the tower, a linear model
fitted on the past of this window (``fitted.py``), the last cycle written on
(``gate_copying.py``), the last value, and the mean of the past. Each is also tried on the last
96 steps of the past, where the truth is known. A small network reads these trials and a
few facts about the window, and gives five weights that sum to one for every sixth of the
future. The forecast is the weighted answer; all quantiles of the tower move with it.

Windows are arrays ``(N, V, 352)``: 256 steps of the past, then 96 steps ahead, sensors
first, commands after them, NaN where a value is missing. The future of a sensor is never
read, only that of the commands. The tower stays as it is.

    model = GatedForecaster.load("runs/first", "runs/gate.pt", device="cpu")
    quantiles, weights = model.forecast(windows, sensors, names, step_seconds)
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from physics_tower.fitted import fit_forecast
from physics_tower.forecast import collate, load_lpm, window_arrays
from physics_tower.gate_copying import last_cycle
from physics_tower.model import FORECAST, KNOWN, LEVELS, SCALE_FLOOR, Lpm

PAST, AHEAD, BLOCKS = 256, 96, 6  # the gate gives one set of weights per block
ANSWERS = ("tower", "fitted", "cycle", "last", "mean")
LAST = ANSWERS.index("last")
SHAPES = {"line": (0, 0.0), "small": (32, 0.1), "wide": (96, 0.2)}  # width, dropout
MIDDLE = len(LEVELS) // 2
WORST = 20.0  # errors and answers are cut at so many spreads
FLAT = 1e-3  # a sensor whose spread is below this share of its level stands still
ENOUGH = 32  # values a trial on the past needs on both sides
NEAR = 16  # first steps of the trial, judged apart
LATE = 64  # last steps of the past whose spread is told
FIT_BATCH = 16  # windows per call of the fitted model
TOWER_START = 2.0  # a new gate gives the tower most of the weight


def moved_back(x: np.ndarray) -> np.ndarray:
    """Return the windows 96 steps earlier: the end of the past stands as the future."""
    gap = np.full_like(x[:, :, :AHEAD], np.nan)
    return np.concatenate([gap, x[:, :, :PAST]], 2)


def stats(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return mean and spread along the last axis, 0 where nothing is seen."""
    x = x.astype(float)
    count = np.maximum(np.isfinite(x).sum(-1), 1)
    mean = np.nansum(x, -1) / count
    return mean, np.sqrt(np.nansum((x - mean[..., None]) ** 2, -1) / count)


def simple_answers(x: np.ndarray, sensors: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the four answers without a tower ``(N, S, 4, 96)`` and the cycle's facts."""
    past = x[:, :sensors, :PAST].astype(float)
    seen = np.isfinite(past)
    at = PAST - 1 - np.argmax(seen[..., ::-1], 2)
    last = np.nan_to_num(np.take_along_axis(past, at[..., None], 2))  # (N, S, 1)
    mean, spread = (v[..., None] for v in stats(past))
    spread = np.where(spread > 0, spread, 1.0)

    ahead = np.zeros((*past.shape[:2], AHEAD))
    z = np.concatenate([np.nan_to_num((past - mean) / spread), ahead], 2)
    there = np.concatenate([seen, ahead.astype(bool)], 2)
    cycle, facts = (
        v.numpy() for v in last_cycle(torch.tensor(z), torch.tensor(there), PAST)
    )
    cycle = np.where(facts[..., 2:] > 0, cycle * spread + mean, last)

    role = torch.full(x.shape[:2], KNOWN)
    role[:, :sensors] = FORECAST
    known = x.astype(float)
    known[:, :sensors, PAST:] = np.nan
    both = torch.tensor(known)
    fits = [
        fit_forecast(b[..., :PAST], b[..., PAST:], r)["fit"][:, :sensors].numpy()
        for b, r in zip(both.split(FIT_BATCH), role.split(FIT_BATCH), strict=True)
    ]
    fit = np.concatenate(fits)
    fit = np.where(np.isfinite(fit), fit, last)
    flat = [np.repeat(v, AHEAD, 2) for v in (last, mean)]
    return np.stack([fit, cycle, *flat], 2), facts


def _all_answers(
    x: np.ndarray, sensors: int, quantiles: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the five answers ``(N, S, 5, 96)`` of a window and the cycle's facts."""
    simple, facts = simple_answers(x, sensors)
    tower = np.nan_to_num(quantiles[:, :, None, :, MIDDLE])
    return np.concatenate([tower, simple], 2), facts


def _log(v: np.ndarray) -> np.ndarray:
    return np.log(np.maximum(v, 0) + 0.01)


def _mean_seen(error: np.ndarray, enough: np.ndarray) -> np.ndarray:
    """Return the log of the mean error over the seen steps, as 1 without enough."""
    count = np.maximum(np.isfinite(error).sum(3), 1)
    return _log(np.where(enough[..., None], np.nansum(error, 3) / count, 1.0))


def _any_moves(commands: np.ndarray) -> np.ndarray:
    """Return for each window whether one of its commands ``(N, U, T)`` changes."""
    seen = np.isfinite(commands)
    high = np.where(seen, commands, -np.inf).max(2, initial=-np.inf)
    low = np.where(seen, commands, np.inf).min(2, initial=np.inf)
    return (high - low > 1e-9).any(1)  # noqa: PLR2004 (rounding)


def gate_inputs(
    x: np.ndarray, sensors: int, quantiles: np.ndarray, quantiles_back: np.ndarray
) -> dict[str, np.ndarray]:
    """Return what the gate chooses from and what it sees.

    ``quantiles`` ``(N, S, 96, 9)``: the tower on ``x``, ``quantiles_back``: the tower on
    ``moved_back(x)``. The result: ``answers`` ``(N, S, 5, 96)`` in spreads from the last
    value, ``sight`` ``(N, S, 6, D)``, ``last`` and ``spread`` ``(N, S, 1)`` to turn an
    answer back, ``moves`` ``(N, S)``: the sensor moved in its past. For the fit alone:
    ``truth`` ``(N, S, 96)`` in the same units and ``usable`` ``(N, S)``.
    """
    x = np.asarray(x, np.float32)
    n = len(x)
    back = moved_back(x)
    answers, facts = _all_answers(x, sensors, quantiles)
    tried, _ = _all_answers(back, sensors, quantiles_back)
    past = x[:, :sensors, :PAST].astype(float)
    mean, spread = stats(past)
    moves = spread > FLAT * (np.abs(mean) + 1e-9)
    unit = np.where(moves, spread, 1.0)[..., None]
    last = answers[:, :, LAST, :1]
    z = np.clip((answers - last[:, :, None]) / unit[:, :, None], -WORST, WORST)

    truth_back = back[:, :sensors, PAST:]
    error = np.abs(tried - truth_back[:, :, None]) / unit[:, :, None]
    error = np.minimum(error, WORST)
    enough = np.isfinite(back[:, :sensors, :PAST]).sum(2) >= ENOUGH
    enough &= np.isfinite(truth_back).sum(2) >= ENOUGH

    commands = x[:, sensors:]
    _, late = stats(past[..., -LATE:])
    of_window = [
        np.full(n, float(commands.shape[1] > 0)),
        _any_moves(commands[..., PAST:]),
        _any_moves(commands[..., :PAST]),
        np.full(n, np.log(sensors)),
    ]
    of_sensor = np.stack(
        [
            *np.moveaxis(_mean_seen(error, enough), 2, 0),
            *np.moveaxis(_mean_seen(error[..., :NEAR], enough), 2, 0),
            enough,
            _log(facts[..., 0]),
            facts[..., 1],
            facts[..., 2],
            np.clip(late / unit[..., 0], 0, 5),
            np.clip(np.abs(last[..., 0] - mean) / unit[..., 0], 0, 10),
            np.isfinite(past).mean(2),
            *(np.broadcast_to(v[:, None], (n, sensors)) for v in of_window),
        ],
        -1,
    )
    width = np.clip((quantiles[..., -1] - quantiles[..., 0]) / unit, 0, WORST)
    width = width.reshape(n, sensors, BLOCKS, AHEAD // BLOCKS).mean(-1)
    blocks = z.reshape(n, sensors, len(ANSWERS), BLOCKS, AHEAD // BLOCKS)
    apart = np.abs(blocks[:, :, :1] - blocks[:, :, 1:]).mean(-1)
    sight = np.concatenate(
        [
            np.repeat(of_sensor[:, :, None], BLOCKS, 2),
            np.moveaxis(_log(apart), 2, 3),
            _log(width)[..., None],
            np.broadcast_to(np.eye(BLOCKS), (n, sensors, BLOCKS, BLOCKS)),
        ],
        -1,
    )
    future = x[:, :sensors, PAST:]
    return {
        "answers": z.astype(np.float32),
        "sight": sight.astype(np.float32),
        "last": last,
        "spread": unit,
        "moves": moves,
        "truth": ((future - last) / unit).astype(np.float32),
        "usable": moves & np.isfinite(future).any(2),
    }


def network(inputs: int, shape: str) -> nn.Module:
    """Return a new gate network; it starts with most of the weight on the tower."""
    width, drop = SHAPES[shape]
    k = len(ANSWERS)
    if width:
        hidden = [nn.Linear(inputs, width), nn.GELU(), nn.Dropout(drop),
                  nn.Linear(width, width), nn.GELU(), nn.Dropout(drop)]  # fmt: skip
        out = nn.Linear(width, k)
        net: nn.Module = nn.Sequential(*hidden, out)
    else:
        net = out = nn.Linear(inputs, k)
    nn.init.zeros_(out.weight)
    nn.init.zeros_(out.bias)
    out.bias.data[0] = TOWER_START
    return net


def blend(weights: torch.Tensor, answers: torch.Tensor) -> torch.Tensor:
    """Return ``(R, 96)``: weights ``(R, 6, 5)`` on answers ``(R, 5, 96)``."""
    steps = answers.shape[2] // weights.shape[1]
    blocks = answers.view(*answers.shape[:2], weights.shape[1], steps)
    return torch.einsum("rbk,rkbt->rbt", weights, blocks).flatten(1)


class Gate:
    """A fitted gate: several networks whose weights are averaged."""

    def __init__(self, state: dict) -> None:
        """Build the networks from ``shape``, ``nets``, ``mu``, ``sd`` and ``answers``."""
        if tuple(state["answers"]) != ANSWERS:
            raise ValueError(f"the gate was fitted for the answers {state['answers']}")
        self.mean, self.spread = state["mu"], state["sd"]
        self.nets = [network(len(self.mean), state["shape"]) for _ in state["nets"]]
        for net, weights in zip(self.nets, state["nets"], strict=True):
            net.load_state_dict(weights)
            net.eval()  # no dropout in a forecast

    @classmethod
    def load(cls, path: str | Path) -> "Gate":
        """Read the file that ``gate_fit.py`` writes."""
        return cls(torch.load(path, map_location="cpu", weights_only=True))

    @torch.no_grad()
    def weights(self, sight: np.ndarray) -> torch.Tensor:
        """Return the weights ``(..., 5)`` of the answers for ``sight`` ``(..., D)``."""
        seen = ((torch.tensor(sight) - self.mean) / self.spread).clamp(-6, 6)
        return torch.stack([net(seen).softmax(-1) for net in self.nets]).mean(0)

    def __call__(
        self,
        x: np.ndarray,
        sensors: int,
        quantiles: np.ndarray,
        quantiles_back: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the gated quantiles ``(N, S, 96, 9)`` and the weights ``(N, S, 6, 5)``.

        A sensor that stood still in its past keeps the forecast of the tower.
        """
        p = gate_inputs(x, sensors, quantiles, quantiles_back)
        weights = self.weights(p["sight"])
        answers = torch.tensor(p["answers"])
        middle = blend(weights.flatten(0, 1), answers.flatten(0, 1)).numpy()
        middle = middle.reshape(len(x), sensors, AHEAD)
        shift = (middle - p["answers"][:, :, 0]) * p["spread"]
        shift = np.where(p["moves"][..., None], shift, 0.0)
        gated = np.nan_to_num(quantiles) + shift[..., None]
        return gated.astype(np.float32), weights.numpy()


def looks_flat(x: np.ndarray, sensors: int) -> np.ndarray:
    """Return ``(N, S)``: the sensor moves, but the tower takes it for a flat line.

    The tower divides by at least ``SCALE_FLOOR`` of one unit and of the level. Below half
    of that floor the shape of the signal is lost, and the forecast is far too large.
    """
    mean, spread = stats(x[:, :sensors, :PAST])
    floor = SCALE_FLOOR + SCALE_FLOOR * np.abs(mean)
    return (spread > 1e-6 * np.abs(mean) + 1e-12) & (spread < 0.5 * floor)


def neutral_units(
    x: np.ndarray, sensors: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the windows with moving sensors over their spread, and mean and spread."""
    mean, spread = stats(x[:, :sensors, :PAST])
    live = spread > 1e-6 * np.abs(mean) + 1e-12
    mean = np.where(live, mean, 0.0)[..., None]
    spread = np.where(live, spread, 1.0)[..., None]
    out = x.astype(np.float64)
    out[:, :sensors] = (out[:, :sensors] - mean) / spread
    return out.astype(np.float32), mean, spread


@torch.inference_mode()
def _run_tower(  # noqa: PLR0913 (the tower and one set of windows)
    tower: Lpm,
    x: np.ndarray,
    sensors: int,
    names: list[str],
    step_seconds: float,
    batch_size: int,
) -> np.ndarray:
    if not len(x):
        return np.empty((0, sensors, AHEAD, len(LEVELS)), np.float32)
    device = next(tower.parameters()).device
    out = []
    for i in range(0, len(x), batch_size):
        items = []
        for window in x[i : i + batch_size]:
            series: list[dict] = [
                {"name": n, "role": "observed", "values": v[:PAST]}
                if k < sensors
                else {"name": n, "role": "control", "values": v[:PAST],
                      "future": v[PAST:]}
                for k, (n, v) in enumerate(zip(names, window, strict=True))
            ]  # fmt: skip
            series[0]["role"] = "target"
            raw = {"series": series, "horizon": AHEAD}
            items.append(window_arrays(raw, tower.config))
        batch = collate(items, step_seconds, device)
        context = batch["context"]
        batch["n_future"] = (batch["values"].shape[-1] - context) // tower.config.patch
        q = tower(batch)["q"][:, :sensors, context : context + AHEAD]
        out.append(q.float().cpu().numpy())
    return np.concatenate(out)


def tower_quantiles(  # noqa: PLR0913 (the tower and one set of windows)
    tower: Lpm,
    x: np.ndarray,
    sensors: int,
    names: list[str],
    step_seconds: float,
    batch_size: int = 16,
) -> np.ndarray:
    """Return the tower's quantiles ``(N, S, 96, 9)`` of every sensor.

    A sensor that ``looks_flat`` to the tower is given in neutral units and turned back.
    """
    if x.ndim != 3 or x.shape[1:] != (len(names), PAST + AHEAD):  # noqa: PLR2004
        raise ValueError(f"windows must be (N, {len(names)}, {PAST + AHEAD})")
    if not 0 < sensors <= len(names):
        raise ValueError("at least one series must be a sensor")
    q = _run_tower(tower, x, sensors, names, step_seconds, batch_size)
    flat = looks_flat(x, sensors)
    if flat.any():
        units, mean, spread = neutral_units(x, sensors)
        other = _run_tower(tower, units, sensors, names, step_seconds, batch_size)
        other = other * spread[..., None] + mean[..., None]
        q = np.where(flat[..., None, None], other, q)
    return q.astype(np.float32)


class GatedForecaster:
    """A trained tower with a fitted gate behind it."""

    def __init__(self, tower: Lpm, gate: Gate) -> None:
        """Wrap a loaded tower and gate."""
        self.tower, self.gate = tower.eval(), gate

    @classmethod
    def load(
        cls, run: str | Path, gate: str | Path, device: str = "cuda"
    ) -> "GatedForecaster":
        """Load the run folder of a tower and the file of a gate."""
        return cls(load_lpm(run).to(torch.device(device)), Gate.load(gate))

    def forecast(
        self, x: np.ndarray, sensors: int, names: list[str], step_seconds: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the quantiles ``(N, S, 96, 9)`` and the weights ``(N, S, 6, 5)``.

        ``x`` ``(N, V, 352)``: the first ``sensors`` series are sensors, the others are
        commands with their planned values. ``names`` names every series.
        """
        x = np.asarray(x, np.float32)
        now, back = (
            tower_quantiles(self.tower, v, sensors, names, step_seconds)
            for v in (x, moved_back(x))
        )
        return self.gate(x, sensors, now, back)
