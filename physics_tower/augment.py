"""Other views of a recorded window, so that one recording teaches more than one thing.

The same machine read more slowly, in other units, with a poor or missing sensor, is still
the same machine. A view changes how the record was made, never what a command did: the
truth of the future is the recorded one in the units of the view, and nothing the tower
sees comes from a later sensor value. Two twins are read with one view.
"""

from dataclasses import dataclass

import numpy as np

# The chances are choices, not measured. All five are drawn on their own: 9 % of the views
# stay as recorded.
P_STEP = 0.3  # a slower window shows less past on short episodes, so it stays the smaller part
P_UNITS = 0.5  # half keep their level, which means something in a record (0 degrees, 1 bar)
P_MIRROR = 0.3  # a smaller part: it costs the name of the series
P_FAULTS = 0.5  # the training folders are cleaner than a raw log; half stay clean
P_FEWER = 0.3  # comes on top of --drop-series, which rarely leaves only one or two
STEPS = (2, 3, 4, 6)  # rows per step; 7 fits in none of 9 recorded sources (64 + 96 steps)
P_MEAN = 0.5  # recorders keep either every k-th value or the mean
SHORTEST = 4  # a slower window has at least 1 / 4 of --context: else 5 of 9 sources fit none
UNIT = 3.0  # factors of 1e-3 to 1e3: mm or m, W or kW, mbar or bar
SMALLEST = 0.05  # spread in the new unit, for a tower whose scale has an absolute floor of 0.001: below it a sensor vanishes
OFFSET = 2.5  # offsets of 1 to 300 spreads: gauge or absolute, Celsius or Kelvin
MIRRORED = 0.5  # of the series that can be mirrored: signs of all combinations
FAULTY = 0.2  # of the sensors, for each of the four faults: most sensors have none or one
NOISE = (0.005, 0.2)  # spreads: from hardly visible to clearly poor
LEVELS = (20, 200)  # of a coarse display or a converter of few bits, over the shown past
CELLS = 0.2  # largest share of single missing values
BLOCK = 40  # longest block of missing rows, 2.5 patches: longer than one hidden patch
ON_OFF = 0.9  # share of values at the two ends: on/off signals have 0.98, other commands up to 0.78


@dataclass(frozen=True)
class View:
    """What is changed in a window; the numbers behind it follow from ``seed``."""

    every: int
    mean: bool
    units: bool
    mirror: bool
    faults: bool
    fewer: bool
    seed: int


def draw_view(rng: np.random.Generator, steps: list[int]) -> View:
    """Draw a view; ``steps``: the rows per step that the episodes can hold."""
    slower = rng.random() < P_STEP and len(steps) > 0
    every, mean = (int(rng.choice(steps)), bool(rng.random() < P_MEAN)) if slower else (1, False)
    chances = rng.random(4) < (P_UNITS, P_MIRROR, P_FAULTS, P_FEWER)
    return View(every, mean, *map(bool, chances), int(rng.integers(2**31)))


def moments(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return mean and spread of the last axis without the missing values, NaN if all are."""
    ok = np.isfinite(x)
    n, x = ok.sum(-1), np.where(ok, x, 0)
    with np.errstate(invalid="ignore"):
        mean = x.sum(-1) / n
        spread = np.sqrt((((x - mean[..., None]) ** 2) * ok).sum(-1) / n)
    return mean, np.where(spread > 1e-9 * np.abs(mean), spread, 0 * spread)


def slower(src, view: View, episode: int, start: int, steps: int) -> np.ndarray:  # noqa: ANN001
    """Return ``(V, steps)`` values from row ``start`` on, ``view.every`` rows per step.

    A sensor is read before the commands of its step act, as in the record: its value is
    that of the first row of the step, or the mean of the rows that end there. Commands
    give the last row, or the mean if the sensors do and they are not on or off.
    """
    k, parts = view.every, []
    for x, first in ((src.states[episode], start - k + 1), (src.controls[episode], start)):
        got = x[max(first, 0) : first + steps * k]
        rows = np.full((steps * k, x.shape[1]), np.nan)
        rows[max(-first, 0) : max(-first, 0) + len(got)] = got
        parts.append(rows)
    rows = np.concatenate(parts, 1).T.reshape(-1, steps, k)
    if not view.mean:
        return rows[..., -1]
    last = src.on_off & (np.arange(len(rows)) >= src.n_states)
    return np.where(last[:, None], rows[..., -1], moments(rows)[0])


def reference(  # noqa: PLR0913 (a window and what of its episode counts)
    src, view: View, episode: int, start: int, context: int, whole: bool  # noqa: ANN001
) -> tuple[np.ndarray, np.ndarray]:
    """Return mean and spread of every series before the forecast, or over the episode."""
    k = view.every
    before = max(0, -(-start // k))
    first = start - before * k
    steps = (src.controls.shape[1] - first) // k if whole else before + context
    return moments(slower(src, view, episode, first, steps))


def other_units(  # noqa: PLR0913
    src, view: View, spread: np.ndarray, spare: int, floor: float = 0.0  # noqa: ANN001
) -> tuple[np.ndarray, np.ndarray]:
    """Return factor and offset of every series; commands keep their units.

    ``spread``: of the past, the unit of the offset (1 for a sensor that stood still).
    ``spare``: a sensor nobody sees keeps its sign.
    """
    r, n, v = np.random.default_rng([view.seed, 0]), src.n_states, len(spread)
    gain, shift, turn = np.ones(v), np.zeros(v), np.zeros(v, bool)
    if view.units:
        gain[:n] = 10 ** r.uniform(-UNIT, UNIT, n)
        if floor:  # no smaller than the floor, or than it was recorded
            moves = np.where(spread[:n] > 0, spread[:n], np.inf)
            gain[:n] = np.maximum(gain[:n], np.minimum(1.0, floor / moves))
        far = r.choice([-1, 1], n) * 10 ** r.uniform(0, OFFSET, n)
        shift[:n] = gain[:n] * far * np.where(spread > 0, spread, 1)[:n]
    if view.mirror:
        turn = (r.random(v) < MIRRORED) & ~src.on_off & (np.arange(v) != spare)
        shift[n:] = 2 * src.range_loc * turn[n:]
    return np.where(turn, -gain, gain), shift


def add_faults(
    seed: int, past: np.ndarray, shown: int, on_off: np.ndarray, tell: dict | None = None
) -> np.ndarray:
    """Return the past ``(S, L)`` of the sensors as a poor recorder would have kept it.

    ``tell`` gets what the recorder is like, for other recordings of it (``read_piece``).
    """
    r, (s, n) = np.random.default_rng([seed, 1]), past.shape
    noisy, coarse, holes, block = r.random((4, s)) < FAULTY
    recent = past[:, -shown:]
    size = np.nan_to_num(moments(recent)[1]) * r.uniform(*NOISE, s) * (noisy & ~on_off)
    out = past + size[:, None] * r.normal(size=past.shape)
    step = (np.fmax.reduce(recent, 1) - np.fmin.reduce(recent, 1)) / r.uniform(*LEVELS, s)
    for k in np.flatnonzero(coarse & (step > 0)):
        out[k] = np.round(out[k] / step[k]) * step[k]
    cell, share = r.random(past.shape), r.uniform(0, CELLS, s)
    out[(cell < share[:, None]) & holes[:, None]] = np.nan
    if tell is not None:
        tell |= {"size": size, "step": step * coarse, "share": share * holes, "block": block}
    for k in np.flatnonzero(block):
        length = int(r.integers(1, min(BLOCK, shown) + 1))
        first = n - shown + int(r.integers(shown - length + 1))
        out[k, first : first + length] = np.nan
    return out


def fewer_sensors(seed: int, keep: list[int], n_states: int) -> list[int]:
    """Return ``keep`` with one to all of its sensors and every command."""
    r = np.random.default_rng([seed, 2])
    sensors = r.permutation([k for k in keep if k < n_states])
    left = sensors[: int(r.integers(1, len(sensors) + 1))]
    return [k for k in keep if k >= n_states or k in left]


def read_view(  # noqa: PLR0913 (a window, its lengths and what is asked of it)
    src, view: View, episode: int, ref: int, start: int, context: int,  # noqa: ANN001
    horizon: int, fitted: int, whole: bool, spare: int, floor: float = 0.0,
    tell: dict | None = None,
) -> tuple[np.ndarray, ...]:  # fmt: skip
    """Return what a window shows, its truth, the ``fitted`` steps before the forecast, the
    mean and spread of its reference and which series are mirrored.

    ``ref``: the episode of the reference (that of the first twin); ``whole``: it covers
    the whole episode. ``tell`` gets units and recorder of the window, for ``read_piece``; if
    it already holds units (of another window with this view), they are taken.
    """  # noqa: D205
    ref_loc, spread = reference(src, view, ref, start, context, whole=False)
    if tell and "gain" in tell:
        gain, shift = tell["gain"], tell["shift"]
    else:
        gain, shift = other_units(src, view, spread, spare, floor)
    if tell is not None:
        tell |= {"gain": gain, "shift": shift}
    if whole:
        ref_loc, spread = reference(src, view, ref, start, context, whole=True)
    past, n = max(context, fitted), src.n_states
    truth = slower(src, view, episode, start - (past - context) * view.every, past + horizon)
    shown = truth.copy()
    if view.faults:
        shown[:n, :past] = add_faults(view.seed, truth[:n, :past], context, src.on_off[:n], tell)
    shown, truth = ((gain * x.T + shift).T.astype(np.float32) for x in (shown, truth))
    return (shown[:, past - context :], truth[:, past - context :], shown[:, past - fitted : past],
            gain * ref_loc + shift, np.abs(gain) * spread, gain < 0)  # fmt: skip


def read_piece(  # noqa: PLR0913
    src, view: View | None, tell: dict, episode: int, start: int, steps: int,  # noqa: ANN001
    rng: np.random.Generator,
) -> np.ndarray:  # fmt: skip
    """Return ``(V, steps)`` values of another recording, read as the window of ``tell`` was.

    The same rows per step, units, signs, zero points and the same poor sensors; only the
    chance of the noise and of the gaps is drawn anew, as in another recording it would be.
    """
    if view is None:
        out = src.cut(episode, start, steps).astype(np.float64)
    else:
        out = slower(src, view, episode, start, steps)
    n = src.n_states
    if "size" in tell:
        x = out[:n] + tell["size"][:, None] * rng.normal(size=(n, steps))
        coarse = tell["step"][:, None]
        with np.errstate(invalid="ignore", divide="ignore"):
            x = np.where(coarse > 0, np.round(x / coarse) * coarse, x)
        x[rng.random(x.shape) < tell["share"][:, None]] = np.nan
        for k in np.flatnonzero(tell["block"]):
            length = int(rng.integers(1, min(BLOCK, steps) + 1))
            first = int(rng.integers(steps - length + 1))
            x[k, first : first + length] = np.nan
        out[:n] = x
    v = len(out)
    gain, shift = tell.get("gain", np.ones(v)), tell.get("shift", np.zeros(v))
    return (gain * out.T + shift + tell.get("far", 0.0)).T.astype(np.float32)
