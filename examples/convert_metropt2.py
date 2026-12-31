"""Turn the public MetroPT2 recording into a log folder that the trainer can read.

MetroPT2 is three months of a real train compressor, about one row per second:
https://zenodo.org/records/7766691 (CC BY 4.0). Run
``python examples/convert_metropt2.py MetroPT2.csv data/metropt2`` from the repository
root.

Each step is 10 seconds and each episode is two hours without a gap. Left out are:

* both reported failures and two hours around them, so the folder holds healthy operation;
* ``Oil_level``, ``Caudal_impulses``, ``Flowmeter`` and ``Pressure_switch``: they change
  almost only in exactly those hours, so they tell a model when the failures were;
* ``TP2``, the pressure at the compressor: near 0 except for about two minutes per
  cycle. A window that hides those minutes has almost no spread, and the scaled error
  of its next rise outweighs all others. ``H1`` moves the opposite way;
* ``COMP`` and ``MPG``, which repeat ``DV_eletric``, and ``TP3``, which repeats
  ``Reservoirs``;
* ``DV_pressure`` and ``LPS``, which hardly ever move, ``Towers`` and the GPS columns.

The controller sets ``DV_eletric`` from the pressure: on near 8.07 bar, off near 10.13
bar. Its future values therefore tell a part of the future pressure.
"""

import json
import sys
from pathlib import Path

import numpy as np

from physics_tower.logs import file_sha256

SENSORS = ("H1", "Reservoirs", "Oil_temperature", "Motor_current")
COMMAND = "DV_eletric"  # 1: the compressor works under load (spelled as in the file)
STEP = 10  # seconds
STEPS = 720  # two hours
MIN_ROWS = 9  # a step with fewer rows has a gap in it
FAILURES = (  # as reported by the operator
    ("2022-06-04T10:19:24.300", "2022-06-04T14:22:39.188"),  # air leak
    ("2022-07-11T10:10:18.948", "2022-07-14T10:22:08.046"),  # oil leak
)
MARGIN = np.timedelta64(2, "h")


def read_csv(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the times ``(N,)``, the sensors ``(N, S)`` and the command ``(N,)``."""
    with path.open() as handle:
        header = handle.readline().strip().split(",")
    names = ("timestamp", *SENSORS, COMMAND)
    missing = [n for n in names if n not in header]
    if missing:
        raise ValueError(f"{path} has no columns {missing}")
    kinds = ["datetime64[ms]"] + ["f4"] * (len(names) - 1)
    rows = np.loadtxt(
        path,
        delimiter=",",
        skiprows=1,
        usecols=[header.index(n) for n in names],
        dtype=list(zip(names, kinds, strict=True)),
    )
    return rows["timestamp"], np.stack([rows[n] for n in SENSORS], -1), rows[COMMAND]


def resample(
    time: np.ndarray, sensors: np.ndarray, command: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the start, the sensors and the command of every step without a gap.

    A sensor is the first reading of the step, before the command of the step acts. The
    command is its share of time on during the step.
    """
    seconds = time.astype("datetime64[s]").astype(np.int64)
    step, first, rows = np.unique(seconds // STEP, return_index=True, return_counts=True)
    share = np.add.reduceat(command.astype(np.float64), first) / rows
    whole = rows >= MIN_ROWS
    start = (step * STEP).astype("datetime64[s]")
    return start[whole], sensors[first][whole], share[whole].astype(np.float32)


def healthy(start: np.ndarray) -> np.ndarray:
    """Return which steps lie outside the failures and the hours around them."""
    keep = np.ones(len(start), bool)
    for begin, end in FAILURES:
        before = start + np.timedelta64(STEP, "s") <= np.datetime64(begin) - MARGIN
        keep &= before | (start > np.datetime64(end) + MARGIN)
    return keep


def episode_starts(start: np.ndarray) -> np.ndarray:
    """Return the index of the first step of every episode.

    An episode of ``STEPS`` commands has one observation more, which is also the first of
    the next episode.
    """
    breaks = np.flatnonzero(np.diff(start) != np.timedelta64(STEP, "s")) + 1
    edges = np.concatenate([[0], breaks, [len(start)]])
    runs = zip(edges[:-1], edges[1:], strict=True)
    return np.concatenate([np.arange(a, b - STEPS, STEPS) for a, b in runs])


def main(csv: Path, out: Path) -> None:
    """Write ``train.npz``, ``val.npz`` and ``manifest.json``.

    Validation is the time after the second failure.
    """
    start, sensors, command = resample(*read_csv(csv))
    keep = healthy(start)
    start, sensors, command = start[keep], sensors[keep], command[keep]
    first = episode_starts(start)
    late = start[first] > np.datetime64(FAILURES[-1][1])
    splits = {"train": first[~late], "val": first[late]}
    for split, chosen in splits.items():
        if not len(chosen):
            raise ValueError(f"{csv} has no whole episode for {split}")
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for split, chosen in splits.items():
        steps = chosen[:, None] + np.arange(STEPS + 1)
        path = out / f"{split}.npz"
        np.savez(path, observations=sensors[steps], controls=command[steps[:, :-1], None])
        files[split] = {"size": path.stat().st_size, "sha256": file_sha256(path)}
        print(f"{split}: {len(chosen)} episodes of two hours")
    manifest = {
        "states": list(SENSORS),
        "controls": [COMMAND],
        "step_time": float(STEP),
        "time_unit": "s",
        "files": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
