"""Write a toy log folder (three sensors, one command) that the trainer can read.

Run ``python examples/make_tiny_logs.py data/tiny`` from the repository root.
"""

import json
import sys
from pathlib import Path

import numpy as np

from physics_tower.logs import file_sha256

STEPS = 720


def episodes(count: int, seed: int) -> dict[str, np.ndarray]:
    """Return toy episodes: pressure rises while the command is on, the rest follows."""
    rng = np.random.default_rng(seed)
    u = np.repeat(rng.integers(0, 2, (count, STEPS // 40)), 40, 1).astype(np.float32)
    x = np.zeros((count, STEPS + 1, 3), np.float32)
    x[:, 0] = [7.0, 40.0, 2.0]
    for t in range(STEPS):
        x[:, t + 1, 0] = x[:, t, 0] + 0.05 * (6 + 4 * u[:, t] - x[:, t, 0])
        x[:, t + 1, 1] = x[:, t, 1] + 0.01 * (35 + 15 * u[:, t] - x[:, t, 1])
        x[:, t + 1, 2] = 2 + 3 * u[:, t]
    noise = rng.normal(0, [0.05, 0.2, 0.1], x.shape).astype(np.float32)
    return {"observations": x + noise, "controls": u[..., None]}


def main(out: Path) -> None:
    """Write ``train.npz``, ``val.npz`` and ``manifest.json``."""
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    for split, count, seed in (("train", 8, 0), ("val", 2, 100)):
        path = out / f"{split}.npz"
        np.savez(path, **episodes(count, seed))
        files[split] = {"size": path.stat().st_size, "sha256": file_sha256(path)}
    manifest = {
        "states": ["Pressure", "Oil_temperature", "Motor_current"],
        "controls": ["Compressor_on"],
        "step_time": 10.0,
        "time_unit": "s",
        "files": files,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
