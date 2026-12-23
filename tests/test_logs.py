"""The toy folder trains end to end, and a damaged folder is refused."""

import json
from pathlib import Path

import numpy as np
import pytest

from examples.make_tiny_logs import main as make_tiny
from physics_tower.forecast import LpmForecaster
from physics_tower.logs import read_episodes
from physics_tower.train import main as train

SMALL = ["--device", "cpu", "--steps", "2", "--warmup", "1", "--batch-size", "2",
         "--width", "32", "--heads", "2", "--blocks", "2", "--predictor-blocks", "1",
         "--jepa-weight", "1.0", "--eval-batches", "1"]  # fmt: skip


def test_the_toy_folder_trains_and_the_saved_run_forecasts(tmp_path: Path) -> None:
    """Train two steps, load the run folder, and forecast the first sensor."""
    make_tiny(tmp_path / "tiny")
    meta = train(["--source", f"{tmp_path / 'tiny'}@1", "--out", str(tmp_path / "run"),
                  *SMALL])  # fmt: skip
    assert meta["complete"] and np.isfinite(meta["history"][-1]["train_loss"])
    window = {
        "step_seconds": 10,
        "horizon": 20,
        "series": [
            {"name": "Pressure", "role": "target", "values": [7.0, 7.1] * 32},
            {"name": "Compressor_on", "role": "control", "values": [1.0] * 64,
             "future": [0.0] * 20},
        ],
    }  # fmt: skip
    out = LpmForecaster.load(tmp_path / "run", device="cpu").many([window])[0]
    assert out.shape == (20, 3) and np.isfinite(out).all()


def test_a_changed_file_or_a_wrong_column_count_is_refused(tmp_path: Path) -> None:
    """The checksum and the channel names guard the arrays."""
    make_tiny(tmp_path)
    path = tmp_path / "manifest.json"
    good = json.loads(path.read_text())
    assert read_episodes(tmp_path, "val")["states"].shape == (2, 721, 3)
    path.write_text(json.dumps({**good, "states": ["Pressure"]}))
    with pytest.raises(ValueError, match="columns"):
        read_episodes(tmp_path, "val")
    path.write_text(json.dumps(good))
    with (tmp_path / "val.npz").open("ab") as handle:
        handle.write(b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        read_episodes(tmp_path, "val")
