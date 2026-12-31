"""The toy folder trains end to end, and a damaged folder is refused."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from examples.make_tiny_logs import main as make_tiny
from physics_tower.forecast import LpmForecaster, load_lpm
from physics_tower.logs import read_episodes
from physics_tower.train import Source, hold_loss, make_batch, parse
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


def test_training_can_start_from_a_finished_run(tmp_path: Path) -> None:
    """The first step starts at the saved weights; another size is refused."""
    make_tiny(tmp_path / "tiny")
    base = ["--source", f"{tmp_path / 'tiny'}@1", *SMALL]
    train([*base, "--out", str(tmp_path / "a")])
    again = [*base, "--start-from", str(tmp_path / "a"), "--seed", "7"]
    train([*again, "--out", str(tmp_path / "b"), "--lr", "0"])
    old, new = (torch.load(tmp_path / d / "weights.pt", weights_only=True) for d in "ab")
    assert all(torch.equal(old[k], new[k]) for k in old)
    with pytest.raises(RuntimeError, match="do not fit"):
        train([*again, "--out", str(tmp_path / "c"), "--blocks", "4"])
    with pytest.raises(SystemExit):  # the start fills the name table
        parse([*again, "--out", str(tmp_path / "d"), "--zero-names"])


def test_training_can_hold_the_answers_of_the_run_it_starts_from(tmp_path: Path) -> None:
    """The hold works on known sources only and keeps the new tower near the old one."""
    make_tiny(tmp_path / "tiny")
    base = ["--source", f"{tmp_path / 'tiny'}@1", *SMALL]
    train([*base, "--out", str(tmp_path / "a")])
    again = [*base, "--start-from", str(tmp_path / "a"), "--seed", "7", "--steps", "30"]
    train([*again, "--out", str(tmp_path / "free")])
    train([*again, "--out", str(tmp_path / "held"), "--hold-weight", "100"])
    (tmp_path / "tiny").rename(tmp_path / "other")  # a source the old run never saw
    again[1] = f"{tmp_path / 'other'}@1"
    train([*again, "--out", str(tmp_path / "new"), "--hold-weight", "100"])
    args = parse([*again, "--out", "x", "--command-hide-share", "1"])
    tower = {k: load_lpm(tmp_path / k).eval() for k in ("a", "free", "held", "new")}
    source = Source(tmp_path / "other", "val", 1.0, tower["a"].config)
    draw = lambda a: make_batch(  # noqa: E731
        [source], np.random.default_rng(3), a, tower["a"].config, torch.device("cpu"), 16
    )
    assert not draw(args)["plain"].any()  # every window hides a command
    args.command_hide_share = 0.0
    batch = draw(args)
    assert batch["plain"].all()
    with torch.no_grad():
        q = {k: m(batch)["zq"] for k, m in tower.items()}
        assert float(hold_loss(q["a"], q["a"], batch)) == 0.0
        far = {k: float(hold_loss(q[k], q["a"], batch)) for k in ("free", "held", "new")}
    assert far["held"] < 0.5 * far["free"]
    assert far["new"] == far["free"]  # not held on a source without old answers
    with pytest.raises(SystemExit):
        parse([*base, "--out", "x", "--hold-weight", "1"])
