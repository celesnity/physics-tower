"""The split tower gives a forecast without the future command and one with it."""

from pathlib import Path

import numpy as np
import pytest
import torch

from examples.make_tiny_logs import main as make_tiny
from physics_tower.forecast import collate, load_lpm, window_arrays
from physics_tower.model import Lpm, LpmConfig
from physics_tower.train import Source, block_mask, free_weight, make_batch, parse
from physics_tower.train import main as train

SMALL = ["--device", "cpu", "--steps", "3", "--warmup", "1", "--batch-size", "2", "--width",
         "32", "--heads", "2", "--blocks", "4", "--split", "2", "--eval-batches", "1"]  # fmt: skip


def tower(film: bool) -> Lpm:
    """Return a small split tower with random weights; ``film``: also in the command path."""
    torch.manual_seed(0)
    model = Lpm(LpmConfig(width=32, heads=2, head_dim=16, ffn=64, blocks=4, split=2)).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if film or "film" not in name:
                p.add_(0.1 * torch.randn_like(p))
    return model


def window(model: Lpm, future: list[float] | None) -> dict:
    """Return the batch of one window with a sensor, a second sensor and a command."""
    t = np.arange(64)
    command = {"name": "Motor_cmd", "role": "control", "values": (t // 16 % 2).astype(float)}
    if future is not None:
        command["future"] = future
    series = [
        {"name": "Pressure", "role": "target", "values": np.sin(t / 5) + 7},
        {"name": "Current", "role": "observed", "values": np.cos(t / 5)},
        command,
    ]
    item = window_arrays({"series": series, "horizon": 32}, model.config)
    batch = collate([item], 10.0, torch.device("cpu"))
    batch["n_future"] = 2
    return batch


@torch.no_grad()
def test_both_answers_are_equal_before_training() -> None:
    """The command path starts at zero."""
    model = tower(film=False)
    out = model(window(model, [1.0] * 32))
    assert float(out["zq"].abs().max()) > 0.0
    assert torch.equal(out["zq"], out["free"]["zq"])


@torch.no_grad()
def test_the_free_answer_never_sees_the_future_command() -> None:
    """Another command changes only the answer with command."""
    model = tower(film=True)
    on, off, none = (model(window(model, f)) for f in ([1.0] * 32, [0.0] * 32, None))
    assert torch.equal(on["free"]["zq"], off["free"]["zq"])
    assert torch.equal(on["free"]["zq"], none["zq"])  # hidden: the free answer
    assert not torch.allclose(on["zq"][:, :2, 64:], off["zq"][:, :2, 64:])


@torch.no_grad()
def test_a_plan_without_a_value_is_not_an_unknown_plan() -> None:
    """A missing value in the plan means automatic control; no plan gives the free answer."""
    model = tower(film=True)
    auto, none = (model(window(model, f)) for f in ([np.nan] * 32, None))
    assert torch.equal(auto["free"]["zq"], none["zq"])
    assert not torch.allclose(auto["zq"][:, :2, 64:], none["zq"][:, :2, 64:])


def test_a_split_tower_trains_and_loads(tmp_path: Path) -> None:
    """Both losses fall into the weights, and options that contradict the split are refused."""
    make_tiny(tmp_path / "tiny")
    base = ["--source", f"{tmp_path / 'tiny'}@1", *SMALL, "--out", str(tmp_path / "run")]
    meta = train([*base, "--free-weight", "0.4", "--mask-blocks"])
    assert np.isfinite(meta["history"][-1]["val"]["tiny"]["free_loss"])
    model = load_lpm(tmp_path / "run")
    assert model.config.split == 2
    assert any(float(p.abs().max()) > 0 for n, p in model.named_parameters() if "film" in n)
    for wrong in (["--command-hide-share", "0.5"], ["--jepa-weight", "1"], ["--split", "3"]):
        with pytest.raises(SystemExit):
            parse([*base, *wrong])


def test_the_free_loss_also_scores_the_commands(tmp_path: Path) -> None:
    """Only the free answer has to forecast the commands."""
    make_tiny(tmp_path / "tiny")
    args = parse(["--source", "x", *SMALL, "--out", "x"])
    config = LpmConfig()
    source = Source(tmp_path / "tiny", "val", 1.0, config)
    b = make_batch([source], np.random.default_rng(1), args, config, torch.device("cpu"), 8)
    known = (b["role"] == 1) & b["valid"]
    assert known.any() and not b["loss_where"][known].any()
    assert b["free_where"][known][:, args.context :].all()
    assert not b["free_where"][known][:, : args.context].any()
    assert torch.equal(b["free_where"][~known], b["loss_where"][~known])


def test_the_weight_of_the_free_answer_rises_and_the_mask_is_one_block() -> None:
    """Zero at the start, full from 37 % of the steps; the hidden share stays near 0.15."""
    args = parse(["--source", "x", "--out", "x", "--steps", "1000", "--split", "6",
                  "--free-weight", "0.4"])  # fmt: skip
    assert free_weight(0, args) == 0.0
    assert free_weight(185, args) == pytest.approx(0.2)
    assert free_weight(370, args) == free_weight(999, args) == pytest.approx(0.4)
    rng = np.random.default_rng(0)
    masks = np.stack([block_mask(rng, 16, 0.15) for _ in range(4000)])
    assert masks.mean() == pytest.approx(0.15, abs=0.01)
    starts = np.diff(masks.astype(int), axis=1, prepend=0) == 1
    assert starts.sum(1).max() == 1 and masks.sum(1).max() > 6
