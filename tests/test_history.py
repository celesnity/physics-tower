"""A longer history: same forecast starts, more past, padding in short episodes."""

from pathlib import Path

import numpy as np
import pytest
import torch

from examples.make_tiny_logs import main as make_tiny
from physics_tower.model import LpmConfig
from physics_tower.train import Source, make_batch, parse


def test_a_long_history_keeps_the_forecast_starts_and_pads_short_episodes(
    tmp_path: Path,
) -> None:
    """The windows forecast the same steps and see more before them."""
    make_tiny(tmp_path / "tiny")
    config = LpmConfig()
    source = Source(tmp_path / "tiny", "val", 1.0, config)
    source.states, source.controls = source.states[:, :361], source.controls[:, :360]
    base = ["--source", "x", "--out", "x", "--batch-size", "1", "--drop-series", "0",
            "--mask-share", "0"]  # fmt: skip
    short = parse(base)
    long = parse([*base, "--context", "512", "--least-history", "256"])
    for seed in range(8):
        a, b = (
            make_batch(
                [source], np.random.default_rng(seed), x, config, torch.device("cpu"), 8
            )
            for x in (short, long)
        )
        assert b["context"] == 512 and b["values"].shape[-1] == 608
        assert torch.equal(a["truth"][..., 256:], b["truth"][..., 512:])
        assert torch.equal(a["values"][..., :256], b["values"][..., 256:512])
        shown = b["seen"][b["valid"]][:, :512].sum(-1)
        assert 256 <= int(shown.min()) and int(shown.max()) <= 264  # the rest is padding
    with pytest.raises(SystemExit):
        parse([*base, "--least-history", "300"])
