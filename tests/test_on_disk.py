"""Folders that stay on disk give the same batches as folders held in memory."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
from test_new_parts import CPU, KW, args, folder  # noqa: E402

from physics_tower.logs import read_episodes  # noqa: E402
from physics_tower.model import LpmConfig  # noqa: E402
from physics_tower.train import Source, make_batch  # noqa: E402


def test_the_same_episodes_and_batches(tmp_path: Path) -> None:
    f, c = folder(tmp_path), LpmConfig(**KW)
    a, b = read_episodes(f, "train"), read_episodes(f, "train", stay=True)
    for k in ("states", "controls"):
        assert np.array_equal(a[k], b[k], equal_nan=True) and not b[k].flags.owndata
    for more in ({}, {"pair_share": 1.0}, {"random_offset": 0.5}):
        x, y = (make_batch([Source(f, "train", 1.0, c, stay=s)], np.random.default_rng(3),
                           args(**more), c, CPU, 16) for s in (False, True))  # fmt: skip
        for k, v in x.items():
            assert torch.equal(v.nan_to_num(-7), y[k].nan_to_num(-7)) if torch.is_tensor(v) else v == y[k], k


def test_a_compressed_file_is_refused(tmp_path: Path) -> None:
    f = folder(tmp_path)
    z = dict(np.load(f / "train.npz"))
    size = (f / "train.npz").stat().st_size
    np.savez_compressed(f / "train.npz", **z)
    import json

    m = json.loads((f / "manifest.json").read_text())
    m["files"]["train"]["size"] = (f / "train.npz").stat().st_size
    (f / "manifest.json").write_text(json.dumps(m))
    assert size > 0
    with pytest.raises(ValueError, match="compressed"):
        read_episodes(f, "train", stay=True)
