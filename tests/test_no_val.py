"""A set whose recordings are all of one run has nothing to check on; it still trains."""

import json
from pathlib import Path

import pytest

from examples.make_tiny_logs import main as make_tiny
from physics_tower import train as T
from physics_tower.model import LpmConfig


def test_a_set_without_val_is_left_out_of_the_check_and_named(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    """The set with a val stays, the other is printed; a set without train still stops the run."""
    for name in ("with", "without"):
        make_tiny(tmp_path / name)
    path = tmp_path / "without/manifest.json"
    manifest = json.loads(path.read_text())
    del manifest["files"]["val"]
    path.write_text(json.dumps(manifest))
    pairs = [(tmp_path / "with", 1.0), (tmp_path / "without", 2.0)]
    val = T.to_check(pairs, LpmConfig())
    assert [s.path.name for s in val] == ["with"]
    assert "without" in capsys.readouterr().out
    assert len(T.Source(tmp_path / "without", "train", 1.0, LpmConfig()).states)
    del manifest["files"]["train"]
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="no split"):
        T.Source(tmp_path / "without", "train", 1.0, LpmConfig())
