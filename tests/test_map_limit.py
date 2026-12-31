"""A process may hold 65,530 mappings; a run that read 72,000 folders died of it."""
import numpy as np

from physics_tower import logs


def test_files_beyond_the_limit_are_read_not_mapped(tmp_path, monkeypatch):
    paths = []
    for i in range(3):
        paths.append(tmp_path / f"{i}.npz")
        np.savez(paths[-1], observations=np.full((2, 5, 3), i, np.float32), controls=np.arange(8, dtype=np.float32).reshape(2, 4, 1) + i)
    monkeypatch.setattr(logs, "MAPS", 2)
    monkeypatch.setattr(logs, "mapped", 0)
    got = [logs.on_disk(p, logs.ARRAYS) for p in paths]
    assert [isinstance(s.base, np.memmap) for s, _ in got] == [True, True, False]
    for p, (s, c) in zip(paths, got):
        with np.load(p) as z:
            assert np.array_equal(s, z["observations"]) and np.array_equal(c, z["controls"])
