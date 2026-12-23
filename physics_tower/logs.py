"""Read a folder of machine logs (numpy only).

Files:

* ``manifest.json``: ``states`` (sensor names), ``controls`` (command names),
  ``step_time`` with ``time_unit`` (``s``, ``min`` or ``h``), and ``files``: the
  ``size`` and ``sha256`` of each array file.
* ``train.npz`` and ``val.npz``: ``observations`` ``(E, T + 1, S)`` and ``controls``
  ``(E, T, U)`` for ``E`` episodes of ``T`` steps, ``S`` sensors and ``U`` commands.

``observations[t]`` is read before ``controls[t]`` acts. ``examples/make_tiny_logs.py``
writes a small folder of this form.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

MANIFEST = "manifest.json"
FIELDS = ("states", "controls", "step_time", "time_unit", "files")
ARRAYS = ("observations", "controls")
SECONDS = {"s": 1.0, "min": 60.0, "h": 3600.0}


def file_sha256(path: Path) -> str:
    """Return the SHA-256 of a file."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_manifest(folder: Path) -> dict:
    """Return the manifest of ``folder``, or say what is missing."""
    path = Path(folder) / MANIFEST
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found")
    manifest = json.loads(path.read_text())
    missing = [k for k in FIELDS if k not in manifest]
    if missing:
        raise ValueError(f"{path} has no keys {missing}")
    if manifest["time_unit"] not in SECONDS:
        raise ValueError(f"{path}: time_unit must be one of {sorted(SECONDS)}")
    return manifest


def read_episodes(folder: Path, split: str) -> dict:
    """Return the episodes of ``split`` after a size, SHA-256 and shape check.

    Keys: ``states`` ``(E, T + 1, S)``, ``controls`` ``(E, T, U)``, ``state_names``,
    ``control_names`` and ``step_seconds``.
    """
    manifest = read_manifest(folder)
    if split not in manifest["files"]:
        raise ValueError(f"{folder} has no split {split!r}")
    path, entry = Path(folder) / f"{split}.npz", manifest["files"][split]
    if not path.is_file():
        raise FileNotFoundError(f"{path} is in the manifest but not on disk")
    if path.stat().st_size != entry["size"] or file_sha256(path) != entry["sha256"]:
        raise ValueError(f"{path} does not match the size or SHA-256 of the manifest")
    with np.load(path, allow_pickle=False) as data:
        missing = [k for k in ARRAYS if k not in data]
        if missing:
            raise ValueError(f"{path} has no arrays {missing}")
        states, controls = (data[k] for k in ARRAYS)
    for name, array in (("states", states), ("controls", controls)):
        if array.shape[-1] != len(manifest[name]):
            raise ValueError(f"{path}: {name} has {array.shape[-1]} columns, "
                             f"the manifest names {len(manifest[name])}")  # fmt: skip
    return {
        "states": states,
        "controls": controls,
        "state_names": list(manifest["states"]),
        "control_names": list(manifest["controls"]),
        "step_seconds": float(manifest["step_time"]) * SECONDS[manifest["time_unit"]],
    }
