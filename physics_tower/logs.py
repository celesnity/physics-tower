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
import io
import json
import zipfile
from pathlib import Path

import numpy as np

MANIFEST = "manifest.json"
FIELDS = ("states", "controls", "step_time", "time_unit", "files")
ARRAYS = ("observations", "controls")
SECONDS = {"s": 1.0, "min": 60.0, "h": 3600.0}
MAPS = 55_000  # files kept as mappings: Linux allows a process 65,530, the rest is for libraries
mapped = 0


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


def on_disk(path: Path, names: tuple[str, ...]) -> list[np.ndarray]:
    """Return arrays of an uncompressed ``.npz`` that stay on disk until they are read.

    One mapping per file, and only for the first ``MAPS`` files; later ones are read into memory.
    """
    global mapped
    mapped += 1
    data = np.memmap(path, np.uint8, "r") if mapped <= MAPS else np.fromfile(path, np.uint8)
    out = []
    with zipfile.ZipFile(path) as z:
        for name in names:
            info = z.getinfo(f"{name}.npy")
            if info.compress_type != zipfile.ZIP_STORED:
                raise ValueError(f"{path}: {name} is compressed, it cannot stay on disk")
            at = info.header_offset  # the lengths of name and extra field stand in the file
            at += 30 + sum(int.from_bytes(data[at + k : at + k + 2], "little") for k in (26, 28))
            head = io.BytesIO(data[at : at + 4096].tobytes())
            read = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}  # fmt: skip
            shape, fortran, dtype = read[np.lib.format.read_magic(head)](head)
            if fortran:
                raise ValueError(f"{path}: {name} is stored by columns")
            out.append(np.ndarray(shape, dtype, data, at + head.tell()))
    return out


def read_episodes(folder: Path, split: str, stay: bool = False) -> dict:
    """Return the episodes of ``split`` after a size, SHA-256 and shape check.

    ``stay``: the arrays stay on disk and the SHA-256 is not checked (thousands of folders;
    check the list of sums of the whole collection instead).

    Keys: ``states`` ``(E, T + 1, S)``, ``controls`` ``(E, T, U)``, ``state_names``,
    ``control_names`` and ``step_seconds``.
    """
    manifest = read_manifest(folder)
    if split not in manifest["files"]:
        raise ValueError(f"{folder} has no split {split!r}")
    path, entry = Path(folder) / f"{split}.npz", manifest["files"][split]
    if not path.is_file():
        raise FileNotFoundError(f"{path} is in the manifest but not on disk")
    if path.stat().st_size != entry["size"] or (not stay and file_sha256(path) != entry["sha256"]):
        raise ValueError(f"{path} does not match the size or SHA-256 of the manifest")
    if stay:
        states, controls = on_disk(path, ARRAYS)
    else:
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
