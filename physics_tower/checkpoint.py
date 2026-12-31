"""Save an unfinished training run and go on with it later.

A run folder holds one checkpoint, the newest. It has everything the next step depends
on: the weights, the optimizer, the state of both random generators and the progress of
the run. On the same machine and device, a run that goes on from it therefore draws the
windows it would have drawn. ``run`` describes the run itself; a checkpoint of another
run is refused.
"""

import os
from pathlib import Path

import numpy as np
import torch

CHECKPOINT_FILE = "checkpoint.pt"


def write(path: Path, state: dict) -> None:
    """Write ``state`` whole or not at all: a break leaves the old file in place."""
    part = path.with_name(path.name + ".part")
    with part.open("wb") as handle:
        torch.save(state, handle)
        handle.flush()
        os.fsync(handle.fileno())
    part.replace(path)


def read(path: Path) -> dict:
    """Return the state in ``path``, on the CPU."""
    if not path.is_file():
        raise FileNotFoundError(f"no checkpoint to resume: {path} not found")
    return torch.load(path, map_location="cpu", weights_only=True)


def save(
    path: Path,
    run: dict,
    progress: dict,
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    rng: np.random.Generator,
) -> None:
    """Write the checkpoint of a run after a whole number of steps."""
    device = next(model.parameters()).device
    state = {
        "run": run,
        "progress": progress,
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "numpy": rng.bit_generator.state,
        "torch": torch.get_rng_state(),
    }
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    write(path, state)


def resume(
    path: Path,
    run: dict,
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    rng: np.random.Generator,
) -> dict:
    """Put model, optimizer and random generators back; return the progress."""
    state = read(path)
    was = state["run"]
    other = [
        f"{k}: {was.get(k)}, now {run.get(k)}"
        for k in sorted(was.keys() | run.keys())
        if was.get(k) != run.get(k)
    ]
    if other:
        raise ValueError(f"{path} is of another run ({'; '.join(other)})")
    model.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    rng.bit_generator.state = state["numpy"]
    torch.set_rng_state(state["torch"])
    if "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"], next(model.parameters()).device)
    return state["progress"]
