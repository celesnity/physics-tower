"""A stopped run goes on as if it had never stopped, and never mixes with another."""

from collections.abc import Callable
from pathlib import Path

import pytest
import torch

from examples.make_tiny_logs import main as make_logs
from physics_tower import checkpoint, train

# every random draw of the trainer is in use: dropped series, masks and SIGReg directions
SMALL = """--device cpu --steps 12 --warmup 3 --eval-every 4 --eval-batches 1
--batch-size 4 --context 32 --horizon 16 --width 16 --heads 2 --blocks 2
--predictor-blocks 1 --jepa-weight 1 --reference-scale-share 0.5
--channel-mask-share 0.25""".split()


@pytest.fixture
def data(tmp_path: Path) -> Path:
    """Write the toy machine."""
    make_logs(tmp_path / "data")
    return tmp_path / "data"


@pytest.fixture
def steps(monkeypatch: pytest.MonkeyPatch) -> Callable:
    """Return a switch: gradients to spoil and the step at which the run is killed."""
    real = train.guarded_step

    def switch(spoil: tuple[int, ...] = (), kill: int | None = None) -> None:
        seen = iter(range(10**6))

        def step(model: torch.nn.Module, opt: torch.optim.Optimizer) -> bool:
            now = next(seen)
            if now == kill:
                raise KeyboardInterrupt
            if now in spoil:
                next(model.parameters()).grad.fill_(torch.nan)
            return real(model, opt)

        monkeypatch.setattr(train, "guarded_step", step)

    return switch


def run(data: Path, out: Path, *extra: str) -> dict:
    """Train on the toy machine."""
    return train.main(["--source", f"{data}@1", "--out", str(out), *SMALL, *extra])


def killed(steps: Callable, data: Path, out: Path) -> None:
    """Leave a run that was killed in its seventh step, two after its checkpoint."""
    steps(spoil=(1,), kill=6)
    with pytest.raises(KeyboardInterrupt):
        run(data, out)
    steps()


def test_a_resumed_run_equals_one_that_never_stopped(
    data: Path, tmp_path: Path, steps: Callable
) -> None:
    """The weights are the same to the last bit, and so is the history."""
    steps(spoil=(1,))
    whole = run(data, tmp_path / "whole")
    killed(steps, data, tmp_path / "cut")
    assert not (tmp_path / "cut" / "weights.pt").exists()
    cut = run(data, tmp_path / "cut", "--resume")
    a, b = (torch.load(tmp_path / n / "weights.pt") for n in ("whole", "cut"))
    assert all(torch.equal(a[k], b[k]) for k in a)
    for row in whole["history"] + cut["history"]:
        del row["minutes"]
    assert [row["step"] for row in cut["history"]] == [4, 8, 12]
    assert cut["history"] == whole["history"]
    assert cut["history"][-1]["steps_left_out"] == 1


def test_the_minutes_of_the_first_part_count(
    data: Path, tmp_path: Path, steps: Callable
) -> None:
    """The clock goes on from the checkpoint."""
    killed(steps, data, tmp_path / "run")
    path = tmp_path / "run" / checkpoint.CHECKPOINT_FILE
    state = torch.load(path)
    state["progress"]["seconds"] += 3600
    torch.save(state, path)
    history = run(data, tmp_path / "run", "--resume")["history"]
    assert history[0]["minutes"] < 60 <= history[1]["minutes"]


def test_other_settings_are_refused(data: Path, tmp_path: Path, steps: Callable) -> None:
    """The message names the setting and both values."""
    killed(steps, data, tmp_path / "run")
    with pytest.raises(ValueError, match=r"lr: 0\.0005, now 0\.1"):
        run(data, tmp_path / "run", "--resume", "--lr", "0.1")


def test_other_data_in_the_same_folder_is_refused(
    data: Path, tmp_path: Path, steps: Callable
) -> None:
    """The manifest holds the checksums of the data."""
    killed(steps, data, tmp_path / "run")
    manifest = data / "manifest.json"
    manifest.write_text(manifest.read_text().replace("Pressure", "Flow"))
    with pytest.raises(ValueError, match=f"manifest of {data}: ") as error:
        run(data, tmp_path / "run", "--resume")
    assert len(str(error.value)) < 400  # names the source, not all it holds


def test_a_moved_run_folder_can_go_on(
    data: Path, tmp_path: Path, steps: Callable
) -> None:
    """The place of the run folder is not a setting of the run."""
    killed(steps, data, tmp_path / "run")
    (tmp_path / "run").rename(tmp_path / "moved")
    assert run(data, tmp_path / "moved", "--resume")["complete"]


def test_a_stopped_run_is_not_overwritten(
    data: Path, tmp_path: Path, steps: Callable
) -> None:
    """Whoever forgets ``--resume`` keeps the checkpoint; a finished run may be redone."""
    killed(steps, data, tmp_path / "run")
    with pytest.raises(FileExistsError, match="--resume"):
        run(data, tmp_path / "run")
    run(data, tmp_path / "run", "--resume")
    assert len(run(data, tmp_path / "run")["history"]) == 3
    assert len(run(data, tmp_path / "run", "--steps", "16")["history"]) == 4


def test_a_run_stopped_before_its_last_files_is_unfinished(
    data: Path, tmp_path: Path
) -> None:
    """All steps are done, but the results are not on disk: ``--resume`` writes them."""
    whole = run(data, tmp_path / "run")
    (tmp_path / "run" / "lpm.json").unlink()
    (tmp_path / "run" / "weights.pt").unlink()
    with pytest.raises(FileExistsError, match="--resume"):
        run(data, tmp_path / "run")
    assert run(data, tmp_path / "run", "--resume")["history"] == whole["history"]
    assert (tmp_path / "run" / "weights.pt").exists()


def test_nothing_to_resume_is_an_error(data: Path, tmp_path: Path) -> None:
    """A wrong folder does not start a new run in silence."""
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        run(data, tmp_path / "run", "--resume")


def test_a_write_that_breaks_off_keeps_the_last_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The new file takes the place of the old one only when it is whole."""
    path = tmp_path / checkpoint.CHECKPOINT_FILE
    checkpoint.write(path, {"step": 1})

    def broken(_: dict, handle: object) -> None:
        handle.write(b"half")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", broken)
    with pytest.raises(OSError, match="disk full"):
        checkpoint.write(path, {"step": 2})
    assert torch.load(path) == {"step": 1}


def test_a_run_without_good_gradients_stops(
    data: Path, tmp_path: Path, steps: Callable, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Three in a row are too many here; three with a good one between are not."""
    monkeypatch.setattr(train, "MAX_LEFT_OUT", 3)
    steps(spoil=(1, 2, 4, 5))
    assert run(data, tmp_path / "good")["complete"]
    steps(spoil=(3, 4, 5))
    with pytest.raises(RuntimeError, match="3 steps in a row"):
        run(data, tmp_path / "bad")
    assert not (tmp_path / "bad" / "weights.pt").exists()
    assert not (tmp_path / "bad" / "lpm.json").exists()
