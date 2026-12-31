"""A run that was cut off and goes on ends with the weights of a run that never stopped."""

from pathlib import Path

import pytest
import torch

from examples.make_tiny_logs import main as make_tiny
from physics_tower import checkpoint
from physics_tower import train as T

SMALL = ["--device", "cpu", "--steps", "7", "--warmup", "2", "--batch-size", "2", "--width", "32",
         "--heads", "2", "--blocks", "2", "--jepa-weight", "0", "--eval-batches", "1",
         "--eval-every", "3", "--save-every", "2"]  # fmt: skip


def cut_off(monkeypatch: pytest.MonkeyPatch, after: int) -> None:
    """Let the training step fail after that many steps, as a restart of the machine does."""
    real, calls = T.step_loss, []

    def step(*args: object, **kwargs: object) -> tuple:
        if torch.is_grad_enabled():
            calls.append(1)
            if len(calls) > after:
                raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr(T, "step_loss", step)


@pytest.mark.parametrize("extra", [[], ["--fitted", "300", "--command-hide-share", "0.5"]])
@pytest.mark.parametrize("after", [1, 5])
def test_a_run_goes_on_as_if_it_had_not_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, extra: list, after: int
) -> None:
    """Stopped before the first save it starts again, later it goes on from the last one."""
    make_tiny(tmp_path / "tiny")
    run = ["--source", f"{tmp_path / 'tiny'}@1", *SMALL, *extra]
    whole = T.main([*run, "--out", str(tmp_path / "a")])
    with monkeypatch.context() as m:
        cut_off(m, after)
        with pytest.raises(KeyboardInterrupt):
            T.main([*run, "--out", str(tmp_path / "b")])
    saved = (tmp_path / "b" / checkpoint.CHECKPOINT_FILE).exists()
    assert saved == (after >= 2)
    assert not (tmp_path / "b" / T.WEIGHTS_FILE).exists()
    again = T.main([*run, "--out", str(tmp_path / "b"), *(["--resume"] if saved else [])])
    a, b = (torch.load(tmp_path / k / T.WEIGHTS_FILE, weights_only=True) for k in "ab")
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    strip = lambda h: [{k: v for k, v in r.items() if k != "minutes"} for r in h]  # noqa: E731
    assert strip(whole["history"]) == strip(again["history"])
    assert again["resumed_at"] == ([4] if after >= 2 else [])
    assert (tmp_path / "b" / checkpoint.CHECKPOINT_FILE).exists()  # it stays


def test_a_saved_state_of_other_settings_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Going on with another learning rate would be another run under the same name."""
    make_tiny(tmp_path / "tiny")
    run = ["--source", f"{tmp_path / 'tiny'}@1", *SMALL, "--out", str(tmp_path / "b")]
    with monkeypatch.context() as m:
        cut_off(m, 5)
        with pytest.raises(KeyboardInterrupt):
            T.main(run)
    with pytest.raises(ValueError, match=r"lr: 0\.0005, now 0\.1"):
        T.main([*run, "--resume", "--lr", "0.1"])
