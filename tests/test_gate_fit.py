"""The fit weighs folders as described, learns the better answer, and saves a gate."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from examples.make_tiny_logs import main as make_tiny
from physics_tower.forecast import CONFIG_FILE, WEIGHTS_FILE
from physics_tower.gate import AHEAD, ANSWERS, BLOCKS, PAST, GatedForecaster
from physics_tower.gate_fit import (
    Folder,
    Table,
    draw_windows,
    errors,
    fit,
    fit_gate,
    main,
    read_source,
)
from physics_tower.model import Lpm, LpmConfig


def inputs(
    seed: int, windows: int = 8, sensors: int = 3, best: int | None = None
) -> dict:
    """Return random inputs of the gate; ``best``: this answer is the truth."""
    rng = np.random.default_rng(seed)
    answers = rng.normal(size=(windows, sensors, 5, AHEAD)).astype(np.float32)
    truth = rng.normal(size=(windows, sensors, AHEAD)).astype(np.float32)
    usable = rng.random((windows, sensors)) < 0.8
    usable[0] = False
    sight = rng.normal(size=(windows, sensors, BLOCKS, 32)).astype(np.float32)
    return {"answers": answers, "sight": sight, "usable": usable,
            "truth": truth if best is None else answers[:, :, best]}  # fmt: skip


def test_the_ratio_is_a_mean_over_windows_of_a_mean_over_sensors() -> None:
    """Checked against a plain loop."""
    folders = [Folder(inputs(0, 5), "a"), Folder(inputs(1, 7), "b")]
    table = Table(folders)
    got = table.ratio(errors(table.answers[:, 1], table.truth))

    def plain(p: dict, forecast: np.ndarray) -> float:
        miss = np.minimum(np.abs(forecast - p["truth"]), 20).mean(-1)
        return float(np.mean([m[u].mean() for m, u in zip(miss, p["usable"], strict=True)
                              if u.any()]))  # fmt: skip

    for ratio, f in zip(got, folders, strict=True):
        p = f.inputs
        want = plain(p, p["answers"][:, :, 1]) / plain(p, 0 * p["truth"])
        assert np.isclose(float(ratio), want, rtol=1e-4)


def test_a_family_of_two_counts_less_than_two_families() -> None:
    """Weight over the root of the family's size."""
    kinds = (("well", 1.0), ("well", 1.0), ("lathe", 0.5))
    table = Table([Folder(inputs(i), f, w) for i, (f, w) in enumerate(kinds)])
    assert torch.allclose(table.weight, torch.tensor([2**-0.5, 2**-0.5, 0.5]))


def test_a_source_names_folder_weight_and_family() -> None:
    """Weight 1 and the folder name when they are not given."""
    assert read_source("data/a") == (Path("data/a"), 1.0, "a")
    assert read_source("data/a@0.5") == (Path("data/a"), 0.5, "a")
    assert read_source("data/a@2@pump") == (Path("data/a"), 2.0, "pump")


def test_windows_hold_sensors_first_and_some_a_short_past(tmp_path: Path) -> None:
    """The toy folder gives full windows; a hidden start is hidden for all series."""
    make_tiny(tmp_path)
    w = draw_windows(tmp_path, "train", 40, np.random.default_rng(0))
    x = w["x"]
    assert x.shape == (40, 4, PAST + AHEAD) and w["sensors"] == 3
    assert set(np.unique(x[:, 3][np.isfinite(x[:, 3])])) == {0.0, 1.0}
    hidden = np.isnan(x[:, 0, 0])
    assert 0 < hidden.sum() < 40
    assert np.isnan(x[hidden][:, :, 0]).all()
    assert np.isfinite(x[:, :, PAST - 48 :]).all()


def test_the_gate_learns_which_answer_is_right() -> None:
    """The truth is the cycle everywhere: a new family is answered with the cycle."""
    cycle = ANSWERS.index("cycle")
    state = fit_gate([Folder(inputs(i, best=cycle), f"kind{i}") for i in range(4)])
    assert state["left_out"] < 0.5 * state["tower"]
    assert len(state["nets"]) == 5


def test_one_family_cannot_be_left_out() -> None:
    """The setting is picked on other families, so there must be some."""
    with pytest.raises(ValueError, match="two families"):
        fit_gate([Folder(inputs(0), "a"), Folder(inputs(1), "a")])


def test_folders_that_cannot_be_judged_are_refused_before_the_fit() -> None:
    """Without movement or weight the score is no number, so no gate is saved."""
    still = [Folder(inputs(i) | {"truth": np.zeros((8, 3, AHEAD), np.float32)}, f"k{i}")
             for i in range(2)]  # fmt: skip
    unweighted = [Folder(inputs(i), f"k{i}", 0.0) for i in range(2)]
    unusable = [Folder(inputs(i) | {"usable": np.zeros((8, 3), bool)}, f"k{i}")
                for i in range(2)]  # fmt: skip
    for folders in (still, unweighted, unusable):
        with pytest.raises(ValueError, match="no folder"):
            fit_gate(folders)
        with pytest.raises(ValueError, match="no folder"):
            Table(folders).score(torch.ones(2))


def test_a_fit_without_a_single_row_is_refused() -> None:
    """One family has no usable sensor: nothing is left when the other is held out."""
    empty = Folder(inputs(0) | {"usable": np.zeros((8, 3), bool)}, "a")
    with pytest.raises(ValueError, match="no usable sensor"):
        fit(
            Table([empty, Folder(inputs(1), "b")]),
            torch.tensor([True, False]),
            "line",
            1,
            0,
        )


def test_the_command_writes_a_gate_that_forecasts(tmp_path: Path) -> None:
    """From two log folders and a run folder to gated quantiles."""
    config = LpmConfig(width=32, heads=2, head_dim=16, ffn=64, blocks=2)
    run = tmp_path / "run"
    run.mkdir()
    torch.save(Lpm(config).state_dict(), run / WEIGHTS_FILE)
    (run / CONFIG_FILE).write_text(json.dumps({"config": config.to_dict()}))
    for name in ("a", "b"):
        make_tiny(tmp_path / name)
    sources = [a for n in ("a", "b") for a in ("--source", str(tmp_path / n))]
    out = tmp_path / "gate.pt"
    main(["--run", str(run), *sources, "--windows", "8", "--out", str(out)])
    model = GatedForecaster.load(run, out, device="cpu")
    w = draw_windows(tmp_path / "a", "val", 2, np.random.default_rng(0))
    q, _ = model.forecast(w["x"], w["sensors"], w["names"], w["step_seconds"])
    assert q.shape == (2, 3, AHEAD, 9) and np.isfinite(q).all()


def test_a_left_out_family_needs_others_that_can_be_judged() -> None:
    """A fold that would train on nothing is refused; one spare folder more is enough."""
    good, other = Folder(inputs(0), "a"), Folder(inputs(1), "b")
    unweighted = Folder(inputs(2), "c", 0.0)
    still = Folder(inputs(3) | {"truth": np.zeros((8, 3, AHEAD), np.float32)}, "c")
    for useless in (unweighted, still):
        table = Table([good, useless])
        table.judged()  # the folders together can be judged, the fold cannot
        with pytest.raises(ValueError, match="no folder to fit on"):
            fit(table, torch.tensor([False, True]), "line", 1, 0)
        with pytest.raises(ValueError, match="no folder to fit on"):
            fit_gate([good, useless])
        fit(
            Table([good, other, useless]), torch.tensor([False, True, True]), "line", 1, 0
        )
