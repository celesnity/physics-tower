"""The honest entrance, the causal future, untold commands and the random past."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from physics_tower.forecast import collate, window_arrays
from physics_tower.model import KNOWN, Lpm, LpmConfig, series_scale
from physics_tower.train import Source, make_batch
from physics_tower.train import main as train

sys.path.insert(0, str(Path(__file__).parent))
from test_new_parts import CPU, KW, args, folder, tower  # noqa: E402

FREE = {"scale_rule": "free"}


def ask(model: Lpm, past: np.ndarray, plan: np.ndarray | None, before: np.ndarray, **command: object) -> np.ndarray:
    """Forecast 32 steps of one sensor and one command from 64 steps of past."""
    c = {"name": "Pump_cmd", "role": "control", "values": before} | command
    if plan is not None:
        c["future"] = plan
    raw = {"series": [{"name": "Level", "role": "target", "values": past}, c], "horizon": 32}
    b = collate([window_arrays(raw, model.config)], 10.0, CPU)
    b["n_future"] = 2
    with torch.no_grad():
        return model(b)["q"][0, 0, 64:].double().numpy()


@pytest.mark.parametrize("factor", [1e-6, 1e-3, 10.0, 1e5])
def test_other_units_change_nothing(factor: float) -> None:
    """Forecast in other units, turned back, is the same forecast."""
    model, r = tower(**FREE), np.random.default_rng(0)
    x, u, p = 7 + np.cumsum(r.normal(size=64)) * 0.1, np.ones(64), np.zeros(32)
    a, b = ask(model, x, p, u, range=(0, 1)), ask(model, x * factor, p, u, range=(0, 1)) / factor
    assert np.allclose(a, b, rtol=1e-3, atol=1e-3 * x.std())
    old = tower()
    assert not np.allclose(ask(old, x, p, u), ask(old, x * 1e-6, p, u) / 1e-6, rtol=1e-1, atol=x.std())


def test_the_size_of_a_plan_is_seen_after_a_still_past() -> None:
    """30 % and 100 % differ although the command never moved; in the old tower they do not."""
    x, u = 7 + np.sin(np.arange(64) / 5), np.zeros(64)
    new, old = tower(**FREE), tower()
    a, b = (ask(new, x, np.full(32, p), u, range=(0, 100)) for p in (30.0, 100.0))
    assert np.abs(a - b).max() > 1e-2
    a, b = (ask(old, x, np.full(32, p), u) for p in (30.0, 100.0))
    assert np.abs(a - b).max() == 0


def test_a_still_sensor_and_a_zero_sensor_have_a_scale() -> None:
    """No floor, but never zero or infinite."""
    v = torch.stack([torch.full((64,), 7.0), torch.zeros(64), 1e-7 * torch.randn(64)])[None]
    loc, scale = series_scale(v, torch.ones_like(v, dtype=torch.bool), 64, "free")
    assert torch.allclose(scale[0, :2], torch.tensor([0.07, 1.0])) and 0 < scale[0, 2] < 1e-6


@torch.no_grad()
@pytest.mark.parametrize("extra", [{}, {"split": 2}])
def test_a_later_command_moves_no_earlier_step(extra: dict) -> None:
    """Causal: only the patch of the change and later ones move. Not causal: earlier ones too."""
    x, u, p, q = np.sin(np.arange(64) / 5), np.zeros(64), np.zeros(32), np.zeros(32)
    q[16:] = 1
    for causal in (True, False):
        m = tower(causal=causal, **FREE, **extra)
        a, b = (ask(m, x, w, u, range=(0, 1)) for w in (p, q))
        assert np.abs(a - b)[16:].max() > 1e-3
        assert (np.abs(a - b)[:16].max() == 0) == causal


def test_an_untold_command_has_its_own_role_and_leaks_nothing(tmp_path: Path) -> None:
    """The future of a hidden command stands only in the loss."""
    config = LpmConfig(**KW, **FREE, untold=True, causal=True)
    src = Source(folder(tmp_path), "train", 1.0, config)
    b = make_batch([src], np.random.default_rng(1), args(command_hide_share=1.0), config, CPU, 16)
    c = b["valid"][:, -1] if b["valid"].shape[1] == 3 else None
    rows = torch.nonzero((b["role"] == KNOWN) & b["valid"])
    assert len(rows) and not any(bool(b["told"][i, j]) for i, j in rows.tolist())
    assert not any(bool(b["seen"][i, j, 64:].any()) for i, j in rows.tolist())
    assert any(bool(b["loss_where"][i, j, 64:].any()) for i, j in rows.tolist())
    model = tower(**FREE, untold=True)
    x, u = np.sin(np.arange(64) / 5), np.zeros(64)
    told, untold = ask(model, x, np.zeros(32), u, range=(0, 1)), ask(model, x, None, u, range=(0, 1))
    assert np.abs(told - untold).max() > 1e-3
    assert c is not None


def test_training_and_forecasting_scale_a_command_alike(tmp_path: Path) -> None:
    """The range over all episodes, for told and hidden commands, whatever the window shows."""
    config = LpmConfig(**KW, **FREE)
    src = Source(folder(tmp_path), "train", 1.0, config)
    b = make_batch([src], np.random.default_rng(1), args(command_hide_share=0.5), config, CPU, 16)
    last = b["valid"].sum(1) - 1
    i = torch.arange(16)
    cmd = b["role"][i, last] == KNOWN
    assert cmd.any()
    assert torch.allclose(b["loc"][i, last][cmd], torch.tensor(0.5))
    assert torch.allclose(b["scale"][i, last][cmd], torch.tensor(0.5))
    raw = {"series": [{"name": "a", "role": "target", "values": np.arange(64.0)},
                      {"name": "u", "role": "control", "values": np.zeros(64), "future": np.zeros(32), "range": (0, 1)}],
           "horizon": 32}  # fmt: skip
    w = window_arrays(raw, config)
    assert w["loc"][1] == 0.5 and w["scale"][1] == 0.5


def test_the_past_has_every_length(tmp_path: Path) -> None:
    """Between 16 and 64 steps are visible, in whole patches, and nothing hidden is scored."""
    config = LpmConfig(**KW, **FREE)
    src = Source(folder(tmp_path), "train", 1.0, config)
    a = args(random_past=16, mask_share=0.0, channel_mask_share=0.0, drop_series=0.0, batch_size=64)
    b = make_batch([src], np.random.default_rng(1), a, config, CPU, 16)
    n = b["seen"][:, 0, :64].sum(1)
    assert set(n.tolist()) == {16, 32, 48, 64}
    a = args(random_past=16, mask_share=0.5, channel_mask_share=0.0, drop_series=0.0, batch_size=64)
    b = make_batch([src], np.random.default_rng(1), a, config, CPU, 16)
    first = b["seen"][:, 2].long().argmax(-1)  # the command is never masked
    older = torch.arange(96)[None] < first[:, None]
    assert older.any() and not (b["loss_where"] & older[:, None]).any()


def test_another_zero_point_moves_level_and_reference_together(tmp_path: Path) -> None:
    """Only on made-up machines; what is scored in spreads stays the same."""
    config = LpmConfig(**KW, **FREE)
    src = Source(folder(tmp_path), "train", 1.0, config)
    draw = lambda x: make_batch([src], np.random.default_rng(3), args(random_offset=x, reference_scale_share=1.0,  # noqa: E731
        drop_series=0.0, mask_share=0.0, channel_mask_share=0.0), config, CPU, 16)  # fmt: skip
    assert torch.equal(draw(1.0)["values"][:, 0], draw(1.0)["values"][:, 0])
    real = draw(1.0)
    src.name = "driven-tank"
    made = draw(1.0)
    assert real["values"][:, 0].abs().max() < 20 < made["values"][:, 0].abs().max()
    z = (made["values"][:, 0] - made["loc"][:, :1]) / made["scale"][:, :1]
    assert z.abs().max() < 20 and float(z.mean().abs()) < 3


def test_everything_new_trains_and_loads(tmp_path: Path) -> None:
    """Three steps of a tiny tower with all new options."""
    out = tmp_path / "run"
    meta = train(["--source", str(folder(tmp_path)), "--out", str(out), "--device", "cpu", "--steps", "3",
                  "--warmup", "1", "--batch-size", "4", "--width", "32", "--heads", "2", "--blocks", "4",
                  "--scale-rule", "free", "--causal", "--untold", "--command-hide-share", "0.5", "--random-past", "16", "--random-offset", "0.5",
                  "--reference-scale-share", "0.5", "--reference-until-forecast", "--context", "64", "--horizon", "32",
                  "--eval-batches", "1", "--eval-every", "3"])  # fmt: skip
    assert np.isfinite(meta["history"][-1]["val"]["tank"]["loss"])
    c = json.loads((out / "lpm.json").read_text())["config"]
    assert c["scale_rule"] == "free" and c["causal"] and c["untold"]


def test_only_a_share_of_the_windows_gets_a_short_past(tmp_path: Path) -> None:
    """Share 0.25 leaves about three quarters whole; share 1 draws as before."""
    config = LpmConfig(**KW)
    src = Source(folder(tmp_path), "train", 1.0, config)

    def lengths(**more: object) -> np.ndarray:
        a = args(context=64, horizon=32, random_past=16, batch_size=64, mask_share=0.0, **more)
        b = make_batch([src], np.random.default_rng(1), a, config, CPU, 4)
        return b["seen"][..., :64].any(1).sum(-1).numpy()

    some, every = lengths(random_past_share=0.25), lengths()
    assert 0.6 < (some == 64).mean() < 0.95 and (some < 64).any()
    assert (every == lengths(random_past_share=1.0)).all() and (every < 64).mean() > 0.5
