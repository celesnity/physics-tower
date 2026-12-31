"""The new parts of version 3: no empty places, pairs, base of the forecast, slow averages."""

import argparse
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from physics_tower.logs import file_sha256
from physics_tower.model import Lpm, LpmConfig, slow_averages
from physics_tower.train import Source, make_batch, pair_loss, step_loss
from physics_tower.train import main as train

CPU = torch.device("cpu")
KW = dict(width=32, heads=2, head_dim=16, ffn=64, blocks=4)


def folder(tmp: Path, episodes: int = 8, steps: int = 400, forks: bool = True) -> Path:
    """Write a tank with an on/off pump: episodes 2k and 2k + 1 part at step 200."""
    r, out = np.random.default_rng(0), tmp / "tank"
    out.mkdir()
    u = (r.random((episodes, steps // 20, 1)) < 0.5).repeat(20, 1).astype(np.float32)
    noise = r.normal(size=(episodes, steps + 1)).astype(np.float32) * 0.01
    u[1::2, :200], noise[1::2] = u[::2, :200], noise[::2]
    x = np.zeros((episodes, steps + 1, 2), np.float32)
    x[:, 0] = 5
    for t in range(steps):
        x[:, t + 1, 0] = x[:, t, 0] * 0.98 + 0.2 * u[:, t, 0] + noise[:, t]
        x[:, t + 1, 1] = 3 * u[:, t, 0]
    extra = {"pair": np.arange(episodes) ^ 1, "fork": np.full(episodes, 200)} if forks else {}
    files = {}
    for split in ("train", "val"):
        np.savez(out / f"{split}.npz", observations=x, controls=u, **extra)
        p = out / f"{split}.npz"
        files[split] = {"size": p.stat().st_size, "sha256": file_sha256(p)}
    m = {"states": ["Level", "Pump_power"], "controls": ["Pump_cmd"], "step_time": 1.0,
         "time_unit": "s", "files": files}  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(m))
    return out


def args(**changes: float) -> argparse.Namespace:
    base = dict(context=64, horizon=32, batch_size=16, mask_share=0.15, drop_series=0.2,
                channel_mask_share=0.25, reference_scale_share=0.5, fitted_drop=0.0)  # fmt: skip
    return argparse.Namespace(**{**base, **changes})


def tower(noise: bool = True, **config: object) -> Lpm:
    torch.manual_seed(0)
    model = Lpm(LpmConfig(**KW, **config)).eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.1 * torch.randn_like(p) * noise)
    return model


def pad(batch: dict, v: int) -> dict:
    """Return the batch with empty series up to ``v``, as before the change."""
    more = v - batch["valid"].shape[1]
    out = dict(batch)
    for k, x in batch.items():
        if torch.is_tensor(x) and x.ndim > 1 and x.shape[1] == batch["valid"].shape[1]:
            fill = torch.nan if k in ("loc", "scale") else 0
            out[k] = torch.cat([x, x.new_full((x.shape[0], more, *x.shape[2:]), fill)], 1)
    return out


@torch.no_grad()
@pytest.mark.parametrize("extra", [{}, {"split": 2, "fitted": 128, "base": True, "averages": (2, 8)}])
def test_empty_places_change_nothing(tmp_path: Path, extra: dict) -> None:
    """A batch without empty places has the same loss as the padded one."""
    model = tower(**extra)
    src = Source(folder(tmp_path), "train", 1.0, model.config)
    batch = make_batch([src], np.random.default_rng(1), args(), model.config, CPU, 16)
    assert batch["valid"].shape[1] == 3
    a, b = (float(step_loss(model, x, args())[0]) for x in (batch, pad(batch, 16)))
    assert a == pytest.approx(b, rel=1e-5)


def test_twins_share_the_past_and_every_draw(tmp_path: Path) -> None:
    """Rows i and i + 1 differ only in the commands and values after the fork."""
    config = LpmConfig(**KW, split=2, fitted=128)
    src = Source(folder(tmp_path), "train", 1.0, config)
    b = make_batch([src], np.random.default_rng(2), args(pair_share=1.0), config, CPU, 16)
    assert b["paired"].tolist() == [True, False] * 8
    i = torch.arange(0, 16, 2)
    for k in ("valid", "role", "names", "loc", "scale"):
        assert torch.equal(b[k][i].nan_to_num(-7), b[k][i + 1].nan_to_num(-7)), k
    for k in ("fit_free", "fit_check"):  # solved in one batch: equal but for rounding
        x, y = (b[k][j].nan_to_num(-7) for j in (i, i + 1))
        torch.testing.assert_close(x, y, rtol=0, atol=1e-6)
    assert torch.equal(b["values"][i][..., :64], b["values"][i + 1][..., :64])
    assert torch.equal(b["seen"][i][..., :64], b["seen"][i + 1][..., :64])
    assert not torch.equal(b["values"][i][..., 64:], b["values"][i + 1][..., 64:])


def test_the_pair_loss_is_zero_only_for_the_right_difference(tmp_path: Path) -> None:
    """An offset on both twins costs nothing, a missing effect costs its size."""
    config = LpmConfig(**KW)
    src = Source(folder(tmp_path), "train", 1.0, config)
    b = make_batch([src], np.random.default_rng(3), args(pair_share=1.0), config, CPU, 16)
    truth = b["truth"]
    right = (truth + 3.0)[..., None].expand(*truth.shape, 9)
    assert float(pair_loss(right, truth, b)) == pytest.approx(0.0, abs=1e-5)
    assert float(pair_loss(torch.zeros_like(right), truth, b)) > 0.05


def test_without_pairs_nothing_is_paired(tmp_path: Path) -> None:
    """A real log has no twins, whatever the share."""
    config = LpmConfig(**KW)
    src = Source(folder(tmp_path, forks=False), "train", 1.0, config)
    b = make_batch([src], np.random.default_rng(3), args(pair_share=1.0), config, CPU, 16)
    assert not b["paired"].any()


@torch.no_grad()
@pytest.mark.parametrize("split", [0, 2])
def test_before_training_the_forecast_is_the_base(tmp_path: Path, split: int) -> None:
    """The middle forecast starts as the fitted forecast, or as the last value without one."""
    model = tower(noise=False, split=split, fitted=128, base=True)
    src = Source(folder(tmp_path), "train", 1.0, model.config)
    for drop in (0.0, 1.0):
        a = args(fitted_drop=drop, mask_share=0.0, channel_mask_share=0.0, drop_series=0.0,
                 reference_scale_share=0.0)  # fmt: skip
        b = make_batch([src], np.random.default_rng(4), a, model.config, CPU, 16)
        q = model(b)["q"][:, :2, 64:, 4]
        want = b["values"][:, :2, 63:64].expand_as(q) if drop else b["fit"][:, :2]
        assert torch.allclose(q, want, atol=1e-2)


@torch.no_grad()
def test_the_answer_without_commands_never_sees_them(tmp_path: Path) -> None:
    """Averages and base leak no future command into the free answer."""
    model = tower(split=2, fitted=128, base=True, averages=(2, 8, 32))
    src = Source(folder(tmp_path), "train", 1.0, model.config)
    b = make_batch([src], np.random.default_rng(5), args(pair_share=1.0), model.config, CPU, 16)
    out, i = model(b), torch.arange(0, 16, 2)
    assert torch.allclose(out["free"]["zq"][i], out["free"]["zq"][i + 1], atol=1e-5)
    assert not torch.allclose(out["zq"][i], out["zq"][i + 1], atol=1e-3)


def test_slow_averages_are_right_and_hold_when_nothing_is_seen() -> None:
    """Against a plain loop; a hidden future keeps the last average."""
    z, seen = torch.randn(1, 1, 40), torch.ones(1, 1, 40, dtype=torch.bool)
    seen[..., 5:8] = False
    seen[..., 30:] = False
    out = slow_averages(z, seen, (4,))[0, 0, 0]
    num = den = 0.0
    for t in range(40):
        k = float(np.exp(-1 / 4))
        num, den = num * k + float(z[0, 0, t]) * bool(seen[0, 0, t]), den * k + bool(seen[0, 0, t])
        assert float(out[t]) == pytest.approx(num / den, abs=1e-4)
    assert float(out[39]) == pytest.approx(float(out[29]), abs=1e-4)


def test_everything_together_trains_and_loads(tmp_path: Path) -> None:
    """Three steps of a tiny tower with all parts, on one folder."""
    out = tmp_path / "run"
    meta = train(["--source", str(folder(tmp_path)), "--out", str(out), "--device", "cpu", "--steps",
                  "3", "--warmup", "1", "--batch-size", "4", "--width", "32", "--heads", "2", "--blocks",
                  "4", "--split", "2", "--free-weight", "0.4", "--mask-blocks", "--fitted", "128", "--base",
                  "--averages", "2,8,32", "--pair-share", "1", "--pair-weight", "1", "--context", "64",
                  "--horizon", "32", "--eval-batches", "1", "--eval-every", "3"])  # fmt: skip
    assert meta["config"]["base"] and np.isfinite(meta["history"][-1]["val"]["tank"]["pair_loss"])
    from physics_tower.forecast import load_lpm

    assert load_lpm(out).config.averages == [2, 8, 32]


def test_twins_are_never_scaled_with_their_future(tmp_path: Path) -> None:
    """Another future after the fork leaves the scale of both twins as it is."""
    config = LpmConfig(**KW)
    src = Source(folder(tmp_path), "train", 1.0, config)
    draw = lambda: make_batch(  # noqa: E731
        [src], np.random.default_rng(6), args(pair_share=1.0, reference_scale_share=1.0), config, CPU, 16
    )
    a = draw()
    src.states[:, 201:] += 100
    src.set_reference()
    b = draw()
    assert torch.isfinite(a["loc"][a["valid"]]).all()
    assert torch.equal(a["loc"].nan_to_num(-7), b["loc"].nan_to_num(-7))


def test_many_small_folders_share_one_weight_when_it_trains(tmp_path: Path) -> None:
    """``--many`` adds every folder below a directory, for training only."""
    many = tmp_path / "many"
    for k in range(3):
        (many / str(k)).mkdir(parents=True)
        folder(many / str(k)).rename(many / f"kind-{k}")
        (many / str(k)).rmdir()
    meta = train(["--source", f"{folder(tmp_path)}@40", "--many", f"{many}@60", "--out", str(tmp_path / "run"),
                  "--device", "cpu", "--steps", "3", "--warmup", "1", "--batch-size", "2", "--width", "32",
                  "--heads", "2", "--blocks", "4", "--context", "64", "--horizon", "32", "--eval-batches", "1"])  # fmt: skip
    assert list(meta["history"][-1]["val"]) == ["tank"]
