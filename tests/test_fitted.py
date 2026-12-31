"""The fitted model: exact on a linear machine, blind to the future, silent at first."""

from pathlib import Path

import numpy as np
import pytest
import torch

from examples.make_tiny_logs import main as make_tiny
from physics_tower.fitted import fit_forecast
from physics_tower.forecast import collate, load_lpm, window_arrays
from physics_tower.model import FORECAST, KNOWN, Lpm, LpmConfig
from physics_tower.train import Source, ahead, make_batch, parse
from physics_tower.train import main as train

SMALL = ["--device", "cpu", "--steps", "3", "--warmup", "1", "--batch-size", "2", "--width",
         "32", "--heads", "2", "--blocks", "4", "--eval-batches", "1", "--fitted", "300"]  # fmt: skip
PAST, AHEAD = 256, 96


def machine(batch: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """Return past and future ``(B, 4, steps)`` of two sensors and two commands."""
    g = torch.Generator().manual_seed(0)
    n = PAST + AHEAD
    u = ((torch.rand(batch, n, 2, generator=g).cumsum(1) * 0.37) % 1 > 0.5).double()
    x = torch.zeros(batch, n + 1, 2, dtype=torch.float64)
    for t in range(n):
        x[:, t + 1, 0] = x[:, t, 0] * 0.97 + 0.3 * u[:, t, 0] - 0.1
        x[:, t + 1, 1] = x[:, t, 1] + 0.1 * (x[:, t, 0] - x[:, t, 1]) + 0.05 * u[:, t, 1]
    both = torch.cat([x[:, :n] * 7 + 3, u], -1).transpose(1, 2)
    return both[..., :PAST], both[..., PAST:]


ROLE = torch.tensor([[FORECAST, FORECAST, KNOWN, KNOWN]])


def test_exact_on_a_linear_machine_and_follows_the_command() -> None:
    """The error is a small share of the spread, and another command moves the forecast."""
    past, future = machine()
    role = ROLE.expand(8, 4)
    out = fit_forecast(past, future, role)
    spread = past[:, :2].std()
    assert float((out["fit"][:, :2] - future[:, :2]).abs().mean() / spread) < 0.02
    assert out["fit_ok"].tolist() == [[True, True, False, False]] * 8
    assert (
        out["fit_check"][:, :2, 0] < out["fit_check"][:, :2, 1]
    ).all()  # beats the last value
    other = future.clone()
    other[:, 2] = 1 - other[:, 2]
    moved = fit_forecast(past, other, role)
    assert float((moved["fit"] - out["fit"])[:, 0].abs().mean()) > 0.1
    assert torch.equal(moved["fit_free"], out["fit_free"])  # the free one never sees it


def test_the_future_of_a_sensor_is_never_read() -> None:
    """Other sensor values after the past change nothing."""
    past, future = machine()
    other = future.clone()
    other[:, :2] = 1e6
    a, b = (fit_forecast(past, f, ROLE.expand(8, 4)) for f in (future, other))
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_padding_and_columns_without_values_change_nothing() -> None:
    """Missing rows ahead of the past or an empty extra series give the same answer."""
    past, future = machine()
    a = fit_forecast(past, future, ROLE.expand(8, 4))
    gap = torch.full((8, 4, 100), torch.nan, dtype=past.dtype)
    b = fit_forecast(torch.cat([gap, past], -1), future, ROLE.expand(8, 4))
    empty = torch.full((8, 1, PAST), torch.nan, dtype=past.dtype)
    c = fit_forecast(torch.cat([past, empty], 1), torch.cat([future, empty[..., :AHEAD]], 1),
                     torch.cat([ROLE, ROLE[:, :1]], 1).expand(8, 5))  # fmt: skip
    for other in (b, c):
        assert torch.allclose(a["fit"][:, :2], other["fit"][:, :2], atol=1e-3)
        assert torch.allclose(a["fit_free"][:, :2], other["fit_free"][:, :2], atol=1e-3)
    assert not c["fit_ok"][:, 4].any()


def test_gaps_noise_and_a_very_short_past_stay_finite_and_in_a_band() -> None:
    """No input makes the forecast run away."""
    past, future = machine()
    past[:, 0, 30:50] = torch.nan
    past[3] = torch.nan
    past[4, :, :-3] = torch.nan
    past[5] = torch.randn(4, PAST).cumsum(-1) * 100
    out = fit_forecast(past, future, ROLE.expand(8, 4))
    assert all(torch.isfinite(v).all() for v in out.values())
    assert float(out["fit"][5].abs().max()) <= 3 * float(past[5].abs().max())
    assert not out["fit_ok"][3].any()


def tower(split: int, noise: bool) -> Lpm:
    """Return a small tower; ``noise``: random weights in the fitted input too."""
    torch.manual_seed(0)
    config = LpmConfig(
        width=32, heads=2, head_dim=16, ffn=64, blocks=4, split=split, fitted=300
    )
    model = Lpm(config).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if noise or "fitted" not in name:
                p.add_(0.1 * torch.randn_like(p))
    return model


def window(model: Lpm, future: list[float] | None, before: float = 0.0) -> dict:
    """Return the batch of one window; ``before``: level of the steps ahead of it."""
    t = np.arange(64)
    command = {
        "name": "Motor_cmd",
        "role": "control",
        "values": (t // 16 % 2).astype(float),
    }
    if future is not None:
        command["future"] = future
    pressure = {"name": "Pressure", "role": "target", "values": np.sin(t / 5) + 7,
                "before": np.sin((t - 64) / 5) + 7 + before}  # fmt: skip
    current = {"name": "Current", "role": "observed", "values": np.cos(t / 5)}
    raw = {"series": [pressure, current, command], "horizon": 32}
    batch = collate([window_arrays(raw, model.config)], 10.0, torch.device("cpu"))
    batch["n_future"] = 2
    return batch


@torch.no_grad()
@pytest.mark.parametrize("split", [0, 2])
def test_the_input_is_silent_before_training_and_read_after(split: int) -> None:
    """At the start the tower answers as without a fitted forecast, later it uses it."""
    for noise in (False, True):
        model = tower(split, noise)
        batch = window(model, [1.0] * 32)
        off = {**batch, "fit_ok": torch.zeros_like(batch["fit_ok"])}
        assert torch.equal(model(batch)["zq"], model(off)["zq"]) != noise


@torch.no_grad()
def test_the_free_answer_never_sees_the_command_through_the_fit() -> None:
    """The two forecasts of the fitted model stay apart in a split tower."""
    model = tower(2, noise=True)
    on, off, none = (model(window(model, f)) for f in ([1.0] * 32, [0.0] * 32, None))
    assert torch.equal(on["free"]["zq"], off["free"]["zq"])
    assert torch.equal(on["free"]["zq"], none["zq"])
    assert not torch.allclose(on["zq"][:, :2, 64:], off["zq"][:, :2, 64:])


def test_steps_before_the_history_reach_the_fit_only() -> None:
    """``before`` changes the fitted forecast, not the values the tower reads."""
    model = tower(0, noise=False)
    a, b = window(model, [1.0] * 32), window(model, [1.0] * 32, before=3.0)
    assert not torch.equal(a["fit"], b["fit"])
    assert torch.equal(a["values"], b["values"])


def test_batches_hold_a_fit_of_the_visible_past(tmp_path: Path) -> None:
    """Dropped in a share of the windows, never for a hidden sensor, no future sensor value."""
    make_tiny(tmp_path / "tiny")
    args = parse(["--source", "x", *SMALL, "--out", "x", "--channel-mask-share", "0.5",
                  "--batch-size", "64"])  # fmt: skip
    config = LpmConfig(fitted=300)
    source = Source(tmp_path / "tiny", "val", 1.0, config)
    total = args.context + args.horizon
    source.states, source.controls = (
        source.states[:, : total + 1],
        source.controls[:, :total],
    )
    draw = lambda: make_batch([source], np.random.default_rng(1), args, config,  # noqa: E731
                              torch.device("cpu"), 8)  # fmt: skip
    a = draw()
    sensors = (a["role"] == FORECAST) & a["valid"]
    without = ~a["fit_ok"].any(1)
    assert 0.05 < float(without.float().mean()) < 0.4
    unseen = sensors & ~a["seen"][..., : args.context].any(-1)
    assert unseen.any() and not a["fit_ok"][unseen].any()
    assert not a["fit_ok"][~sensors].any()
    source.states[:, args.context :] += 50.0
    b = draw()
    assert all(
        torch.equal(a[k], b[k]) for k in ("fit", "fit_free", "fit_ok", "fit_check")
    )


def test_a_tower_with_the_fitted_input_trains_and_loads(tmp_path: Path) -> None:
    """The new weights move, and the options travel with the weights."""
    make_tiny(tmp_path / "tiny")
    base = ["--source", f"{tmp_path / 'tiny'}@1", *SMALL, "--out", str(tmp_path / "run")]
    train([*base, "--split", "2", "--free-weight", "0.4"])
    model = load_lpm(tmp_path / "run")
    assert model.config.fitted == 300
    assert float(model.fitted_in.weight.abs().max()) > 0


def test_batches_made_ahead_come_in_order_and_errors_come_through() -> None:
    """A second thread makes the next batches; it changes no draw."""
    rng = np.random.default_rng(0)
    want = np.random.default_rng(0).integers(1000, size=20).tolist()
    got = ahead(lambda: int(rng.integers(1000)))
    assert [next(got) for _ in range(20)] == want

    def broken() -> int:
        raise ValueError("no data")

    with pytest.raises(ValueError, match="no data"):
        next(ahead(broken))
