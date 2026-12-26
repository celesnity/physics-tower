"""The fitted model: exact on a linear machine, blind to the future, never out of band."""

import torch

from physics_tower.fitted import fit_forecast
from physics_tower.model import FORECAST, KNOWN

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
    """The error is a small share of the spread, another command moves it."""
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
    c = fit_forecast(
        torch.cat([past, empty], 1),
        torch.cat([future, empty[..., :AHEAD]], 1),
        torch.cat([ROLE, ROLE[:, :1]], 1).expand(8, 5),
    )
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
