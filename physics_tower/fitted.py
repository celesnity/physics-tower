"""A small linear machine model, fitted on the past of one window, without trained weights.

The next change of every sensor is a linear function of the sensors now, of the commands
of the coming step and of some steps before it. The fit shrinks towards "nothing
changes". Several strengths of shrinking, with and without the last change of the sensors
as an input, forecast the last steps of the past; the best of them, or the last value
held, is fitted again on the whole past and rolled forward. The tower reads the result as
an input: on a machine it has never seen, this model has seen the past of that machine.
"""

import torch

from physics_tower.model import FORECAST, KNOWN

LAGS = (0, 1, 2, 4, 8, 16)  # steps before the coming one whose commands count
SHRINK = (1e-4, 1e-2, 1e-1)
CHECK = 96  # last steps of the past that pick the candidate


def _filled(x: torch.Tensor) -> torch.Tensor:
    """Fill gaps along ``(B, L, C)``: last known value, else the first, else 0."""
    ok = ~torch.isnan(x)
    t = torch.arange(x.shape[1], device=x.device).view(1, -1, 1)
    last = torch.where(ok, t, -1).cummax(1).values
    first = torch.where(ok, t, x.shape[1]).amin(1, keepdim=True)
    first = first.clamp(max=x.shape[1] - 1).expand_as(last)
    return torch.nan_to_num(torch.gather(x, 1, torch.where(last < 0, first, last)))


def _scaled(x: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Return ``x``, its mean and its spread over the rows of weight ``w`` ``(B, L)``."""
    n = w.sum(1).clamp(min=2)[:, None, None]
    past = x[:, : w.shape[1]]
    mean = (past * w[..., None]).sum(1, keepdim=True) / n
    var = (((past - mean) ** 2) * w[..., None]).sum(1, keepdim=True) / (n - 1)
    return x, mean, var.sqrt()


def _solve(
    f: torch.Tensor,
    y: torch.Tensor,
    w: torch.Tensor,
    shrink: torch.Tensor,
    on: torch.Tensor,
) -> torch.Tensor:
    """Return the ridge weights ``(B, K, D, S)`` of ``K`` candidates per window.

    ``f`` ``(B, L, D)`` inputs, ``y`` ``(B, L, S)`` changes, ``w`` ``(B, L)`` rows that
    count, ``shrink`` ``(B, K)`` and ``on`` ``(B, K, D)``: the inputs a candidate may use.
    """
    n = w.sum(1).clamp(min=1)[:, None]
    fw = (f * w[..., None]).transpose(1, 2)
    gram, target = (fw @ f)[:, None], (fw @ y)[:, None]
    use = on[..., None] & on[..., None, :]
    penalty = (shrink * n)[..., None].repeat(1, 1, f.shape[-1])
    penalty[..., -1] = 1e-6 * n  # the constant is hardly shrunk
    return torch.linalg.solve(
        gram * use + torch.diag_embed(penalty), target * on[..., None]
    )


def _roll(  # noqa: PLR0913 (state, last state, command part, weights and band)
    now: torch.Tensor,
    before: torch.Tensor,
    push: torch.Tensor,
    weights: torch.Tensor,
    low: torch.Tensor,
    high: torch.Tensor,
) -> torch.Tensor:
    """Roll ``(B, K, S)`` over the steps of ``push`` ``(B, K, H, S)``, inside a band."""
    s, out = now.shape[-1], []
    a, b = weights[:, :, :s], weights[:, :, s : 2 * s]
    a = a + b + torch.eye(s, dtype=a.dtype, device=a.device)
    now, before = now[:, :, None], before[:, :, None]
    for h in range(push.shape[2]):
        new = now @ a - before @ b + push[:, :, h : h + 1]
        before, now = now, torch.maximum(torch.minimum(new, high), low)
        out.append(now)
    return torch.cat(out, 2)


@torch.no_grad()
def _fit_and_roll(
    past: torch.Tensor, commands: torch.Tensor, check: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return forecasts ``(B, 2, H, S)`` with and without the plan, and the check errors.

    ``past`` ``(B, L, S)``, ``commands`` ``(B, L + H, U)``. The errors ``(B, S, 2)`` of the
    chosen candidate and of the last value held are those over the last ``check`` steps of
    the past, in spreads of the past.
    """
    dt, dev = torch.float64, past.device
    past, commands = past.to(dt), commands.to(dt)
    b, n, s = past.shape
    ok = ~torch.isnan(past)
    rows = torch.arange(n, device=dev)
    begin = torch.where(ok.any(-1), rows, n).amin(1, keepdim=True)
    w = (rows >= begin).to(dt)  # rows before the first value are padding
    x, mean, spread = _scaled(_filled(past), w)
    spread = torch.where(
        spread > 1e-6 * mean.abs() + 1e-9, spread, torch.ones_like(spread)
    )
    x = (x - mean) / spread
    blind = commands.clone()
    blind[:, n:] = torch.nan
    u, u_mean, u_spread = _scaled(_filled(commands), w)
    u, u_free = ((v - u_mean) / u_spread.clamp(min=1e-6) for v in (u, _filled(blind)))
    low, high = x.amin(1), x.amax(1)
    room = 0.5 * (high - low)
    low, high = (low - room)[:, None, None], (high + room)[:, None, None]

    def lagged(v: torch.Tensor, start: int, stop: int) -> torch.Tensor:
        """Return the command inputs and the constant of the steps ``start`` to ``stop``."""
        t = torch.arange(start, stop, device=dev)
        parts = [v[:, (t + 1 - k).clamp(min=0)] for k in LAGS]
        return torch.cat([*parts, torch.ones_like(v[:, t, :1])], -1)

    moved = torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], 1)
    f = torch.cat([x[:, :-1], moved[:, :-1], lagged(u, 0, n - 1)], -1)
    y = moved[:, 1:]
    shrink = torch.tensor(SHRINK * 2, dtype=dt, device=dev).expand(b, -1)
    on = torch.ones(b, shrink.shape[1], f.shape[-1], dtype=torch.bool, device=dev)
    on[:, : len(SHRINK), s : 2 * s] = False  # half of them without the last change

    c = max(n - check, 1)
    k = shrink.shape[1]
    weights = _solve(f[:, : c - 1], y[:, : c - 1], w[:, : c - 1], shrink, on)
    state = lambda t: x[:, max(t, 0), None].expand(b, k, s)  # noqa: E731
    push = lagged(u, c - 1, n - 1)[:, None] @ weights[:, :, 2 * s :]
    tried = _roll(state(c - 1), state(c - 2), push, weights, low, high)
    hold = x[:, c - 1 : c].expand(b, n - c, s)
    seen = ok[:, None, c:]
    wrong = (torch.cat([hold[:, None], tried], 1) - x[:, None, c:]).abs() * seen
    wrong = torch.nan_to_num(wrong, nan=1e9)
    best = wrong.mean((2, 3)).argmin(1)  # 0: hold the last value
    each = wrong.sum(2) / seen.sum(2).clamp(min=1)
    errors = torch.stack([each[torch.arange(b, device=dev), best], each[:, 0]], -1)

    row = torch.arange(b, device=dev)
    pick = (best - 1).clamp(min=0)
    weights = _solve(f, y, w[:, :-1], shrink[row, pick][:, None], on[row, pick][:, None])
    steps = commands.shape[1]
    push = torch.cat([lagged(v, n - 1, steps - 1)[:, None] for v in (u, u_free)], 1)
    two = weights.expand(b, 2, -1, s)
    state = lambda t: x[:, max(t, 0), None].expand(b, 2, s)  # noqa: E731
    out = _roll(state(n - 1), state(n - 2), push @ two[:, :, 2 * s :], two, low, high)
    out = torch.where((best == 0)[:, None, None, None], x[:, None, -1:], out)
    return out * spread[:, None] + mean[:, None], errors


@torch.no_grad()
def fit_forecast(
    past: torch.Tensor, future: torch.Tensor, role: torch.Tensor, check: int = CHECK
) -> dict[str, torch.Tensor]:
    """Return the fitted model's forecasts of a batch of windows.

    ``past`` ``(B, V, L)`` and ``future`` ``(B, V, H)`` hold every series, NaN where a value
    is missing; ``role`` ``(B, V)``. Of ``future`` only the known commands are read.
    ``fit`` ``(B, V, H)`` follows them, ``fit_free`` holds each command at its last past
    value. ``fit_ok`` ``(B, V)``: a sensor with a value in the past. ``fit_check``
    ``(B, V, 2)``: error of the chosen model and of the last value held over the last
    ``check`` steps of the past, in spreads of the past.
    """
    sensor, known = role == FORECAST, role == KNOWN
    states, controls = (torch.nonzero(m.any(0)).flatten() for m in (sensor, known))
    x = torch.where(sensor[..., None], past, torch.nan)[:, states].transpose(1, 2)
    u = torch.where(known[..., None], torch.cat([past, future], -1), torch.nan)
    b, v, h = future.shape
    out = {
        "fit": past.new_zeros(b, v, h, dtype=torch.float32),
        "fit_free": past.new_zeros(b, v, h, dtype=torch.float32),
        "fit_check": past.new_zeros(b, v, 2, dtype=torch.float32),
        "fit_ok": sensor & torch.isfinite(past).any(-1),
    }
    if len(states):
        q, errors = _fit_and_roll(x, u[:, controls].transpose(1, 2), check)
        q = q.transpose(2, 3).float()
        out["fit"][:, states], out["fit_free"][:, states] = q[:, 0], q[:, 1]
        out["fit_check"][:, states] = errors.float()
    return out
