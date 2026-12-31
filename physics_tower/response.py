"""A path of single rows from the commands to the sensors (``--response``).

Commands enter the tower as one token per 16 rows, so a quick answer comes out blurred. Here the
tower writes for every sensor ``s``, command ``c`` and future patch ``p`` a short impulse response

    k[s, c, p, j] = sum over l of  out[j, l] * a(h_s,p)[l] * b(h_c,p)[l]      j = 0 .. R-1

from the final states of the two tokens, and adds  d[s, t] = sum over c, j of  k[s, c, p(t), j] * x_c[t - j]
to all nine levels. The states alone do not find a delay that is new in every recording (toy). So the
tower is also told what the past itself says about the answer, see ``measured``: taps that were fitted
to the visible changes. It learns how far to trust them and what to add.
"""

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

LOW = 64  # filters
BOUND = 4.0  # spreads of the command: farther from its last value it counts no more
NEWEST = 512  # rows of past that are measured
RIDGE = 0.02  # of the largest power of a command
HINT = "ridge"  # what the maker of the responses is told about the past: "ridge", "corr" or "" (nothing), see measured
FORM = "level"  # what enters: "level", the scaled value. For the toy also "last" and "step", see moves


def held(z: torch.Tensor, seen: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``z`` ``(..., T)`` with every missing row at the value before it, and which rows have one."""
    at = torch.where(seen, torch.arange(z.shape[-1], device=z.device), -1).cummax(-1).values
    return z.gather(-1, at.clamp(min=0)) * (at >= 0), at >= 0


def moves(z: torch.Tensor, seen: torch.Tensor, now: int, rows: int) -> torch.Tensor:
    """Return what enters the path, ``(..., rows - 1 + future)``, from scaled values ``(..., T)``.

    ``level``: the scaled value, zero for a command at its mean and for one that never moved.
    ``last``: how far it is from its last value before the forecast ``now``. ``step``: its change
    from row to row. A toy test chose ``level``. Bounded, and nothing for a command without any value in the past.
    """
    x, there = held(z, seen)
    known = there[..., now - 1 : now]
    first = now - rows + 1
    part = x[..., first:]
    if FORM == "last":
        part = part - x[..., now - 1 : now]
    elif FORM == "step":
        part = part - x[..., first - 1 : -1]
        there = there & F.pad(there, (1, 0))[..., :-1]
    return BOUND * torch.tanh(part / BOUND) * (there[..., first:] & known)


def tables(window: torch.Tensor, reads: torch.Tensor, gives: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the sensors ``(W, S)`` and the commands ``(W, C)`` of every window as numbers of series, -1: empty.

    ``window``, ``reads``, ``gives`` ``(N,)``: window, is a sensor, is a command with a plan.
    """
    many, out = int(window.max()) + 1, []
    for some in (reads, gives):
        at = torch.nonzero(some).flatten()
        at = at[torch.argsort(window[at], stable=True)]
        w = window[at]
        count = torch.bincount(w, minlength=many)
        place = torch.arange(len(at), device=at.device) - (count.cumsum(0) - count)[w]
        table = torch.full((many, max(1, int(count.max()))), -1, device=at.device)
        out.append(table.index_put((w, place), at))
    return out[0], out[1]


@torch.no_grad()
def measured(z: torch.Tensor, seen: torch.Tensor, now: int, sensors: torch.Tensor, commands: torch.Tensor, rows: int) -> dict:  # noqa: PLR0913
    """Return what the visible past says about the answers, from changes from row to row before ``now``.

    ``corr`` ``(W, S, C, rows)``: correlation of the change of the sensor with that of the command
    ``j`` rows earlier. ``fit``: the taps that explain the changes of the sensor, in scaled units;
    with ``HINT`` "ridge" those of all commands and lags together, so commands that move together
    or answer each other are told apart, with "corr" each lag alone. ``moves`` ``(W, C)``: rows in
    which the command moved; ``part`` ``(W, S)``: share of the changes that ``fit`` explains.
    A change next to a missing row is none.
    """
    first = max(0, now - NEWEST)
    z, seen = z[:, first:now].float(), seen[:, first:now]
    both = seen[:, 1:] & seen[:, :-1]
    d = torch.where(both, z[:, 1:] - z[:, :-1], 0.0)
    take = lambda x, at: x[at.clamp(min=0)] * (at >= 0)[..., None]  # noqa: E731
    dx, du = take(d, sensors), take(d, commands)
    w, c, t = du.shape
    late = F.pad(du, (rows - 1, 0)).unfold(-1, rows, 1).flip(-1)  # (W, C, T, rows): the change j rows earlier
    late = late.permute(0, 1, 3, 2).reshape(w, c * rows, t)
    there = take(both.float(), sensors).mean(-1)  # rows a sensor misses count for its share
    cross = (dx @ late.transpose(1, 2)) / there.clamp(min=0.05)[..., None]  # (W, S, C * rows)
    power, own = (late**2).sum(-1), (dx**2).sum(-1) / there.clamp(min=0.05)
    corr = cross / (power[:, None] * own[..., None]).clamp(min=1e-12).sqrt()
    if HINT == "ridge":
        gram = late @ late.transpose(1, 2)
        least = RIDGE * power.amax(-1).clamp(min=1e-6)
        gram = gram + torch.diag_embed(least[:, None].expand(w, c * rows))
        fit = torch.cholesky_solve(cross.transpose(1, 2), torch.linalg.cholesky(gram)).transpose(1, 2)
    else:
        fit = cross / (power + RIDGE * power.amax(-1, keepdim=True) + 1e-6)[:, None]
    part = ((fit * cross).sum(-1) / own.clamp(min=1e-12)).clamp(0, 1) * (own > 1e-12)
    cut = lambda x: x.view(w, -1, c, rows).clamp(-BOUND, BOUND)  # noqa: E731
    return {"corr": cut(corr), "fit": cut(fit), "moves": (du != 0).sum(-1).float(), "part": part}


class Response(nn.Module):
    """Impulse responses of ``rows`` taps for every sensor and command of a window; zero at the start."""

    def __init__(self, width: int, rows: int) -> None:
        """Create the maps of the two states, the filters, and the net that reads what was measured."""
        super().__init__()
        self.rows = rows
        self.sensor, self.command = nn.Linear(width, LOW), nn.Linear(width, LOW)
        self.out = nn.Parameter(torch.zeros(rows, LOW))
        if HINT:
            self.read = nn.Linear(LOW + 2 * rows + 2, LOW)
            self.trust = nn.Linear(LOW, 1)  # how much of the measured taps to take
            self.mend = nn.Linear(LOW, rows)  # what to add to them
            for m in (self.trust, self.mend):
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)

    def kernels(  # noqa: PLR0913
        self, h: torch.Tensor, z: torch.Tensor, seen: torch.Tensor, now: int, sensors: torch.Tensor, commands: torch.Tensor,
    ) -> torch.Tensor:  # fmt: skip
        """Return the impulse responses ``(W, S, C, P', rows)`` in scaled units."""
        kind = self.out.dtype
        a, b = self.sensor(h.to(kind)), self.command(h.to(kind))
        there = ((sensors >= 0)[:, :, None] & (commands >= 0)[:, None])[..., None, None]
        both = a[sensors.clamp(min=0)][:, :, None] * b[commands.clamp(min=0)][:, None]  # (W, S, C, P', LOW)
        k = both @ self.out.T
        if HINT:
            m = {x: y.to(kind) for x, y in measured(z, seen, now, sensors, commands, self.rows).items()}
            shape = (*both.shape[:3], 1)
            facts = torch.cat([m["corr"], m["fit"], torch.log1p(m["moves"])[:, None, :, None].expand(shape) / 5, m["part"][..., None, None].expand(shape)], -1)
            state = F.silu(self.read(torch.cat([both, facts[:, :, :, None].expand(*both.shape[:4], -1)], -1)))
            k = k + self.trust(state) * m["fit"][:, :, :, None] + self.mend(state)
        return k * there

    def forward(  # noqa: PLR0913
        self, h: torch.Tensor, z: torch.Tensor, seen: torch.Tensor, now: int, sensors: torch.Tensor, commands: torch.Tensor,
    ) -> torch.Tensor:  # fmt: skip
        """Return what every series gets ``(N, future)`` in scaled units: nothing but for sensors.

        ``h`` ``(N, P', width)``: states of the future patches. ``z``, ``seen`` ``(N, T)``. ``sensors``, ``commands``: see ``tables``.
        """
        with torch.autocast(h.device.type, enabled=False):
            k = self.kernels(h, z, seen, now, sensors, commands)
            w, s, c, p, r = k.shape
            at = commands.clamp(min=0)
            x = moves(z[at], seen[at], now, r).to(k.dtype) * (commands >= 0)[..., None]
            x = x.unfold(-1, r, 1).flip(-1).view(w, c, p, -1, r)  # tap j holds row t - j
            d = torch.einsum("wscpr,wcptr->wspt", k, x).flatten(2)
            on = sensors >= 0
            return h.new_zeros(len(h), d.shape[-1], dtype=d.dtype).index_put((sensors.clamp(min=0),), d * on[..., None], accumulate=True)
