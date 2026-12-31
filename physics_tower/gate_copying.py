"""The last cycle of every series, found in its own past and written on.

Machines run programs: a press, a pump on a timer, a defrost. The lag of such a cycle is
rarely a multiple of a patch, so a tower of patches finds it hard to repeat one. Here the
lag is searched on the past, and the gate learns when the copy can be trusted.
"""

import torch

LOW = 8  # shortest lag in steps: faster signals look like noise
HIGH = 128  # longest lag: two cycles in 256 steps
CHECK = 96  # steps of the past on which a lag is judged
TIE = 1e-4  # per step of lag: of two equal lags the shorter one
CYCLES = 3  # the copy is the mean of so many cycles, as far as they are seen
WORST = 3.0  # the reported error is cut here


@torch.no_grad()
def last_cycle(
    z: torch.Tensor, seen: torch.Tensor, context: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the copy ``(B, V, F)`` and three facts ``(B, V, 3)`` about it.

    ``z`` ``(B, V, T)``: scaled values, ``seen``: which of them may be read. Nothing after
    ``context`` is read. The facts: mean error of the best lag on the last steps (in
    spreads, 1 if there is none), the lag over ``HIGH``, and whether there is a copy.
    """
    past, there = z[..., :context].float(), seen[..., :context]
    ahead = z.shape[-1] - context
    high = min(HIGH, context // 2)
    check = min(CHECK, context - high)
    lags = torch.arange(LOW, high + 1, device=z.device)
    now = torch.arange(context - check, context, device=z.device)
    back = now[None] - lags[:, None]  # (L, check)
    both = there[..., now][:, :, None] & there[..., back]  # (B, V, L, check)
    miss = (past[..., now][:, :, None] - past[..., back]).abs() * both
    count = both.sum(-1)
    error = miss.sum(-1) / count.clamp(min=1)
    error = torch.where(count >= check // 2, error, torch.inf)
    best = (error + TIE * lags).argmin(-1)  # (B, V)
    size = error.gather(-1, best[..., None])[..., 0]
    found = torch.isfinite(size)
    lag = lags[best]
    step = torch.arange(ahead, device=z.device)
    turns = torch.arange(1, CYCLES + 1, device=z.device)
    long = lag[..., None, None]
    at = context - turns[:, None] * long + step % long  # (B, V, CYCLES, F)
    flat = at.clamp(min=0).flatten(2)
    use = there.gather(-1, flat).view(at.shape) & (at >= 0)
    total = (past.gather(-1, flat).view(at.shape) * use).sum(2)
    copy = torch.where(found[..., None], total / use.sum(2).clamp(min=1), 0.0)
    size = torch.where(found, size, 1.0).clamp(max=WORST)
    return copy, torch.stack([size, lag / HIGH, found.float()], -1)
