"""The last cycle of every series, found in its own past, as something the tower may copy.

Machines run programs: a press, a pump on a timer, a defrost. A tower of patches has to
learn to shift its past by a lag that is no multiple of a patch; here the shift is done for
it, and the tower only learns when the copy is right (``Lpm.copy_gate``).
"""

import torch

LOW = 8  # shortest lag in steps, half a patch: faster signals look like noise
HIGH = 288  # longest lag: a day in steps of five minutes; at most half of a past of 256
UNIT = 128  # the lag is told to the tower in this unit, as the first version did
CHECK = 96  # steps of the past on which a lag is judged, as many as are forecast
TIE = 1e-4  # per step of lag: of two equal lags the shorter one
LONGER = 256  # with more rows of past than this, short and long lags are judged alike
CHUNK = 256  # lags compared at once: a past of 2,048 steps has hundreds
CYCLES = 3  # the copy is the mean of so many cycles, as far as they are seen


@torch.no_grad()
def last_cycle(
    z: torch.Tensor, seen: torch.Tensor, context: int, limit: int = 0, past: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the copy ``(B, V, F)`` and three facts ``(B, V, 3)`` about it.

    ``z`` ``(B, V, T)``: scaled values, ``seen``: which of them the tower may read. Nothing
    after ``context`` is read. The facts: mean error of the best lag on the last steps (in
    spreads, 1 if there is none), the lag over ``UNIT``, and whether there is a copy at all.

    ``limit``: longest lag instead of ``HIGH``. ``past`` ``(B,)``: rows of past that a window
    really has; its lags are those it would get if ``context`` were that long. Up to ``LONGER``
    rows the lag is chosen as without ``past``.
    """
    top = limit or HIGH
    row, there, ahead = z[..., :context].float(), seen[..., :context], z.shape[-1] - context
    high = min(top, max(context // 2, context - 2 * CHECK - 32))  # 256: 128, 512: 288
    check = min(CHECK, context - high)
    lags = torch.arange(LOW, high + 1, device=z.device)
    now = torch.arange(context - check, context, device=z.device)
    parts = []
    for some in lags.split(CHUNK):
        back = now[None] - some[:, None]  # (L, check)
        both = there[..., now][:, :, None] & there[..., back]  # (B, V, L, check)
        miss = (row[..., now][:, :, None] - row[..., back]).abs() * both
        count = both.sum(-1)
        parts.append(torch.where(count >= check // 2, miss.sum(-1) / count.clamp(min=1), torch.inf))
    error = torch.cat(parts, -1)
    if past is not None:
        far = torch.maximum(past // 2, past - 2 * CHECK - 32)
        error = error.masked_fill(lags > far[:, None, None], torch.inf)
        # A slow signal hardly changes in 8 steps, so 8 would beat its true day of 1,440. But the
        # copy goes on for ``CHECK`` steps: a short lag is judged as many turns back as that takes.
        turns = torch.minimum(-(-check // lags), torch.div(far[:, None], lags, rounding_mode="floor")).clamp(min=1)
        at = (turns * lags).clamp(max=high) - LOW
        fair = error.gather(-1, at[:, None].expand_as(error))
        error = torch.where((past > LONGER)[:, None, None], fair, error)
    tie = TIE * lags.clamp(max=HIGH) + TIE / 10 * (lags - HIGH).clamp(min=0)  # a day of 1,440 steps is not held back
    best = (error + tie).argmin(-1)  # (B, V)
    found = torch.isfinite(error.gather(-1, best[..., None]))[..., 0]
    size = error.gather(-1, best[..., None])[..., 0]
    lag = lags[best]
    h = torch.arange(ahead, device=z.device)
    turns = torch.arange(1, CYCLES + 1, device=z.device)
    at = context - turns[:, None] * lag[..., None, None] + h % lag[..., None, None]  # (B, V, C, F)
    inside = at >= 0
    flat = at.clamp(min=0).flatten(2)
    use = there.gather(-1, flat).view(at.shape) & inside
    total = (row.gather(-1, flat).view(at.shape) * use).sum(2)
    copy = total / use.sum(2).clamp(min=1)
    copy = torch.where(found[..., None], copy, 0.0)
    facts = torch.stack([torch.where(found, size, 1.0).clamp(max=3), lag / UNIT, found.float()], -1)
    return copy, facts
