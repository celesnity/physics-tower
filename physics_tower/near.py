"""The last recorded steps of every series, for the first steps of the forecast.

The tower reads the past in patches of 16 steps and its head answers from the mean of the
window. So the first forecast step can miss the value recorded just before it. Here the last
steps reach the head directly, and the answer starts from the last value.
"""

import torch

STEPS = 32  # steps of the past handed on
HOLD = 0.9  # share of the way to the near answer at step 1, falls by this factor a step


@torch.no_grad()
def last_steps(
    z: torch.Tensor, seen: torch.Tensor, context: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the last value ``(B, V)``, the steps before it ``(B, V, STEPS)``, a flag.

    ``z`` ``(B, V, T)``: scaled values, ``seen``: which of them the tower may read. Nothing
    after ``context`` is read. A gap holds the value before it (the first seen value at the
    start), the steps are given as distance from the last value. The flag ``(B, V)`` is
    False for a series without a seen value there; then everything is zero.
    """
    v, s = z[..., context - STEPS : context].float(), seen[..., context - STEPS : context]
    t = torch.arange(STEPS, device=z.device)
    there = torch.where(s, t, -1).cummax(-1).values
    first = torch.where(s, t, STEPS - 1).amin(-1, keepdim=True)
    filled = v.gather(-1, torch.where(there < 0, first, there))
    has = s.any(-1)
    last = torch.where(has, filled[..., -1], 0.0)
    return last, torch.where(has[..., None], filled - last[..., None], 0.0), has


def start_share(steps: int) -> torch.Tensor:
    """Return the logits of ``HOLD ** (k + 1)`` for the first ``steps`` steps, -6 at least."""
    p = HOLD ** torch.arange(1, steps + 1, dtype=torch.float32)
    return torch.logit(p).clamp(min=-6.0)
