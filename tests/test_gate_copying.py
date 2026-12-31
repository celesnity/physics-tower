"""The last cycle: found at any lag, written on, and never read from the future."""

import numpy as np
import torch

from physics_tower.gate_copying import HIGH, last_cycle

PAST, TOTAL = 256, 352


def test_a_cycle_of_any_length_is_written_on() -> None:
    """The lag need not be a multiple of a patch."""
    t = torch.arange(TOTAL)
    z = torch.stack([torch.sin(2 * np.pi * t / lag) for lag in (37, 100)])[None]
    copy, facts = last_cycle(z, torch.ones_like(z, dtype=torch.bool), PAST)
    assert torch.allclose(copy, z[..., PAST:], atol=1e-3)
    assert torch.allclose(facts[0, :, 1] * HIGH, torch.tensor([37.0, 100.0]))
    assert (facts[..., 2] == 1).all()


def test_the_future_is_not_read_and_an_empty_past_has_no_cycle() -> None:
    """Values after the past change nothing; without values there is no copy."""
    z = torch.randn(2, 3, TOTAL, generator=torch.Generator().manual_seed(0))
    seen = torch.ones_like(z, dtype=torch.bool)
    seen[1] = False
    other = z.clone()
    other[..., PAST:] = 1e6
    a, b = last_cycle(z, seen, PAST), last_cycle(other, seen, PAST)
    assert all(torch.equal(p, q) for p, q in zip(a, b, strict=True))
    assert not a[0][1].any()
    assert (a[1][1, :, 0] == 1).all() and not a[1][1, :, 2].any()
