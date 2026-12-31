"""A broken gradient changes nothing, and what the training keeps on the way."""

import torch

from physics_tower.train import guarded_step, parse


def _one(bad: bool) -> tuple[torch.nn.Linear, torch.Tensor, float]:
    torch.manual_seed(0)
    m = torch.nn.Linear(3, 1)
    opt = torch.optim.AdamW(m.parameters(), lr=0.1)
    was = m.weight.detach().clone()
    for p in m.parameters():
        p.grad = torch.ones_like(p) * 7
    if bad:
        m.weight.grad[0, 1] = float("nan")
    return m, was, guarded_step(m, opt)


def test_a_good_gradient_moves_the_weights_and_its_length_is_told() -> None:
    m, was, length = _one(bad=False)
    assert not torch.equal(m.weight, was) and abs(length - 14.0) < 1e-3


def test_a_broken_gradient_is_left_out() -> None:
    m, was, length = _one(bad=True)
    assert torch.equal(m.weight, was) and length != length


def test_the_option_to_keep_weights() -> None:
    base = ["--source", "x", "--out", "y"]
    assert parse(base).keep_every == 0 and parse([*base, "--keep-every", "25000"]).keep_every == 25000
