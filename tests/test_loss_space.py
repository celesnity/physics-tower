"""The training loss in asinh units: one wild sensor cannot rule a batch, and the best answer stays the same quantile."""

import argparse

import torch

from physics_tower.model import LEVELS, pinball
from physics_tower.train import loss_units, pair_loss, parse


def _args(space: str) -> argparse.Namespace:
    return argparse.Namespace(loss_space=space)


def _loss(zq: torch.Tensor, truth: torch.Tensor, space: str) -> float:
    a, b = loss_units(zq, truth, _args(space))
    return float(pinball(a, b, torch.ones_like(truth, dtype=torch.bool)))


def test_plain_changes_nothing() -> None:
    zq, truth = torch.randn(2, 3, 32, 9).sort(-1).values, torch.randn(2, 3, 32)
    a, b = loss_units(zq, truth, _args("plain"))
    assert a is zq and b is truth
    a, b = loss_units(zq, truth, None)
    assert a is zq and b is truth


def test_one_wild_sensor_does_not_rule_the_batch() -> None:
    zq, truth = torch.zeros(1, 100, 32, 9), torch.randn(1, 100, 32)
    wild = truth.clone()
    wild[0, 0] = 1e6
    assert _loss(zq, wild, "plain") > 1000 * _loss(zq, truth, "plain")
    assert _loss(zq, wild, "asinh") < 1.3 * _loss(zq, truth, "asinh")


def test_the_best_constant_is_the_same_quantile() -> None:
    torch.manual_seed(0)
    draws = (torch.randn(20000) * 1.5).exp()  # skewed
    grid = torch.linspace(0.05, 12, 1200)
    for k, level in enumerate(LEVELS):
        e = torch.asinh(draws)[None] - torch.asinh(grid)[:, None]
        best = grid[torch.maximum(level * e, (level - 1) * e).mean(1).argmin()]
        assert abs(float((draws < best).float().mean()) - level) < 0.02, k


def test_pairs_are_measured_in_the_same_units() -> None:
    batch = {"paired": torch.tensor([True, False]), "context": 0, "valid": torch.ones(2, 4, dtype=torch.bool)}
    batch["loss_where"] = torch.ones(2, 4, 16, dtype=torch.bool)
    zq, truth = torch.zeros(2, 4, 16, 9), torch.zeros(2, 4, 16)
    truth[0, 0] = 1e6
    plain = float(pair_loss(*loss_units(zq, truth, _args("plain")), batch))
    calm = float(pair_loss(*loss_units(zq, truth, _args("asinh")), batch))
    assert plain > 1e5 and calm < 5


def test_the_option_is_known_and_off_by_default() -> None:
    base = ["--source", "x", "--out", "y"]
    assert parse(base).loss_space == "plain"
    assert parse([*base, "--loss-space", "asinh"]).loss_space == "asinh"
