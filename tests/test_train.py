"""Batches scaled by the past alone, steps that see several machines, and the guard."""

import argparse
import math

import numpy as np
import pytest
import torch

from physics_tower import train
from physics_tower.model import FORECAST, Lpm, LpmConfig

TINY = LpmConfig(
    width=32, heads=2, head_dim=16, ffn=64, blocks=2, patch=4, name_buckets=64
)
CPU = torch.device("cpu")
PAST, WIDE = 24, 6


def settings(*extra: str) -> argparse.Namespace:
    """Return the parsed options of a small run."""
    small = [
        "--context",
        str(PAST),
        "--horizon",
        "8",
        "--patch",
        "4",
        "--batch-size",
        "8",
    ]
    return train.parse(["--source", "x", "--out", "y", *small, *extra])


def source(states: np.ndarray, controls: int = 1, name: str = "toy") -> train.Source:
    """Return a source in memory; its step length is its number of sensors."""
    src = object.__new__(train.Source)
    rng = np.random.default_rng(9)
    episodes, steps, sensors = states.shape
    src.name, src.weight, src.step_s, src.n_states = name, 1.0, float(sensors), sensors
    src.states = states.astype(np.float32)
    src.controls = rng.normal(size=(episodes, steps - 1, controls)).astype(np.float32)
    src.words = rng.integers(1, 60, (sensors + controls, TINY.max_name_words))
    both = np.concatenate([src.states[:, :-1], src.controls], -1)
    src.ref_loc, src.ref_scale = both.mean(1), both.std(1)
    return src


def walk(sensors: int, steps: int = 201, seed: int = 0) -> np.ndarray:
    """Return six episodes of random walks."""
    return np.random.default_rng(seed).normal(size=(6, steps, sensors)).cumsum(1)


def draw(src: train.Source, *extra: str) -> dict:
    """Return one batch of this source, always the same draws."""
    args = settings("--reference-scale-share", "1", "--drop-series", "0", *extra)
    return train.make_batch([src], np.random.default_rng(1), args, TINY, CPU, WIDE)


@pytest.mark.parametrize("hide", ["0", "1"])
def test_the_scale_of_a_window_never_holds_the_steps_to_forecast(hide: str) -> None:
    """By default other values from the forecast on change neither level nor spread."""
    states = walk(2, steps=33)  # an episode of exactly one window
    later = states.copy()
    later[:, PAST:] += 100.0
    share = ("--channel-mask-share", hide)
    a, b = (draw(source(s), *share) for s in (states, later))
    sensors = a["valid"] & (a["role"] == FORECAST)
    assert torch.isfinite(a["loc"][sensors]).all()
    for k in ("loc", "scale"):
        assert torch.equal(a[k][sensors], b[k][sensors])
    old = ("--no-reference-until-forecast", *share)
    a, b = (draw(source(s), *old) for s in (states, later))
    assert not torch.allclose(a["loc"][sensors], b["loc"][sensors])


def test_the_scale_reads_the_whole_past_of_the_episode() -> None:
    """Also the steps before the window count."""
    states = np.linspace(0, 50, 201)[None, :, None] + 0.1 * walk(1)[:1]
    src = source(states)
    b = draw(src)
    for i in range(len(b["loc"])):
        first = float(b["truth"][i, 0, 0])
        end = int(np.flatnonzero(src.states[0, :, 0] == first)[0]) + PAST
        want = src.states[0, :end, 0]
        assert float(b["loc"][i, 0]) == pytest.approx(want.mean(), rel=1e-4)
        assert float(b["scale"][i, 0]) == pytest.approx(want.std(), rel=1e-4)


def test_a_sensor_without_a_past_is_not_in_the_loss() -> None:
    """Without a value before the forecast there is no scale to measure an error with."""
    states = walk(2, steps=33)
    states[:, :PAST, 1] = np.nan
    b = draw(source(states))
    assert b["loss_where"][:, 0].any() and not b["loss_where"][:, 1].any()


def three() -> list[train.Source]:
    """Return three machines of different width."""
    return [source(walk(n, seed=n), name=f"m{n}") for n in (2, 3, 5)]


def test_one_machine_a_step_is_the_plain_batch() -> None:
    """The default draws the same batch as before."""
    a, b = (
        make(three(), np.random.default_rng(3), settings(), TINY, CPU, WIDE)
        for make in (train.make_batch, train.mixed_batch)
    )
    assert a.keys() == b.keys()
    for k, x in a.items():
        if torch.is_tensor(x):
            assert torch.allclose(x.float(), b[k].float(), 0, 0, equal_nan=True), k
        else:
            assert x == b[k], k


def test_the_rows_of_a_mixed_step_are_those_drawn_alone() -> None:
    """Four machines of two windows each, every one with its own step length."""
    mixed = train.mixed_batch(
        three(), np.random.default_rng(5), settings("--machines", "4"), TINY, CPU, WIDE
    )
    assert len(mixed["values"]) == 8
    rng, small = np.random.default_rng(5), settings("--batch-size", "2")
    names = []
    for at in range(0, 8, 2):
        one = train.make_batch(three(), rng, small, TINY, CPU, WIDE)
        names.append(one["source"])
        for k, x in one.items():
            if torch.is_tensor(x):
                got = mixed[k][at : at + 2]
                if x.dim() > 1 and got.shape[1] > x.shape[1]:  # padded to the widest machine
                    assert not mixed["valid"][at : at + 2, x.shape[1] :].any()
                    got = got[:, : x.shape[1]]
                assert torch.allclose(got.float(), x.float(), 0, 0, equal_nan=True), k
    assert mixed["source"] == "+".join(names)
    assert len(set(names)) > 1 and len(mixed["step_s"].unique()) == len(set(names))


def test_empty_places_change_neither_answer_nor_loss() -> None:
    """Other values in the places of a narrow machine are never read."""
    args = settings("--machines", "4")
    a = train.mixed_batch(three(), np.random.default_rng(5), args, TINY, CPU, WIDE)
    empty = ~a["valid"]
    assert empty.any() and not a["loss_where"][empty].any()
    b = {**a, "values": a["values"].clone(), "truth": a["truth"].clone(),
         "names": a["names"].clone()}  # fmt: skip
    b["values"][empty], b["truth"][empty], b["names"][empty] = 1e3, 1e3, 7
    b["seen"], b["loss_where"] = a["seen"] | empty[..., None], a["loss_where"].clone()
    b["loss_where"][empty] = True
    torch.manual_seed(0)
    model = Lpm(TINY)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.1 * torch.randn_like(p))
        assert torch.allclose(model(a)["q"][~empty], model(b)["q"][~empty], atol=1e-4)
        assert torch.allclose(train.step_loss(model, a)[0], train.step_loss(model, b)[0])


@pytest.mark.parametrize("machines", ["0", "3"])
def test_the_batch_must_split_evenly(machines: str) -> None:
    """Eight windows cannot come from three machines alike."""
    with pytest.raises(SystemExit):
        settings("--machines", machines)


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_a_gradient_that_is_not_finite_is_left_out(bad: float) -> None:
    """The weights stay, and the next good gradient moves them."""
    net = torch.nn.Linear(3, 1)
    opt = torch.optim.AdamW(net.parameters(), lr=0.1)
    was = net.weight.detach().clone()
    for value, moves in ((bad, False), (7.0, True)):
        for p in net.parameters():
            p.grad = torch.full_like(p, 7.0)
        net.weight.grad[0, 1] = value
        length = train.guarded_step(net, opt)
        assert math.isfinite(length) is moves  # NaN: the step was left out
        assert torch.equal(net.weight, was) is not moves
    assert torch.isfinite(net.weight).all()
