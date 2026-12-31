"""A step that sees several machines: rows as drawn alone, empty places that change nothing."""

import copy

import numpy as np
import torch

from physics_tower import train as T
from physics_tower.model import Lpm, LpmConfig

CPU = torch.device("cpu")


def _made(name: str, states: int, controls: int, seed: int) -> T.Source:
    r = np.random.default_rng(seed)
    src = object.__new__(T.Source)
    src.name, src.weight, src.step_s, src.n_states = name, 1.0, 10.0, states
    src.states = r.normal(size=(6, 201, states)).cumsum(1).astype(np.float32)
    src.controls = r.normal(size=(6, 200, controls)).astype(np.float32)
    src.words = r.integers(1, 60, (states + controls, 8))
    src.set_reference()
    return src


def _args(machines: int) -> object:
    return T.parse(["--source", "x", "--out", "y", "--context", "64", "--horizon", "32",
                    "--batch-size", "8", "--copy", "--near", "32", "--machines", str(machines)])  # fmt: skip


def _config() -> LpmConfig:
    return LpmConfig(width=48, heads=2, head_dim=24, ffn=96, blocks=2, name_buckets=64, copy=True, near=32)  # fmt: skip


def _sources() -> list:
    return [_made("a", 3, 1, 0), _made("b", 7, 2, 1), _made("c", 5, 0, 2)]


def test_one_machine_is_the_old_batch() -> None:
    s, c = _sources(), _config()
    a = T.make_batch(s, np.random.default_rng(3), _args(1), c, CPU, 16)
    b = T.mixed_batch(s, np.random.default_rng(3), _args(1), c, CPU, 16)
    assert a.keys() == b.keys()
    for k in a:
        same = torch.equal(a[k].nan_to_num(-7), b[k].nan_to_num(-7)) if torch.is_tensor(a[k]) else a[k] == b[k]
        assert same, k


def test_rows_are_those_drawn_alone() -> None:
    s, c, args = _sources(), _config(), _args(4)
    mixed = T.mixed_batch(s, np.random.default_rng(5), args, c, CPU, 16)
    assert mixed["values"].shape[0] == 8 and len(mixed["source"].split("+")) == 4
    small, rng, at = copy.copy(args), np.random.default_rng(5), 0
    small.batch_size = 2
    for _ in range(4):
        one = T.make_batch(s, rng, small, c, CPU, 16)
        v = one["values"].shape[1]
        for k, x in one.items():
            if torch.is_tensor(x) and x.dim() > 1:
                assert torch.equal(mixed[k][at : at + 2, :v].nan_to_num(-7), x.nan_to_num(-7)), k
            elif torch.is_tensor(x):
                assert torch.equal(mixed[k][at : at + 2], x), k
        assert not mixed["valid"][at : at + 2, v:].any()
        assert not mixed["loss_where"][at : at + 2, v:].any()
        at += 2


def test_empty_places_change_no_answer() -> None:
    s, c, args = _sources(), _config(), _args(4)
    torch.manual_seed(1)
    m = Lpm(c).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
        mixed = T.mixed_batch(s, np.random.default_rng(5), args, c, CPU, 16)
        together = m(mixed)["q"]
        small, rng, at = copy.copy(args), np.random.default_rng(5), 0
        small.batch_size = 2
        for _ in range(4):
            one = T.make_batch(s, rng, small, c, CPU, 16)
            v = one["values"].shape[1]
            assert torch.allclose(m(one)["q"], together[at : at + 2, :v], atol=1e-3, rtol=1e-3)
            at += 2
