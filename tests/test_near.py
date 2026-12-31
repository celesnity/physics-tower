"""The last recorded steps reach the first steps of the forecast, and nothing else does."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from test_new_parts import CPU, KW, args, folder, tower  # noqa: E402

from physics_tower.model import KNOWN, Lpm, LpmConfig  # noqa: E402
from physics_tower.near import STEPS, last_steps, start_share  # noqa: E402
from physics_tower.train import Source, make_batch  # noqa: E402

PATCH = LpmConfig(**KW).patch
NEW = ("near_in", "near_steps", "near_state", "near_out", "near_gate", "near_start")


def batch(tmp_path: Path) -> dict:
    config = LpmConfig(**KW)
    src = Source(folder(tmp_path), "train", 1.0, config)
    return make_batch([src], np.random.default_rng(1), args(), config, CPU, 4)


def shake(net: torch.nn.Module) -> None:
    """Give the new parts weights as after some training."""
    g = torch.Generator().manual_seed(3)
    for name, p in net.named_parameters():
        if name.split(".")[0] in NEW:
            p.data = p.data + 0.3 * torch.randn(p.shape, generator=g)


def test_the_steps_are_the_last_ones_in_order_and_gaps_hold() -> None:
    z = torch.arange(100.0)[None, None].repeat(1, 4, 1)
    seen = torch.ones_like(z, dtype=torch.bool)
    seen[0, 1, 75:80] = False  # the last five steps are hidden
    seen[0, 2, 48:80] = False  # nothing left of the last 32
    seen[0, 3, 48:60] = False  # the oldest are missing
    last, steps, has = last_steps(z, seen, 80)
    assert STEPS == 32 and has.tolist() == [[True, True, False, True]]
    assert last.tolist() == [[79.0, 74.0, 0.0, 79.0]]
    assert torch.equal(steps[0, 0], torch.arange(48.0, 80) - 79)
    assert (steps[0, 1, -6:] == 0).all() and steps[0, 1, 0] == 48 - 74
    assert (steps[0, 2] == 0).all() and (steps[0, 3, :13] == 60 - 79).all()


def test_nothing_after_the_context_and_nothing_hidden_is_read() -> None:
    g = torch.Generator().manual_seed(0)
    z = torch.randn(2, 3, 100, generator=g)
    seen = torch.rand(2, 3, 100, generator=g) > 0.4
    y = torch.where(seen, z, torch.tensor(99.0))
    y[..., 80:] = 77
    for a, b in zip(last_steps(z, seen, 80), last_steps(y, seen, 80), strict=True):
        assert torch.equal(a, b)


def test_the_share_starts_high_and_fades() -> None:
    s = torch.sigmoid(start_share(64))
    assert abs(float(s[0]) - 0.9) < 1e-5 and (s.diff() <= 0).all() and s[31] < 0.04


def test_a_new_tower_starts_at_the_last_value(tmp_path: Path) -> None:
    b = batch(tmp_path)
    plain, new = tower(), tower(near=PATCH)
    new.load_state_dict(plain.state_dict(), strict=False)
    fresh = Lpm(LpmConfig(**KW, near=PATCH)).state_dict()  # the new parts as they start
    old = plain.state_dict()
    new.load_state_dict({k: v for k, v in fresh.items() if k not in old}, strict=False)
    with torch.no_grad():
        q0, q1 = plain(b)["zq"], new(b)["zq"]
        last, _, has = new.near(b, *new.scales(b))
    ctx, known = b["context"], b["role"] == KNOWN
    assert has.any() and known.any() and not has[known].any()
    assert torch.equal(q0[:, :, :ctx], q1[:, :, :ctx])  # the past is never moved
    assert torch.equal(q0[~has], q1[~has])  # nor a command, nor a series without a last value
    mid0, mid1 = q0[:, :, ctx, 4], q1[:, :, ctx, 4]
    assert torch.allclose((mid1 - mid0)[has], 0.9 * (last - mid0)[has], atol=1e-4)
    if q0.shape[2] > ctx + PATCH:
        assert torch.equal(q0[:, :, ctx + PATCH :], q1[:, :, ctx + PATCH :])
    assert (q1.diff(dim=-1) > 0).all()  # still in order


def test_the_future_and_hidden_values_of_a_sensor_change_nothing(tmp_path: Path) -> None:
    b = batch(tmp_path)
    new = tower(near=PATCH)
    shake(new)
    ctx, sensor = b["context"], (b["role"] != KNOWN) & b["valid"]
    c = {k: v.clone() if torch.is_tensor(v) else v for k, v in b.items()}
    spoil = sensor[..., None] & ~b["seen"]
    assert spoil[..., ctx:].any()
    c["values"] = torch.where(spoil, 1e3 + c["values"], c["values"])
    with torch.no_grad():
        assert torch.equal(new(b)["zq"], new(c)["zq"])


def test_the_last_steps_matter_and_only_to_their_own_answer(tmp_path: Path) -> None:
    b = batch(tmp_path)
    new = tower(near=PATCH)
    shake(new)
    with torch.no_grad():
        parts = new.near(b, *new.scales(b))
        h = torch.randn(*b["values"].shape[:2], b["values"].shape[2] // PATCH, new.config.width)
        loc = torch.zeros(b["values"].shape[:2])
        run = lambda n: new.quantiles(h, loc, loc + 1, None, None, n, b["n_future"])["zq"]  # noqa: E731
        other = (parts[0], parts[1].clone(), parts[2])
        i = int(torch.nonzero(parts[2][0]).flatten()[0])
        other[1][0, i, -3] += 1.0
        moved = (run(parts) != run(other)).any(-1).any(-1)
    assert moved[0, i] and int(moved.sum()) == 1


def test_without_the_option_nothing_changes(tmp_path: Path) -> None:
    b = batch(tmp_path)
    net = tower()
    assert not [n for n, _ in net.named_parameters() if n.split(".")[0] in NEW]
    with torch.no_grad():
        assert net.near(b, *net.scales(b)) is None


def test_every_new_part_learns(tmp_path: Path) -> None:
    b = batch(tmp_path)
    new = tower(near=PATCH)
    shake(new)
    new(b)["zq"].square().mean().backward()
    for name, p in new.named_parameters():
        if name.split(".")[0] in NEW:
            assert p.grad is not None and p.grad.abs().sum() > 0, name
