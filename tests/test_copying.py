"""The tower may copy the last cycle of a series, and reads nothing it should not."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from test_new_parts import CPU, KW, args, folder, tower  # noqa: E402

from physics_tower.copying import last_cycle  # noqa: E402
from physics_tower.model import KNOWN, LpmConfig  # noqa: E402
from physics_tower.train import Source, make_batch  # noqa: E402

T = torch.arange(352)
WAVE = (T % 60 < 20).float() + 0.3 * ((T % 60) / 60) ** 2


def test_the_cycle_is_found_and_goes_on() -> None:
    r = torch.Generator().manual_seed(0)
    walk = torch.cumsum(torch.randn(352, generator=r), 0)
    z = torch.stack([WAVE, walk / walk.std(), torch.zeros(352)])[None]
    copy, facts = last_cycle(z, torch.ones_like(z, dtype=torch.bool), 256)
    assert torch.allclose(copy[0, 0], WAVE[256:], atol=1e-6)
    assert facts[0, 0, 0] < 1e-6 and abs(facts[0, 0, 1] * 128 - 60) < 1e-4
    assert facts[0, 1, 0] > 0.05 and (copy[0, 2] == 0).all()  # a walk is badly copied, a still series well


def test_nothing_after_the_context_and_nothing_hidden_is_read() -> None:
    z = torch.stack([WAVE, WAVE.roll(7)])[None].repeat(2, 1, 1)
    seen = torch.ones_like(z, dtype=torch.bool)
    a = last_cycle(z, seen, 256)
    y = z.clone()
    y[..., 256:] = 99
    assert all(torch.equal(p, q) for p, q in zip(a, last_cycle(y, seen, 256), strict=True))
    seen[0, 0, 100:130] = False
    y = z.clone()
    y[0, 0, 100:130] = 99  # hidden values may be anything
    b, c = last_cycle(z, seen, 256), last_cycle(y, seen, 256)
    assert all(torch.equal(p, q) for p, q in zip(b, c, strict=True))
    seen[1] = False
    copy, facts = last_cycle(z, seen, 256)
    assert (facts[1, :, 2] == 0).all() and (copy[1] == 0).all()


def test_a_short_past_says_how_bad_its_copy_is() -> None:
    z = torch.stack([WAVE, (T % 12 < 4).float()])[None]
    seen = torch.ones_like(z, dtype=torch.bool)
    seen[..., :176] = False  # 80 steps are left
    copy, facts = last_cycle(z, seen, 256)
    assert facts[0, 1, 2] == 1 and torch.allclose(copy[0, 1], z[0, 1, 256:])
    assert facts[0, 0, 0] > 0.2  # one and a third cycles of 60: only wrong lags can be judged, and it shows


def test_the_gate_opens_for_the_copy_and_leaves_commands_alone(tmp_path: Path) -> None:
    config = LpmConfig(**KW)
    src = Source(folder(tmp_path), "train", 1.0, config)
    b = make_batch([src], np.random.default_rng(1), args(), config, CPU, 4)
    plain, new = tower(), tower(copy=True)  # with noise: every middle forecast is off zero
    new.load_state_dict(plain.state_dict(), strict=False)
    with torch.no_grad():
        new.copy_in.weight.zero_()  # as a new tower starts
        new.copy_gate.weight.zero_()
        new.copy_gate.bias.fill_(-3.0)
        q0, q1 = plain(b)["zq"], new(b)["zq"]
        copy, facts = new.cycle(b, *new.scales(b))
        ctx, mid = b["context"], q0[:, :, b["context"] :, 4]
        known = b["role"] == KNOWN
        on = (facts[:, :, 0, 2] > 0) & ~known
        assert known.any() and on.any() and (facts[known] == 0).all()
        assert torch.equal(q0[:, :, :ctx], q1[:, :, :ctx])  # the past is never moved
        assert torch.equal(q0[known], q1[known])  # nor is a command, nor a series without a copy
        assert torch.equal(q0[~on], q1[~on])
        moved = q1[:, :, ctx:, 4] - mid
        assert torch.allclose(moved[on], 0.0474 * (copy.flatten(2) - mid)[on], atol=2e-3)
        new.copy_gate.bias.fill_(30.0)
        out = new(b)["zq"]
        assert torch.allclose(out[:, :, ctx:, 4][on], copy.flatten(2)[on], atol=1e-4)
        assert torch.equal(out[~on], q0[~on])
        assert (out.diff(dim=-1) > 0).all()  # still in order


def test_a_hidden_series_without_a_copy_is_left_as_it_is(tmp_path: Path) -> None:
    config = LpmConfig(**KW)
    src = Source(folder(tmp_path), "train", 1.0, config)
    b = make_batch([src], np.random.default_rng(1), args(), config, CPU, 4)
    b["seen"][:, 0, : b["context"]] = False
    plain, new = tower(), tower(copy=True)
    new.load_state_dict(plain.state_dict(), strict=False)
    with torch.no_grad():
        new.copy_in.weight.zero_()
        new.copy_gate.bias.fill_(30.0)
        assert torch.allclose(plain(b)["zq"][:, 0], new(b)["zq"][:, 0], atol=1e-6)


def test_without_the_option_nothing_changes(tmp_path: Path) -> None:
    config = LpmConfig(**KW)
    assert not config.copy and not any("copy" in k for k in tower().state_dict())


EXPECTED = (-4923.1841, 37.52406)  # sums from the first version


def wave(period: int, steps: int) -> torch.Tensor:
    t = torch.arange(steps)
    return (torch.sin(2 * torch.pi * t / period) + (t % period < 20).float())[None, None]


def test_a_day_of_288_steps_is_found_in_a_past_of_512_and_not_in_256() -> None:
    z = wave(288, 608)
    copy, facts = last_cycle(z, torch.ones_like(z, dtype=torch.bool), 512)
    assert torch.allclose(facts[0, 0, 1], torch.tensor(288 / 128))
    assert torch.allclose(copy, z[..., 512:], atol=1e-4)
    z = wave(288, 352)
    _, facts = last_cycle(z, torch.ones_like(z, dtype=torch.bool), 256)
    assert facts[0, 0, 1] <= 1


def test_with_256_steps_the_copy_is_that_of_code_11() -> None:
    g = torch.Generator().manual_seed(0)
    z = torch.randn(4, 3, 352, generator=g).cumsum(-1)
    z[0, 0] = wave(37, 352)[0, 0]
    seen = torch.rand(4, 3, 352, generator=g) > 0.1
    copy, facts = last_cycle(z, seen, 256)
    assert abs(float(copy.sum()) - EXPECTED[0]) < 1e-2 and abs(float(facts.sum()) - EXPECTED[1]) < 1e-3
