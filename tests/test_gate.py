"""The gate reads no future, knows no units, and mixes the answers as it is told."""

import numpy as np
import pytest
import torch

from physics_tower.gate import (
    AHEAD,
    ANSWERS,
    BLOCKS,
    PAST,
    Gate,
    GatedForecaster,
    blend,
    gate_inputs,
    looks_flat,
    moved_back,
    network,
    neutral_units,
    simple_answers,
    tower_quantiles,
)
from physics_tower.model import Lpm, LpmConfig

N, S, V, TOTAL = 4, 3, 5, PAST + AHEAD
INPUTS = 32
NAMES = ["Pressure", "Temperature", "Current", "Valve_cmd", "Motor_cmd"]
TINY = LpmConfig(width=32, heads=2, head_dim=16, ffn=64, blocks=2)


def windows(seed: int = 0) -> np.ndarray:
    """Return windows of a cycle, two random walks and two commands."""
    x = np.random.default_rng(seed).normal(size=(N, V, TOTAL)).cumsum(2)
    t = np.arange(TOTAL)
    x[:, 0] = np.sin(2 * np.pi * t / 37) + 5
    x[:, 4] = t // 40 % 2
    return x.astype(np.float32)


def quantiles(seed: int) -> np.ndarray:
    """Return random quantiles in order."""
    return np.sort(np.random.default_rng(seed).normal(size=(N, S, AHEAD, 9)), -1)


def gate_state(bias: list[float], noise: float = 0.0) -> dict:
    """Return the state of a gate whose last layer has this bias."""
    torch.manual_seed(0)
    net = network(INPUTS, "small")
    last = net[-1]
    torch.nn.init.normal_(last.weight, std=noise)
    last.bias.data = torch.tensor(bias)
    return {"answers": ANSWERS, "shape": "small", "nets": [net.state_dict()],
            "mu": torch.zeros(INPUTS), "sd": torch.ones(INPUTS)}  # fmt: skip


def only(answer: str) -> Gate:
    """Return a gate that gives one answer all the weight."""
    return Gate(gate_state([30.0 if a == answer else -30.0 for a in ANSWERS]))


def noisy_tower() -> Lpm:
    """Return a small untrained tower with random weights."""
    torch.manual_seed(0)
    tower = Lpm(TINY).eval()
    with torch.no_grad():
        for p in tower.parameters():
            p.add_(0.1 * torch.randn_like(p))
    return tower


def test_the_future_of_the_sensors_is_not_read() -> None:
    """Other values after the past change the truth and nothing else."""
    x, a, b = windows(), quantiles(1), quantiles(2)
    y = x.copy()
    y[:, :S, PAST:] = 1e3
    p, o = gate_inputs(x, S, a, b), gate_inputs(y, S, a, b)
    for k in ("answers", "sight", "last", "spread", "moves"):
        assert np.array_equal(p[k], o[k])
    assert not np.array_equal(p["truth"], o["truth"])


def test_the_planned_commands_are_read() -> None:
    """The fitted model follows another plan."""
    x, a, b = windows(), quantiles(1), quantiles(2)
    y = x.copy()
    y[:, S:, PAST:] = np.roll(y[:, S:, PAST:], 17, 2)
    fit = ANSWERS.index("fitted")
    p, o = (gate_inputs(v, S, a, b)["answers"][:, :, fit] for v in (x, y))
    assert not np.array_equal(p, o)


def test_the_simple_answers() -> None:
    """A cycle is written on; the last value and the mean are those of the past."""
    x = windows()
    answers, facts = simple_answers(x, S)
    _, cycle, last, mean = np.moveaxis(answers, 2, 0)
    assert np.abs(cycle[:, 0] - x[:, 0, PAST:]).max() < 0.02
    assert (facts[:, 0, 2] == 1).all()
    assert np.allclose(last, x[:, :S, PAST - 1 : PAST], rtol=1e-6)
    assert np.allclose(mean[..., 0], x[:, :S, :PAST].mean(2), rtol=1e-4, atol=1e-5)


def test_units_do_not_matter() -> None:
    """Sensors in other units give the same answers in spreads."""
    x, a, b = windows(), quantiles(1), quantiles(2)
    k = np.array([3.0, 0.02, 500.0])[None, :, None]
    y = x.copy()
    y[:, :S] = x[:, :S] * k
    p = gate_inputs(x, S, a, b)
    o = gate_inputs(y, S, a * k[..., None], b * k[..., None])
    assert np.allclose(p["answers"], o["answers"], atol=2e-2)
    assert np.allclose(p["truth"], o["truth"], atol=1e-2)


def test_gaps_a_short_past_and_dead_sensors_stay_finite() -> None:
    """Missing sensors, commands and rows give numbers, dead sensors are left out."""
    x, a, b = windows(), quantiles(1), quantiles(2)
    x[0, 0] = np.nan
    x[1, 1, :PAST] = 4.0
    x[2, :, : PAST - 48] = np.nan
    x[3, S:] = np.nan
    p = gate_inputs(x, S, a, b)
    assert p["sight"].shape == (N, S, BLOCKS, INPUTS)
    assert np.isfinite(p["answers"]).all() and np.isfinite(p["sight"]).all()
    assert not p["usable"][0, 0] and not p["usable"][1, 1]
    alone = gate_inputs(x[:, :S], S, a, b)  # a machine without commands
    assert np.isfinite(alone["sight"]).all()


def test_the_trial_on_the_past_holds_no_future() -> None:
    """The end of the past stands where the future stands."""
    x = windows()
    b = moved_back(x)
    assert np.isnan(b[:, :, :AHEAD]).all()
    assert np.array_equal(b[:, :, PAST:], x[:, :, PAST - AHEAD : PAST])


def test_every_block_has_its_own_weights() -> None:
    """All weight on one answer gives it, block by block."""
    a = torch.randn(1, len(ANSWERS), AHEAD)
    w = torch.zeros(1, BLOCKS, len(ANSWERS))
    w[:, :3, 0] = 1
    w[:, 3:, 4] = 1
    mixed = blend(w, a)
    assert torch.equal(mixed[:, :48], a[:, 0, :48])
    assert torch.equal(mixed[:, 48:], a[:, 4, 48:])


@pytest.mark.parametrize("shape", ["line", "small", "wide"])
def test_a_new_gate_trusts_the_tower(shape: str) -> None:
    """Before the fit the tower has most of the weight on any input."""
    w = network(INPUTS, shape).eval()(torch.randn(3, INPUTS)).softmax(-1)
    assert (w[:, 0] > 0.6).all() and torch.allclose(w[0], w[1])


def test_all_quantiles_move_alike_and_a_dead_sensor_keeps_the_tower() -> None:
    """The width stays that of the tower, the middle is the chosen answer."""
    x, a, b = windows(), quantiles(1), quantiles(2)
    x[1, 1, :PAST] = 4.0
    q, w = only("cycle")(x, S, a, b)
    assert np.allclose(w[..., ANSWERS.index("cycle")], 1)
    assert np.allclose(q[1, 1], a[1, 1])
    assert np.allclose(q[..., 8] - q[..., 0], a[..., 8] - a[..., 0], atol=1e-3)
    p = gate_inputs(x, S, a, b)
    want = (
        p["answers"][0, 0, ANSWERS.index("cycle")] * p["spread"][0, 0] + p["last"][0, 0]
    )
    assert np.allclose(q[0, 0, :, 4], want, atol=1e-3)


def test_a_loaded_gate_has_no_dropout(tmp_path) -> None:  # noqa: ANN001
    """The same input gives the same weights twice, also after a file."""
    torch.save(gate_state([0.0] * 5, noise=1.0), tmp_path / "gate.pt")
    gate = Gate.load(tmp_path / "gate.pt")
    sight = np.random.default_rng(0).normal(size=(50, BLOCKS, INPUTS)).astype(np.float32)
    assert torch.equal(gate.weights(sight), gate.weights(sight))
    assert not any(net.training for net in gate.nets)


def test_a_gate_for_other_answers_is_refused() -> None:
    """The order of the answers is part of the file."""
    with pytest.raises(ValueError, match="answers"):
        Gate({**gate_state([0.0] * 5), "answers": ANSWERS[::-1]})


def test_only_a_sensor_the_tower_takes_for_flat_is_given_in_neutral_units() -> None:
    """Small moves count, a real flat line and normal sensors do not."""
    x = np.random.default_rng(0).normal(size=(2, 6, TOTAL))
    x[:, 1] *= 1e-6
    x[:, 2] = 2000 + 0.3 * x[:, 2]
    x[:, 3] = 5.0
    x[:, 4] = 2000 + 3 * x[:, 4]
    x[0, 5, :200] = np.nan
    flat = looks_flat(x, 6)
    assert flat.tolist() == [[False, True, True, False, False, False]] * 2
    y = x.copy()
    y[:, :, PAST:] = 1e6
    assert np.array_equal(looks_flat(y, 6), flat)


def test_neutral_units_turn_back_and_leave_the_commands() -> None:
    """Value = neutral value times spread plus mean."""
    x = windows()
    out, mean, spread = neutral_units(x, S)
    assert np.allclose(out[:, :S] * spread + mean, x[:, :S], atol=1e-4)
    assert np.array_equal(out[:, S:], x[:, S:])


def test_a_tiny_signal_gets_the_same_forecast_as_a_large_one() -> None:
    """One sensor in units a million times smaller: the forecast scales along."""
    tower, x = noisy_tower(), windows()[:, :1]
    x = (x - x[..., :PAST].mean(2, keepdims=True)) / x[..., :PAST].std(2, keepdims=True)
    a = tower_quantiles(tower, x, 1, NAMES[:1], 10.0)
    b = tower_quantiles(tower, x * 1e-6, 1, NAMES[:1], 10.0)
    assert np.allclose(a, b * 1e6, atol=1e-2)


def test_tower_and_gate_together_never_read_the_future_of_a_sensor() -> None:
    """From raw windows to quantiles in order, with noise in place of the future."""
    model = GatedForecaster(noisy_tower(), Gate(gate_state([0.0] * 5, noise=0.5)))
    x = windows()
    y = x.copy()
    y[:, :S, PAST:] = 1e3
    (q, w), (r, _) = (model.forecast(v, S, NAMES, 10.0) for v in (x, y))
    assert q.shape == (N, S, AHEAD, 9) and w.shape == (N, S, BLOCKS, len(ANSWERS))
    assert np.array_equal(q, r)
    assert (np.diff(q, axis=-1) >= 0).all()
    assert np.allclose(w.sum(-1), 1)
    with pytest.raises(ValueError, match="windows must be"):
        model.forecast(x[..., 1:], S, NAMES, 10.0)


def test_a_machine_without_commands_goes_through_the_gate() -> None:
    """The weights are those of the gate, not all of it on the tower."""
    tower, x = noisy_tower(), windows()[:, :S]
    q, w = GatedForecaster(tower, only("cycle")).forecast(x, S, NAMES[:S], 10.0)
    alone = tower_quantiles(tower, x, S, NAMES[:S], 10.0)
    assert np.allclose(w[..., ANSWERS.index("cycle")], 1)
    assert not np.allclose(q, alone)
    assert np.abs(q[:, 0, :, 4] - x[:, 0, PAST:]).max() < 0.05  # the cycle itself


@pytest.mark.parametrize("series", [V, S])
def test_no_windows_give_an_empty_forecast(series: int) -> None:
    """An empty batch has the shape of a forecast, with and without commands."""
    x, names = windows()[:0, :series], NAMES[:series]
    assert tower_quantiles(noisy_tower(), x, S, names, 10.0).shape == (0, S, AHEAD, 9)
    q, w = GatedForecaster(noisy_tower(), only("tower")).forecast(x, S, names, 10.0)
    assert q.shape == (0, S, AHEAD, 9) and w.shape == (0, S, BLOCKS, len(ANSWERS))
    assert q.dtype == w.dtype == np.float32
