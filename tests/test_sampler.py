"""Scaling, hidden commands and hidden names: the options of the training sampler."""

import argparse
from dataclasses import replace

import numpy as np
import pytest
import torch

from physics_tower.forecast import LpmForecaster, window_arrays
from physics_tower.model import FORECAST, KNOWN, Lpm, LpmConfig, series_scale
from physics_tower.train import Source, make_batch

TINY = LpmConfig(
    width=32, heads=2, head_dim=16, ffn=64, blocks=2, patch=4, name_buckets=64
)
CPU = torch.device("cpu")


def _source(states: np.ndarray, controls: np.ndarray) -> Source:
    src = object.__new__(Source)
    src.name, src.weight, src.step_s = "toy", 1.0, 10.0
    src.states, src.controls = states.astype(np.float32), controls.astype(np.float32)
    src.n_states = states.shape[2]
    v = states.shape[2] + controls.shape[2]
    src.words = np.arange(1, v + 1)[:, None] * np.ones((1, 8), np.int64)
    src.words = src.words.astype(np.int64)
    src.set_reference()
    return src


def _toy(episodes: int = 3, steps: int = 40, controls: int = 1) -> Source:
    rng = np.random.default_rng(0)
    return _source(
        rng.normal(5.0, 2.0, (episodes, steps + 1, 2)),
        rng.normal(0.0, 1.0, (episodes, steps, controls)),
    )


def _args(**changes: float) -> argparse.Namespace:
    base = {
        "context": 24, "horizon": 8, "batch_size": 64, "drop_series": 0.0,
        "mask_share": 0.0, "reference_scale_share": 0.0, "channel_mask_share": 0.0,
        "reference_until_forecast": False, "command_hide_share": 0.0,
        "name_hide_share": 0.0,
    }  # fmt: skip
    return argparse.Namespace(**{**base, **changes})


def _draw(src: Source, config: LpmConfig = TINY, **changes: float) -> dict:
    rng = np.random.default_rng(1)
    return make_batch([src], rng, _args(**changes), config, CPU, 6)


# ------------------------------------------------------------------ scaling


def test_reference_without_the_forecast_steps_ignores_the_future() -> None:
    """Changing every step from the forecast on leaves the given scale unchanged."""
    rng = np.random.default_rng(0)
    states, controls = rng.normal(5, 2, (1, 33, 2)), rng.normal(0, 1, (1, 32, 1))
    later = states.copy()
    later[:, 24:] += 100.0  # an episode of exactly one window: 24 past, 8 future steps
    opts = {"reference_scale_share": 1.0, "batch_size": 2}
    for flag, same in ((True, True), (False, False)):
        a, b = (
            _draw(_source(s, controls), reference_until_forecast=flag, **opts)
            for s in (states, later)
        )
        ok = a["valid"]
        assert torch.allclose(a["loc"][ok], b["loc"][ok]) is same
        assert torch.allclose(a["scale"][ok], b["scale"][ok]) is same


def test_reference_without_the_forecast_steps_reads_the_whole_past() -> None:
    """The given scale is the mean and spread of all steps before the forecast."""
    rng = np.random.default_rng(0)
    states = rng.normal(5, 2, (1, 201, 1)) + np.linspace(0, 50, 201)[None, :, None]
    src = _source(states, np.zeros((1, 200, 1)))
    b = _draw(src, reference_scale_share=1.0, reference_until_forecast=True)
    past = b["truth"][:, 0, :24]
    for i in range(8):
        start = int(np.flatnonzero(src.states[0, :, 0] == float(past[i, 0]))[0])
        want = src.states[0, : start + 24, 0]
        assert float(b["loc"][i, 0]) == pytest.approx(want.mean(), rel=1e-4)
        assert float(b["scale"][i, 0]) == pytest.approx(want.std(), rel=1e-4)


def _scale(x: np.ndarray, rule: str) -> tuple[float, float]:
    v = torch.tensor(x, dtype=torch.float32)[None, None]
    loc, scale = series_scale(v, torch.isfinite(v), v.shape[-1], rule)
    return float(loc), float(scale)


def test_step_rule_keeps_small_changes_on_a_large_offset() -> None:
    """The spread of a signal does not depend on its offset."""
    wave = np.sin(np.arange(64) / 5) * 4
    small, large = _scale(wave, "step")[1], _scale(wave + 95_000, "step")[1]
    assert large == pytest.approx(small, rel=0.01)
    assert _scale(wave + 95_000, "offset")[1] > 10 * small


def test_step_rule_never_goes_below_one_recorded_step() -> None:
    """One flicker of a coarse sensor gives one step, not a tiny spread."""
    x = np.full(64, 20.0)
    x[10] = 20.5
    assert _scale(x, "step")[1] == pytest.approx(0.5)


def test_step_rule_of_a_flat_signal_is_a_small_share_of_its_level() -> None:
    """A signal that never moves still gets a positive spread."""
    assert _scale(np.full(64, 8.0), "step")[1] == pytest.approx(0.009, rel=1e-3)
    assert _scale(np.zeros(64), "step")[1] == pytest.approx(0.001, rel=1e-3)


def test_step_rule_reads_only_visible_values() -> None:
    """A hidden jump does not reach the scale."""
    v = torch.sin(torch.arange(64.0) / 5)[None, None]
    seen = torch.ones_like(v, dtype=torch.bool)
    seen[..., 30:34] = False
    w = v.clone()
    w[..., 30:34] = 1e6
    for a, b in zip(
        series_scale(v, seen, 64, "step"), series_scale(w, seen, 64, "step"), strict=True
    ):
        assert torch.equal(a, b)


def test_a_sensor_without_a_visible_value_is_out_of_the_loss() -> None:
    """No history and no given scale: the series is not a training target."""
    rng = np.random.default_rng(0)
    states = rng.normal(5, 2, (1, 33, 2))
    states[:, :24, 0] = np.nan
    src = _source(states, np.zeros((1, 32, 1)))
    strict = replace(TINY, scale_rule="step")
    b = _draw(src, config=strict, batch_size=2)
    assert not b["valid"][:, 0].any()
    assert not b["loss_where"][:, 0].any()
    assert b["valid"][:, 1].all()
    assert b["loss_where"][:, 1].any()


def _raw(values: list[float], **extra: float) -> dict:
    return {
        "step_seconds": 10,
        "horizon": 8,
        "series": [
            {"name": "p", "role": "target", "values": values, **extra},
            {"name": "t", "role": "observed", "values": list(np.sin(np.arange(24)))},
        ],
    }


def test_the_forecaster_refuses_a_sensor_without_data() -> None:
    """No visible value and no given scale gives NaN, a given scale gives a forecast."""
    fc = LpmForecaster(Lpm(replace(TINY, scale_rule="step")), CPU)
    dead = [float("nan")] * 24
    alive = list(np.cos(np.arange(24)))
    out = fc.many([_raw(dead), _raw(alive), _raw(dead, loc=8.9, scale=0.5)])
    assert np.isnan(out[0]).all()
    assert np.isfinite(out[1]).all()
    assert np.isfinite(out[2]).all()


def test_a_dead_neighbour_does_not_change_the_forecast() -> None:
    """A second sensor without data acts like no second sensor."""
    torch.manual_seed(0)
    model = Lpm(replace(TINY, scale_rule="step"))
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.2)
    fc = LpmForecaster(model, CPU)
    alone = _raw(list(np.cos(np.arange(24))))
    alone["series"] = alone["series"][:1]
    pair = _raw(list(np.cos(np.arange(24))))
    pair["series"][1]["values"] = [float("nan")] * 24
    assert np.allclose(fc.many([alone])[0], fc.many([pair])[0], atol=1e-5)


# ----------------------------------------------------------- hidden commands


def test_hidden_commands_are_forecast_targets() -> None:
    """With share 1 at least one command per window loses its future and is scored."""
    b = _draw(_toy(controls=3), command_hide_share=1.0)
    cmd = b["valid"].clone()
    cmd[:, :2] = False
    hidden = cmd & (b["role"] == FORECAST)
    assert hidden.any(1).float().mean() > 0.6  # noqa: PLR2004 (some windows drop them)
    assert not b["seen"][hidden][:, 24:].any()
    assert b["seen"][hidden][:, :24].all()
    assert b["loss_where"][hidden][:, 24:].all()
    assert not b["loss_where"][hidden][:, :24].any()
    known = cmd & (b["role"] == KNOWN)
    assert known.any()  # some windows hide only part of the commands
    assert b["seen"][known].all()


def test_some_windows_leave_a_hidden_command_out() -> None:
    """In a part of the windows the tower does not even see that a command exists."""
    b = _draw(_toy(controls=1), command_hide_share=1.0, batch_size=400)
    share = 1 - b["valid"][:, 2].float().mean()
    assert 0.1 < share < 0.3  # noqa: PLR2004
    assert b["valid"][:, :2].all()


def test_without_the_option_every_command_is_known() -> None:
    """The default sampler shows every command, as before."""
    b = _draw(_toy(controls=2))
    assert (b["role"][:, 2:4] == KNOWN).all()
    assert b["seen"][:, 2:4].all()


# -------------------------------------------------------------- hidden names


def test_hidden_names_are_empty_and_partly_kept() -> None:
    """Some windows lose every name, some lose a part, the others keep all."""
    b = _draw(_toy(controls=2), name_hide_share=0.6, batch_size=600)
    hidden = (b["names"][:, :4] == 0).all(-1)
    count = hidden.sum(1)
    assert 0.35 < (count == 0).float().mean() < 0.6  # noqa: PLR2004
    assert (count == 4).float().mean() > 0.25  # noqa: PLR2004
    assert ((count > 0) & (count < 4)).any()  # noqa: PLR2004


def test_an_unknown_name_word_adds_nothing() -> None:
    """Words never met in training start at zero, so a new name acts like no name."""
    torch.manual_seed(0)
    model = Lpm(replace(TINY, zero_names=True))
    assert not model.names.weight.any()
    fc = LpmForecaster(model, CPU)
    for p in model.head.parameters():
        torch.nn.init.normal_(p, std=0.2)
    a, b = _raw(list(np.cos(np.arange(24)))), _raw(list(np.cos(np.arange(24))))
    b["series"][0]["name"] = "never_seen_before"
    assert np.allclose(fc.many([a])[0], fc.many([b])[0])


# ------------------------------------------------------- nothing changes by default


def test_the_default_options_draw_the_same_batches() -> None:
    """Old arguments without the new names give the batch of the new defaults."""
    new = _args(drop_series=0.2, mask_share=0.15, reference_scale_share=0.5,
                channel_mask_share=0.25, reference_until_forecast=True)  # fmt: skip
    old = argparse.Namespace(**vars(new))
    for k in ("reference_until_forecast", "command_hide_share", "name_hide_share"):
        delattr(old, k)
    a, b = (
        make_batch([_toy()], np.random.default_rng(3), x, TINY, CPU, 6)
        for x in (new, old)
    )
    for k, x in a.items():
        if torch.is_tensor(x):
            assert torch.allclose(x.float(), b[k].float(), 0, 0, equal_nan=True)


def test_old_run_folders_keep_their_scale_rule() -> None:
    """A config without the new fields means the rule of versions 1 and 2."""
    assert LpmConfig().scale_rule == "offset"
    assert not LpmConfig().zero_names
    arrays = window_arrays(_raw([float("nan")] * 24), LpmConfig(patch=4))
    assert arrays["valid"].all()
