"""The tower reads any series set, never sees hidden values, and learns a toy series."""

import numpy as np
import torch

from physics_tower.block import RMSNorm
from physics_tower.forecast import LpmForecaster
from physics_tower.model import (
    FORECAST,
    KNOWN,
    Lpm,
    LpmConfig,
    name_words,
    pinball,
)

TINY = LpmConfig(
    width=32, heads=2, head_dim=16, ffn=64, blocks=2, patch=4, name_buckets=64
)


def _batch(v: int, t: int = 32, future: int = 8, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    values = torch.randn(2, v, t, generator=g)
    seen = torch.ones(2, v, t, dtype=torch.bool)
    seen[:, 0, t - future :] = False  # the target's future is unknown
    role = torch.full((2, v), FORECAST)
    role[:, -1] = KNOWN
    return {
        "values": values,
        "seen": seen,
        "valid": torch.ones(2, v, dtype=torch.bool),
        "role": role,
        "names": torch.zeros(2, v, TINY.max_name_words, dtype=torch.long),
        "step_s": torch.full((2,), 10.0),
        "n_future": future // TINY.patch,
        "context": t - future,
    }


def test_a_new_norm_has_scale_one_and_a_zero_weight() -> None:
    """Saved weights hold the scale minus one: a new norm stores zeros."""
    norm = RMSNorm(4)
    assert not norm.weight.any()
    assert torch.allclose(norm(torch.full((1, 4), 3.0)), torch.ones(1, 4))


def test_any_series_count_gives_quantiles_of_every_step() -> None:
    """Three and five series both work; quantiles are monotone in the level."""
    model = Lpm(TINY)
    for v in (3, 5):
        q = model(_batch(v))["q"]
        assert q.shape == (2, v, 32, 9)
        assert bool((q[..., 1:] >= q[..., :-1]).all())


def test_hidden_values_do_not_reach_the_output() -> None:
    """Changing a hidden future value of the target leaves every output unchanged."""
    torch.manual_seed(0)
    model = Lpm(TINY)
    for p in model.parameters():  # leave the zero init so the check is not trivial
        torch.nn.init.normal_(p, std=0.2)
    a = _batch(3)
    b = {**a, "values": a["values"].clone()}
    b["values"][:, 0, -8:] += 100.0
    assert torch.allclose(model(a)["q"], model(b)["q"], atol=1e-5)


def test_a_known_future_control_changes_the_forecast() -> None:
    """The future of a control is read: changing it moves the target's forecast."""
    torch.manual_seed(1)
    model = Lpm(TINY)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.2)
    a = _batch(3)
    b = {**a, "values": a["values"].clone()}
    b["values"][:, -1, -8:] += 5.0
    assert not torch.allclose(model(a)["q"][:, 0, -8:], model(b)["q"][:, 0, -8:])


def test_training_lowers_the_pinball_loss_of_a_sine() -> None:
    """A few steps on a sine forecast lower the loss on the hidden future."""
    torch.manual_seed(0)
    model = Lpm(TINY)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    t = torch.arange(32).float()
    batch = _batch(2)
    batch["values"] = torch.stack([torch.sin(t / 3), torch.cos(t / 3)])[None].repeat(
        2, 1, 1
    )
    where = ~batch["seen"]
    losses = []
    for _ in range(60):
        out = model(batch)
        truth = (batch["values"] - out["loc"][..., None]) / out["scale"][..., None]
        loss = pinball(out["zq"], truth, where)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert losses[-1] < 0.5 * losses[0]


def test_forecaster_answers_a_raw_window(tmp_path) -> None:  # noqa: ANN001
    """A raw window with any history and horizon gives (horizon, 3) of the target."""
    model = Lpm(TINY)
    fc = LpmForecaster(model, torch.device("cpu"))
    raw = {
        "step_seconds": 10,
        "horizon": 7,
        "series": [
            {
                "name": "Pressure",
                "role": "target",
                "values": list(np.sin(np.arange(13))),
            },
            {"name": "Oil_temperature", "role": "observed", "values": [1.0] * 13},
            {
                "name": "Compressor_on",
                "role": "control",
                "values": [0.0] * 13,
                "future": [1.0] * 7,
            },
        ],
    }
    out = fc.many([raw, raw])
    assert [o.shape for o in out] == [(7, 3), (7, 3)]


def test_name_words_split_case_and_symbols() -> None:
    """``Oil_temperature`` and ``OilTemperature`` give the same words."""
    assert name_words("Oil_temperature", 64, 4) == name_words("OilTemperature", 64, 4)
    assert name_words("x", 64, 4)[1:] == [0, 0, 0]


def test_given_scale_and_hidden_target_history_change_the_input() -> None:
    """A given loc/scale replaces the window's; hiding the target's history removes it."""
    torch.manual_seed(2)
    model = Lpm(TINY)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.2)
    fc = LpmForecaster(model, torch.device("cpu"))
    past = list(np.sin(np.arange(16)))
    base = {
        "step_seconds": 10,
        "horizon": 8,
        "series": [
            {"name": "p", "role": "target", "values": past},
            {"name": "c", "role": "control", "values": [0.0] * 16, "future": [1.0] * 8},
        ],
    }

    def with_target(**extra: float) -> dict:
        return {**base, "series": [{**base["series"][0], **extra}, base["series"][1]]}

    plain = fc.many([base])[0]
    assert not np.allclose(plain, fc.many([with_target(loc=5.0, scale=2.0)])[0])
    hidden = with_target(hide_last=16, loc=0.0, scale=1.0)
    changed = {**hidden, "series": [{**hidden["series"][0], "values": [9.0] * 16},
                                    hidden["series"][1]]}  # fmt: skip
    assert np.allclose(fc.many([hidden])[0], fc.many([changed])[0], atol=1e-5)


def _toy_source() -> object:
    """Return a ``train.Source`` built in memory: 3 episodes, 2 states, 1 control."""
    from physics_tower.train import Source  # noqa: PLC0415

    src = object.__new__(Source)
    rng = np.random.default_rng(0)
    src.name, src.weight, src.step_s, src.n_states = "toy", 1.0, 10.0, 2
    src.states = rng.normal(5.0, 2.0, (3, 41, 2)).astype(np.float32)
    src.controls = rng.normal(0.0, 1.0, (3, 40, 1)).astype(np.float32)
    src.words = np.zeros((3, TINY.max_name_words), np.int64)
    both = np.concatenate([src.states[:, :-1], src.controls], -1)
    src.ref_loc, src.ref_scale = both.mean(1), both.std(1)
    return src


def test_reference_scale_and_channel_mask_in_training_batches() -> None:
    """Reference windows carry the episode scale; a masked series is wholly unseen."""
    import argparse  # noqa: PLC0415

    from physics_tower.train import make_batch  # noqa: PLC0415

    args = argparse.Namespace(context=24, horizon=8, batch_size=6, drop_series=0.0,
                              mask_share=0.0, reference_scale_share=1.0,
                              channel_mask_share=1.0)  # fmt: skip
    b = make_batch([_toy_source()], np.random.default_rng(1), args, TINY,
                   torch.device("cpu"), 4)  # fmt: skip
    assert bool(torch.isfinite(b["loc"][b["valid"]]).all())
    states = b["role"] == FORECAST
    unseen = ~b["seen"].any(-1) & states & b["valid"]
    assert unseen.sum(1).tolist() == [1] * 6
    assert bool(b["loss_where"][unseen][:, :24].any())


def test_latent_predictor_starts_as_identity_and_trains() -> None:
    """A new predictor returns the encoder state; its loss has gradients."""
    import argparse  # noqa: PLC0415
    from dataclasses import replace  # noqa: PLC0415

    from physics_tower.train import make_batch, step_loss  # noqa: PLC0415

    torch.manual_seed(3)
    model = Lpm(replace(TINY, predictor_blocks=2))
    batch = _batch(3)
    assert torch.allclose(model(batch)["q"], model(batch, latent=True)["q"])
    args = argparse.Namespace(context=24, horizon=8, batch_size=4, drop_series=0.0,
                              mask_share=0.3, reference_scale_share=0.5,
                              channel_mask_share=0.5, jepa_weight=1.0, sigreg_weight=0.05,
                              jepa_decode_weight=1.0)  # fmt: skip
    b = make_batch([_toy_source()], np.random.default_rng(2), args, model.config,
                   torch.device("cpu"), 4)  # fmt: skip
    loss, parts = step_loss(model, b, args)
    loss.backward()
    assert {"jepa_mse", "sigreg", "jepa_decode"} <= set(parts)
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model.predictor.parameters()
    )
