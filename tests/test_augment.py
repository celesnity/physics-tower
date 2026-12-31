"""Other views of a recorded window: nothing without the option, nothing false with it."""

import argparse
import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from physics_tower import augment
from physics_tower import train as T
from physics_tower.fitted import fit_forecast
from physics_tower.logs import file_sha256
from physics_tower.model import FORECAST, KNOWN, LpmConfig
from physics_tower.train import Source, evaluate, make_batch, parse

sys.path.insert(0, str(Path(__file__).parent))
from test_new_parts import CPU, KW, args, folder, tower  # noqa: E402

CHANCES = ("P_STEP", "P_UNITS", "P_MIRROR", "P_FAULTS", "P_FEWER")
FLOW, POWER, LEVEL, ROOM, PUMP, VALVE = range(6)  # rows of the plant below
C, H = 64, 32  # context and horizon of ``args``
OLD = Path(__file__).parents[2] / "code-8/physics_tower/train.py"
EVERYTHING = dict(command_hide_share=0.5, name_hide_share=0.5, mask_blocks=True)


def plant(tmp: Path, steps: int = 720, gaps: float = 0.0) -> Path:
    """Write a plant: Flow and Power follow the valve and the pump one row later, exactly.

    Episodes 2k and 2k + 1 part at row 400 (of 720).
    """
    r, out, e, fork = np.random.default_rng(0), tmp / "plant", 8, steps * 5 // 9
    out.mkdir()
    pump = (r.random((e, steps // 20)) < 0.5).repeat(20, 1).astype(float)
    valve = (100 * r.random((e, steps // 9 + 1))).repeat(9, 1)[:, :steps]
    noise = r.normal(size=(e, steps + 1, 2))
    for x in (pump, valve, noise):
        x[1::2, :fork] = x[::2, :fork]
    x = np.zeros((e, steps + 1, 4))
    x[:, 0] = 10, 0, 50, 20
    for t in range(steps):
        x[:, t + 1, FLOW] = 10 + 2 * valve[:, t]
        x[:, t + 1, POWER] = 3 * pump[:, t]
        x[:, t + 1, LEVEL] = 0.98 * x[:, t, LEVEL] + 0.02 * valve[:, t] + noise[:, t, 0]
        x[:, t + 1, ROOM] = 20 + np.sin(t / 30) + 0.1 * noise[:, t, 1]
    if gaps:
        x[r.random(x.shape) < gaps] = np.nan
    files = {}
    for split in ("train", "val"):
        p = out / f"{split}.npz"
        np.savez(p, observations=x.astype(np.float32), pair=np.arange(e) ^ 1, fork=np.full(e, fork),
                 controls=np.stack([pump, valve], -1).astype(np.float32))  # fmt: skip
        files[split] = {"size": p.stat().st_size, "sha256": file_sha256(p)}
    m = {"states": ["Flow", "Power", "Level", "Room"], "controls": ["Pump_cmd", "Valve_cmd"],
         "step_time": 10.0, "time_unit": "s", "files": files}  # fmt: skip
    (out / "manifest.json").write_text(json.dumps(m))
    return out


@pytest.fixture
def only(monkeypatch: pytest.MonkeyPatch):  # noqa: ANN201
    """Return a function that makes the named changes certain and the others impossible."""

    def choose(*names: str) -> None:
        for n in CHANCES:
            monkeypatch.setattr(augment, n, float(n in names))

    return choose


@pytest.fixture
def views(monkeypatch: pytest.MonkeyPatch) -> list:
    """Return the list of (view, episode, start) of every window that was read as a view."""
    out, real = [], T.read_view

    def spy(src: Source, view: object, episode: int, ref: int, start: int, *rest: object) -> tuple:
        out.append((view, episode, start))
        return real(src, view, episode, ref, start, *rest)

    monkeypatch.setattr(T, "read_view", spy)
    return out


def source(path: Path, config: LpmConfig, split: str = "train") -> Source:
    return Source(path, split, 1.0, config)


def draw(src: Source, config: LpmConfig, seed: int = 1, **changes: object) -> dict:
    """Return a batch of 64 windows, all of them views, nothing hidden or masked."""
    base = dict(batch_size=64, augment=[(src.name, 1.0)], mask_share=0.0, drop_series=0.0,
                channel_mask_share=0.0, reference_scale_share=1.0, reference_until_forecast=True)  # fmt: skip
    return make_batch([src], np.random.default_rng(seed), args(**base | changes), config, CPU, 16)


def rows(src: Source, episode: int, start: int, stop: int) -> np.ndarray:
    """Return the recorded rows (V, stop - start), sensors first, NaN before the episode."""
    out = np.full((len(src.names), stop - start), np.nan)
    both = np.concatenate([src.states[episode, :-1], src.controls[episode]], -1).T
    out[:, max(-start, 0) :] = both[:, max(start, 0) : stop]
    return out


def slow(src: Source, view: augment.View, episode: int, start: int) -> np.ndarray:
    """Return the window (V, C + H) in recorded units: k rows up to the first of a step for
    a sensor, k rows from it on for a command; the last of them or, for a mean, all.
    """
    k, n = view.every, C + H
    x = rows(src, episode, start - k + 1, start + k * n)
    groups = [np.stack([x[:, i : i + k] for i in range(first, first + k * n, k)], 1) for first in (0, k - 1)]
    x = np.concatenate([groups[0][:4], groups[1][4:]])
    out = x[..., -1].copy()
    if view.mean:
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out[[0, 1, 2, 3, 5]] = np.nanmean(x[[0, 1, 2, 3, 5]], -1)
    return out


def same(a: dict, b: dict, keys: list | None = None) -> bool:
    """Whether two batches are equal bit for bit, keys and types included."""
    return a.keys() == b.keys() and all(
        a[k].dtype == b[k].dtype and torch.equal(a[k].nan_to_num(-7), b[k].nan_to_num(-7))
        if torch.is_tensor(a[k])
        else a[k] == b[k]
        for k in keys or a
    )


# ------------------------------------------------------------------ nothing without it


@pytest.mark.skipif(not OLD.exists(), reason="the code before this change is not beside it")
@pytest.mark.parametrize("extra", [{}, EVERYTHING, {"pair_share": 0.7}, {"random_past": 16, "least_history": 32}])
def test_without_the_option_a_batch_is_the_old_one_bit_for_bit(tmp_path: Path, extra: dict) -> None:
    """The same arrays and the same state of the generator as the code before this change."""
    spec = importlib.util.spec_from_file_location("old_train", OLD)
    old = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    config = LpmConfig(**KW, fitted=128, scale_rule="free", untold=True)
    a, b = (m.Source(plant(tmp_path / n), "train", 1.0, config) for m, n in ((old, "a"), (T, "b"))
            if (tmp_path / n).mkdir() is None)  # fmt: skip
    r, q, s = (np.random.default_rng(5) for _ in range(3))
    for _ in range(6):
        x = old.make_batch([a], r, args(**extra), config, CPU, 16)
        assert same(x, make_batch([b], q, args(**extra), config, CPU, 16))
        assert same(x, make_batch([b], s, args(**extra, augment=[("other", 1.0)]), config, CPU, 16))
        assert r.bit_generator.state == q.bit_generator.state == s.bit_generator.state


def test_the_share_counts_windows_of_the_named_source_only(tmp_path: Path, views: list) -> None:
    config = LpmConfig(**KW)
    a, b = source(plant(tmp_path), config), source(folder(tmp_path), config)
    for seed in range(10):
        draw(a, config, seed, augment=[("plant", 0.3)])
    assert 0.2 < len(views) / 640 < 0.4
    views.clear()
    draw(b, config, augment=[("plant", 0.3)])
    assert not views


def test_the_option_names_a_source_and_a_share() -> None:
    base = ["--source", "/x/plant@2", "--source", "/x/tank", "--out", "x"]
    assert parse(base).augment == []
    assert parse([*base, "--augment", "plant@0.5", "--augment", "tank"]).augment == [("plant", 0.5), ("tank", 1.0)]
    for wrong in ("plan@0.5", "plant@0", "plant@1.5", "plant@x"):
        with pytest.raises(SystemExit):
            parse([*base, "--augment", wrong])


def test_the_validation_reads_the_record_as_it_is(tmp_path: Path, views: list) -> None:
    model = tower()
    a = args(augment=[("plant", 1.0)], eval_batches=2)
    evaluate(model, [source(plant(tmp_path), model.config)], a, model.config, CPU, 16)
    assert not views


# ------------------------------------------------------------------ 1. another step


def test_a_slower_step_is_told_and_commands_still_act_one_step_later(tmp_path: Path, only, views: list) -> None:  # noqa: ANN001
    """Every k-th row or means; Flow and Power answer the command of the step before, exactly."""
    only("P_STEP")
    config = LpmConfig(**KW)
    src = source(plant(tmp_path), config)
    b = draw(src, config)
    x, seen, kinds = b["truth"].double().numpy(), b["seen"][:, VALVE].numpy(), set()
    for i, (view, e, start) in enumerate(views):
        kinds.add((view.every, view.mean))
        assert float(b["step_s"][i]) == 10.0 * view.every
        want = slow(src, view, e, start)
        ok = seen[i] & np.isfinite(want).all(0)
        assert ok[C - C // 4 :].all()
        assert np.allclose(x[i, :, ok], want[:, ok].T, atol=1e-3)
        now, next_ = np.flatnonzero(ok)[1:-1], np.flatnonzero(ok)[2:]
        assert np.allclose(x[i, FLOW, next_], 10 + 2 * x[i, VALVE, now], atol=1e-2)
        if not view.mean:
            assert np.allclose(x[i, POWER, next_], 3 * x[i, PUMP, now], atol=1e-4)
    assert kinds == {(k, m) for k in (2, 3, 4, 6) for m in (False, True)}


def test_the_reference_of_a_slower_step_is_that_of_its_own_past(tmp_path: Path, only, views: list) -> None:  # noqa: ANN001
    only("P_STEP")
    config = LpmConfig(**KW)
    src = source(plant(tmp_path), config)
    b = draw(src, config)
    for i, (view, e, start) in enumerate(views):
        now, k = start + C * view.every, view.every
        t = np.arange(now - k, -1, -k)  # the rows that are read before the forecast
        x = src.states[e].astype(float)
        past = np.stack([x[max(j - k + 1, 0) : j + 1].mean(0) if view.mean else x[j] for j in t])
        assert np.allclose(b["loc"][i, :4], past.mean(0), rtol=1e-3)
        assert np.allclose(b["scale"][i, :4], past.std(0), rtol=1e-3)


def test_a_short_episode_gives_only_the_steps_it_holds(tmp_path: Path, only, views: list) -> None:  # noqa: ANN001
    """At least a quarter of the past is there, the rest is missing, not made up."""
    only("P_STEP")
    config = LpmConfig(**KW)
    b = draw(source(plant(tmp_path, steps=180), config), config)
    assert {v.every for v, _, _ in views} == {2, 3}  # (16 + 32) * 4 > 180
    n = b["seen"][:, ROOM, :C].sum(1)
    assert n.min() >= C // 4 and n.min() < C
    views.clear()
    draw(source(folder(tmp_path, steps=100), config), config)
    assert {v.every for v, _, _ in views} == {2}


# ------------------------------------------------------------------ 2. units


@pytest.mark.parametrize("until", [True, False])
def test_other_units_move_values_truth_and_reference_together(tmp_path: Path, only, views: list, until: bool, monkeypatch) -> None:  # noqa: ANN001
    """In spreads of the reference every window is the recorded one; factor and offset vary."""
    only("P_UNITS")
    monkeypatch.setattr(T, "SMALLEST", 0.0)  # the whole range of factors; the floor has its own test
    config = LpmConfig(**KW)
    src = source(plant(tmp_path), config)
    b = draw(src, config, reference_until_forecast=until)
    z = (b["truth"] - b["loc"][..., None]) / b["scale"][..., None]
    factors = []
    for i, (view, e, start) in enumerate(views):
        assert view.every == 1 and float(b["step_s"][i]) == 10.0
        raw = rows(src, e, start, start + C + H)
        ref = src.past_reference(e, start + C) if until else (src.ref_loc[e], src.ref_scale[e])
        moved = ref[1] > 0
        assert np.allclose(z[i][moved], ((raw - ref[0][:, None])[moved] / ref[1][moved, None]), atol=2e-2)
        size = src.past_reference(e, start + C)[1]  # the offset is sized by the past, always
        fits = [np.polyfit(raw[k], b["truth"][i, k].double().numpy(), 1) for k in (FLOW, LEVEL, ROOM)]
        factors.append([g for g, _ in fits] + [abs(o) / g / size[k] for k, (g, o) in zip((FLOW, LEVEL, ROOM), fits, strict=True)])
        assert np.allclose(b["truth"][i, 4:], raw[4:])  # commands keep theirs
        for k in np.flatnonzero(raw[:4].std(1) > 0):  # no sensor does, on/off ones included
            gain, shift = np.polyfit(raw[k], b["truth"][i, k].double().numpy(), 1)
            assert abs(gain - 1) > 1e-4 and abs(shift) > 1e-6
    f, far = np.split(np.array(factors), 2, 1)
    assert f.min() > 0 and f.max() / f.min() > 1e4 and (f.std(1) > 0).all()
    assert 0.9 < far.min() < 3 and 100 < far.max() < 330
    assert torch.equal(b["values"], b["truth"])
    assert (b["names"] != 0).any(-1).all()


def test_the_fitted_forecast_is_in_the_new_units(tmp_path: Path, only, views: list) -> None:  # noqa: ANN001
    """The long past of the fitted model gets the same factor and offset as the window."""
    only("P_UNITS", "P_MIRROR")
    config = LpmConfig(**KW, fitted=128)
    src = source(plant(tmp_path), config)
    b = draw(src, config)
    for i, (_, e, start) in enumerate(views[:16]):
        past = torch.tensor(src.past(e, start + C, 128))[None]
        future = torch.tensor(rows(src, e, start + C, start + C + H), dtype=torch.float32)[None]
        want = fit_forecast(past, future, b["role"][i : i + 1])["fit"][0]
        raw = rows(src, e, start, start + C + H)
        for k in (FLOW, LEVEL, ROOM):
            gain, shift = np.polyfit(raw[k], b["truth"][i, k].double().numpy(), 1)
            assert np.allclose(b["fit"][i, k], gain * want[k] + shift, atol=5e-2 * abs(gain) * raw[k].std())


# ------------------------------------------------------------------ 3. mirror


def test_a_mirrored_series_has_no_name_and_on_off_is_never_mirrored(tmp_path: Path, only, views: list) -> None:  # noqa: ANN001
    only("P_MIRROR")
    config = LpmConfig(**KW)
    src = source(plant(tmp_path), config)
    b = draw(src, config)
    nameless = (b["names"] == 0).all(-1).numpy()
    middle = (src.controls[..., 1].max() + src.controls[..., 1].min()) / 2
    for i, (_, e, start) in enumerate(views):
        raw, ref = rows(src, e, start, start + C + H), src.past_reference(e, start + C)
        sign = np.where(nameless[i], -1, 1)
        shift = np.where(nameless[i] & (np.arange(6) == VALVE), 2 * middle, 0)
        assert np.allclose(b["truth"][i], sign[:, None] * raw + shift[:, None], atol=1e-3)
        assert np.allclose(b["loc"][i], sign * ref[0] + shift, rtol=1e-3)
        assert np.allclose(b["scale"][i], ref[1], rtol=1e-3)
    share = nameless.mean(0)
    assert share[POWER] == share[PUMP] == 0
    assert (share[[FLOW, LEVEL, ROOM, VALVE]] > 0.2).all() and (share < 0.8).all()


def test_a_sensor_that_is_hidden_whole_is_never_mirrored(tmp_path: Path, only) -> None:  # noqa: ANN001
    """Without a name and a past nobody could tell its sign."""
    only("P_MIRROR")
    config = LpmConfig(**KW)
    b = draw(source(plant(tmp_path), config), config, channel_mask_share=1.0)
    masked = (b["role"] == FORECAST) & ~b["seen"].any(-1)
    assert masked.any(1).all() and (b["names"][masked] != 0).any(-1).all()
    assert torch.isfinite(b["loc"][masked]).all()


# ------------------------------------------------------------------ 4. faults


def test_faults_reach_the_past_of_sensors_only(tmp_path: Path, only, views: list) -> None:  # noqa: ANN001
    """The truth is clean in past and future, commands are clean, gaps are not scored."""
    only("P_FAULTS")
    config = LpmConfig(**KW)
    src = source(plant(tmp_path), config)
    b = draw(src, config, mask_share=0.15)
    seen, x, truth = (b[k].numpy() for k in ("seen", "values", "truth"))
    assert np.array_equal(x[..., C:], truth[..., C:]) and np.array_equal(x[:, 4:], truth[:, 4:])
    assert seen[:, 4:].all()
    for i, (_, e, start) in enumerate(views):
        assert np.allclose(truth[i], rows(src, e, start, start + C + H), atol=1e-3)
    b = draw(src, config)
    seen, x, truth = (b[k].numpy() for k in ("seen", "values", "truth"))
    assert not b["loss_where"][..., :C].any()  # a gap has no truth
    gone = ~seen[:, :4, :C]
    count = gone.sum(-1)
    assert (count == 0).mean() > 0.3 and (count > 0).mean() > 0.2
    assert count.max() <= 40 + 0.45 * C  # one block and up to 20 % of the cells, with luck
    longest = max(len(g) for row in gone.reshape(-1, C) for g in "".join(map(str, row.astype(int))).split("0"))
    assert 20 < longest <= 60
    far = np.where(seen, np.abs(x - truth), 0)[:, :4, :C].max(-1) / np.nanstd(truth[:, :4, :C], -1).clip(1e-9)
    assert 0.2 < (far > 1e-3).mean() < 0.8 and far.max() < 0.2 * 5
    assert far[:, POWER].max() < 0.1  # an on/off signal is rounded at most, never noisy


def test_rounding_leaves_twenty_to_two_hundred_levels() -> None:
    past, levels = np.random.default_rng(0).uniform(3, 9, (400, 4000)), []
    for x, y in zip(past, augment.add_faults(3, past, 4000, np.ones(400, bool)), strict=True):  # no noise
        if len(np.unique(y[np.isfinite(y)])) < 1000:
            levels.append(len(np.unique(y[np.isfinite(y)])))
            assert np.nanmax(np.abs(x - y)) <= 6 / 20 / 2 + 1e-6
    assert 20 <= min(levels) < 40 and 150 < max(levels) <= 202 and 40 < len(levels) < 130


# ------------------------------------------------------------------ 5. fewer sensors


def test_sensors_are_left_out_but_one_and_all_commands_stay(tmp_path: Path, only) -> None:  # noqa: ANN001
    only("P_FEWER")
    config = LpmConfig(**KW)
    b = draw(source(plant(tmp_path), config), config, drop_series=0.2)
    sensors = ((b["role"] == FORECAST) & b["valid"]).sum(1)
    assert set(sensors.tolist()) == {1, 2, 3, 4}
    assert (((b["role"] == KNOWN) & b["valid"]).sum(1) == 2).all()


# ------------------------------------------------------------------ twins, leaks, gaps


def test_twins_get_one_treatment_and_their_difference_survives(tmp_path: Path, only, views: list) -> None:  # noqa: ANN001
    """All that is seen before the forecast is equal; the difference is the recorded one."""
    only(*CHANCES)
    config = LpmConfig(**KW, fitted=128)
    src = source(plant(tmp_path), config)
    b = draw(src, config, pair_share=1.0, mask_share=0.15, drop_series=0.2, channel_mask_share=0.25, **EVERYTHING)
    assert b["paired"].tolist() == [True, False] * 32
    i, apart = torch.arange(0, 64, 2), []
    for k in ("valid", "role", "names", "loc", "scale", "step_s", "told", "fit_free", "fit_check"):
        assert torch.equal(b[k][i].nan_to_num(-7), b[k][i + 1].nan_to_num(-7)), k
    for k in ("values", "seen", "truth", "loss_where"):
        assert torch.equal(b[k][i][..., :C], b[k][i + 1][..., :C]), k
    assert {v.every for v, _, _ in views} == {2, 3, 4, 6}  # 400 + 6 * 32 <= 720
    for n in range(0, 64, 2):
        (view, e, start), (other, f, begin) = views[n], views[n + 1]
        assert view == other and start == begin and f == e + 1
        assert start + C * view.every <= 400
        d = (b["truth"][n] - b["truth"][n + 1])[b["valid"][n]].double().numpy()
        raw = slow(src, view, e, start) - slow(src, view, f, start)
        raw = raw[:, np.isfinite(raw).all(0)]
        for x in d[:, -raw.shape[1] :]:  # one of the recorded differences, times a constant
            gain = [x @ y / max(y @ y, 1e-9) for y in raw]
            assert min(np.abs(x - g * y).max() for g, y in zip(gain, raw, strict=True)) <= 1e-2 * np.abs(x).max() + 1e-6
        apart.append(np.abs(d).max(1) > 0)
    assert np.concatenate(apart).mean() > 0.9


def test_no_later_sensor_value_reaches_the_tower(tmp_path: Path, only, views: list) -> None:  # noqa: ANN001
    """Other values after the last one that is read leave all inputs and the answer equal.

    So do other future commands in a window that tells none.
    """
    only(*CHANCES)
    model = tower(fitted=128, scale_rule="free", untold=True, base=True)
    src = source(plant(tmp_path), model.config)
    clean, commands, untold = src.states.copy(), src.controls.copy(), 0
    for seed in range(60):
        opts = dict(batch_size=1, channel_mask_share=0.25, mask_share=0.15, pair_share=0.0, **EVERYTHING)
        a = draw(src, model.config, seed, **opts)
        view, e, start = views[-1]
        src.states[e, start + (C - 1) * view.every + 1 :] = src.states[e, ::-1][: 720 - start - (C - 1) * view.every] * 3 + 40
        if not a["told"].any():
            src.controls[e, start + C * view.every :] += 7
            untold += 1
        b = draw(src, model.config, seed, **opts)
        src.states[:], src.controls[:] = clean, commands
        assert not torch.equal(a["truth"], b["truth"])
        for x in (a, b):
            x["values"] = x["values"] * x["seen"]
        assert same(a, b, [k for k in a if k != "truth"])
        with torch.no_grad():
            assert torch.equal(model(a)["q"], model(b)["q"])
    assert untold > 5


def test_missing_values_stay_missing_and_unscored(tmp_path: Path, only, views: list) -> None:  # noqa: ANN001
    only("P_STEP", "P_UNITS", "P_MIRROR", "P_FAULTS")
    config = LpmConfig(**KW)
    src = source(plant(tmp_path, gaps=0.3), config)
    b = draw(src, config, mask_share=0.15)
    for i, (view, e, start) in enumerate(views):
        gone = np.isnan(slow(src, view, e, start)[:4])
        assert gone.any() or view.mean and view.every > 3
        assert not b["seen"][i, :4][gone].any() and not b["loss_where"][i, :4][gone].any()
        assert b["loss_where"][i, :4, C:][~gone[:, C:]].all()
    assert all(torch.isfinite(b[k]).all() for k in ("values", "truth"))


def test_a_sensor_without_a_visible_value_is_not_scored(tmp_path: Path, only) -> None:  # noqa: ANN001
    """In other units its truth would be a number of any size."""
    only("P_UNITS")
    config = LpmConfig(**KW, scale_rule="free")
    src = source(plant(tmp_path), config)
    src.states[:, :, LEVEL] = np.nan
    src.states[:, 700:, LEVEL] = 5.0
    b = draw(src, config, reference_scale_share=0.0, least_history=32)
    assert not b["valid"][:, LEVEL].any() and not b["loss_where"][:, LEVEL].any()
    assert b["valid"][:, ROOM].all()


def test_old_answers_are_not_held_on_a_view(tmp_path: Path) -> None:
    config = LpmConfig(**KW)
    src = source(plant(tmp_path), config)
    assert not draw(src, config)["plain"].any()
    assert draw(src, config, augment=[])["plain"].all()


def test_everything_at_once_is_finite_and_keeps_the_shapes(tmp_path: Path) -> None:
    """With the chances of the file, beside every other option of the sampler."""
    model = tower(fitted=128, scale_rule="free", untold=True, base=True, averages=(2, 8))
    src = source(plant(tmp_path, gaps=0.05), model.config)
    a = args(augment=[("plant", 0.7)], batch_size=64, random_past=16, least_history=32, pair_share=0.5, **EVERYTHING)
    assert isinstance(a, argparse.Namespace)
    for seed in range(8):
        b = make_batch([src], np.random.default_rng(seed), a, model.config, CPU, 16)
        with torch.no_grad():
            loss, _ = T.step_loss(model, b, a)
        assert torch.isfinite(loss) and b["values"].shape == b["truth"].shape == (64, 6, C + H)
        assert b["step_s"].dtype == torch.float32 and b["step_s"].shape == (64,)


def test_no_sensor_vanishes_under_the_floor_of_the_old_scale(tmp_path: Path, only, views: list) -> None:  # noqa: ANN001
    """With the offset rule a new unit leaves a spread of 0.05 or the recorded one; with the free rule it may be tiny."""
    only("P_UNITS")

    def smallest(rule: str) -> tuple[float, float]:
        config = LpmConfig(**KW, scale_rule=rule)
        views.clear()
        (tmp_path / rule).mkdir(exist_ok=True)
        home = tmp_path / rule / str(len(list((tmp_path / rule).iterdir())))
        home.mkdir()
        src = source(plant(home), config)
        b = draw(src, config)
        out = []
        for i, (_, e, start) in enumerate(views):
            size = src.past_reference(e, start + C)[1][:4]
            raw = rows(src, e, start, start + C)[:4].std(1)  # it may stand still in the window
            gain = b["truth"][i, :4, :C].double().numpy().std(1) / np.where(raw > 1e-6, raw, np.nan)
            out += [g * s / min(0.05, s) for g, s in zip(gain, size, strict=True) if g > 0]
        return min(out), len(out)

    assert smallest("offset")[0] > 0.6 and smallest("offset")[1] > 50
    assert smallest("free")[0] < 0.5
