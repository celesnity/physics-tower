"""One unbroken past of any length from 256 rows on."""

import argparse
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
from test_new_parts import CPU, KW  # noqa: E402
from test_refs import walk, write  # noqa: E402

from physics_tower import model as M  # noqa: E402
from physics_tower import train as T  # noqa: E402
from physics_tower.copying import last_cycle  # noqa: E402
from physics_tower.feed import Feed  # noqa: E402
from physics_tower.forecast import collate, load_lpm, window_arrays  # noqa: E402
from physics_tower.model import Lpm, LpmConfig  # noqa: E402
from physics_tower.packing import pack_long, patches_of, tokens  # noqa: E402
from physics_tower.refs import Kin  # noqa: E402

OLD = Path(__file__).resolve().parents[2] / "code-20"
PLAIN = LpmConfig(**KW, copy=True, near=64)
LONG = LpmConfig(**KW, copy=True, near=64, recent=True, cycle=1536)
LARGE = LpmConfig(**KW, copy=True, near=64, recent=True, cycle=1536, coarse=64)
LINE = ["--source", "x", "--out", "y", "--copy", "--near", "64", "--context", "2048", "--least-history", "256", "--any-past", "--cycle", "1536", "--batch-size", "16",
        "--machines", "4", "--random-past", "32", "--random-past-share", "0.25", "--reference-until-forecast", "--augment", "x@0.5"]  # fmt: skip


def ask(**k: object) -> argparse.Namespace:
    a = T.parse(LINE)
    a.augment = [("a", 0.5), ("c", 0.5)]
    for x, y in k.items():
        setattr(a, x, y)
    return a


def sources(tmp_path: Path) -> list:
    """Recordings of 2,400, 720 and 352 rows, 3 to 9 series."""
    out = []
    for name, more, rows in (("a", 0, 2400), ("b", 2, 720), ("c", 6, 2400), ("d", 1, 352)):
        x, u = walk(6, rows, seed=more)
        x = np.concatenate([x, *[x[..., :1] * (k + 2) for k in range(more)]], -1) / 50
        out.append(T.Source(write(tmp_path / name, x, u), "train", 1.0, LONG))
        if name != "c":
            out[-1].kin = Kin(np.zeros(6, int), rows, pair=[1, 0, 3, 2, 5, 4])
    return out


def shaken(config: LpmConfig) -> Lpm:
    torch.manual_seed(0)
    m = Lpm(config).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.1 * torch.randn_like(p))
    return m


def draw(s: list, seed: int, a: argparse.Namespace, config: LpmConfig = LONG) -> dict:
    return T.mixed_batch(s, np.random.default_rng(seed), a, config, CPU, 16)


# ---------------------------------------------------------------- which past
def test_the_length_is_even_on_a_log_scale_and_the_rows_are_the_ones_before_the_forecast(tmp_path: Path) -> None:
    n = 5
    x = np.broadcast_to(np.arange(2401.0)[None, :, None], (n, 2401, 2)).astype(np.float32)
    s = T.Source(write(tmp_path / "a", x, x[:, :2400, :1]), "train", 1.0, LONG)
    a = ask(machines=1, batch_size=1500, augment=[], random_past_share=0.0, mask_share=0.0, drop_series=0.0, channel_mask_share=0.0)
    b = T.make_batch([s], np.random.default_rng(0), a, LONG, CPU, 16)
    seen = b["seen"][:, 0, :2048]
    long = seen.sum(-1).numpy()
    assert long.min() == 256 and long.max() == 2048 and (long % 16 == 0).all()
    half = np.log(long / 256) / np.log(8)
    assert abs(np.mean(half < 0.5) - 0.5) < 0.05 and abs(np.mean(long > 1000) - 0.345) < 0.05
    for i in range(0, 1500, 37):  # unbroken, and it ends where the forecast begins
        now = b["truth"][i, 0, 2048]
        assert torch.equal(b["values"][i, 0, :2048][seen[i]], now - torch.arange(int(long[i]), 0, -1))
        assert not b["seen"][i, :2, 2048:].any() and b["loss_where"][i, 0, 2048:].all() and b["seen"][i, 2, 2048:].all()


def test_the_past_of_a_short_recording_and_of_a_slower_view(tmp_path: Path) -> None:
    s = sources(tmp_path)
    for src, most in ((s[1], 624), (s[3], 256)):
        b = T.make_batch([src], np.random.default_rng(0), ask(machines=1, batch_size=200, augment=[], mask_share=0.0), LONG, CPU, 16)
        assert int(b["seen"][..., :2048].any(1).sum(-1).max()) == most
    b = T.make_batch([s[0]], np.random.default_rng(0), ask(machines=1, batch_size=200, augment=[("a", 1.0)], random_past_share=0.0), LONG, CPU, 16)
    slow = b["step_s"] > 1
    assert slow.any() and int(b["seen"][slow, :, :2048].any(1).sum(-1).max()) <= 1104  # 2,400 / 2 - 96


def test_short_pasts_stay_and_the_number_of_hidden_patches_does_not_grow(tmp_path: Path) -> None:
    s = sources(tmp_path)
    b = T.make_batch([s[0]], np.random.default_rng(0), ask(machines=1, batch_size=1500, augment=[], drop_series=0.0, channel_mask_share=0.0), LONG, CPU, 16)
    held = b["seen"][:, 2, :2048].sum(-1)
    assert held.min() >= 32 and abs(float((held < 256).float().mean()) - 0.22) < 0.04
    gone = b["loss_where"][:, 0, :2048].sum(-1) / 16
    for some in (held == 256, held > 1200):
        assert abs(float(gone[some].mean()) - 0.15 * 16) < 0.35


def test_the_share_of_long_recordings(tmp_path: Path) -> None:
    s = sources(tmp_path)
    s[1].weight = 5.0
    facts = T.share_out(s, 0.6, 2144)
    w = [x.weight for x in s]
    assert facts["folders"] == 2 and sum(w) == pytest.approx(8) and (w[0] + w[2]) / 8 == pytest.approx(0.6) and w[1] / w[3] == pytest.approx(5)
    with pytest.raises(ValueError, match="no share"):
        T.share_out(s[1:2], 0.5, 2144)


@pytest.mark.parametrize("k", [{}, {"join_share": 0.6}, {"mask_blocks": True, "name_hide_share": 0.5, "command_hide_share": 0.5}])
def test_the_processes_give_the_batches_of_one(tmp_path: Path, k: dict) -> None:
    s, a, rng, want = sources(tmp_path), ask(**k), np.random.default_rng(5), []
    for _ in range(8):
        want.append(T.mixed_batch(s, rng, a, LONG, CPU, 16) | {"rng": rng.bit_generator.state})

    def make(state: dict, dry: bool) -> tuple:
        r = np.random.default_rng(0)
        r.bit_generator.state = state
        return T.mixed_batch(s, r, a, LONG, CPU, 16, dry), r.bit_generator.state

    feed = Feed(make, np.random.default_rng(5).bit_generator.state, 2, CPU)
    try:
        for w in want:
            got = next(feed)
            assert all(torch.equal(got[n].nan_to_num(-7), x.nan_to_num(-7)) if torch.is_tensor(x) else got[n] == x for n, x in w.items())
    finally:
        feed.close()


# ---------------------------------------------------------------- the tower
@pytest.mark.parametrize("config", [LONG, LARGE])
def test_a_window_gets_the_answer_it_gets_alone(tmp_path: Path, config: LpmConfig) -> None:
    """Dense, packed, and cut to its own length: three ways, one answer. Another window changes nothing."""
    s, m, large = sources(tmp_path), shaken(config).double(), config.coarse
    b = draw(s, 2, ask(join_share=0.5), config)
    b = {k: x.double() if torch.is_tensor(x) and x.is_floating_point() else x for k, x in b.items()}
    p = pack_long(b, 16, large)
    first = M.first_patch(b, 16)
    if large:  # a window of its own begins with a whole large patch
        first = torch.where(first < 96, first // 4 * 4, first)
    assert len(set(first.tolist())) > 5
    with torch.no_grad():
        dense, packed = m(b)["q"], m(p)["q"][:, 0]
        k = 0
        for i in range(len(b["valid"])):
            on, cut = torch.nonzero(b["valid"][i]).flatten(), int(first[i]) * 16
            one = {n: (x[i : i + 1, :, cut:] if x.dim() == 3 and x.shape[-1] == 2144 else x[i : i + 1]) if torch.is_tensor(x) else x for n, x in b.items()}
            one["context"] = 2048 - cut
            alone = m(one)["q"][0]
            for j in on.tolist():
                here = max(cut, 1536 if large else 0)  # large patches have no answer of their own
                assert torch.allclose(dense[i, j, here:], alone[j, here - cut :], atol=2e-4), (i, j)
                assert torch.allclose(packed[k, here:], alone[j, here - cut :], atol=2e-4), (i, j)
                k += 1
    if large:
        first = torch.where(first < 96, 96 - (96 - first) // 4, first)
    used = int(((2144 // 16 - first) * b["valid"].sum(1)).sum())
    assert used <= tokens(p, 16)[0] < 1.5 * used < b["valid"].numel() * 134 / 2


@pytest.mark.parametrize("room", [1e9, 0.0])
@pytest.mark.parametrize(("recent", "config"), [(1.0, LONG), (10.0, LONG), (10.0, LARGE)])
def test_loss_and_gradients_of_a_packed_step(tmp_path: Path, room: float, recent: float, config: LpmConfig) -> None:
    s, m, a, got = sources(tmp_path), shaken(config).double(), ask(loss_recent=recent, join_share=0.3), []
    b = {k: x.double() if torch.is_tensor(x) and x.is_floating_point() else x for k, x in draw(s, 4, a, config).items()}
    for batch, k in ((b, {}), (pack_long(b, 16, config.coarse), {"room": room})):
        m.zero_grad()
        loss, _ = T.step_loss(m, batch, a, **k)
        loss.backward()
        got.append((loss, {n: x.grad.clone() for n, x in m.named_parameters()}))
    assert torch.allclose(got[0][0], got[1][0], rtol=1e-9)
    for n, x in got[0][1].items():
        assert x.abs().sum() > 0 or n.startswith("step_in"), n  # every step is one second here
        assert torch.allclose(x, got[1][1][n], rtol=1e-5, atol=1e-9), n


SCRIPT = """
import sys, pickle, torch; sys.path.insert(0, sys.argv[1]); from physics_tower.model import Lpm, LpmConfig; import physics_tower.model as M; assert "code-20" in M.__file__
c, state, batches = pickle.load(open(sys.argv[2], "rb")); m = Lpm(LpmConfig(**c)).eval(); m.load_state_dict(state)
torch.manual_seed(9); fresh = Lpm(LpmConfig(**c)).state_dict()
with torch.no_grad(): pickle.dump(([m(b)["q"] for b in batches], fresh), open(sys.argv[3], "wb"))
"""


@pytest.mark.skipif(not OLD.is_dir(), reason="code-20 is not here")
def test_with_256_rows_it_is_code_20_bit_for_bit(tmp_path: Path) -> None:
    s = sources(tmp_path)
    a = T.parse(["--source", "x", "--out", "y", "--copy", "--near", "64", "--batch-size", "16", "--machines", "4", "--random-past", "32"])
    batches = [draw(s, k, a) for k in range(3)]
    old = shaken(PLAIN)
    cfg = {k: v for k, v in PLAIN.to_dict().items() if k not in ("recent", "cycle", "coarse", "response")}
    (tmp_path / "in").write_bytes(pickle.dumps((cfg, old.state_dict(), batches)))
    subprocess.run([sys.executable, "-c", SCRIPT, str(OLD), str(tmp_path / "in"), str(tmp_path / "out")], check=True, env={**os.environ, "PYTHONPATH": str(OLD)})  # noqa: S603
    want, fresh = pickle.loads((tmp_path / "out").read_bytes())  # noqa: S301
    new = Lpm(LARGE).eval()  # the longer cycle asks for nothing more in 256 rows
    new.load_old(old.state_dict())
    with torch.no_grad():
        for b, q in zip(batches, want, strict=True):
            assert torch.equal(new(b)["q"], q) and torch.equal(old(b)["q"], q)
    torch.manual_seed(9)
    start = Lpm(LARGE).state_dict()
    assert all(torch.equal(start[k], v) for k, v in fresh.items())


# ---------------------------------------------------------------- large patches
def test_large_patches_begin_at_the_newest_512_and_keep_the_distance() -> None:
    at, place, n = patches_of(0, 134, 96, 4)
    assert n == 24 and len(at) == 24 + 32 + 6 and at[:3].tolist() == [0, 4, 8] and at[24] == 96
    assert place[0] == 1.5 and place[1] - place[0] == 4 and place[24] == 96 and place[24] - place[23] == 2.5  # from the middle of 92..95 to 96
    at, place, n = patches_of(50, 134, 96, 4)  # begins inside a large patch
    assert n == 12 and at[0] == 48 and place[12] == 96 - 48
    at, place, n = patches_of(112, 134, 96, 4)
    assert n == 0 and torch.equal(at, torch.arange(112, 134)) and place[0] == 0


@torch.no_grad()
def test_every_single_old_value_is_read() -> None:
    """A mean would lose it: two old rows change places inside one large patch."""
    m, r = shaken(LARGE), np.random.default_rng(0)
    x = r.normal(size=2048)
    y = x.copy()
    y[70], y[71] = x[71], x[70]
    f = lambda v: m(collate([window_arrays({"series": [{"name": "a", "role": "target", "values": v}], "horizon": 96}, LARGE)], 1.0, CPU) | {"n_future": 6})["zq"][..., 2048:, :]  # noqa: E731
    assert (f(x) - f(y)).abs().max() > 1e-4


def test_no_large_patch_is_asked_for_and_the_loss_does_not_grow_with_the_past(tmp_path: Path) -> None:
    s = sources(tmp_path)
    b = T.make_batch([s[0]], np.random.default_rng(0), ask(machines=1, batch_size=900, augment=[], channel_mask_share=0.5, random_past_share=0.0), LARGE, CPU, 16)
    assert not b["loss_where"][..., :1536].any()
    past = 2048 - 16 * M.first_patch(b, 16)
    asked = b["loss_where"][..., :2048].sum((1, 2)).float()
    assert 0.75 < asked[past > 1000].mean() / asked[past < 400].mean() < 1.25


# ---------------------------------------------------------------- a past of several recordings
def test_older_rows_of_other_recordings(tmp_path: Path) -> None:
    """The newest 256 rows are the window's own; behind them others of the machine, never its twin, with a gap at every joint."""
    n = 6
    x = (np.arange(721.0)[None, :, None] + 10000 * np.arange(n)[:, None, None]) * np.ones((1, 1, 2))
    s = T.Source(write(tmp_path / "rig", x.astype(np.float32), x[:, :720, :1].astype(np.float32)), "train", 1.0, LONG)
    s.kin = Kin([0, 0, 0, 0, 0, 1], 720, pair=[1, 0, -1, -1, -1, -1])
    a = ask(machines=1, batch_size=400, augment=[], random_past_share=0.0, mask_share=0.0, drop_series=0.0, channel_mask_share=0.0, join_share=1.0)
    b = T.make_batch([s], np.random.default_rng(3), a, LONG, CPU, 16)
    found, many, long = 0, 0, []
    for i in range(400):
        seen, v = b["seen"][i, 0, :2048], b["values"][i, 0, :2048]
        own = int(b["truth"][i, 0, 2048]) // 10000
        who = (v[seen] / 10000).floor().int()
        assert (who[-256:] == own).all() and seen[-256:].all()
        others = set(who.tolist()) - {own}
        assert not others & ({1} if own == 0 else {0} if own == 1 else set()) and (5 not in others)
        if own == 5:
            assert not others  # nothing is proven for it: a short past
            continue
        found, many = found + bool(others), many + (len(others) > 1)
        long.append(int(seen.sum()))
        where = torch.nonzero(seen).flatten()
        step, rows = where.diff(), v[where].diff()
        joints = step > 1
        assert (step[joints] <= T.GAP + 1).all() and (rows[~joints] == 1).all() and int(joints.sum()) == len(others)
    assert found > 0.95 * len(long) and many > 50 and np.mean(np.array(long) > 1000) > 0.25  # recordings hold 720 rows


def test_other_recordings_are_read_with_the_view_of_the_window(tmp_path: Path) -> None:
    s = sources(tmp_path)[0]
    s.states[1:], s.controls[1:] = s.states[:1], s.controls[:1]  # all recordings are one
    a = ask(machines=1, batch_size=64, augment=[("a", 1.0)], random_past_share=0.0, mask_share=0.0, channel_mask_share=0.0, join_share=1.0, drop_series=0.0)
    b = T.make_batch([s], np.random.default_rng(3), a, LONG, CPU, 16)
    mid = []
    for i in range(64):
        for j in torch.nonzero(b["valid"][i]).flatten().tolist():
            ok = b["seen"][i, j, :2048]
            x, c = b["values"][i, j, :2048].double(), b["truth"][i, j].double()
            old, new = x[: 2048 - 1100][ok[: 2048 - 1100]], x[-256:][ok[-256:]]
            if len(old) > 200 and len(new) > 100:
                mid.append(float((old.mean() - new.mean()).abs() / (c[c != 0].std() + 1e-9)))
    assert len(mid) > 20 and max(mid) < 6  # units, signs and zero points agree: a wrong one is 10 to 1,000 spreads away


# ---------------------------------------------------------------- level, spread and the cycle
@torch.no_grad()
def test_a_small_signal_after_a_large_one_is_not_lost() -> None:
    m = shaken(LONG)
    t = np.arange(2048)
    q = []
    for shape in (np.sin(t / 9), np.sign(np.sin(t / 9))):
        x = np.where(t < 1500, 1000 * np.sin(t / 40), 0.01 * shape)
        raw = {"series": [{"name": "Speed", "role": "target", "values": x}], "horizon": 96}
        b = collate([window_arrays(raw, LONG)], 1.0, CPU) | {"n_future": 6}
        out = m(b)
        q.append((out["zq"], m.lately(b, out["loc"], out["scale"])[0, 0, 112:128, :16]))
        assert float(out["scale"]) > 300  # one spread over the whole past
    assert float((q[0][1] - q[1][1]).abs().mean()) > 0.2  # in the recent units the two shapes differ clearly
    assert not torch.allclose(q[0][0], q[1][0], atol=1e-3)
    m.recent_in.weight.zero_()
    lost = []
    for shape in (np.sin(t / 9), np.sign(np.sin(t / 9))):
        x = np.where(t < 1500, 1000 * np.sin(t / 40), 0.01 * shape)
        b = collate([window_arrays({"series": [{"name": "Speed", "role": "target", "values": x}], "horizon": 96}, LONG)], 1.0, CPU) | {"n_future": 6}
        lost.append(m(b)["zq"])
    assert float((lost[0] - lost[1]).abs().max()) < 0.05 * float((q[0][0] - q[1][0]).abs().max())


def test_a_quiet_series_counts_more_up_to_the_limit() -> None:
    t = torch.arange(2144.0)
    x = torch.stack([torch.sin(t), torch.where(t < 1500, 5 * torch.sin(t), torch.sin(t)), torch.where(t < 1500, 1e4 * torch.sin(t), torch.sin(t))])[None]
    b = {"values": x, "seen": torch.ones_like(x, dtype=torch.bool), "context": 2048}
    w = T.quiet_weight(b, M.series_scale(x, b["seen"], 2048)[1], 10.0, "offset")[0, :, 0]
    assert w[0] == pytest.approx(1, abs=0.02) and 3.5 < w[1] < 5 and w[2] == 10


@pytest.mark.parametrize("day", [300, 700, 1000, 1440])
def test_a_long_programme_is_found_in_a_long_past_only(day: int) -> None:
    r = np.random.default_rng(day)
    one = np.interp(np.arange(day), np.linspace(0, day, 13), np.append(k := r.normal(size=12), k[0]))
    z = torch.as_tensor(np.tile(one, 8)[None, None, :2144] + r.normal(size=2144) * 0.02, dtype=torch.float32)
    seen = torch.ones_like(z, dtype=torch.bool)
    copy, facts = last_cycle(z, seen, 2048, 1536)
    turns = float(facts[0, 0, 1]) * 128 / day  # two days back is as good as one
    assert round(turns) >= 1 and abs(turns - round(turns)) * day <= 1 and float((copy - z[..., 2048:]).abs().mean()) < 0.1
    far = last_cycle(z, seen, 2048, 1536, torch.tensor([256]))[1]
    assert float(far[0, 0, 1]) <= 1  # a window that has 256 rows gets no longer lag than a tower of 256
    alone = last_cycle(z[..., 1792:], seen[..., 1792:], 256)
    own = last_cycle(z, seen & (torch.arange(2144) >= 1792), 2048, 1536, torch.tensor([256]))
    assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(alone, own, strict=True))


# ---------------------------------------------------------------- use


def test_what_does_not_go_together_is_refused() -> None:
    for bad in (["--refs", "3"], ["--least-history", "128"], ["--context", "256"], ["--pair-share", "0.5"], ["--random-past", "512"], ["--long-share", "1"], ["--coarse", "60"], ["--coarse", "64", "--no-pack"]):
        with pytest.raises(SystemExit):
            T.parse([*LINE, *bad])


def test_a_short_run_trains_goes_on_and_loads(tmp_path: Path) -> None:
    s = sources(tmp_path)
    line = [*[x for y in s for x in ("--source", str(y.path))], *LINE[4:-2], "--augment", "a@0.5", "--long-share", "0.6", "--loss-recent", "10", "--coarse", "64", "--join-share", "0.5", "--refs-safe", str(tmp_path / "safe.json"), "--device", "cpu", "--steps", "6", "--warmup", "2",
            "--width", "32", "--heads", "2", "--blocks", "4", "--eval-batches", "1", "--save-every", "3"]  # fmt: skip
    row = {"machine": [0] * 6, "line": list(range(6)), "at": [0] * 6, "clash": []}
    (tmp_path / "safe.json").write_text(json.dumps({"folders": {str(y.path): {"train": row} for y in s[:2]}, "prefixes": []}))
    T.main([*line, "--out", str(tmp_path / "one")])
    real = T.way_back
    calls = []

    def stop(*a: object) -> torch.Tensor:
        calls.append(1)
        if len(calls) == 5:
            raise KeyboardInterrupt
        return real(*a)

    T.way_back = stop
    try:
        with pytest.raises(KeyboardInterrupt):
            T.main([*line, "--out", str(tmp_path / "two")])
    finally:
        T.way_back = real
    assert T.main([*line, "--out", str(tmp_path / "two"), "--workers", "1", "--resume"])["resumed_at"] == [3]
    a, b = (load_lpm(tmp_path / n) for n in ("one", "two"))
    assert a.config.coarse == 64 and a.coarse_in[0].weight.abs().sum() > 0 and a.recent_in.weight.abs().sum() > 0
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values(), strict=True))


@pytest.mark.skipif(os.environ.get("V3_TRAIN_TESTS") != "1", reason="the compiler needs a minute: set V3_TRAIN_TESTS=1")
def test_the_compiled_blocks_give_the_same_gradients(tmp_path: Path) -> None:
    torch._dynamo.config.recompile_limit = 64
    s, a, m = sources(tmp_path), ask(join_share=0.3), shaken(LARGE)
    b = [pack_long(draw(s, k, a, LARGE), 16, 64) for k in range(2)]

    def grads(room: float) -> list:
        out = []
        for x in b:
            m.zero_grad()
            loss, _ = T.step_loss(m, x, a, room=room, facts=False)
            loss.backward()
            out += [loss.detach(), *(p.grad.clone() for p in m.parameters())]
        return out

    want = grads(1e9)
    for block in m.blocks:
        block.compile(dynamic=True)
    for room in (1e9, 0.0):
        for x, y in zip(want, grads(room), strict=True):
            assert torch.allclose(x, y, rtol=5e-3, atol=1e-4)


def toy(n: int, seed: int, still: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The sensor follows the command up or down, one way per recording; the command rests for a few hundred rows at a time."""
    r, t = np.random.default_rng(seed), 1200
    sign, u = r.choice([-1.0, 1.0], n), np.zeros((n, t))
    for i in range(n):
        at = np.cumsum(r.exponential(220, 60).astype(int) + 5)
        u[i] = r.random(61)[np.searchsorted(at, np.arange(t), "right")]
    if still:  # rests in the last 256 rows before ``still``, then moves
        u[:, still - 260 : still] = u[:, still - 260 : still - 259]
        u[:, still:] = (u[:, still - 1 : still] + r.uniform(0.3, 0.7, (n, 1))) % 1
    x, y = np.zeros((n, t + 1)), sign * u[:, 0]
    for k in range(t):
        x[:, k] = y
        y = y + (sign * u[:, k] - y) / 4
    x[:, t] = y
    x = x + r.normal(size=(n, 1)) * 3 + r.normal(size=x.shape) * 0.03
    return x[..., None].astype(np.float32), u[..., None].astype(np.float32), sign


@pytest.mark.skipif(os.environ.get("V3_TRAIN_TESTS") != "1", reason="a slow toy run: set V3_TRAIN_TESTS=1")
def test_a_longer_past_is_used_when_the_last_rows_say_nothing(tmp_path: Path) -> None:
    """The direction of the command cannot be known from 256 rows in which it rested."""
    x, u, _ = toy(400, 0)
    root = write(tmp_path / "toy", x, u)
    T.main(["--source", str(root), "--device", "cpu", "--steps", os.environ.get("V3_TOY_STEPS", "3000"), "--warmup", "100", "--batch-size", "32", "--lr", "0.001", "--width", "64", "--heads", "2",
            "--blocks", "4", "--context", "1024", "--least-history", "256", "--any-past", "--coarse", "64", "--cycle", "512", "--copy", "--near", "64", "--horizon", "32", "--eval-batches", "1", "--eval-every", "500",
            "--drop-series", "0", "--mask-share", "0", "--loss-recent", "10", "--out", str(tmp_path / "run")])  # fmt: skip
    m, now = load_lpm(tmp_path / "run").eval(), 1100
    x, u, sign = toy(160, 1, still=now)
    use = (np.ptp(u[:, now - 1024 : now - 300, 0], 1) > 0.3) & (np.abs(u[:, now, 0] - u[:, now - 1, 0]) > 0.25)
    err = {}
    for what in ("none", "own", "other"):
        items = []
        for i in np.flatnonzero(use):
            y = x[i, :now, 0].copy()
            if what == "other":  # the earlier rows of a machine that turns the other way, on the same level
                y[: now - 256] = 2 * y[now - 256 : now - 200].mean() - y[: now - 256]
            a = now - (256 if what == "none" else 1024)
            items.append(window_arrays({"series": [{"name": "Sensor_0", "role": "target", "values": y[a:]},
                                                   {"name": "Order_0", "role": "control", "values": u[i, a:now, 0], "future": u[i, now : now + 32, 0]}], "horizon": 32}, m.config))  # fmt: skip
        b = collate(items, 1.0, CPU) | {"n_future": 2}
        with torch.no_grad():
            q = m(b)["q"][:, 0, -32:, 4].numpy()
        err[what] = float(np.abs(q - x[use, now : now + 32, 0])[:, 8:].mean())
    err["still"] = float(np.abs(x[use, now + 8 : now + 32, 0] - x[use, now - 16 : now, 0].mean(1, keepdims=True)).mean())
    print("toy errors", {k: round(v, 3) for k, v in err.items()}, "windows", int(use.sum()))
    assert err["own"] < 0.6 * err["none"] and err["other"] > err["none"]


def test_a_share_of_the_windows_takes_all_the_past_there_is(tmp_path: Path) -> None:
    """--full-share: that share has the whole past, the others are drawn as before; 0 changes no draw."""
    x = np.broadcast_to(np.arange(2401.0)[None, :, None], (5, 2401, 2)).astype(np.float32)
    s = T.Source(write(tmp_path / "a", x, x[:, :2400, :1]), "train", 1.0, LONG)

    def lengths(join: bool = False, short: bool = False, **k: float) -> np.ndarray:
        a = argparse.Namespace(context=2048, horizon=96, least_history=256, **k)
        out = [s.place_long(np.random.default_rng([7, i]), a, 16, 1, short, join) for i in range(600)]
        assert all(start >= 0 and start + rows + 96 <= 2400 for _, start, rows, _ in out)
        return np.array([rows + older for _, _, rows, older in out])

    before = lengths()
    assert (lengths(full_share=0.0) == before).all()
    assert (lengths(full_share=1.0) == 2048).all()
    assert (lengths(full_share=1.0, join=True) == 2048).all()
    assert (lengths(full_share=1.0, short=True) == 256).all()
    assert abs((lengths(full_share=0.5) > 1000).mean() - 0.5 - 0.5 * (before > 1000).mean()) < 0.07
