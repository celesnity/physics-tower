"""Experience: which recordings may be read, what the memory changes, and that it is used when it is needed."""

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
from test_new_parts import CPU, KW, args, folder  # noqa: E402

from physics_tower import model as M  # noqa: E402
from physics_tower import train as T  # noqa: E402
from physics_tower.forecast import collate, load_lpm, window_arrays  # noqa: E402
from physics_tower.logs import file_sha256  # noqa: E402
from physics_tower.model import Lpm, LpmConfig  # noqa: E402
from physics_tower.refs import Kin, shared_rows  # noqa: E402

CODE = Path(__file__).resolve().parents[1]
OLD = CODE.parent / "code-18"
SMALL = LpmConfig(**KW, copy=True, near=32)
BIG = LpmConfig(**KW, copy=True, near=32, refs=True)


def write(out: Path, x: np.ndarray, u: np.ndarray, **more: np.ndarray) -> Path:
    out.mkdir(parents=True)
    files = {}
    for split in ("train", "val"):
        np.savez(out / f"{split}.npz", observations=x, controls=u, **more)
        p = out / f"{split}.npz"
        files[split] = {"size": p.stat().st_size, "sha256": file_sha256(p)}
    names = [f"Sensor_{k}" for k in range(x.shape[2])], [f"Order_{k}" for k in range(u.shape[2])]
    (out / "manifest.json").write_text(json.dumps({"states": names[0], "controls": names[1], "step_time": 1.0, "time_unit": "s", "files": files}))
    return out


def walk(n: int, steps: int = 400, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    r = np.random.default_rng(seed)
    x = r.normal(size=(n, steps + 1, 2)).cumsum(1) + 1000 * np.arange(n)[:, None, None]  # the level tells the recording
    return x.astype(np.float32), r.normal(size=(n, steps, 1)).astype(np.float32)


def ask(**k: object) -> argparse.Namespace:
    base = dict(refs=3, refs_none=0.0, refs_short=0.0, refs_before=0.0, refs_share=1, refs_wrong=False, patch=16)
    return args(**{**base, **k})


def source(path: Path, kin: Kin | None = None) -> T.Source:
    s = T.Source(path, "train", 1.0, SMALL)
    if kin:
        s.kin = kin
    return s


def tower(config: LpmConfig, shake: float = 0.1) -> Lpm:
    torch.manual_seed(0)
    m = Lpm(config).eval()
    with torch.no_grad():
        for n, p in m.named_parameters():
            if n not in M.NEW:
                p.add_(shake * torch.randn_like(p))
    return m


def awake(m: Lpm) -> Lpm:
    """Give the parts of the memory weights as after training."""
    torch.manual_seed(5)
    with torch.no_grad():
        for p in (m.other, m.nothing, m.machine_in.weight, m.age_in.weight):
            p.add_(0.3 * torch.randn_like(p))
    return m


# ---------------------------------------------------------------- which recordings
def test_never_itself_nor_its_twin_in_both_directions() -> None:
    k = Kin(np.zeros(6, int), 100, pair=[1, -1, -1, 2, -1, -1])  # 0 names 1, 3 names 2: written in one direction only
    assert np.flatnonzero(~k.others(0)).tolist() == [0, 1] and np.flatnonzero(~k.others(1)).tolist() == [0, 1]
    assert np.flatnonzero(~k.others(2)).tolist() == [2, 3] and np.flatnonzero(~k.others(3)).tolist() == [2, 3]


def test_never_another_or_an_unknown_machine() -> None:
    k = Kin([0, 0, 1, 1, -1, -1], 100)
    assert np.flatnonzero(k.others(0)).tolist() == [1] and np.flatnonzero(k.others(2)).tolist() == [3]
    assert not k.others(4).any()  # two recordings of unknown origin are not one machine


def test_no_overlap_in_time_and_only_earlier_ones() -> None:
    k = Kin(np.zeros(5, int), 100, line=[0, 0, 0, 0, 1], at=[0, 100, 150, 300, 0])
    assert np.flatnonzero(k.others(2)).tolist() == [0, 4]  # 1 overlaps by 50 rows, 3 is later, 4 is another log
    assert np.flatnonzero(k.others(3)).tolist() == [0, 1, 2, 4] and np.flatnonzero(k.others(0)).tolist() == [4]


@pytest.mark.parametrize("held", [1, 7])
def test_common_rows_are_found_whatever_the_folder_says(held: int) -> None:
    """An overlap at any shift is found, also in a slow log; the same resting values are not one."""
    x, u = walk(6)
    x[4, :150], u[4, :150] = x[1, 251:401], np.concatenate([u[1, 251:400], u[4, 149:150]])
    x[5, 60:90], x[2, 200:230] = np.nan, np.nan  # a gap is no common past
    x[0, 100:200], x[3, 250:350], u[0, 100:200], u[3, 250:350] = 5.0, 5.0, 1.0, 1.0  # both at rest
    x, u = x.repeat(held, 1), u.repeat(held, 1)
    s = shared_rows(x, u)
    assert np.argwhere(np.triu(s, 1)).tolist() == [[1, 4]] and (s == s.T).all()


def planted(tmp_path: Path) -> tuple[T.Source, dict]:
    """8 recordings, one of them with no fault: twin 1, other machine 2, overlap 3, later 4, common rows 5, gone 6, good 7."""
    x, u = walk(8)
    src = source(write(tmp_path / "rig", x, u))
    facts = dict(machine=[0, 0, 1, 0, 0, 0, -1, 0], steps=400, line=[0, 1, 1, 0, 0, 2, 0, 0], at=[1000, 0, 0, 700, 2000, 0, 0, 0],
                 clash=[(5, 0)], pair=[1, 0, -1, -1, -1, -1, -1, -1])  # fmt: skip
    src.kin = Kin(**facts)
    return src, facts


def test_the_sampler_takes_only_the_good_recording(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src, facts = planted(tmp_path)
    monkeypatch.setattr(src, "window", lambda rng, total, pad=0, dry=False: (src.cut(0, 50, total), 2, 0, 50))
    level = lambda b: sorted({int(round(float(v) / 1000)) for m, s in zip(b["mem_values"], b["mem_seen"]) for v in m[:2][s[:2]][::50]})  # noqa: E731
    draw = lambda: T.make_batch([src], np.random.default_rng(1), ask(batch_size=64, drop_series=0.0), SMALL, CPU, 16)  # noqa: E731
    assert level(draw()) == [7]
    for rule, value, caught in (("pair", None, 1), ("machine", [0] * 8, 2), ("at", [1000, 0, 0, 0, 2000, 0, 0, 0], 3), ("line", [0, 1, 1, 0, 4, 2, 0, 0], 4), ("clash", (), 5)):
        src.kin = Kin(**{**facts, rule: value})  # without the rule the bad recording comes in, so the test can see it
        assert caught in level(draw()), rule


def test_a_folder_without_proof_gives_no_experience(tmp_path: Path) -> None:
    x, u = walk(6)
    here = [source(write(tmp_path / n / "a", x, u)) for n in ("one", "two", "made")]
    safe = tmp_path / "safe.json"
    row = {"machine": [0] * 6, "line": list(range(6)), "at": [0] * 6, "clash": []}
    safe.write_text(json.dumps({"folders": {str(here[0].path): {"train": row}}, "prefixes": []}))
    facts = T.give_experience(here, safe, [str(tmp_path / "made")], "train")
    assert facts == {"folders": 2, "share_of_weight": 0.667}
    assert [getattr(s, "kin", None) is not None for s in here] == [True, False, True]
    b = T.make_batch([here[1]], np.random.default_rng(0), ask(), SMALL, CPU, 16)
    assert (b["mem_of"] == -1).all() and len(b["mem_values"]) == 0
    safe.write_text(json.dumps({"folders": {str(here[0].path): {"train": row | {"machine": [0] * 5}}}, "prefixes": []}))
    with pytest.raises(ValueError, match="6 recordings"):  # the list was made for other data
        T.give_experience(here, safe, [], "train")


def test_made_up_folders_are_searched_for_common_rows_on_first_use(tmp_path: Path) -> None:
    src = source(folder(tmp_path))  # twins 2k and 2k + 1
    with np.load(src.path / "train.npz") as z:
        bare = {k: z[k] for k in ("observations", "controls")}
    src.path = write(tmp_path / "bare", bare["observations"], bare["controls"])  # nobody names the twins
    T.give_experience([src], None, [str(tmp_path)], "train")
    assert all(not src.kin.others(e)[e ^ 1] and src.kin.others(e).sum() == 6 for e in range(8))


def test_a_made_up_folder_that_names_its_machines_is_believed(tmp_path: Path) -> None:
    x, u = walk(6)
    src = source(write(tmp_path / "made" / "a", x, u, machine=np.array([0, 0, 0, 1, 1, 1])))
    T.give_experience([src], None, [str(tmp_path / "made")], "train")
    assert np.flatnonzero(src.kin.others(0)).tolist() == [1, 2] and np.flatnonzero(src.kin.others(4)).tolist() == [3, 5]


# ---------------------------------------------------------------- the same view
@pytest.mark.parametrize("seed", range(12))
def test_a_piece_is_read_as_the_window(tmp_path: Path, seed: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """If the piece is the very stretch of the window, it shows the values of the truth: same step, unit, sign, zero point."""
    x, u = walk(4, 720)
    src = source(write(tmp_path / "rig", x / 50, u), Kin(np.zeros(4, int), 720))
    r = np.random.default_rng(seed)
    from physics_tower.augment import View, read_piece, read_view

    view = View(int(r.integers(1, 4)), bool(r.random() < 0.5), True, True, False, False, seed)
    tell: dict = {}
    _, clean, *_ = read_view(src, view, 1, 1, 100, 64, 32, 0, False, -1, 0.05, tell)
    piece = read_piece(src, view, tell, 1, 100, 96, r)
    np.testing.assert_allclose(piece, clean, rtol=1e-5)
    raw = src.cut(1, 100, 96)
    assert not np.allclose(piece, raw)


def test_poor_sensors_are_poor_in_the_pieces_too_but_not_with_the_same_noise(tmp_path: Path) -> None:
    from physics_tower.augment import View, read_piece, read_view

    x, u = walk(4, 720)
    x[..., 1] = x[..., 0]
    src, hits = source(write(tmp_path / "rig", x, u)), 0
    for seed in range(40):
        view, tell = View(1, False, False, False, True, False, seed), {}
        shown, clean, *_ = read_view(src, view, 1, 1, 100, 256, 32, 0, False, -1, 0.05, tell)
        piece = read_piece(src, view, tell, 1, 100, 256, np.random.default_rng(seed))
        a, b = shown[:2, :256] - clean[:2, :256], piece[:2] - clean[:2, :256]
        for k in range(2):
            poor = [bool(np.nanmax(np.abs(v[k])) > 1e-2 * np.std(clean[k])) for v in (a, b)]
            assert np.isnan(a[k]).any() == np.isnan(b[k]).any()
            if tell["size"][k] > 0:
                hits += 1
                assert poor == [True, True] and abs(np.ma.corrcoef(np.ma.masked_invalid(a[k]), np.ma.masked_invalid(b[k]))[0, 1]) < 0.4
        assert np.array_equal(piece[2], clean[2, :256])  # commands are never spoilt
    assert hits > 5


def test_the_memory_has_the_series_names_and_step_of_the_window(tmp_path: Path) -> None:
    x, u = walk(8, 720)
    src = source(write(tmp_path / "rig", x, u), Kin(np.zeros(8, int), 720))
    a = ask(batch_size=64, augment=[("rig", 1.0)], drop_series=0.4)
    b = T.make_batch([src], np.random.default_rng(3), a, SMALL, CPU, 16)
    of = b["mem_of"]
    on = of >= 0
    assert on.all()
    for k, w in (("names", "names"), ("role", "role"), ("step", "step_s")):
        assert torch.equal(b[f"mem_{k}"][of], b[w]), k
    seen = b["mem_seen"][of].any(-1).any(-1)
    assert not (seen & ~b["valid"]).any() and (seen == b["valid"]).float().mean() > 0.95
    k = b["mem_seen"].any(-1).any(1).sum(1)
    assert set(k.tolist()) == {1, 2, 3}


def test_shares_and_short_pasts(tmp_path: Path) -> None:
    x, u = walk(8, 720)
    src = source(write(tmp_path / "rig", x, u), Kin(np.zeros(8, int), 720))
    a = ask(batch_size=400, refs_none=0.25, refs_short=0.5, context=256, horizon=96, mask_share=0.0, channel_mask_share=0.0)
    b = T.make_batch([src], np.random.default_rng(3), a, SMALL, CPU, 16)
    on = b["mem_of"] >= 0
    past = b["seen"][:, 2 if b["seen"].shape[1] > 2 else 0, :256].sum(-1)
    past = b["seen"][..., :256].any(1).sum(-1)
    assert abs(float(on.float().mean()) - 0.75) < 0.07
    assert (past[~on] == 256).all() and abs(float((past[on] < 256).float().mean()) - 0.5) < 0.08
    assert past[past < 256].min() >= 32 and past[past < 256].max() <= 128


@pytest.mark.parametrize("share", [2, 4])
def test_shared_memories_hold_no_window_of_theirs(tmp_path: Path, share: int) -> None:
    x, u = walk(12, 720)
    src = source(write(tmp_path / "rig", x, u), Kin(np.zeros(12, int), 720))
    a = ask(batch_size=32, refs_share=share, drop_series=0.4, augment=[("rig", 0.5)])
    drawn: list = []
    keep = T.draw_memory
    T.draw_memory = lambda s, r, episodes, *z: (drawn.append(list(episodes)), keep(s, r, episodes, *z))[1]
    try:
        b = T.make_batch([src], np.random.default_rng(3), a, SMALL, CPU, 16)
    finally:
        T.draw_memory = keep
    assert len(b["mem_values"]) == 32 // share and all(len(e) == share for e in drawn)
    assert b["mem_of"].tolist() == [i // share for i in range(32)]
    for k in ("names", "role"):
        assert torch.equal(b[f"mem_{k}"][b["mem_of"]], b[k])
    assert not np.logical_and.reduce([src.kin.others(e) for e in drawn[0]])[drawn[0]].any()


def test_the_control_takes_the_pieces_of_another_machine(tmp_path: Path) -> None:
    x, u = walk(8)
    a = source(write(tmp_path / "a", x, u), Kin(np.zeros(8, int), 400))
    b = source(write(tmp_path / "b", x + 1e6, u))
    b.words = b.words + 1
    c = source(write(tmp_path / "a-10s", x + 2e6, u))  # the same names: the same machine, read more slowly
    for s in (a, b, c):
        s.alike = [a, b, c]
    right, wrong = (T.make_batch([a], np.random.default_rng(3), ask(refs_wrong=w, drop_series=0.0), SMALL, CPU, 16) for w in (False, True))
    assert torch.equal(right["mem_seen"].sum((1, 2, 3)) > 0, wrong["mem_seen"].sum((1, 2, 3)) > 0)
    assert right["mem_values"][:, :2].max() < 1e5
    v = wrong["mem_values"][:, :2][wrong["mem_seen"][:, :2]]
    assert v.min() > 9e5 and v.max() < 1.1e6
    assert torch.equal(right["values"], wrong["values"])


# ---------------------------------------------------------------- the rows right before the window
def test_the_pieces_before_the_window_end_where_it_begins(tmp_path: Path) -> None:
    """Strictly earlier rows of the same recording, in every folder, with their age; never a row of the window."""
    n = 6
    x = np.broadcast_to(np.arange(721.0)[None, :, None], (n, 721, 2)) + 10000 * np.arange(n)[:, None, None]
    src = source(write(tmp_path / "rig", x.astype(np.float32), x[:, :720, :1].astype(np.float32)))  # no kin: nothing is proven
    b = T.make_batch([src], np.random.default_rng(3), ask(batch_size=200, refs_before=1.0, refs=4, drop_series=0.0, mask_share=0.0, channel_mask_share=0.0), SMALL, CPU, 16)
    on, count = b["mem_of"] >= 0, set()
    start = b["truth"][:, 0, 0] % 10000
    assert torch.equal(on, start >= 64) and 100 < int(on.sum()) < 200
    for i in torch.nonzero(on).flatten().tolist():
        m = int(b["mem_of"][i])
        for k in range(4):
            j, ok = int(b["mem_age"][m, k]), b["mem_seen"][m, :, k]
            assert ok.any() == (j > 0)
            if j:
                want = b["truth"][i, 0, 0] - 64 * j + torch.arange(64)
                assert torch.equal(b["mem_values"][m, 0, k][ok[0]], want[ok[0]]) and ok[0].float().mean() >= 0.25
                assert (b["mem_values"][m, :, k][ok] < b["truth"][i, 0, 0]).all()  # planted: any row of the window is higher
        count.add(int((b["mem_age"][m] > 0).sum()))
    assert count == {1, 2, 3, 4}


@pytest.mark.parametrize("seed", range(6))
def test_the_pieces_before_are_read_with_the_view(tmp_path: Path, seed: int) -> None:
    from physics_tower.augment import View, read_view

    x, u = walk(4, 720)
    src = source(write(tmp_path / "rig", x / 50, u))
    view, tell, first = View(1 + seed % 3, seed % 2 == 0, True, True, False, False, seed), {}, 500
    read_view(src, view, 1, 1, first, 64, 32, 0, False, -1, 0.05, tell)
    pieces, age = T.draw_before(src, np.random.default_rng(seed), 1, first, [0, 1, 2], view, tell, ask(refs=1))
    _, clean, *_ = read_view(src, view, 1, 1, first - 64 * view.every, 64, 32, 0, False, -1, 0.05, dict(tell))
    np.testing.assert_allclose(pieces[:, 0], clean[:, :64], rtol=1e-5)
    assert age.tolist() == [1]
    src.states[1, first:] += 1e6  # nothing from the first row of the window on is read
    src.controls[1, first:] += 1e6
    again, _ = T.draw_before(src, np.random.default_rng(seed), 1, first, [0, 1, 2], view, tell, ask(refs=1))
    assert np.array_equal(pieces, again)


@torch.no_grad()
def test_age_counts_and_consecutive_pieces_see_each_other(tmp_path: Path) -> None:
    m, b = awake(tower(BIG)), batch(tmp_path, batch_size=8, refs=3)
    r = np.random.default_rng(0)
    b["mem_values"] = torch.as_tensor(r.normal(size=b["mem_values"].shape), dtype=torch.float32)
    b["mem_seen"] = b["mem_valid"][..., None, None].expand(b["mem_values"].shape)
    old = {**b, "mem_age": torch.tensor([[1, 2, 3]]).expand(len(b["mem_values"]), 3)}
    q = m(old)["zq"]
    turn = {**old, "mem_values": b["mem_values"].flip(2), "mem_age": old["mem_age"].flip(1)}
    assert torch.allclose(m(turn)["zq"], q, atol=1e-4)  # the age tells the place, not the row of the table
    assert not torch.allclose(m({**old, "mem_age": old["mem_age"].flip(1)})["zq"], q, atol=1e-3)
    assert not torch.allclose(m(b)["zq"], q, atol=1e-3)
    changed = {**old, "mem_values": b["mem_values"].clone()}
    changed["mem_values"][:, :, 2, :32] = changed["mem_values"][:, :, 2, 32:]
    changed["mem_values"][:, :, 2, 32:] = b["mem_values"][:, :, 2, :32]  # the same level and spread
    first = lambda z: m.remember(z)["kept"][-1][0][:, :, :, :4]  # noqa: E731 (what the last block gives of the first piece)
    assert not torch.allclose(first(changed), first(old), atol=1e-3)  # it reads the third piece
    loose = {**changed, "mem_age": torch.zeros_like(old["mem_age"])}
    assert torch.allclose(first(loose), first({**old, "mem_age": loose["mem_age"]}), atol=1e-5)  # pieces of other recordings do not
    both = {**old, "mem_age": torch.tensor([[1, 0, 2]]).expand(len(b["mem_values"]), 3)}
    assert torch.isfinite(m(both)["zq"]).all() and not torch.allclose(m(both)["zq"], q, atol=1e-3)
    gone = {**old, "mem_seen": old["mem_seen"].clone()}
    gone["mem_seen"][:, :, 1] = False  # a missing piece in the middle: as if it were not in the table
    less = {**gone, **{k: gone[k][:, :, [0, 2]] for k in ("mem_values", "mem_seen")}, "mem_age": gone["mem_age"][:, [0, 2]]}
    assert torch.allclose(m(gone)["zq"], m(less)["zq"], atol=1e-4)


# ---------------------------------------------------------------- the model
def batch(tmp_path: Path, **k: object) -> dict:
    x, u = walk(8)
    src = source(write(tmp_path / "rig", x - 1000 * np.arange(8)[:, None, None].astype(np.float32), u), Kin(np.zeros(8, int), 400))
    return T.make_batch([src], np.random.default_rng(3), ask(**k), SMALL, CPU, 16)


def without(b: dict) -> dict:
    return {k: v for k, v in b.items() if not k.startswith("mem_")}


SCRIPT = """
import sys, pickle, numpy as np, torch; from pathlib import Path; sys.path.insert(0, sys.argv[1]); sys.dont_write_bytecode = True
from physics_tower import train as T; from physics_tower.model import Lpm, LpmConfig; from physics_tower.logs import __file__ as f; assert "code-18" in f
w = pickle.load(open(sys.argv[2], "rb")); c = LpmConfig(**w["config"]); m = Lpm(c).eval(); m.load_state_dict(w["state"]); src = T.Source(Path(w["folder"]), "train", 1.0, c)
new = Lpm.__init__; torch.manual_seed(9); fresh = Lpm(c).state_dict()
b = [T.make_batch([src], np.random.default_rng(s), w["args"], c, torch.device("cpu"), 16) for s in range(4)]
with torch.no_grad(): q = [m(x)["q"] for x in b]
pickle.dump((b, q, fresh), open(sys.argv[3], "wb"))
"""


@pytest.mark.skipif(not OLD.is_dir(), reason="code-18 is not here")
def test_without_pieces_everything_is_that_of_code_18_bit_for_bit(tmp_path: Path) -> None:
    """Windows, answers, start of the weights; also the windows of a run that has experience."""
    x, u = walk(8, 720)
    src = source(write(tmp_path / "rig", x, u), Kin(np.zeros(8, int), 720))
    old = tower(SMALL)
    a = ask(augment=[("rig", 0.5)], random_past=32, random_past_share=0.25, refs_before=0.5)
    cfg = SMALL.to_dict()
    for k in ("refs", "recent", "cycle", "coarse", "response"):
        del cfg[k]
    (tmp_path / "in").write_bytes(pickle.dumps({"config": cfg, "state": old.state_dict(), "folder": str(src.path), "args": a}))
    subprocess.run([sys.executable, "-c", SCRIPT, str(OLD), str(tmp_path / "in"), str(tmp_path / "out")], check=True, env={**os.environ, "PYTHONPATH": str(OLD)})  # noqa: S603
    batches, answers, fresh = pickle.loads((tmp_path / "out").read_bytes())  # noqa: S301
    new = Lpm(BIG).eval()
    new.load_old(old.state_dict())
    for s, (b, q) in enumerate(zip(batches, answers, strict=True)):
        mine = T.make_batch([src], np.random.default_rng(s), a, SMALL, CPU, 16)
        assert {k for k in mine if not k.startswith("mem_")} == set(b)
        for k in b:
            assert torch.equal(mine[k].nan_to_num(-7), b[k].nan_to_num(-7)) if torch.is_tensor(b[k]) else mine[k] == b[k], k
        with torch.no_grad():
            assert torch.equal(new(b)["q"], q) and torch.equal(old(b)["q"], q)
            off = {**mine, "mem_of": torch.full_like(mine["mem_of"], -1)}
            assert torch.equal(new(off)["q"], q)
    torch.manual_seed(9)
    start = Lpm(BIG).state_dict()
    assert all(torch.equal(start[k], v) for k, v in fresh.items())
    with pytest.raises(RuntimeError, match="do not fit"):
        new.load_old({k: v for k, v in old.state_dict().items() if k != "head.bias"})


@torch.no_grad()
def test_rows_without_a_memory_beside_rows_with_one(tmp_path: Path) -> None:
    """In a mixed batch a window without a memory gets the answer it gets alone."""
    m, b = awake(tower(BIG)), batch(tmp_path, refs_none=0.5)
    off = b["mem_of"] < 0
    assert 2 < int(off.sum()) < 14
    a, c = m(b)["zq"], m(without(b))["zq"]
    assert torch.allclose(a[off], c[off], atol=1e-4) and not torch.allclose(a[~off], c[~off], atol=1e-2)


@torch.no_grad()
def test_order_and_number_of_places_do_not_matter(tmp_path: Path) -> None:
    m, b = awake(tower(BIG)), batch(tmp_path)
    q = m(b)["zq"]
    turn = {**b, "mem_values": b["mem_values"].flip(2), "mem_seen": b["mem_seen"].flip(2)}
    assert torch.allclose(m(turn)["zq"], q, atol=1e-4)
    wide = lambda x: torch.cat([torch.zeros_like(x), x], 2)  # noqa: E731
    assert torch.allclose(m({**b, "mem_values": wide(b["mem_values"]), "mem_seen": wide(b["mem_seen"]), "mem_age": torch.zeros(len(b["mem_values"]), 6, dtype=torch.long)})["zq"], q, atol=1e-4)
    late = {**b, "mem_values": b["mem_values"].roll(16, 3), "mem_seen": b["mem_seen"]}
    assert not torch.allclose(m(late)["zq"], q, atol=1e-3)  # but the order inside a piece does


@torch.no_grad()
def test_the_memory_never_sees_the_window_and_can_be_kept(tmp_path: Path) -> None:
    m, b = awake(tower(BIG)), batch(tmp_path)
    kept = m.remember(b)
    other = {**b, "values": b["values"] + 3}
    for (k1, v1), (k2, v2) in zip(kept["kept"], m.remember(other)["kept"], strict=True):
        assert torch.equal(k1, k2) and torch.equal(v1, v2)
    assert torch.equal(m({**without(b), "memory": kept, "mem_of": b["mem_of"]})["zq"], m(b)["zq"])


@torch.no_grad()
def test_one_shared_memory_gives_the_answer_of_many_equal_ones(tmp_path: Path) -> None:
    m, b = awake(tower(BIG)), batch(tmp_path, drop_series=0.0)
    n = len(b["values"])
    one = {**b, **{k: b[k][:1] for k in b if k.startswith("mem_")}, "mem_of": torch.zeros(n, dtype=torch.long)}
    many = {**b, **{k: b[k][:1].expand(n, *b[k].shape[1:]) for k in b if k.startswith("mem_") and k != "mem_of"}, "mem_of": torch.arange(n)}
    assert torch.allclose(m(one)["zq"], m(many)["zq"], atol=1e-4)


@torch.no_grad()
def test_empty_places_and_other_machines_change_nothing(tmp_path: Path) -> None:
    """Rows of narrow and wide machines in one step: each row as alone."""
    x, u = walk(8)
    a = source(write(tmp_path / "a", x, u), Kin(np.zeros(8, int), 400))
    y = np.concatenate([x, x[..., :1] * 2, x[..., :1] * 3], -1)
    b = source(write(tmp_path / "b", y, u), Kin(np.zeros(8, int), 400))
    q = ask(machines=4, batch_size=16, refs_none=0.3)
    m, both = awake(tower(BIG)), T.mixed_batch([a, b], np.random.default_rng(5), q, SMALL, CPU, 16)
    assert len({p for p in both["source"].split("+")}) == 2
    together, rng, at = m(both)["zq"], np.random.default_rng(5), 0
    for _ in range(4):
        one = T.make_batch([a, b], rng, argparse.Namespace(**{**vars(q), "batch_size": 4}), SMALL, CPU, 16)
        v = one["values"].shape[1]
        ok = one["valid"]
        assert torch.allclose(m(one)["zq"][ok], together[at : at + 4, :v][ok], atol=1e-3)
        at += 4


def test_the_window_keeps_its_own_level_and_spread_and_every_new_part_learns(tmp_path: Path) -> None:
    m, b = tower(BIG), batch(tmp_path, refs_none=0.3, refs_before=0.5)
    out, plain = m(b), m(without(b))
    assert torch.equal(out["loc"], plain["loc"]) and torch.equal(out["scale"], plain["scale"])
    T.step_loss(m, b, ask())[0].backward()
    for n in M.NEW[1:]:  # the first belongs to a long past
        assert m.get_parameter(n).grad.abs().sum() > 0, n


@torch.no_grad()
def test_a_command_that_stood_still_keeps_the_size_of_its_move() -> None:
    """In the units of the window two moves of different size are cut to the same value; in those of the machine not."""
    m = awake(tower(BIG))
    r = np.random.default_rng(0)
    refs = np.stack([r.normal(size=(2, 64)).cumsum(1), (r.random((2, 64)) < 0.5) * 5.0])
    q = []
    for size in (1.0, 5.0):
        s = [{"name": "Level", "role": "target", "values": np.sin(np.arange(64)), "refs": refs[0]},
             {"name": "Order", "role": "control", "values": np.zeros(64), "future": np.full(32, size), "refs": refs[1]}]  # fmt: skip
        for drop in (False, True):
            raw = {"series": [{k: v for k, v in x.items() if k != "refs" or not drop} for x in s], "horizon": 32}
            b = collate([window_arrays(raw, BIG)], 1.0, CPU)
            b["n_future"] = 2
            q.append(m(b)["q"][:, 0])
    assert torch.equal(q[1], q[3])  # without experience the size is lost: that is code-18
    assert not torch.allclose(q[0], q[2], atol=1e-3)


# ---------------------------------------------------------------- forecast


def test_an_old_run_folder_loads(tmp_path: Path) -> None:
    cfg = SMALL.to_dict()
    del cfg["refs"]  # as code-18 wrote it
    torch.save(tower(SMALL).state_dict(), tmp_path / "weights.pt")
    (tmp_path / "lpm.json").write_text(json.dumps({"config": cfg}))
    assert load_lpm(tmp_path).config.refs is False
    (tmp_path / "lpm.json").write_text(json.dumps({"config": cfg | {"refs": True}}))
    assert float(load_lpm(tmp_path).machine_in.weight.abs().sum()) == 0


# ---------------------------------------------------------------- with training, only where it is allowed
def test_a_short_run_trains_goes_on_and_loads(tmp_path: Path) -> None:
    x, u = walk(8)
    root = write(tmp_path / "made" / "rig", x, u)
    line = ["--source", str(root), "--refs-from", str(tmp_path / "made"), "--device", "cpu", "--steps", "4", "--warmup", "1", "--batch-size", "8", "--machines", "2",
            "--width", "32", "--heads", "2", "--blocks", "4", "--context", "64", "--horizon", "32", "--eval-batches", "1", "--copy", "--near", "32", "--refs", "4"]  # fmt: skip
    meta = T.main([*line, "--out", str(tmp_path / "run")])
    assert meta["config"]["refs"] and load_lpm(tmp_path / "run").nothing.abs().sum() > 0
    T.main([*line, "--refs-share", "4", "--out", str(tmp_path / "run2")])
    T.main([*line, "--refs-wrong", "--refs-before", "1", "--out", str(tmp_path / "run3")])


def toy(n: int, seed: int, still: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two kinds of machine: the sensor follows the command up or down. The level tells nothing (another zero point each time)."""
    r = np.random.default_rng(seed)
    t, sign = 288, np.where(np.arange(n) % 2, 1.0, -1.0)
    u = np.zeros((n, t))
    for i in range(n):
        at = np.sort(r.choice(np.arange(4, t), 10, replace=False))
        u[i] = np.interp(np.arange(t), at, r.random(10)) * 0 + r.random(11)[np.searchsorted(at, np.arange(t), "right")]
    if still:
        u[:, :still] = u[:, :1]
        u[:, still:] = (u[:, :1] + r.uniform(0.3, 0.7, (n, 1))) % 1
    x, y = np.zeros((n, t + 1)), (sign * u[:, 0])
    for k in range(t):
        x[:, k] = y
        y = y + (sign * u[:, k] - y) / 4
    x[:, t] = y
    x = x + r.normal(size=(n, 1)) * 3 + r.normal(size=x.shape) * 0.03
    return x[..., None].astype(np.float32), u[..., None].astype(np.float32), (sign > 0).astype(int)


@pytest.mark.skipif(os.environ.get("V3_TRAIN_TESTS") != "1", reason="a slow toy run: set V3_TRAIN_TESTS=1")
def test_the_right_experience_helps_and_the_wrong_one_does_not(tmp_path: Path) -> None:
    """The gain of the command cannot be known from a window in which it stood still; another recording shows it."""
    x, u, kind = toy(400, 0)
    root = write(tmp_path / "toy", x, u)
    row = {"machine": kind.tolist(), "line": list(range(400)), "at": [0] * 400, "clash": []}
    (tmp_path / "safe.json").write_text(json.dumps({"folders": {str(root): {"train": row}}, "prefixes": []}))
    steps = os.environ.get("V3_TOY_STEPS", "1500")
    T.main(["--source", str(root), "--refs-safe", str(tmp_path / "safe.json"), "--device", "cpu", "--steps", steps, "--warmup", "100", "--batch-size", "32", "--lr", "0.001",
            "--width", "64", "--heads", "2", "--blocks", "4", "--patch", "8", "--context", "64", "--horizon", "32", "--eval-batches", "1", "--eval-every", "500", "--drop-series", "0",
            "--mask-share", "0", "--refs", "3", "--refs-none", "0.25", "--refs-before", os.environ.get("V3_TOY_BEFORE", "0"), "--out", str(tmp_path / "run")])  # fmt: skip
    m = load_lpm(tmp_path / "run").eval()
    n = 120
    x, u, kind = toy(n, 1, still=64)
    y, v, k2 = toy(400, 2)
    r, err = np.random.default_rng(3), {}
    for what in ("none", "right", "wrong"):
        items = []
        for i in range(n):
            pick = r.choice(np.flatnonzero(k2 == (kind[i] if what != "wrong" else 1 - kind[i])), 3, replace=False)
            s = [{"name": "Sensor_0", "role": "target", "values": x[i, :64, 0]}, {"name": "Order_0", "role": "control", "values": u[i, :64, 0], "future": u[i, 64:96, 0]}]
            if what != "none":
                s[0]["refs"], s[1]["refs"] = y[pick, 100:164, 0], v[pick, 100:164, 0]
            items.append(window_arrays({"series": s, "horizon": 32}, m.config))
        b = collate(items, 1.0, CPU)
        b["n_future"] = 4
        with torch.no_grad():
            err[what] = float((m(b)["q"][:, 0, 64:, 4].numpy() - x[:, 64:96, 0]).__abs__()[:, 8:].mean())
    err["still"] = float(np.abs(x[:, 72:96, 0] - x[:, 56:64, 0].mean(1, keepdims=True)).mean())
    print("toy errors", {k: round(v, 3) for k, v in err.items()})
    assert err["right"] < 0.6 * err["none"] and err["wrong"] > err["none"]


@torch.no_grad()
def test_compiled_blocks_as_with_fast_give_the_same_answers(tmp_path: Path) -> None:
    """``--fast`` compiles every block; the block now has three ways to be called."""
    m, b = awake(tower(BIG)), batch(tmp_path, refs_none=0.4)
    q = m(b)["zq"], m(without(b))["zq"]
    for block in m.blocks:
        block.compile(dynamic=True, backend="aot_eager")  # as the trainer, without the machine code
    assert torch.allclose(m(b)["zq"], q[0], atol=1e-4) and torch.allclose(m(without(b))["zq"], q[1], atol=1e-4)


def test_less_memory_on_the_card_changes_no_gradient(monkeypatch: pytest.MonkeyPatch) -> None:
    """Blocks that are computed again on the way back give the same loss and gradients, and are used."""
    from torch.utils import checkpoint as C

    from physics_tower import model as M

    torch.manual_seed(0)
    c = LpmConfig(width=32, heads=2, blocks=4, predictor_blocks=0, refs=True, copy=True, near=64)
    net = Lpm(c)
    for x in net.parameters():  # maps that start at zero would hide a fault
        torch.nn.init.normal_(x, std=0.05)
    b, v, t, k = 4, 3, 352, 3
    g = torch.Generator().manual_seed(1)
    values = torch.randn(b, v, t, generator=g)
    seen = torch.ones(b, v, t, dtype=torch.bool)
    seen[:, :2, 256:] = False
    role = torch.tensor([[M.FORECAST, M.FORECAST, M.KNOWN]]).expand(b, -1)
    batch = {"values": values, "seen": seen, "role": role, "told": role == M.KNOWN, "valid": torch.ones(b, v, dtype=torch.bool),
             "names": torch.zeros(b, v, c.max_name_words, dtype=torch.long), "step_s": torch.ones(b), "context": 256, "n_future": 6,
             "mem_values": torch.randn(2, v, k, 256, generator=g), "mem_seen": torch.ones(2, v, k, 256, dtype=torch.bool),
             "mem_age": torch.tensor([[0, 0, 0], [1, 2, 3]]), "mem_of": torch.tensor([0, 1, -1, 1]), "mem_role": role[:2],
             "mem_names": torch.zeros(2, v, c.max_name_words, dtype=torch.long), "mem_valid": torch.ones(2, v, dtype=torch.bool), "mem_step": torch.ones(2)}  # fmt: skip
    calls, real = [], C.checkpoint
    monkeypatch.setattr(M, "checkpoint", lambda *a, **q: (calls.append(1), real(*a, **q))[1])
    got = []
    for again in (False, True):
        monkeypatch.setattr(M, "COMPUTE_AGAIN", again)
        net.zero_grad()
        loss = net(batch)["zq"].square().mean()
        loss.backward()
        got.append([loss.detach(), *(x.grad.clone() for x in net.parameters() if x.grad is not None)])
        assert bool(calls) == again
    assert len(got[0]) == len(got[1])
    assert any(float(x.abs().max()) > 1e-6 for x in got[0][1:])
    for x, y in zip(*got, strict=True):
        assert torch.allclose(x, y, rtol=1e-5, atol=1e-8)
    calls.clear()
    with torch.no_grad():
        net(batch)
    assert not calls, "without a way back nothing is computed again"
