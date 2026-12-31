"""code-20 against code-19: the same batches, answers, losses and gradients, with less work."""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
from test_new_parts import CPU, KW, folder  # noqa: E402
from test_refs import ask, awake, tower, walk, write  # noqa: E402

from physics_tower import model as M  # noqa: E402
from physics_tower import train as T  # noqa: E402
from physics_tower.feed import Feed  # noqa: E402
from physics_tower.model import LpmConfig  # noqa: E402
from physics_tower.packing import bins, pack, sheets, tokens  # noqa: E402
from physics_tower.refs import Kin  # noqa: E402

BIG = LpmConfig(**KW, copy=True, near=32, refs=True)


def sources(tmp_path: Path) -> list:
    """Three machines of 3, 5 and 9 series, one of them with twins."""
    out = []
    for name, more in (("a", 0), ("b", 2), ("c", 6), ("d", 6)):
        x, u = walk(10, 720, seed=more)
        x = np.concatenate([x, *[x[..., :1] * (k + 2) for k in range(more)]], -1)
        s = T.Source(write(tmp_path / name, x, u), "train", 1.0, BIG)
        s.kin = Kin(np.zeros(10, int), 720) if name != "b" else None
        s.words = s.words + (name == "d")  # another machine of the shape of c
        out.append(s)
    out.append(T.Source(folder(tmp_path), "train", 1.0, BIG))
    return out


def full(**k: object) -> argparse.Namespace:
    base = dict(machines=4, batch_size=16, refs=4, refs_none=0.3, refs_before=0.5, refs_short=0.5, drop_series=0.4,
                augment=[("a", 0.7), ("c", 0.5)], random_past=32, random_past_share=0.3, reference_until_forecast=True)  # fmt: skip
    return ask(**{**base, **k})


def test_bins_hold_every_window_once_and_none_twice() -> None:
    r = np.random.default_rng(0)
    for _ in range(200):
        wide = [int(x) for x in r.integers(1, 17, r.integers(1, 65))]
        taken = [(b, k) for (b, a), n in zip(bins(wide, 16), wide, strict=True) for k in range(a, a + n)]
        assert len(set(taken)) == sum(wide) and max(k for _, k in taken) < 16
        size = [(int(n), int(k)) for n, k in zip(r.integers(1, 17, 30), r.integers(1, 8, 30), strict=True)]
        cells = [(s, i, j) for (s, a, t), (n, k) in zip(sheets(size, 16, 7), size, strict=True) for i in range(a, a + n) for j in range(t, t + k)]
        assert len(set(cells)) == sum(n * k for n, k in size) and max(j for *_, j in cells) < 7 and max(i for _, i, _ in cells) < 16


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("room", [1e9, 0.0])
def test_a_packed_step_has_the_same_answers_loss_and_gradients(tmp_path: Path, seed: int, room: float) -> None:
    s, m = sources(tmp_path), awake(tower(BIG)).double()
    a = full() if seed else full(refs_none=1.0)  # once without any memory
    b = T.mixed_batch(s, np.random.default_rng(seed), a, BIG, CPU, 16)
    b = {k: x.double() if torch.is_tensor(x) and x.is_floating_point() else x for k, x in b.items()}
    p = pack(b)
    assert tokens(p, 16)[0] < b["values"].numel() / 16
    one, two = m(b), m(p, room=room)
    at, on = p["packed"], b["valid"]
    order = [torch.nonzero(x).flatten().tolist() for x in on]
    seen = {i: 0 for i in range(len(on))}
    for r in range(at.shape[0]):
        for c in range(at.shape[1]):
            i = int(at[r, c])
            if i >= 0:
                j = order[i][seen[i]]
                seen[i] += 1
                assert torch.allclose(two["q"][r, c], one["q"][i, j], rtol=1e-6, atol=1e-7)
    assert [seen[i] for i in range(len(on))] == [len(x) for x in order]
    got = []
    for batch, k in ((b, {}), (p, {"room": room})):
        m.zero_grad()
        loss, facts = T.step_loss(m, batch, a, **k)
        loss.backward()
        got.append((loss, facts["mae_z"], {n: x.grad.clone() for n, x in m.named_parameters() if x.grad is not None}))
        assert torch.equal(T.step_loss(m, batch, a, **k, facts=False)[0], loss)
    assert torch.allclose(got[0][0], got[1][0], rtol=1e-9) and got[0][1] == pytest.approx(got[1][1], rel=1e-6)
    assert got[0][2].keys() == got[1][2].keys()
    for n, x in got[0][2].items():
        assert torch.allclose(x, got[1][2][n], rtol=1e-5, atol=1e-9), n


def test_a_window_never_reads_its_neighbour_in_the_same_row(tmp_path: Path) -> None:
    """Another window, or another memory, with other values: the answers of the rest stay bit for bit."""
    s, m = sources(tmp_path), awake(tower(BIG))
    b = T.mixed_batch(s, np.random.default_rng(3), full(), BIG, CPU, 16)
    other = {**b, "values": b["values"].clone(), "mem_values": b["mem_values"].clone()}
    k = int(torch.nonzero(b["mem_of"] >= 0)[0])
    other["values"][k] = other["values"][k] * 1.7 + 1
    other["mem_values"][b["mem_of"][k]] *= -2
    p, q = pack(b), pack(other)
    with torch.no_grad():
        x, y = m(p)["zq"], m(q)["zq"]
    mine = p["packed"] == k
    assert mine.any() and (p["packed"][mine.any(1)] != k).any()  # it does have a neighbour
    rest = p["valid"] & ~mine
    assert torch.equal(x[rest], y[rest]) and not torch.allclose(x[mine], y[mine], atol=1e-3)


def test_what_is_computed_again_follows_the_room() -> None:
    m = M.Lpm(LpmConfig(refs=True, copy=True, near=64))
    ask_ = lambda w, k, room: m.again(w, k, w // 22, 134, room)  # noqa: E731
    assert ask_(13000, 19000, 17) == (False, 0)
    steps = [ask_(20000, 60000, r) for r in (30, 20, 17, 12, 8, 0)]
    assert steps == sorted(steps) and steps[0] == (False, 0) and steps[-1] == (True, 10)


HARD = dict(name_hide_share=0.5, command_hide_share=0.5, random_offset=0.5, mask_blocks=True, pair_share=0.5)


@pytest.mark.parametrize("k", [{}, HARD, {"refs_share": 2, "machines": 2}, {"refs": 0}, {"refs_wrong": True}])
def test_the_processes_give_the_batches_of_one(tmp_path: Path, k: dict) -> None:
    s, a = sources(tmp_path), full(**k)
    s[-1].name = "wide-" + s[-1].name  # made up: it gets other zero points
    for x in s:
        x.alike = [y for y in s if (y.n_states, y.controls.shape[-1]) == (x.n_states, x.controls.shape[-1])]
    rng, want = np.random.default_rng(5), []
    for _ in range(12):
        b = T.mixed_batch(s, rng, a, BIG, CPU, 16)
        want.append(b | {"rng": rng.bit_generator.state})

    def make(state: dict, dry: bool) -> tuple:
        r = np.random.default_rng(0)
        r.bit_generator.state = state
        return T.mixed_batch(s, r, a, BIG, CPU, 16, dry), r.bit_generator.state

    for first in (0, 4):  # from the start, and gone on from a saved state
        feed = Feed(make, want[first - 1]["rng"] if first else np.random.default_rng(5).bit_generator.state, 3, CPU)
        try:
            for w in want[first:]:
                got = next(feed)
                assert got.keys() == w.keys()
                for n, x in w.items():
                    assert (torch.equal(got[n].nan_to_num(-7), x.nan_to_num(-7)) and got[n].dtype == x.dtype) if torch.is_tensor(x) else got[n] == x, n
        finally:
            feed.close()
        assert not any(j.is_alive() for j in feed.jobs)


def test_the_dry_way_reads_nothing(tmp_path: Path) -> None:
    s, a = sources(tmp_path), full(**HARD)
    for x in s:
        x.states, x.controls = (np.broadcast_to(np.float32(np.nan), y.shape) for y in (x.states, x.controls))
        x.cut = x.past = x.past_reference = None  # a call would fail
    assert T.mixed_batch(s, np.random.default_rng(1), a, BIG, CPU, 16, True) == {}


def test_a_failing_or_dying_process_stops_the_run() -> None:
    def bad(state: dict, dry: bool) -> tuple:
        if not dry:
            raise ValueError("broken file")
        return {}, state

    def dead(state: dict, dry: bool) -> tuple:
        os._exit(3)

    def drift(state: dict, dry: bool) -> tuple:
        return {}, {"n": state.get("n", 0) + 1 + dry}

    for make, says in ((bad, "broken file"), (dead, "ended with 3"), (drift, "another state")):
        t = time.time()
        with pytest.raises(RuntimeError, match=says):
            next(Feed(make, {}, 2, CPU))
        assert time.time() - t < 20


def test_a_step_that_does_not_fit_is_taken_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    root = write(tmp_path / "made" / "rig", *walk(8, 720))
    line = ["--source", str(root), "--refs-from", str(tmp_path / "made"), "--device", "cpu", "--steps", "4", "--warmup", "1", "--batch-size", "8", "--machines", "2",
            "--width", "32", "--heads", "2", "--blocks", "4", "--context", "64", "--horizon", "32", "--eval-batches", "1", "--copy", "--near", "32", "--refs", "4"]  # fmt: skip
    T.main([*line, "--out", str(tmp_path / "one")])
    real, rooms = T.way_back, []

    def full_card(*a: object) -> torch.Tensor:
        rooms.append(a[-1])
        if len(rooms) == 2:
            raise torch.OutOfMemoryError("CUDA out of memory")
        return real(*a)

    monkeypatch.setattr(T, "way_back", full_card)
    T.main([*line, "--out", str(tmp_path / "two"), "--workers", "0"])
    assert len(rooms) == 5 and rooms[2] == 0
    a, b = (torch.load(tmp_path / n / "weights.pt") for n in ("one", "two"))
    assert all(torch.allclose(a[k], b[k], atol=1e-6) for k in a)
    T.main([*line, "--out", str(tmp_path / "three"), "--no-pack"])
    c = torch.load(tmp_path / "three" / "weights.pt")
    assert all(torch.allclose(a[k], c[k], atol=2e-5) for k in a)


def test_speed_options_do_not_make_another_run() -> None:
    line = ["--source", "x", "--out", "y"]
    a, b = T.settings(T.parse(line)), T.settings(T.parse([*line, "--workers", "0", "--no-pack", "--room", "9"]))
    assert a == b and "seed" in a


@pytest.mark.skipif(os.environ.get("V3_TRAIN_TESTS") != "1", reason="the compiler needs a minute: set V3_TRAIN_TESTS=1")
def test_the_compiled_blocks_with_the_way_back_give_the_same_gradients(tmp_path: Path) -> None:
    """The whole compiler, with nothing and with everything computed again."""
    torch._dynamo.config.recompile_limit = 64
    s, a, m = sources(tmp_path), full(), awake(tower(BIG))
    b = [pack(T.mixed_batch(s, np.random.default_rng(k), a, BIG, CPU, 16)) for k in range(2)]

    def grads(room: float) -> list:
        out = []
        for x in b:
            m.zero_grad()
            loss, _ = T.step_loss(m, x, a, room=room, facts=False)
            loss.backward()
            out += [loss.detach(), *(p.grad.clone() for p in m.parameters() if p.grad is not None)]
        return out

    want = grads(1e9)
    for block in m.blocks:
        block.compile(dynamic=True)
    for room in (1e9, 0.0):
        for x, y in zip(want, grads(room), strict=True):
            assert torch.allclose(x, y, rtol=2e-3, atol=1e-5)


OLD = Path(__file__).resolve().parents[2] / "code-19"
SCRIPT = """
import sys, json; sys.path.insert(0, sys.argv[1]); from physics_tower import train as T; assert "code-19" in T.__file__
line = json.loads(sys.argv[2]); print(json.dumps(T.settings(T.parse(line)))); sys.stdout.flush()
if len(sys.argv) > 3: T.main(line)
"""


def old_code(line: list, train: bool) -> dict:
    """Run code-19 with a command line; return its settings."""
    import json
    import subprocess

    out = subprocess.run([sys.executable, "-c", SCRIPT, str(OLD), json.dumps(line), *["train"] * train], check=True, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(OLD)})  # noqa: S603
    return json.loads(out.stdout.splitlines()[0])


@pytest.mark.skipif(not OLD.is_dir(), reason="code-19 is not here")
def test_a_state_of_code_19_belongs_to_the_same_run() -> None:
    line = ["--source", "x", "--out", "y", "--refs", "7", "--copy"]
    old, new = old_code(line, False), T.settings(T.parse(line))
    assert old["refs_safe"] != new["refs_safe"] and T.same_run(old, new)
    assert not T.same_run(old, new | {"cycle": "1536"}) and not T.same_run(old, new | {"seed": "1"}) and not T.same_run(old, new | {"refs_safe": __file__})


@pytest.mark.skipif(not OLD.is_dir(), reason="code-19 is not here")
def test_a_whole_run_ends_with_the_weights_of_code_19(tmp_path: Path) -> None:
    for name, more in (("a", 0), ("b", 4)):
        x, u = walk(10, 720, seed=more)
        write(tmp_path / "made" / name, np.concatenate([x, *[x[..., :1] * (k + 2) for k in range(more)]], -1), u)
    line = ["--source", str(tmp_path / "made/a"), "--source", str(tmp_path / "made/b"), "--refs-from", str(tmp_path / "made"), "--device", "cpu", "--steps", "12", "--warmup", "3",
            "--batch-size", "16", "--machines", "4", "--width", "32", "--heads", "2", "--blocks", "4", "--context", "64", "--horizon", "32", "--eval-batches", "2", "--copy", "--near", "32",
            "--refs", "4", "--augment", "a@0.5", "--random-past", "32", "--reference-until-forecast"]  # fmt: skip
    new = T.main([*line, "--out", str(tmp_path / "new")])
    old_code([*line, "--out", str(tmp_path / "old")], True)
    a, b = (torch.load(tmp_path / n / "weights.pt") for n in ("old", "new"))
    far = max(float((a[k] - b[k]).abs().max()) for k in a)
    moved = max(float((a[k] - x).abs().max()) for k, x in M.Lpm(LpmConfig(**new["config"])).state_dict().items())
    print("largest difference of a weight", far, "the weights moved up to", moved)
    assert far < 1e-4 < moved
