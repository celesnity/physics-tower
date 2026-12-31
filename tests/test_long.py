"""Long runs: passes over the data, large steps in small pieces, averaged weights."""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
from test_new_parts import CPU  # noqa: E402
from test_past import LARGE, LINE, ask, shaken, sources  # noqa: E402

from physics_tower import long as L  # noqa: E402
from physics_tower import train as T  # noqa: E402
from physics_tower.feed import Feed  # noqa: E402
from physics_tower.forecast import load_lpm  # noqa: E402
from physics_tower.packing import tokens  # noqa: E402


class Plain:
    """What the plan reads of a source."""

    def __init__(self, name: str, episodes: int, rows: int, weight: float) -> None:
        self.name, self.weight, self.path = name, weight, Path("/") / name
        self.states, self.controls = np.broadcast_to(np.float32(0), (episodes, rows + 1, 2)), np.broadcast_to(np.float32(0), (episodes, rows, 1))


def passes(s: list, steps: int, windows: int, a: argparse.Namespace) -> np.ndarray:
    w = np.array([x.weight for x in s])
    return steps * windows * w / w.sum() * np.array([L.rows_shown(x, a) for x in s]) / np.array([L.rows_held(x) for x in s])


# ---------------------------------------------------------------- how long
def test_the_rows_a_window_shows_are_those_that_are_drawn(tmp_path: Path) -> None:
    a = ask(full_share=0.5)
    for s in sources(tmp_path):
        rng, drawn = np.random.default_rng(0), []
        for _ in range(4000):
            short = rng.random() < a.random_past_share
            drawn.append(s.place_long(rng, a, 16, 1, short)[2] + a.horizon)
        assert L.rows_shown(s, a) == pytest.approx(np.mean(drawn), rel=0.03)


def test_the_plan_gives_the_epochs_asked_for_and_keeps_the_limits() -> None:
    a = ask(batch_size=64, accumulate=4, full_share=0.5)
    s = [Plain("small", 4, 2400, 1.0), Plain("middle", 100, 2400, 1.0), Plain("large", 3000, 2400, 1.0)]
    steps, facts = L.plan(s, a, epochs=20, least=5, most=50)
    got = passes(s, steps, 256, a)
    held = np.array([L.rows_held(x) for x in s])
    assert (got * held).sum() / held.sum() == pytest.approx(20, rel=0.01)
    assert got[0] == pytest.approx(50, rel=0.01) and got.min() >= 4.95 and got.max() <= 50.5
    assert facts["epochs"] == 20 and facts["steps"] == steps


def test_without_a_limit_that_binds_the_shares_stay() -> None:
    a = ask(batch_size=64)
    s = [Plain("a", 100, 2400, 1.0), Plain("b", 100, 2400, 3.0)]
    L.plan(s, a, epochs=10, least=0, most=1000)
    assert s[1].weight / s[0].weight == pytest.approx(3, rel=1e-6)


def test_the_same_recordings_cut_twice_share_one_limit() -> None:
    a = ask(batch_size=64)
    s = [Plain("pump", 4, 2400, 1.0), Plain("pump", 16, 600, 1.0), Plain("rest", 3000, 2400, 1.0)]
    steps, _ = L.plan(s, a, epochs=10, least=0, most=40)
    got = passes(s, steps, 64, a)
    assert got[0] + got[1] == pytest.approx(40, rel=0.02)


def test_epochs_that_the_limit_forbids_are_refused() -> None:
    with pytest.raises(ValueError, match="most"):
        L.plan([Plain("a", 4, 2400, 1.0)], ask(batch_size=64), epochs=60, least=0, most=50)


def test_a_tower_is_kept_every_so_many_epochs() -> None:
    assert L.marks(20, 5, 89000) == {22250: 5, 44500: 10, 66750: 15}
    assert L.marks(3.4, 5, 15500) == {} and L.marks(20, 0, 89000) == {}


# ---------------------------------------------------------------- large steps in small pieces
def test_the_pieces_of_a_step_hold_every_window_once_and_stay_under_the_budget(tmp_path: Path) -> None:
    s, a = sources(tmp_path), ask(accumulate=3)
    parts = L.draw(s, np.random.default_rng(1), a, LARGE, 16)
    sizes = [L.tokens_of(p, LARGE) for p in parts]
    budget = max(sizes) * 2
    groups = L.share_pieces(sizes, budget)
    assert sorted(i for g in groups for i in g) == list(range(12)) and all(sum(sizes[i] for i in g) <= budget for g in groups)
    assert len(groups) < 12
    assert L.share_pieces([5, 1], 3) == [[0], [1]]  # one that is larger than the budget goes alone


def test_the_gradient_of_the_pieces_is_that_of_the_whole_step(tmp_path: Path) -> None:
    s, m = sources(tmp_path), shaken(LARGE).double()
    got, largest = [], max(L.tokens_of(p, LARGE) for p in L.draw(s, np.random.default_rng(3), ask(accumulate=2), LARGE, 16))
    for budget in (0, 1, largest):  # as drawn in groups of --machines, every machine alone, by tokens
        a = ask(accumulate=2, token_budget=budget, loss_recent=10.0)
        pieces = [_double(p) for p in L.pieces(s, np.random.default_rng(3), a, LARGE, 16)]
        m.zero_grad()
        loss = L.way_back(pieces, lambda b: T.step_loss(m, b, a, facts=False)[0])
        got.append((len(pieces), loss, {n: x.grad.clone() for n, x in m.named_parameters()}))
    whole = _double(L.lay(T.join(L.draw(s, np.random.default_rng(3), ask(accumulate=2), LARGE, 16), CPU), LARGE))
    m.zero_grad()
    loss, _ = T.step_loss(m, whole, ask(loss_recent=10.0), facts=False)
    loss.backward()
    assert len({n for n, *_ in got}) == 3
    for _, one, g in got:
        assert float(one) == pytest.approx(float(loss.detach()), rel=1e-9)
        for n, x in m.named_parameters():
            assert torch.allclose(g[n], x.grad, rtol=1e-5, atol=1e-9), n


def _double(b: dict) -> dict:
    return {k: x.double() if torch.is_tensor(x) and x.is_floating_point() else x for k, x in b.items()}


def test_the_calm_loss_leaves_out_what_lies_far_away_and_changes_no_gradient(tmp_path: Path) -> None:
    zq, truth = torch.zeros(1, 4, 9), torch.tensor([[1.0, -1.0, 1e6, 3.0]])
    where = torch.tensor([[True, True, True, False]])
    total, n = T.calm_loss(zq, truth, where)
    assert int(n) == 2 and float(total / n) == pytest.approx(0.5)
    s, m, got = sources(tmp_path), shaken(LARGE).double(), []
    for every in (0, 1):
        a, calm = ask(accumulate=2, token_budget=1000, log_every=every), []
        m.zero_grad()
        L.way_back([_double(p) for p in L.pieces(s, np.random.default_rng(3), a, LARGE, 16)], lambda b: T.piece_loss(m, b, a, 1e9, calm))  # noqa: B023
        got.append({k: x.grad.clone() for k, x in m.named_parameters()})
        assert bool(calm) == bool(every)
    assert all(torch.equal(x, got[1][k]) for k, x in got[0].items())


def test_values_beyond_the_limit_pull_at_nothing(tmp_path: Path) -> None:
    s, m, got = sources(tmp_path), shaken(LARGE).double(), []
    pieces = [_double(p) for p in L.pieces(s, np.random.default_rng(3), ask(accumulate=1), LARGE, 16)]
    for size in (1.0, 1e6):  # a jump in the forecast of one series, small or very large
        moved = [p | {"truth": p["truth"].clone()} for p in pieces]
        moved[0]["truth"][0, 0, -96:] += 1e4 * size
        m.zero_grad()
        L.way_back(moved, lambda b: T.piece_loss(m, b, ask(far_limit=20.0), 1e9))
        got.append({k: x.grad.clone() for k, x in m.named_parameters()})
    assert all(torch.equal(x, got[1][k]) for k, x in got[0].items())


def test_the_watch_sees_every_value_whatever_the_training_leaves_out(tmp_path: Path) -> None:
    s, m = sources(tmp_path), shaken(LARGE)
    a, b = ask(far_limit=0.0, eval_batches=2), ask(far_limit=0.5, eval_batches=2)
    assert T.evaluate(m, s[:2], a, LARGE, CPU, 16) == T.evaluate(m, s[:2], b, LARGE, CPU, 16)


def test_one_piece_is_the_batch_of_before(tmp_path: Path) -> None:
    s, a = sources(tmp_path), ask(accumulate=1, token_budget=0)
    old = L.lay(T.mixed_batch(s, np.random.default_rng(4), a, LARGE, CPU, 16), LARGE)
    (new,) = L.pieces(s, np.random.default_rng(4), a, LARGE, 16)
    assert set(new) - set(old) == {"cells"}
    assert all(torch.equal(new[k].nan_to_num(-7), x.nan_to_num(-7)) if torch.is_tensor(x) else new[k] == x for k, x in old.items())


def test_the_processes_hand_over_the_same_pieces(tmp_path: Path) -> None:
    s, a = sources(tmp_path), ask(accumulate=3, token_budget=2000)
    rng = np.random.default_rng(5)
    want = [L.pieces(s, rng, a, LARGE, 16) for _ in range(4)]

    def make(state: dict, dry: bool) -> tuple:
        r = np.random.default_rng(0)
        r.bit_generator.state = state
        got = L.pieces(s, r, a, LARGE, 16, dry)
        return (None if dry else L.flat(got)), r.bit_generator.state

    feed = Feed(make, np.random.default_rng(5).bit_generator.state, 2, CPU, places=3)
    try:
        for w in want:
            got = L.unflat(next(feed))
            assert len(got) == len(w)
            for p, q in zip(got, w, strict=True):
                assert all(torch.equal(p[n].nan_to_num(-7), x.nan_to_num(-7)) if torch.is_tensor(x) else p[n] == x for n, x in q.items())
    finally:
        feed.close()


def test_the_size_of_a_part_is_that_of_the_step(tmp_path: Path) -> None:
    s = sources(tmp_path)
    for seed in range(5):
        for p in L.draw(s, np.random.default_rng(seed), ask(), LARGE, 16):
            assert L.tokens_of(p, LARGE) <= tokens(L.lay(p, LARGE), 16)[0]


# ---------------------------------------------------------------- averaged weights
def test_the_average_follows_and_comes_back() -> None:
    m = torch.nn.Linear(2, 1, bias=False)
    with torch.no_grad():
        m.weight.fill_(0.0)
    e = L.Average(m, 0.9)
    for _ in range(300):
        with torch.no_grad():
            m.weight.fill_(1.0)
        e.follow(m)
    assert 0.99 < float(e.state["weight"].mean()) <= 1.0
    with torch.no_grad():
        m.weight.fill_(5.0)
    with e.worn_by(m):
        assert float(m.weight.mean()) < 1.01
    assert torch.equal(m.weight, torch.full((1, 2), 5.0))
    f = L.Average(m, 0.9)
    f.load(e.saved())
    assert torch.equal(f.state["weight"], e.state["weight"]) and f.steps == e.steps


def test_a_branch_has_the_rates_of_its_own() -> None:
    class Kept:
        param_groups = [{"top": 0.001, "lr": 0.0009}, {"lr": 0.0002}]  # Muon as saved, AdamW

    a = T.parse([*LINE, "--optimizer", "muon", "--muon-lr", "0.0005", "--lr", "0.000125", "--warmup", "0", "--steps", "100"])
    T.own_tops(Kept, a)
    T.set_rate(Kept, 0, a)
    assert [g["lr"] for g in Kept.param_groups] == [0.0005, 0.000125]
    T.set_rate(Kept, 100, a)
    assert [g["lr"] for g in Kept.param_groups] == pytest.approx([0.00005, 0.0000125])


def test_what_does_not_go_together_is_refused() -> None:
    for more in (["--accumulate", "0"], ["--token-budget", "-1"], ["--epochs", "20", "--most-passes", "10"], ["--ema", "1"], ["--epochs", "5", "--least-passes", "9"], ["--keep-epochs", "5"], ["--branch-steps", "5"], ["--far-limit", "-1"]):
        with pytest.raises(SystemExit):
            T.parse([*LINE, *more])
    a = T.parse([*LINE, "--epochs", "20", "--accumulate", "4", "--token-budget", "60000", "--ema", "0.999"])
    assert (a.epochs, a.accumulate, a.token_budget, a.ema, a.most_passes) == (20, 4, 60000, 0.999, 50)


def test_a_long_run_trains_stops_and_goes_on(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    s = sources(tmp_path)
    line = [*[x for y in s for x in ("--source", str(y.path))], *LINE[4:-2], "--coarse", "64", "--device", "cpu", "--warmup", "2", "--width", "32", "--heads", "2", "--blocks", "4", "--eval-batches", "1",
            "--save-every", "3", "--optimizer", "muon", "--muon-lr", "0.001", "--epochs", "2", "--least-passes", "0", "--accumulate", "2", "--token-budget", "3000", "--ema", "0.9", "--log-every", "2", "--keep-epochs", "1", "--watch", "2", "--watch-every", "2", "--eval-every", "1000"]  # fmt: skip
    T.main([*line, "--out", str(tmp_path / "one")])
    log = [json.loads(x) for x in (tmp_path / "one/log.jsonl").read_text().splitlines()]
    steps, looks = [x for x in log if "loss" in x], [x["watch"] for x in log if "watch" in x]
    assert all(0 < x["loss_calm"] < 20 and 0 <= x["far_share"] < 1 for x in steps)
    assert steps[-1]["epoch"] == pytest.approx(2, rel=0.1) and all(x["windows"] == 32 for x in steps)
    assert len(looks) == 2 and set(looks[-1]) == {"learnt", "other", "average_learnt", "average_other"}
    whole, average = (torch.load(tmp_path / "one" / f, weights_only=True) for f in ("weights.pt", "weights-average.pt"))
    assert set(whole) == set(average) and any(not torch.equal(x, average[k]) for k, x in whole.items())
    save = T.checkpoint.write

    def cut(*a: object) -> None:
        save(*a)
        if a[1]["progress"]["step"] == 3:
            raise KeyboardInterrupt

    with monkeypatch.context() as c, pytest.raises(KeyboardInterrupt):
        c.setattr(T.checkpoint, "write", cut)
        T.main([*line, "--out", str(tmp_path / "two")])
    T.main([*line, "--out", str(tmp_path / "two"), "--resume"])
    assert json.loads((tmp_path / "two/lpm.json").read_text())["resumed_at"] == [3]
    for f in ("weights.pt", "weights-average.pt"):
        a, b = (torch.load(tmp_path / k / f, weights_only=True) for k in ("one", "two"))
        assert all(torch.equal(x, b[k]) for k, x in a.items()), f

    kept = tmp_path / "one/epoch-1"  # after 2 of 4 steps
    assert json.loads((kept / "lpm.json").read_text())["step"] == 2 and not list((tmp_path / "one").glob("epoch-2*"))
    load_lpm(kept)
    (tmp_path / "three").mkdir()
    shutil.copy(kept / "checkpoint.pt", tmp_path / "three/checkpoint.pt")  # it can go on from there
    T.main([*line, "--out", str(tmp_path / "three"), "--resume"])
    a, b = (torch.load(tmp_path / k / "weights.pt", weights_only=True) for k in ("one", "three"))
    assert all(torch.equal(x, b[k]) for k, x in a.items())

    state = tmp_path / "one/epoch-1/checkpoint.pt"  # a branch begins there, with a rate and an end of its own
    more = ["--branch-from", str(state), "--branch-steps", "3", "--lr", "0.0001", "--far-limit", "20", "--optimizer", "muon", "--muon-lr", "0.0001"]
    T.main([*[x for x in line if x not in ("--keep-epochs",)][: line.index("--keep-epochs")], *line[line.index("--keep-epochs") + 2 :], *more, "--warmup", "0", "--log-every", "1", "--out", str(tmp_path / "branch")])
    log = [json.loads(x) for x in (tmp_path / "branch/log.jsonl").read_text().splitlines()]
    steps = [x for x in log if "loss" in x]
    assert [x["epoch"] for x in steps] == [1.5, 2.0, 2.5] and steps[0]["lr"] == pytest.approx(0.0001) and steps[-1]["lr"] < 0.0001
    before = torch.load(state, map_location="cpu", weights_only=False)["model"]
    after = torch.load(tmp_path / "branch/weights.pt", weights_only=True)
    assert 0 < max(float((after[k] - x).abs().max()) for k, x in before.items()) < 0.01

    done = torch.load(state, map_location="cpu", weights_only=False)  # a finished run: weights and average, no optimiser, no draws
    torch.save({"progress": {"step": done["progress"]["step"], "average": done["progress"]["average"]}, "model": done["model"]}, tmp_path / "finished.pt")
    more = ["--branch-from", str(tmp_path / "finished.pt"), "--branch-steps", "2", "--keep-epochs", "1.5", "--warmup", "1", "--log-every", "1", "--out", str(tmp_path / "on")]
    T.main([*[x for x in line if x not in ("--keep-epochs",)][: line.index("--keep-epochs")], *line[line.index("--keep-epochs") + 2 :], *more])
    steps = [x for x in map(json.loads, (tmp_path / "on/log.jsonl").read_text().splitlines()) if "loss" in x]
    assert [x["epoch"] for x in steps] == [1.5, 2.0] and steps[0]["lr"] < steps[1]["lr"] or steps[0]["lr"] > 0
    assert json.loads((tmp_path / "on/epoch-1.5/lpm.json").read_text())["step"] == 1

    torch.save({"progress": {"step": done["progress"]["step"]}, "model": done["model"]}, tmp_path / "bare.pt")  # a run without --ema: the average begins at the branch
    more = ["--branch-from", str(tmp_path / "bare.pt"), "--branch-steps", "2", "--warmup", "1", "--out", str(tmp_path / "bare")]
    T.main([*[x for x in line if x not in ("--keep-epochs",)][: line.index("--keep-epochs")], *line[line.index("--keep-epochs") + 2 :], *more])
    assert (tmp_path / "bare/weights-average.pt").exists()
