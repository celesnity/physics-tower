"""--optimizer muon: which weights go where, how far a step goes, the plan, the cut, a broken gradient, a run taken up again, compiled blocks. And --optimizer adamw is code-23."""

import copy
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parent))
from test_new_parts import KW  # noqa: E402
from test_refs import walk, write  # noqa: E402

from physics_tower import train as T  # noqa: E402
from physics_tower.model import Lpm, LpmConfig  # noqa: E402

LINE = ["--source", "x", "--out", "y"]
MAPS = ("q_proj", "k_proj", "v_proj", "o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
CONFIG = LpmConfig(**KW, copy=True, near=32, response=8)


def asked(*more: str) -> object:
    return T.parse([*LINE, *more])


def tower(seed: int = 0) -> Lpm:
    """A tower whose zero weights are awake, so that every weight can get a gradient."""
    torch.manual_seed(seed)
    m = Lpm(CONFIG)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return m


def pull(m: Lpm, seed: int = 1, size: float = 1e-3) -> None:
    g = torch.Generator().manual_seed(seed)
    for p in m.parameters():
        p.grad = size * torch.randn(p.shape, generator=g)


def parts(opt: torch.optim.Optimizer) -> dict:
    """Return {weight: kind of optimiser}; a weight given twice fails."""
    out = {}
    for one in getattr(opt, "parts", [opt]):
        for g in one.param_groups:
            for p in g["params"]:
                assert id(p) not in out
                out[id(p)] = type(one).__name__
    return out


def test_the_default_is_one_adamw_over_all_weights_in_their_order() -> None:
    m, a = tower(), asked()
    opt = T.optimiser(m, a, fast=False)
    assert type(opt) is torch.optim.AdamW and len(opt.param_groups) == 1 and a.optimizer == "adamw"
    assert all(p is q for p, q in zip(opt.param_groups[0]["params"], m.parameters(), strict=True))
    assert opt.param_groups[0]["weight_decay"] == a.weight_decay and opt.param_groups[0]["betas"] == (0.9, 0.999)


@pytest.mark.parametrize("compiled", [False, True])
def test_muon_gets_the_maps_of_the_blocks_and_adamw_every_other_weight(compiled: bool) -> None:
    m = tower()
    if compiled:
        for b in m.blocks:
            b.compile(dynamic=True)
    where = parts(T.optimiser(m, asked("--optimizer", "muon"), fast=False))
    names = {n: where.pop(id(p)) for n, p in m.named_parameters()}
    assert not where
    want = {f"blocks.{i}.{k}.weight" for i in range(len(m.blocks)) for k in MAPS}
    assert {n for n, k in names.items() if k == "Muon"} == want
    assert {k for n, k in names.items() if n not in want} == {"AdamW"}
    assert {"head.weight", "names.weight", "role.weight", "blocks.0.input_layernorm.weight", "response.out"} <= names.keys() - want


def test_a_step_goes_as_far_as_the_docs_say_and_decays_like_adamw() -> None:
    """All directions of a matrix move alike (0.5 to 1.5), the mean step is 0.2 of the rate, the decay is rate times weight decay."""
    m, a = tower(), asked("--optimizer", "muon", "--lr", "0.001", "--muon-lr", "0.01", "--weight-decay", "0.05")
    old = {n: p.detach().clone() for n, p in m.named_parameters()}
    pull(m)
    with torch.no_grad():  # one direction pulls some 30 times harder than the strongest of the rest (five rounds lift a weak one at most 3.4445 ** 5 = 485 times)
        w = m.blocks[0].q_proj.weight
        w.grad += 0.01 * torch.outer(torch.ones(len(w)), torch.ones(w.shape[1]))
    alone = tower()
    pull(alone)
    plain = torch.optim.AdamW(alone.parameters(), lr=0.001, weight_decay=0.05)
    plain.step()
    opt = T.optimiser(m, a, fast=False)
    opt.step()
    for (n, p), q in zip(m.named_parameters(), alone.parameters(), strict=True):
        if not any(n.endswith(f"{k}.weight") for k in MAPS):
            assert torch.equal(p, q), n  # AdamW as today
            continue
        step = (old[n] * (1 - 0.01 * 0.05) - p) / 0.01
        s = torch.linalg.svdvals(step.detach().double()) / (0.2 * math.sqrt(max(p.shape)))
        assert 0.6 < float(s.median()) < 1.3 and float(s.max()) < 1.4, n
        assert float(step.pow(2).mean().sqrt()) == pytest.approx(0.2, rel=0.35), n


def test_the_decay_alone_is_that_of_adamw() -> None:
    m = tower()
    old = {n: p.detach().clone() for n, p in m.named_parameters()}
    for p in m.parameters():
        p.grad = torch.zeros_like(p)
    T.optimiser(m, asked("--optimizer", "muon", "--lr", "0.01", "--weight-decay", "0.5"), fast=False).step()
    for n, p in m.named_parameters():
        assert torch.allclose(p, old[n] * (1 - 0.01 * 0.5), rtol=1e-6), n


def test_both_parts_follow_the_plan_each_from_its_own_top() -> None:
    a = asked("--optimizer", "muon", "--lr", "0.00025", "--muon-lr", "0.0005", "--warmup", "10", "--steps", "100")
    opt = T.optimiser(tower(), a, fast=False)
    assert len(opt.param_groups) == 2
    for step in (0, 4, 9, 10, 55, 99):
        T.set_rate(opt, step, a)
        adam, muon = (one.param_groups[0]["lr"] for one in sorted(opt.parts, key=lambda o: type(o).__name__))
        assert adam == T.lr_at(step, a) and muon == pytest.approx(2 * adam, rel=1e-12)
    T.set_rate(opt, 0, a)
    assert opt.parts[0].param_groups[0]["lr"] in (0.000025, 0.00005)
    T.set_rate(opt, 99, a)
    assert min(g["lr"] for g in opt.param_groups) == pytest.approx(0.000025, rel=0.01)
    same = asked("--optimizer", "muon", "--lr", "0.00025")  # without a rate of its own: that of the run
    opt = T.optimiser(tower(), same, fast=False)
    T.set_rate(opt, 700, same)
    assert len({g["lr"] for g in opt.param_groups}) == 1


def test_the_cut_counts_both_parts_and_a_broken_gradient_moves_nothing() -> None:
    m = tower()
    opt = T.optimiser(m, asked("--optimizer", "muon"), fast=False)
    pull(m, size=1.0)
    long = math.sqrt(sum(float(p.grad.pow(2).sum()) for p in m.parameters()))
    assert T.guarded_step(m, opt) == pytest.approx(long, rel=1e-5)
    assert math.sqrt(sum(float(p.grad.pow(2).sum()) for p in m.parameters())) == pytest.approx(1, rel=1e-3)
    for bad in ("head.weight", "blocks.0.q_proj.weight"):
        was, state = copy.deepcopy(m.state_dict()), copy.deepcopy(opt.state_dict())
        pull(m)
        dict(m.named_parameters())[bad].grad[0, 0] = math.nan
        assert math.isnan(T.guarded_step(m, opt))
        assert all(torch.equal(x, was[k]) for k, x in m.state_dict().items())
        assert str(state) == str(opt.state_dict())
    opt.zero_grad(set_to_none=True)
    assert all(p.grad is None for p in m.parameters())


def test_a_saved_optimiser_goes_on_the_same_way(tmp_path: Path) -> None:
    a = asked("--optimizer", "muon", "--muon-lr", "0.002")
    m = tower()
    opt = T.optimiser(m, a, fast=False)
    for k in range(3):
        pull(m, k)
        opt.step()
    torch.save({"m": m.state_dict(), "o": opt.state_dict()}, tmp_path / "s")
    was = torch.load(tmp_path / "s", map_location="cpu", weights_only=False)
    n = tower(5)
    n.load_state_dict(was["m"])
    new = T.optimiser(n, a, fast=False)
    new.load_state_dict(was["o"])
    for k in range(3, 6):
        for x, o in ((m, opt), (n, new)):
            pull(x, k)
            o.step()
    assert all(torch.equal(p, q) for p, q in zip(m.parameters(), n.parameters(), strict=True))
    with pytest.raises((ValueError, KeyError)):
        T.optimiser(n, asked(), fast=False).load_state_dict(was["o"])


def test_the_options() -> None:
    assert asked().muon_lr == 0
    for wrong in (["--muon-lr", "0.001"], ["--optimizer", "sgd"], ["--optimizer", "muon", "--muon-lr", "-1"]):
        with pytest.raises(SystemExit):
            asked(*wrong)
    old = {k: v for k, v in T.settings(asked()).items() if k not in ("optimizer", "muon_lr")}  # as code-23 wrote it
    assert T.same_run(old, T.settings(asked()))
    assert not T.same_run(old, T.settings(asked("--optimizer", "muon")))
    assert not T.same_run(T.settings(asked("--optimizer", "muon")), T.settings(asked("--optimizer", "muon", "--muon-lr", "0.001")))


# ---------------------------------------------------------------- short runs: only with V3_TRAIN_TESTS=1
def made(tmp_path: Path) -> list:
    x, u = walk(12, 720)
    return ["--source", str(write(tmp_path / "a", x, u)), "--device", "cpu", "--steps", "9", "--warmup", "3", "--batch-size", "8", "--width", "32", "--heads", "2", "--blocks", "3",
            "--context", "64", "--horizon", "32", "--eval-batches", "1", "--eval-every", "4", "--save-every", "2", "--copy", "--near", "32", "--workers", "0"]  # fmt: skip


def weights(out: Path) -> dict:
    return torch.load(out / T.WEIGHTS_FILE, weights_only=True)


@pytest.mark.parametrize("fast", [[], ["--fast"]])
def test_a_run_cut_off_and_taken_up_again_ends_as_in_one_go(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fast: list) -> None:
    line, real, calls = [*made(tmp_path), "--optimizer", "muon", "--muon-lr", "0.002", *fast], T.way_back, []
    if fast:  # as on the card: compiled blocks and the fused AdamW
        monkeypatch.setattr(T, "is_fast", lambda a, d: a.fast)
        if os.environ.get("V3_TRAIN_TESTS") != "1":
            pytest.skip("the compiler needs a minute: set V3_TRAIN_TESTS=1")
    T.main([*line, "--out", str(tmp_path / "one")])

    def cut(*a: object) -> torch.Tensor:
        calls.append(1)
        if len(calls) == 6:
            raise KeyboardInterrupt
        return real(*a)

    monkeypatch.setattr(T, "way_back", cut)
    with pytest.raises(KeyboardInterrupt):
        T.main([*line, "--out", str(tmp_path / "two")])
    assert T.main([*line, "--out", str(tmp_path / "two"), "--resume"])["resumed_at"] == [4]
    a, b = weights(tmp_path / "one"), weights(tmp_path / "two")
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    start = Lpm(LpmConfig(**json.loads((tmp_path / "one" / T.CONFIG_FILE).read_text())["config"])).state_dict()
    assert a.keys() == start.keys()  # the compiler left the names alone


OLD = Path(__file__).resolve().parents[2] / "code-23"
SCRIPT = "import sys, json; sys.path.insert(0, sys.argv[1]); from physics_tower import train as T; assert 'code-23' in T.__file__; T.main(json.loads(sys.argv[2]))"


@pytest.mark.skipif(not OLD.is_dir(), reason="code-23 is not here")
@pytest.mark.parametrize("extra", [[], ["--response", "8"]])
def test_adamw_is_code_23_bit_for_bit(tmp_path: Path, extra: list) -> None:
    line = [*made(tmp_path), *extra]
    T.main([*line, "--out", str(tmp_path / "new")])
    subprocess.run([sys.executable, "-c", SCRIPT, str(OLD), json.dumps([*line, "--out", str(tmp_path / "old")])], check=True, capture_output=True, env={**os.environ, "PYTHONPATH": str(OLD)})  # noqa: S603
    a, b = weights(tmp_path / "old"), weights(tmp_path / "new")
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
    T.main([*line, "--optimizer", "muon", "--out", str(tmp_path / "muon")])
    c = weights(tmp_path / "muon")
    assert not torch.equal(a["blocks.0.q_proj.weight"], c["blocks.0.q_proj.weight"])
