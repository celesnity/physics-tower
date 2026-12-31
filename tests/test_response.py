"""The path of single rows from commands to sensors (--response)."""

import os
import pickle
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).resolve().parents[1])]
from test_past import LARGE, LINE, LONG, ask, draw, shaken, sources  # noqa: E402

from physics_tower import response as R  # noqa: E402
from physics_tower import train as T  # noqa: E402
from physics_tower.model import FORECAST, KNOWN, Lpm, LpmConfig  # noqa: E402
from physics_tower.packing import pack, pack_long  # noqa: E402

PATH = {"response": 16}
SHORT = LpmConfig(**{**LONG.to_dict(), "recent": False, "cycle": 0, **PATH})
WIDE = LpmConfig(**{**LARGE.to_dict(), **PATH})
OWN = Path(__file__).resolve().parents[2]


def short(**k: object) -> object:
    a = T.parse(["--source", "x", "--out", "y", "--copy", "--near", "64", "--batch-size", "16", "--machines", "4", "--random-past", "32", "--command-hide-share", "0.3"])
    for x, y in k.items():
        setattr(a, x, y)
    return a


def double(b: dict) -> dict:
    return {k: x.double() if torch.is_tensor(x) and x.is_floating_point() else x for k, x in b.items()}


def window(n: int = 2, now: int = 256) -> dict:
    """Two sensors and two commands, every place filled."""
    r = np.random.default_rng(0)
    x = torch.tensor(r.normal(size=(n, 4, now + 96)), dtype=torch.float64)
    seen = torch.ones_like(x, dtype=torch.bool)
    seen[:, :2, now:] = False
    return {"values": x, "seen": seen, "valid": torch.ones(n, 4, dtype=torch.bool), "told": torch.tensor([[False, False, True, True]] * n),
            "role": torch.tensor([[FORECAST, FORECAST, KNOWN, KNOWN]] * n), "names": torch.zeros(n, 4, 8, dtype=torch.long) + torch.arange(1, 5)[:, None],
            "step_s": torch.ones(n, dtype=torch.float64), "context": now, "n_future": 6}  # fmt: skip


def kernels(m: Lpm, b: dict, h: torch.Tensor | None = None) -> torch.Tensor:
    """(windows, sensors, commands, future patches, rows)"""
    with torch.no_grad():
        out = m(b)
        return m.response.kernels(*m.response_parts(out, out["h"] if h is None else h, b))


def part(m: Lpm, b: dict, h: torch.Tensor | None = None) -> torch.Tensor:
    """What the path adds, (B, V, future) in scaled units."""
    with torch.no_grad():
        out = m(b)
        h = out["h"] if h is None else h
        nothing = {"zq": torch.zeros_like(out["zq"]), "q": out["q"], "loc": out["loc"], "scale": out["scale"]}
        return m.answered(nothing, h, b)["zq"][:, :, b["context"] :, 4]


# ---------------------------------------------------------------- the sum itself
def test_it_is_the_sum_over_commands_and_rows() -> None:
    """Against the formula written out, pair by pair and row by row."""
    m, b = shaken(SHORT).double(), window()
    with torch.no_grad():
        out = m(b)
        z = ((b["values"] - out["loc"][..., None]) / out["scale"][..., None])[:, 2:]
        x = R.BOUND * torch.tanh(z / R.BOUND)
        want, every = torch.zeros(2, 4, 96, dtype=torch.float64), kernels(m, b)
        assert every.shape == (2, 2, 2, 6, 16)
        for s in (0, 1):
            for t in range(96):
                k = every[:, s, :, t // 16]  # (B, commands, R)
                for j in range(16):
                    want[:, s, t] += (k[..., j] * x[..., 256 + t - j]).sum(1)
    got = part(m, b)
    h = out["h"].clone()
    h[:, :, 16 + 3] += torch.randn_like(h[:, :, 16 + 3])  # the states of a patch speak for its own rows
    d = (part(m, b, h) - got)[:, :2].abs().amax((0, 1)) > 1e-9
    assert d[48:64].all() and not d[:48].any() and not d[64:].any()
    assert torch.allclose(got, want, atol=1e-5) and got[:, :2].abs().max() > 0.01 and (got[:, 2:] == 0).all()


def test_all_nine_levels_move_alike_and_the_past_stays() -> None:
    m, b = shaken(SHORT).double(), window()
    with torch.no_grad():
        a = m(b)
        m.response.out.zero_()
        c = m(b)
    d = a["zq"] - c["zq"]
    assert torch.allclose(d, d[..., :1].expand_as(d), atol=1e-9) and (d[:, :, :256] == 0).all() and (d[:, 2:] == 0).all()
    assert torch.allclose(a["q"] - c["q"], d * a["scale"][..., None, None], atol=1e-6)


# ---------------------------------------------------------------- what may not reach it
def test_no_future_value_of_a_sensor_no_later_command_no_other_sensor() -> None:
    m, b = shaken(SHORT).double(), window()
    h = m(b)["h"].detach()
    base = part(m, b, h)
    for where, rows in ((slice(0, 2), slice(256, None)), (slice(1, 2), slice(0, 256))):  # what lies there though nobody sees it; the past of a sensor
        c = {**b, "values": b["values"].clone()}
        c["values"][:, where, rows] += 100
        loc = m(b)["loc"], m(b)["scale"]
        assert torch.equal(part(m, c | {"loc": loc[0], "scale": loc[1]}, h)[:, 0], part(m, b | {"loc": loc[0], "scale": loc[1]}, h)[:, 0])
    c = {**b, "values": b["values"].clone()}
    c["values"][:, 2, 256 + 40] += 1  # a command acts from its row on, for 16 rows
    d = (part(m, c, h) - base)[:, :2].abs().amax((0, 1))
    assert (d[:40] == 0).all() and (d[40:56] > 0).all() and (d[56:] == 0).all()


def test_a_hidden_command_gives_nothing_and_tells_nothing() -> None:
    m, b = shaken(SHORT).double(), window()
    b["told"][:, 3] = False
    b["role"][:, 3] = FORECAST
    b["seen"][:, 3, 256:] = False
    h = m(b)["h"].detach()
    c = {**b, "values": b["values"].clone()}
    c["values"][:, 3] += torch.randn_like(c["values"][:, 3])
    loc = {k: m(b)[k].detach() for k in ("loc", "scale")}
    assert torch.equal(part(m, b | loc, h)[:, :2], part(m, c | loc, h)[:, :2])  # its own past may tell about itself
    c["values"][:, 3, :256] = b["values"][:, 3, :256]
    assert torch.equal(part(m, b | loc, h), part(m, c | loc, h))
    kept = b | {"role": torch.tensor([[FORECAST, FORECAST, KNOWN, KNOWN]] * 2)}  # --untold: hidden, but with the role of a command
    assert torch.allclose(part(m, kept | loc, h)[:, :2], part(m, b | loc, h)[:, :2], atol=1e-5)


def test_a_command_that_rests_or_was_never_seen_adds_nothing_and_a_gap_holds_the_last_value() -> None:
    m, b = shaken(SHORT).double(), window()
    b["values"][:, 2:] = b["values"][:, 2:, :1]
    assert part(m, b).abs().max() < 1e-9
    b = window()
    b["seen"][:, 2:, :256] = False
    assert part(m, b).abs().max() < 1e-9
    b = window()
    b["values"][:, 2, 300:310] = b["values"][:, 2, 299:300]
    c = {**b, "seen": b["seen"].clone(), "values": b["values"].clone()}
    c["seen"][:, 2, 300:310], c["values"][:, 2, 300:310] = False, 1e6
    h = m(b)["h"].detach()
    assert torch.equal(part(m, b, h), part(m, c, h))


def test_far_outside_its_range_a_command_counts_no_more_than_the_bound() -> None:
    m, b = shaken(SHORT).double(), window()
    h = m(b)["h"].detach()
    seen = []
    for far in (0, 1e1, 1e3, 1e6):
        c = {**b, "values": b["values"].clone()}
        c["values"][:, 2:, 256:] += far
        seen.append(part(m, c, h).abs().max())
    top = lambda c: kernels(m, c, h).abs().sum((2, -1)).max()  # noqa: E731
    k = top(b)
    assert max(seen) <= R.BOUND * k + 1e-9 and torch.isclose(seen[2], seen[3], rtol=1e-3)
    b["values"][:, 2, :256] = 5.0  # it never moved: the smallest step is far outside
    assert part(m, b, h).abs().max() <= R.BOUND * top(b) + 1e-9


# ---------------------------------------------------------------- what the past says
def answers(n: int = 6, gap: bool = False) -> tuple[torch.Tensor, torch.Tensor, list]:
    """Two sensors, two commands that move at the same rows; the first sensor follows the first command 5 rows late, the second the other one, upside down."""
    r = np.random.default_rng(3)
    u = r.normal(size=(2 * n, 40)).repeat(8, 1)[:, :300]
    u[1::2] = 0.6 * u[::2] + 0.8 * u[1::2]
    x = np.zeros_like(u)
    x[::2, 5:], x[1::2, 2:] = 0.7 * u[::2, :-5], -1.2 * u[1::2, :-2]
    z = torch.tensor(np.stack([x, u], 1).reshape(4 * n, 300) + 0.01 * r.normal(size=(4 * n, 300)))
    seen = torch.ones_like(z, dtype=torch.bool)
    if gap:
        seen[0, 100:140] = False
    at = torch.arange(4 * n).view(n, 4)
    return z, seen, [at[:, [0, 2]], at[:, [1, 3]]]


@pytest.mark.parametrize("gap", [False, True])
def test_the_right_tap_is_found_and_commands_that_move_together_are_told_apart(gap: bool) -> None:
    z, seen, at = answers(gap=gap)
    m = R.measured(z, seen, 280, *at, 16)
    want = torch.zeros(6, 2, 2, 16)
    want[:, 0, 0, 5], want[:, 1, 1, 2] = 0.7, -1.2
    assert torch.allclose(m["fit"], want, atol=0.12) and (m["part"] > 0.9).all()
    assert (m["corr"][:, 0, 0].argmax(-1) == 5).all() and (m["corr"][:, 1, 1].argmin(-1) == 2).all() and m["corr"].abs().max() <= 1.2


def test_the_measure_reads_the_past_only_and_no_unit() -> None:
    z, seen, at = answers()
    m = R.measured(z, seen, 280, *at, 16)
    late = z.clone()
    late[:, 280:] = torch.randn_like(late[:, 280:]) * 9
    assert all(torch.equal(x, y) for x, y in zip(m.values(), R.measured(late, seen, 280, *at, 16).values(), strict=True))
    more = z.clone()
    more[at[0].flatten()] *= 7
    n = R.measured(more, seen, 280, *at, 16)
    assert torch.allclose(m["corr"], n["corr"], atol=1e-5) and torch.allclose(m["part"], n["part"], atol=1e-5)
    b = window()
    tower = shaken(SHORT).double()
    units = {**b, "values": b["values"] * torch.tensor([40.0, 1.0, 0.5, 1.0]).double()[:, None]}
    assert torch.allclose(kernels(tower, units, tower(b)["h"]), kernels(tower, b), atol=1e-5)  # the same states: another unit changes nothing


def test_what_cannot_be_measured_is_zero() -> None:
    z, seen, at = answers()
    z[at[1][:, 0]] = 2.0  # never moved
    seen[at[0][:, 1]] = False  # a sensor nobody sees
    m = R.measured(z, seen, 280, *at, 16)
    assert (m["fit"][:, :, 0] == 0).all() and (m["corr"][:, :, 0] == 0).all() and (m["moves"][:, 0] == 0).all()
    assert (m["fit"][:, 1] == 0).all() and (m["part"][:, 1] == 0).all() and all(torch.isfinite(x).all() for x in m.values())


# ---------------------------------------------------------------- batches
@pytest.mark.parametrize("kind", ["short", "long", "large"])
def test_packed_and_dense_give_one_answer(tmp_path: Path, kind: str) -> None:
    config = {"short": SHORT, "long": LpmConfig(**{**LONG.to_dict(), **PATH}), "large": WIDE}[kind]
    m, s = shaken(config).double(), sources(tmp_path)
    b = double(draw(s, 2, short() if kind == "short" else ask(join_share=0.3, command_hide_share=0.3), config))
    now, at = b["context"], torch.nonzero(b["valid"], as_tuple=True)
    p = pack(b) if kind == "short" else pack_long(b, 16, config.coarse)
    with torch.no_grad():
        a, c = m(b)["q"][at][:, now:], m(p)["q"]
        if kind == "short":
            alone = [m({k: x[i : i + 1] if torch.is_tensor(x) else x for k, x in b.items()} )["q"][0][b["valid"][i]][:, now:] for i in range(len(b["valid"]))]
            assert torch.allclose(a, torch.cat(alone), atol=1e-6)
            c = torch.cat([c[p["packed"] == i][:, now:] for i in range(len(b["valid"]))])
        else:
            c = c[:, 0, now:]
    assert torch.allclose(a, c, atol=1e-4, rtol=1e-5)
    m.response.out.data.zero_()
    with torch.no_grad():
        assert not torch.allclose(a, m(b)["q"][at][:, now:], atol=1e-3)


def test_a_machine_without_commands(tmp_path: Path) -> None:
    m, b = shaken(SHORT).double(), window()
    b = {k: x[:, :2] if torch.is_tensor(x) and x.dim() > 1 else x for k, x in b.items()}
    assert (part(m, b) == 0).all()


# ---------------------------------------------------------------- old numbers, old towers
def test_at_the_start_nothing_changes_and_then_every_weight_learns(tmp_path: Path) -> None:
    s, a = sources(tmp_path), ask()
    torch.manual_seed(0)
    old = Lpm(LARGE)
    torch.manual_seed(0)
    new = Lpm(WIDE)
    assert all(torch.equal(new.state_dict()[k], x) for k, x in old.state_dict().items())
    b = pack_long(draw(s, 1, a, WIDE), 16, 64)
    assert torch.equal(new(b)["q"], old(b)["q"])
    for _ in range(3):  # what starts at zero first, then what feeds it
        new.zero_grad()
        T.step_loss(new, b, a)[0].backward()
        with torch.no_grad():
            [p.sub_(0.1 * p.grad) for p in new.response.parameters() if p.grad is not None]
    assert all(p.grad.abs().sum() > 0 for p in new.response.parameters())
    new.load_old(old.state_dict())  # weights without the path


OLD = """
import sys, pickle, torch; from pathlib import Path; sys.path[:0] = [sys.argv[1], sys.argv[1] + "/tests"]
import physics_tower.model as M; assert sys.argv[1] in M.__file__; import physics_tower.train as T
from test_past import *
s, out = sources(Path(sys.argv[2])), []
for config, make, lay in ((LARGE, ask(join_share=0.3, loss_recent=10.0, full_share=0.5), lambda b: pack_long(b, 16, 64)), (PLAIN, T.parse(["--source", "x", "--out", "y", "--copy", "--near", "64", "--batch-size", "16", "--machines", "4", "--random-past", "32"]), lambda b: b)):
    m = shaken(config)
    for k in range(2):
        b = lay(draw(s, k, make, config)); m.zero_grad(); loss, _ = T.step_loss(m, b, make); loss.backward(); [b.pop(x, None) for x in ("window", "reads_at", "gives_at")]
        out.append([b, loss.detach(), {n: p.grad.clone() for n, p in m.named_parameters() if p.grad is not None}])
pickle.dump(out, open(sys.argv[3], "wb"))
"""


@pytest.mark.skipif(not (OWN / "code-21").is_dir(), reason="code-21 is not here")
def test_without_the_option_a_step_is_that_of_code_21_bit_for_bit(tmp_path: Path) -> None:
    got = []
    for name in ("code-21", "code-23"):
        subprocess.run([sys.executable, "-W", "ignore", "-c", OLD, str(OWN / name), str(tmp_path / name), str(tmp_path / f"{name}.out")], check=True, env={**os.environ, "PYTHONPATH": f"{OWN / name}:{os.environ.get('PYTHONPATH', '')}"})  # noqa: S603
        got.append(pickle.loads((tmp_path / f"{name}.out").read_bytes()))  # noqa: S301
    for (b, x, g), (c, y, h) in zip(*got, strict=True):
        assert set(b) == set(c) and torch.equal(x, y) and set(g) == set(h) and all(torch.equal(g[k], h[k]) for k in g)
        assert all(torch.equal(v.nan_to_num(-7), c[n].nan_to_num(-7)) if torch.is_tensor(v) else v == c[n] for n, v in b.items())


def test_what_does_not_go_together_is_refused() -> None:
    assert T.parse([*LINE, "--response", "16"]).response == 16 and T.LATER["response"] == str(T.parse(LINE).response)
    for bad in (["--response", "4096"], ["--response", "-1"]):
        with pytest.raises(SystemExit):
            T.parse([*LINE, *bad])
    with pytest.raises(ValueError, match="split"):
        Lpm(LpmConfig(**{**SHORT.to_dict(), "copy": False, "near": 0, "split": 2}))


# ---------------------------------------------------------------- planted errors
MISTAKES = {
    "the sum is not kept inside a window": ("model.py", "return window.flatten(), reads", "return window.flatten() // 2, reads"),
    "a future row in the measure": ("response.py", "z[:, first:now].float(), seen[:, first:now]", "z[:, first : now + 1].float(), seen[:, first : now + 1]"),
    "the measure one row late": ("response.py", "both = seen[:, 1:] & seen[:, :-1]\n", "both = seen[:, 1:] & seen[:, :-1]\n    z = z.roll(1, 1)\n    z[::2] = z[::2].roll(1, 1)\n"),
    "a gap is measured": ("response.py", "both = seen[:, 1:] & seen[:, :-1]", "both = torch.ones_like(seen[:, 1:])"),
    "one row late": ("response.py", "x.unfold(-1, r, 1).flip(-1)", "x.unfold(-1, r, 1).flip(-1).roll(1, 2)"),
    "taps in reverse": ("response.py", "x.unfold(-1, r, 1).flip(-1)", "x.unfold(-1, r, 1)"),
    "no bound": ("response.py", "BOUND * torch.tanh(part / BOUND)", "part"),
    "a gap is zero": ("response.py", "at = torch.where(seen, torch.arange(z.shape[-1], device=z.device), -1).cummax(-1).values", "at = torch.where(seen, torch.arange(z.shape[-1], device=z.device), -1)"),
    "hidden commands give": ("model.py", 'gives = (batch["role"] == KNOWN) & batch["told"] & batch["valid"]', 'gives = (batch["role"] == KNOWN) & batch["valid"]'),
    "sensors give": ("model.py", 'gives = (batch["role"] == KNOWN) & batch["told"] & batch["valid"]', 'gives = batch["valid"]'),
    "commands read": ("model.py", 'reads = (batch["role"] == FORECAST) & batch["valid"]', 'reads = batch["valid"]'),
    "the future of the past": ("model.py", 'h[:, :, p - batch["n_future"] :]', 'h[:, :, p - batch["n_future"] - 1 : p - 1]'),
}


@pytest.mark.parametrize("name", MISTAKES)
def test_a_planted_error_is_caught(tmp_path: Path, name: str) -> None:
    """Plant it in a copy and run the tests above: one of them must fail."""
    import shutil

    if os.environ.get("V3_PLANTED"):
        pytest.skip("inside a planted copy")
    file, right, wrong = MISTAKES[name]
    here = tmp_path / "code"
    shutil.copytree(Path(__file__).resolve().parents[1], here, ignore=shutil.ignore_patterns("__pycache__", ".git", ".venv", "data", "runs"))
    text = (here / "physics_tower" / file).read_text()
    assert text.count(right) == 1
    (here / "physics_tower" / file).write_text(text.replace(right, wrong))
    env = {**os.environ, "V3_PLANTED": "1", "PYTHONPATH": f"{here}:{os.environ.get('PYTHONPATH', '')}"}
    out = subprocess.run([sys.executable, "-W", "ignore", "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider", str(here / "tests/test_response.py"), "-k", "sum or future or hidden or rests or outside or packed or tap or measure or states"], env=env, capture_output=True, text=True)  # noqa: S603
    assert out.returncode == 1 and "AssertionError" in out.stdout, out.stdout[-2000:]
