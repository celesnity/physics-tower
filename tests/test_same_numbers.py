"""The faster paths give the numbers of the slow ones: no mask where nothing is masked, no turning by zero."""

import torch

from physics_tower import model as M
from physics_tower.model import Lpm, LpmConfig


def _batch(empty: bool) -> dict:
    torch.manual_seed(0)
    b, v, ctx, ahead = 3, 5, 64, 32
    values = torch.randn(b, v, ctx + ahead).cumsum(-1)
    seen = torch.rand(b, v, ctx + ahead) > 0.1
    role = torch.full((b, v), M.FORECAST)
    role[:, 3:] = M.KNOWN
    seen[:, :3, ctx:] = False
    valid = torch.ones(b, v, dtype=torch.bool)
    if empty:
        valid[1, 2] = False
        seen[1, 2] = False
    return {
        "values": values, "seen": seen, "valid": valid, "role": role, "context": ctx,
        "names": torch.randint(1, 60, (b, v, 8)), "step_s": torch.full((b,), 10.0),
        "n_future": ahead // 16, "told": role == M.KNOWN,
    }  # fmt: skip


def _tower() -> Lpm:
    torch.manual_seed(1)
    c = LpmConfig(width=48, heads=2, head_dim=24, ffn=96, blocks=4, name_buckets=64, copy=True, near=32)
    m = Lpm(c).eval()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return m


def test_same_answer_with_and_without_the_short_cuts() -> None:
    m = _tower()
    for empty in (False, True):
        batch = _batch(empty)
        with torch.no_grad():
            M.SHORT_CUTS = False
            slow = m(batch)["q"]
            M.SHORT_CUTS = True
            fast = m(batch)["q"]
        ok = batch["valid"]
        assert torch.allclose(slow[ok], fast[ok], rtol=1e-4, atol=1e-4), empty


def test_an_empty_place_is_still_masked() -> None:
    m, batch = _tower(), _batch(True)
    other = {**batch, "values": batch["values"].clone()}
    other["values"][1, 2] += 100.0
    other["names"] = batch["names"].clone()
    other["names"][1, 2] = 7
    with torch.no_grad():
        a, b = m(batch)["q"], m(other)["q"]
    assert torch.allclose(a[batch["valid"]], b[batch["valid"]], atol=1e-4)
