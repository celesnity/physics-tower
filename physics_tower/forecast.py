"""Forecast series windows with a trained tower.

A raw window is ``{"step_seconds", "horizon", "series": [{"name", "role", "values",
"future"?}]}`` with roles ``target``, ``observed`` or ``control``. Any history length and
horizon work: the history is left-padded to whole patches (missing steps), the horizon
is rounded up to whole patches and cut back. Controls keep their ``future`` values (a
what-if query changes them); the future of every other series is unknown.

Optional per series: ``loc`` and ``scale`` (used instead of the window statistics, for
example those of a reference period) and ``hide_last`` (the last steps of its history
are hidden: all of it makes the series a virtual sensor read from the others).
"""

import json
from pathlib import Path

import numpy as np
import torch

from physics_tower.model import (
    FORECAST,
    KNOWN,
    LEVELS,
    Lpm,
    LpmConfig,
    name_words,
    round_up,
)

CONFIG_FILE, WEIGHTS_FILE = "lpm.json", "weights.pt"
OUT_LEVELS = (0.1, 0.5, 0.9)  # the three levels that ``many`` returns


def window_arrays(raw: dict, config: LpmConfig) -> dict[str, np.ndarray]:
    """Return the arrays of one raw window (no batch axis) and the target row."""
    series = raw["series"]
    history = len(series[0]["values"])
    horizon = int(raw["horizon"])
    context = round_up(history, config.patch)
    total = context + round_up(horizon, config.patch)
    pad = context - history
    v = len(series)
    values = np.zeros((v, total), np.float32)
    seen = np.zeros((v, total), bool)
    role = np.zeros(v, np.int64)
    names = np.zeros((v, config.max_name_words), np.int64)
    loc = np.full(v, np.nan, np.float32)
    scale = np.full(v, np.nan, np.float32)
    target = -1
    for i, s in enumerate(series):
        past = np.asarray(s["values"], np.float32)
        ok = np.isfinite(past)
        values[i, pad:context] = np.where(ok, past, 0.0)
        seen[i, pad:context] = ok
        hide = min(int(s.get("hide_last", 0)), history)
        if hide:
            seen[i, context - hide : context] = False
        loc[i], scale[i] = s.get("loc", np.nan), s.get("scale", np.nan)
        if s["role"] == "control":
            role[i] = KNOWN
            fut = np.asarray(s.get("future", []), np.float32)[: total - context]
            values[i, context : context + len(fut)] = fut
            seen[i, context : context + len(fut)] = np.isfinite(fut)
        else:
            role[i] = FORECAST
        if s["role"] == "target":
            target = i
        names[i] = name_words(s["name"], config.name_buckets, config.max_name_words)
    if target < 0:
        raise ValueError("a window needs one target series")
    return {
        "values": values,
        "seen": seen,
        "role": role,
        "names": names,
        "loc": loc,
        "scale": scale,
        "context": context,
        "target": target,
        "horizon": horizon,
    }


def collate(items: list[dict], step_s: float, device: torch.device) -> dict:
    """Stack windows of one shape (same series count and length) into a batch."""
    t = lambda k, dt: torch.as_tensor(np.stack([x[k] for x in items]), dtype=dt)  # noqa: E731
    batch = {
        "values": t("values", torch.float32),
        "seen": t("seen", torch.bool),
        "role": t("role", torch.long),
        "names": t("names", torch.long),
        "loc": t("loc", torch.float32),
        "scale": t("scale", torch.float32),
    }
    batch = {k: x.to(device) for k, x in batch.items()}
    b, v = batch["role"].shape
    batch["valid"] = torch.ones(b, v, dtype=torch.bool, device=device)
    batch["step_s"] = torch.full((b,), float(step_s), device=device)
    batch["context"] = items[0]["context"]
    return batch


def load_lpm(run: str | Path) -> Lpm:
    """Return the tower of a run folder (``lpm.json`` and ``weights.pt``), on the CPU."""
    run = Path(run)
    config = LpmConfig(**json.loads((run / CONFIG_FILE).read_text())["config"])
    model = Lpm(config)
    state = torch.load(run / WEIGHTS_FILE, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model


class LpmForecaster:
    """A trained tower that answers raw windows with the target's q10, q50 and q90."""

    def __init__(self, model: Lpm, device: torch.device, latent: bool = False) -> None:
        """Wrap a loaded model; ``latent`` decodes the latent predictor's guess."""
        self.model, self.device, self.latent = model.eval(), device, latent
        self.config = model.config

    @classmethod
    def load(
        cls, run: str | Path, device: str = "cuda", latent: bool = False
    ) -> "LpmForecaster":
        """Load ``lpm.json`` and ``weights.pt`` of a run folder."""
        model = load_lpm(run)
        dev = torch.device(device)
        return cls(model.to(dev), dev, latent)

    @torch.no_grad()
    def many(self, raws: list[dict], batch_size: int = 256) -> list[np.ndarray]:
        """Return ``(horizon, 3)`` quantiles (q10, q50, q90) of each window's target.

        All windows of one call need the same series count, history length, horizon
        and ``step_seconds``.
        """
        out = []
        pick = [LEVELS.index(lv) for lv in OUT_LEVELS]
        for i in range(0, len(raws), batch_size):
            items = [window_arrays(r, self.config) for r in raws[i : i + batch_size]]
            batch = collate(items, float(raws[i]["step_seconds"]), self.device)
            future = items[0]["values"].shape[-1] - items[0]["context"]
            batch["n_future"] = future // self.config.patch
            with torch.autocast(
                self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"
            ):
                q = self.model(batch, latent=self.latent)["q"].float()
            for k, item in enumerate(items):
                rows = q[
                    k, item["target"], item["context"] : item["context"] + item["horizon"]
                ]
                out.append(rows[:, pick].cpu().numpy().astype(np.float64))
        return out
