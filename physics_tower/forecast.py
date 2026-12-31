"""Forecast series windows with a trained tower.

A raw window is ``{"step_seconds", "horizon", "series": [{"name", "role", "values",
"future"?}]}`` with roles ``target``, ``observed`` or ``control``. Any history length and
horizon work: the history is left-padded to whole patches (missing steps), the horizon
is rounded up to whole patches and cut back. Controls keep their ``future`` values (a
what-if query changes them); the future of every other series is unknown. A missing value
in ``future`` means that nobody gives this command then; without ``future`` the plan is
unknown.

Optional per series: ``loc`` and ``scale`` (used instead of the window statistics, for
example those of a reference period) and ``hide_last`` (the last steps of its history
are hidden: all of it makes the series a virtual sensor read from the others) and
``before`` (values right before ``values``: only the fitted model of a tower with
``fitted`` reads them, all series need the same number) and
``refs`` (experience, for a tower with ``refs``): ``(K, steps)`` values of up to 8 pieces of
other recordings of the same machine, NaN where a value or a whole piece is missing. All series
need the same shape. ``ages`` of the window, ``K`` whole numbers: 1 for the piece that ends where
the history begins, 2 for the one before it, 0 for a piece of another recording (without
``ages``: all 0). ``pieces_before`` cuts a long history into such pieces.
"""

import json
from pathlib import Path

import numpy as np
import torch

from physics_tower.fitted import fit_forecast
from physics_tower.model import (
    FINE,
    FORECAST,
    KNOWN,
    LEVELS,
    Lpm,
    LpmConfig,
    name_words,
    round_up,
)

CONFIG_FILE, WEIGHTS_FILE = "lpm.json", "weights.pt"
MOST_REFS = 8  # pieces of experience
OUT_LEVELS = (0.1, 0.5, 0.9)  # the three levels that ``many`` returns


def window_arrays(raw: dict, config: LpmConfig) -> dict[str, np.ndarray]:
    """Return the arrays of one raw window (no batch axis) and the target row."""
    series = raw["series"]
    history = len(series[0]["values"])
    horizon = int(raw["horizon"])
    context = round_up(history, config.patch)
    if config.coarse and context > FINE:  # large patches behind the newest rows
        context = FINE + round_up(context - FINE, config.coarse)
    total = context + round_up(horizon, config.patch)
    pad = context - history
    v = len(series)
    valid = np.ones(v, bool)
    values = np.zeros((v, total), np.float32)
    seen = np.zeros((v, total), bool)
    role = np.zeros(v, np.int64)
    names = np.zeros((v, config.max_name_words), np.int64)
    loc = np.full(v, np.nan, np.float32)
    scale = np.full(v, np.nan, np.float32)
    told = np.zeros(v, bool)  # commands with a plan
    target = -1
    long = np.full((v, config.fitted), np.nan, np.float32)  # past of the fitted model
    for i, s in enumerate(series):
        past = np.asarray(s["values"], np.float32)
        ok = np.isfinite(past)
        values[i, pad:context] = np.where(ok, past, 0.0)
        seen[i, pad:context] = ok
        hide = min(int(s.get("hide_last", 0)), history)
        if hide:
            seen[i, context - hide : context] = False
        if config.fitted:
            shown = np.where(seen[i, pad:context], past, np.nan)
            both = np.concatenate([np.asarray(s.get("before", []), np.float32), shown])
            both = both[-config.fitted :]
            long[i, config.fitted - len(both) :] = both
        loc[i], scale[i] = s.get("loc", np.nan), s.get("scale", np.nan)
        if s["role"] == "control":
            role[i], told[i] = KNOWN, "future" in s
            fut = np.asarray(s.get("future", []), np.float32)[: total - context]
            values[i, context : context + len(fut)] = fut
            seen[i, context : context + len(fut)] = np.isfinite(fut)
            if config.scale_rule == "free":  # the range of the command, as in training
                known = values[i][seen[i]]
                low, high = s.get("range") or (
                    (known.min(), known.max()) if len(known) else (0.0, 0.0)
                )
                loc[i] = (high + low) / 2
                scale[i] = (high - low) / 2 if high > low else 1.0
        else:
            role[i] = FORECAST
        if s["role"] == "target":
            target = i
        names[i] = name_words(s["name"], config.name_buckets, config.max_name_words)
        if config.scale_rule == "step":  # without data or a given scale: no series
            given = np.isfinite(loc[i]) and np.isfinite(scale[i])
            valid[i] = given or seen[i, :context].any()
    if target < 0:
        raise ValueError("a window needs one target series")
    given = {}
    if any("refs" in s for s in series):
        if not config.refs:
            raise ValueError("this tower reads no experience")
        refs = np.stack([np.asarray(s["refs"], np.float32) for s in series])  # (V, K, steps)
        if refs.shape[1] > MOST_REFS:
            raise ValueError(f"at most {MOST_REFS} pieces of experience, not {refs.shape[1]}")
        room = round_up(refs.shape[2], config.patch) - refs.shape[2]
        given["refs"] = np.pad(refs, ((0, 0), (0, 0), (room, 0)), constant_values=np.nan)
        ages = np.asarray(raw.get("ages", np.zeros(refs.shape[1])), np.int64)
        if ages.shape != refs.shape[1:2] or (ages < 0).any() or len(set(ages[ages > 0])) < (ages > 0).sum():
            raise ValueError("ages: one whole number per piece, 0 for another recording, no other twice")
        given["ages"] = ages
    return given | {
        "values": values,
        "seen": seen,
        "role": role,
        "names": names,
        "loc": loc,
        "scale": scale,
        "valid": valid,
        "long": long,
        "told": told,
        "context": context,
        "target": target,
        "horizon": horizon,
    }


def pieces_before(long: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(..., K, steps)`` pieces of the rows right before a window, and their ages.

    ``long`` ``(..., L)`` ends where the history of the window begins. Up to ``MOST_REFS`` whole
    pieces; rows older than these are left out.
    """
    k = min(MOST_REFS, long.shape[-1] // steps)
    if not k:
        raise ValueError(f"{long.shape[-1]} rows hold no piece of {steps}")
    cut = long[..., long.shape[-1] - k * steps :]
    return cut.reshape(*long.shape[:-1], k, steps), np.arange(k, 0, -1)


def one_each(refs: np.ndarray, ages: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """Return the different experiences of a batch and which one every window has.

    Windows of one machine with the same pieces so cost one pass of the pieces.
    """
    seen: dict[bytes, int] = {}
    of = [seen.setdefault(x.tobytes() + a.tobytes(), len(seen)) for x, a in zip(refs, ages, strict=True)]
    return refs[[of.index(k) for k in range(len(seen))]], of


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
        "valid": t("valid", torch.bool),
        "told": t("told", torch.bool),
    }
    batch = {k: x.to(device) for k, x in batch.items()}
    batch["step_s"] = torch.full((len(items),), float(step_s), device=device)
    batch["context"] = c = items[0]["context"]
    if "refs" in items[0]:
        ages = np.stack([x["ages"] for x in items])
        refs, of = one_each(np.stack([x["refs"] for x in items]), ages)
        first = [of.index(k) for k in range(len(refs))]
        x = torch.as_tensor(refs, device=device)
        batch |= {"mem_values": x.nan_to_num(), "mem_seen": torch.isfinite(x), "mem_of": torch.tensor(of, device=device),
                  "mem_step": batch["step_s"][first], "mem_age": torch.as_tensor(ages[first], device=device),
                  **{f"mem_{k}": batch[k][first] for k in ("role", "names", "valid")}}  # fmt: skip
    if items[0]["long"].shape[-1]:
        future = batch["values"].masked_fill(~batch["seen"], torch.nan)[..., c:]
        long = t("long", torch.float32).to(device)
        batch |= fit_forecast(long, future, batch["role"])
    return batch


def load_lpm(run: str | Path) -> Lpm:
    """Return the tower of a run folder (``lpm.json`` and ``weights.pt``), on the CPU."""
    run = Path(run)
    config = LpmConfig(**json.loads((run / CONFIG_FILE).read_text())["config"])
    model = Lpm(config)
    state = torch.load(run / WEIGHTS_FILE, map_location="cpu", weights_only=True)
    model.load_old(state)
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
        and ``step_seconds``. With the scale rule ``step``, a target without a visible
        value and without a given scale gives NaN: the tower cannot forecast it.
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
                answer = rows[:, pick].cpu().numpy().astype(np.float64)
                out.append(answer if item["valid"][item["target"]] else answer * np.nan)
        return out
