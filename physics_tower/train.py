r"""Pre-train the tower on folders of machine logs with any sensor set.

Each ``--source DIR@WEIGHT`` is a log folder (see ``logs.py``): its states are series to
forecast, its controls are known-future series. A training window draws a source by
weight, an episode and an offset, then cuts ``context + horizon`` steps.
Objectives (one pinball loss over nine quantiles):

- the future patches of every state series (forecast);
- context patches of the state series hidden at random (``--mask-share``);
- whole observed series are dropped at random (``--drop-series``), so the model meets
  varying channel sets;
- ``--reference-scale-share``: that share of windows is scaled by the mean and spread of
  its episode up to the forecast (a long healthy reference) instead of the window, so a
  level shift is not scaled away. ``--no-reference-until-forecast`` takes the whole
  episode, the steps to be forecast included, which no model in use can know;
- ``--channel-mask-share``: in that share of windows one state series is hidden over the
  whole window and predicted from the others (a virtual sensor), with reference scale;
- ``--jepa-weight`` (latent prediction, LeJEPA recipe without an EMA copy): the same
  model, run without gradient on the window with every value seen, gives target latents;
  the predictor guesses the latents of every hidden patch (future or masked) from the
  encoder state. Loss ``jepa_weight * (MSE + sigreg_weight * SIGReg(seen latents)
  + jepa_decode_weight * pinball(quantile head on the guess))``.

Controls keep their future values (the what-if input). With ``--machines N`` the windows
of one step come from ``N`` sources, drawn one by one, instead of one.

    python -m physics_tower.train --source data/machine-a@1 \
        --source data/machine-b@1 --steps 20000 --out runs/first

Every ``--eval-every`` steps the run folder gets a checkpoint. A run that was stopped goes
on from it when the same command is given with ``--resume``.
"""

import argparse
import json
import math
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from physics_tower import checkpoint
from physics_tower.forecast import CONFIG_FILE, WEIGHTS_FILE
from physics_tower.logs import MANIFEST, file_sha256, read_episodes
from physics_tower.model import (
    FORECAST,
    KNOWN,
    Lpm,
    LpmConfig,
    name_words,
    parameter_count,
    pinball,
)
from physics_tower.sigreg import sigreg

MAX_LEFT_OUT = 100  # steps in a row without a finite gradient, then the run stops


class Source:
    """The episodes of one log folder, held in memory for random windows."""

    def __init__(
        self, folder: Path, split: str, weight: float, config: LpmConfig
    ) -> None:
        """Read the episodes and channel names of one split."""
        a = read_episodes(folder, split)
        self.name, self.weight, self.step_s = folder.name, weight, a["step_seconds"]
        self.states = np.asarray(a["states"], np.float32)  # (E, T + 1, S)
        self.controls = np.asarray(a["controls"], np.float32)  # (E, T, U)
        self.names = a["state_names"] + a["control_names"]
        self.words = np.array(
            [
                name_words(n, config.name_buckets, config.max_name_words)
                for n in self.names
            ]
        )
        self.n_states = len(a["state_names"])
        # per-episode reference statistics of every series (states, then controls)
        both = np.concatenate([self.states[:, :-1], self.controls], -1)
        with np.errstate(invalid="ignore"):
            self.ref_loc = np.nanmean(both, 1).astype(np.float32)  # (E, V)
            self.ref_scale = np.nanstd(both, 1).astype(np.float32)

    def past_reference(self, episode: int, end: int) -> tuple[np.ndarray, np.ndarray]:
        """Return mean and spread ``(V,)`` of every series before step ``end``."""
        parts = [x[episode, :end].astype(float) for x in (self.states, self.controls)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a series without values
            return tuple(
                np.concatenate([f(x, 0) for x in parts]) for f in (np.nanmean, np.nanstd)
            )

    def window(
        self, rng: np.random.Generator, total: int
    ) -> tuple[np.ndarray, int, int, int]:
        """Return ``(V, total)`` values (states first), state count, episode and start."""
        e = int(rng.integers(len(self.states)))
        length = min(self.states.shape[1] - 1, self.controls.shape[1])
        if length < total:
            raise ValueError(f"{self.name}: episodes of {length} steps < window {total}")
        s = int(rng.integers(0, length - total + 1))
        st = self.states[e, s : s + total].T
        ct = self.controls[e, s : s + total].T
        return np.concatenate([st, ct], 0), self.n_states, e, s


def make_batch(  # noqa: PLR0913 (one batch of the sampler)
    sources: list[Source],
    rng: np.random.Generator,
    args: argparse.Namespace,
    config: LpmConfig,
    device: torch.device,
    max_series: int,
) -> dict:
    """Return one training batch from one source (one step size per batch)."""
    w = np.array([s.weight for s in sources])
    src = sources[int(rng.choice(len(sources), p=w / w.sum()))]
    ctx_p = args.context // config.patch
    total = args.context + args.horizon
    b, v = args.batch_size, max_series
    values = np.zeros((b, v, total), np.float32)
    seen = np.zeros((b, v, total), bool)
    loss_where = np.zeros((b, v, total), bool)
    valid = np.zeros((b, v), bool)
    role = np.zeros((b, v), np.int64)
    names = np.zeros((b, v, config.max_name_words), np.int64)
    loc = np.full((b, v), np.nan, np.float32)
    scale = np.full((b, v), np.nan, np.float32)
    past_only = getattr(args, "reference_until_forecast", True)
    for i in range(b):
        win, n_states, ep, start = src.window(rng, total)
        use_ref = rng.random() < args.reference_scale_share
        order = np.arange(len(win))
        keep = [k for k in order if k >= n_states or rng.random() >= args.drop_series]
        if not any(k < n_states for k in keep):
            keep = [int(rng.integers(n_states))] + [k for k in keep if k >= n_states]
        keep = keep[:v]
        states_kept = [j for j, k in enumerate(keep) if k < n_states]
        masked = (
            int(rng.choice(states_kept))
            if len(states_kept) > 1 and rng.random() < args.channel_mask_share
            else -1
        )
        ref_loc, ref_scale = src.ref_loc[ep], src.ref_scale[ep]
        if past_only and (use_ref or masked >= 0):
            ref_loc, ref_scale = src.past_reference(ep, start + args.context)
        for j, k in enumerate(keep):
            if use_ref or j == masked:
                loc[i, j], scale[i, j] = ref_loc[k], ref_scale[k]
            values[i, j] = win[k]
            valid[i, j] = True
            names[i, j] = src.words[k]
            finite = np.isfinite(win[k])
            if k >= n_states:  # a control: known over context and future
                role[i, j] = KNOWN
                seen[i, j] = finite
                continue
            role[i, j] = FORECAST
            seen[i, j, : args.context] = finite[: args.context]
            hide = rng.random(ctx_p) < args.mask_share
            for q in np.flatnonzero(hide):
                seen[i, j, q * config.patch : (q + 1) * config.patch] = False
            if j == masked:  # virtual sensor: no value of this series is seen
                seen[i, j] = False
            loss_where[i, j] = finite & ~seen[i, j]
            if (use_ref or j == masked) and not np.isfinite(ref_loc[k]):
                loss_where[i, j] = False  # no value before the forecast, so no scale
    values = np.nan_to_num(values)
    t = lambda x, dt: torch.as_tensor(x, dtype=dt, device=device)  # noqa: E731
    return {
        "values": t(values, torch.float32),
        "seen": t(seen, torch.bool),
        "truth": t(values, torch.float32),
        "loss_where": t(loss_where, torch.bool),
        "valid": t(valid, torch.bool),
        "role": t(role, torch.long),
        "names": t(names, torch.long),
        "loc": t(loc, torch.float32),
        "scale": t(scale, torch.float32),
        "step_s": torch.full((b,), src.step_s, device=device),
        "context": args.context,
        "n_future": args.horizon // config.patch,
        "source": src.name,
    }


def mixed_batch(  # noqa: PLR0913 (as make_batch)
    sources: list[Source],
    rng: np.random.Generator,
    args: argparse.Namespace,
    config: LpmConfig,
    device: torch.device,
    max_series: int,
) -> dict:
    """Return one batch whose rows come from ``args.machines`` sources, drawn one by one.

    The places that a narrow machine leaves empty are not ``valid``: attention and loss
    skip them.
    """
    n = args.machines
    small = argparse.Namespace(**{**vars(args), "batch_size": args.batch_size // n})
    parts = [
        make_batch(sources, rng, small, config, device, max_series) for _ in range(n)
    ]
    out = {
        k: torch.cat([p[k] for p in parts]) if torch.is_tensor(x) else x
        for k, x in parts[0].items()
    }
    return out | {"source": "+".join(p["source"] for p in parts)}


SIGREG_ROWS = 2048  # seen latents drawn for the SIGReg term


def jepa_terms(  # noqa: PLR0913 (the batch, the encoder output and the targets)
    model: Lpm,
    batch: dict,
    out: dict,
    truth_z: torch.Tensor,
    where: torch.Tensor,
    args: argparse.Namespace,
) -> tuple[torch.Tensor, dict]:
    """Return the latent prediction loss (prediction, SIGReg, decoded pinball)."""
    b, v, t = batch["values"].shape
    patch = model.config.patch
    with torch.no_grad():  # the target: the same model with every value seen
        seen_all = torch.isfinite(batch["truth"]) & batch["valid"][..., None]
        full = {**batch, "seen": seen_all, "loc": out["loc"].detach(),
                "scale": out["scale"].detach(), "context": t, "n_future": 0}  # fmt: skip
        target = model.encode(full)["h"]
    guess = model.predict(out["h"], batch["valid"])
    hidden = where.view(b, v, t // patch, patch).any(-1)
    mse = ((guess - target) ** 2).mean(-1)[hidden].mean()
    seen = batch["seen"].view(b, v, t // patch, patch).all(-1) & batch["valid"][..., None]
    rows = out["h"][seen]
    if len(rows) > SIGREG_ROWS:
        rows = rows[torch.randperm(len(rows), device=rows.device)[:SIGREG_ROWS]]
    reg = sigreg(rows) if len(rows) > 1 else mse.new_zeros(())
    decoded = model.quantiles(guess, out["loc"], out["scale"])
    dec = pinball(decoded["zq"], truth_z, where)
    total = mse + args.sigreg_weight * reg + args.jepa_decode_weight * dec
    parts = {"jepa_mse": float(mse.detach()), "sigreg": float(reg.detach()),
             "jepa_decode": float(dec.detach())}  # fmt: skip
    return args.jepa_weight * total, parts


def step_loss(model: Lpm, batch: dict, args: argparse.Namespace | None = None
              ) -> tuple[torch.Tensor, dict]:  # fmt: skip
    """Return the training loss of a batch and the future-only MAE beside copy-last."""
    out = model(batch)
    truth_z = (batch["truth"] - out["loc"][..., None]) / out["scale"][..., None]
    where = batch["loss_where"] & batch["valid"][..., None]
    loss = pinball(out["zq"], truth_z, where)
    parts: dict = {}
    if args is not None and getattr(args, "jepa_weight", 0) > 0:
        extra, parts = jepa_terms(model, batch, out, truth_z, where, args)
        loss = loss + extra
    ctx = batch["context"]
    fut = where[..., ctx:]
    q50 = out["q"][..., ctx:, 4]
    err = (q50 - batch["truth"][..., ctx:]).abs() / out["scale"][..., None]
    last = batch["truth"][..., ctx - 1 : ctx]
    copy = (last - batch["truth"][..., ctx:]).abs() / out["scale"][..., None]
    f = fut.float()
    n = f.sum().clamp(min=1)
    return loss, {
        "mae_z": float((err * f).sum() / n),
        "copy_z": float((copy * f).sum() / n),
        **parts,
    }


def guarded_step(model: torch.nn.Module, opt: torch.optim.Optimizer) -> bool:
    """Cut the gradient to length 1 and take the step; return whether it was taken.

    A gradient that is not finite is left out: one such step would ruin the weights.
    """
    length = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    if not torch.isfinite(length):
        return False
    opt.step()
    return True


def lr_at(step: int, args: argparse.Namespace) -> float:
    """Return the learning rate: linear warm-up, then cosine to 10 %."""
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    frac = (step - args.warmup) / max(1, args.steps - args.warmup)
    return args.lr * (0.1 + 0.45 * (1 + math.cos(math.pi * frac)))


@torch.no_grad()
def evaluate(
    model: Lpm,
    sources: list[Source],
    args: argparse.Namespace,
    config: LpmConfig,
    device: torch.device,
    max_series: int,
) -> dict:
    """Return per-source val loss and future MAE (scaled units) on fixed draws."""
    model.eval()
    out = {}
    for s in sources:
        rng = np.random.default_rng(1234)
        sums = {"loss": 0.0, "mae_z": 0.0, "copy_z": 0.0, "jepa_mse": 0.0}
        for _ in range(args.eval_batches):
            batch = make_batch([s], rng, args, config, device, max_series)
            with torch.autocast(
                device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
            ):
                loss, extra = step_loss(model, batch, args)
            sums["loss"] += float(loss)
            for k in ("mae_z", "copy_z", "jepa_mse"):
                sums[k] += extra.get(k, 0.0)
        out[s.name] = {k: round(v / args.eval_batches, 4) for k, v in sums.items()}
    model.train()
    return out


def parse(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", action="append", required=True, help="DIR@WEIGHT")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--machines", type=int, default=1, help="sources in one step")
    ap.add_argument("--context", type=int, default=256)
    ap.add_argument("--horizon", type=int, default=96)
    ap.add_argument("--mask-share", type=float, default=0.15)
    ap.add_argument("--drop-series", type=float, default=0.2)
    ap.add_argument("--reference-scale-share", type=float, default=0.0)
    ap.add_argument(
        "--reference-until-forecast",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="the reference scale reads no step that is to be forecast",
    )
    ap.add_argument("--channel-mask-share", type=float, default=0.0)
    ap.add_argument("--predictor-blocks", type=int, default=4)
    ap.add_argument("--jepa-weight", type=float, default=0.0)
    ap.add_argument("--sigreg-weight", type=float, default=0.05)
    ap.add_argument("--jepa-decode-weight", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--eval-batches", type=int, default=8)
    ap.add_argument("--max-series", type=int, default=16)
    ap.add_argument("--width", type=int, default=384)
    ap.add_argument("--blocks", type=int, default=12)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--patch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument(
        "--resume",
        action="store_true",
        help="go on from the checkpoint in --out; all other options must stay the same",
    )
    args = ap.parse_args(argv)
    for name in ("context", "horizon"):
        if getattr(args, name) % args.patch:
            ap.error(f"--{name} must be a multiple of --patch")
    if args.machines < 1 or args.batch_size % args.machines:
        ap.error("--batch-size must be a multiple of --machines")
    return args


def describe(args: argparse.Namespace, folders: list[Path], device: torch.device) -> dict:
    """Return what must stay the same when a run goes on: options, data and device."""
    options = {k: str(v) for k, v in vars(args).items() if k not in ("out", "resume")}
    # a manifest holds the checksums of its data
    data = {f"manifest of {d}": file_sha256(d / MANIFEST) for d in folders}
    return options | {"device": device.type} | data


def refuse_to_overwrite(path: Path) -> None:
    """Raise if ``path`` is the checkpoint of a run that has steps or files to go."""
    if not path.is_file():
        return
    state = checkpoint.read(path)
    steps_to_go = state["progress"]["step"] < int(state["run"]["steps"])
    if steps_to_go or not path.with_name(CONFIG_FILE).is_file():  # the last file written
        raise FileExistsError(
            f"{path} is of an unfinished run: add --resume to go on, or delete it"
        )


def main(argv: list[str] | None = None) -> dict:
    """Train, evaluate on the val splits, save ``weights.pt`` and ``lpm.json``."""
    args = parse(argv)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    config = LpmConfig(
        width=args.width,
        heads=args.heads,
        head_dim=args.width // args.heads,
        ffn=4 * args.width,
        blocks=args.blocks,
        patch=args.patch,
        predictor_blocks=args.predictor_blocks if args.jepa_weight > 0 else 0,
    )
    pairs = [
        (Path(s.split("@")[0]), float(s.split("@")[1]) if "@" in s else 1.0)
        for s in args.source
    ]
    train = [Source(d, "train", w, config) for d, w in pairs]
    val = [Source(d, "val", w, config) for d, w in pairs]
    model = Lpm(config).to(device)
    opt = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    args.out.mkdir(parents=True, exist_ok=True)
    print(
        json.dumps(
            {"parameters": parameter_count(model), "sources": [s.name for s in train]}
        )
    )
    path = args.out / checkpoint.CHECKPOINT_FILE
    run = describe(args, [d for d, _ in pairs], device)
    done = {"step": 0, "seconds": 0.0, "left_out": 0, "in_a_row": 0, "history": []}
    if args.resume:
        done = checkpoint.resume(path, run, model, opt, rng)
        print(json.dumps({"resumed_after_step": done["step"]}), flush=True)
    else:
        refuse_to_overwrite(path)
    start = time.time() - done["seconds"]
    for step in range(done["step"], args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, args)
        batch = mixed_batch(train, rng, args, config, device, args.max_series)
        with torch.autocast(
            device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"
        ):
            loss, _ = step_loss(model, batch, args)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        taken = guarded_step(model, opt)
        done["left_out"] += not taken
        done["in_a_row"] = 0 if taken else done["in_a_row"] + 1
        if done["in_a_row"] >= MAX_LEFT_OUT:
            raise RuntimeError(
                f"stopped at step {step + 1}: the gradient was not finite for "
                f"{MAX_LEFT_OUT} steps in a row"
            )
        if (step + 1) % args.eval_every == 0 or step + 1 == args.steps:
            ev = evaluate(model, val, args, config, device, args.max_series)
            done["step"], done["seconds"] = step + 1, time.time() - start
            row = {
                "step": step + 1,
                "train_loss": round(float(loss), 4),
                "minutes": round(done["seconds"] / 60, 1),
                "steps_left_out": done["left_out"],  # so far: gradient was not finite
                "val": ev,
            }
            done["history"].append(row)
            print("eval", json.dumps(row), flush=True)
            checkpoint.save(path, run, done, model, opt, rng)
    torch.save(model.state_dict(), args.out / WEIGHTS_FILE)
    meta = {
        "config": config.to_dict(),
        "args": {k: str(v) for k, v in vars(args).items()},
        "parameters": parameter_count(model),
        "history": done["history"],
        "complete": True,
    }
    (args.out / CONFIG_FILE).write_text(json.dumps(meta, indent=1))
    return meta


if __name__ == "__main__":
    main()
