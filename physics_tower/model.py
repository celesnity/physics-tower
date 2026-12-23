"""The tower: a series tokenizer, alternating time and group attention, a quantile head.

A window holds ``V`` named series of ``T = P * patch`` steps, ``P`` patches of which the
last ``n_future`` lie in the future. Every (series, patch) pair is one token. Values that
are unknown (the future of a forecast series, a masked patch, a gap) are zero with a
missing flag. Controls and other known-future series keep their future values: a what-if
query changes those values and reads the forecast.

Token = patch map of the instance-scaled values and their missing flags (Moirai 2.0
single patch and missing indicator) + the level and spread of the series (the absolute
level is lost when a window is scaled) + a role embedding (forecast or known future) +
an embedding of the channel name words + the step time + a future-patch flag.

Blocks alternate: even blocks attend along the patches of one series (rotary over the
patch index), odd blocks attend across the series of one patch step (Chronos-2 group
attention, no position). The blocks are ``PhysicalBlock`` (pre-norm, QK-norm, gated MLP,
zero-init outputs). The head gives nine monotone quantiles of every step of every patch,
in the scaled units of each series.
"""

import math
import zlib
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from physics_tower.block import PhysicalBlock

LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
FORECAST, KNOWN = 0, 1  # roles: values to predict in the future, values known ahead
SCALE_FLOOR = 1e-3  # relative floor of a series spread (a flat series)
Z_CLIP = 50.0  # scaled values beyond this are clipped (sensor spikes)


@dataclass(frozen=True)
class LpmConfig:
    """Shape of a tower; saved beside the weights (``lpm.json``)."""

    width: int = 384
    heads: int = 6
    head_dim: int = 64
    ffn: int = 1536
    blocks: int = 12
    patch: int = 16
    name_buckets: int = 4096
    max_name_words: int = 8
    rotary_base: float = 10000.0
    predictor_blocks: int = 0  # latent predictor (0: none)

    def to_dict(self) -> dict:
        """Return the fields as a dict."""
        return asdict(self)


def name_words(name: str, buckets: int, limit: int) -> list[int]:
    """Return the bucket ids (1..buckets-1) of the lowercase words of a channel name.

    Words split at non-alphanumerics and at lower-to-upper case changes; the hash is
    ``crc32`` so ids are the same on every machine.
    """
    spaced = "".join(
        f" {c}" if c.isupper() and i and name[i - 1].islower() else c
        for i, c in enumerate(name)
    )
    words = [
        w for w in "".join(c if c.isalnum() else " " for c in spaced).lower().split()
    ]
    ids = [zlib.crc32(w.encode()) % (buckets - 1) + 1 for w in words][:limit]
    return ids + [0] * (limit - len(ids))


def series_scale(
    values: torch.Tensor, seen: torch.Tensor, context: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(loc, scale)`` ``(B, V)``: mean and spread of the seen context values."""
    v, s = values[..., :context], seen[..., :context].float()
    count = s.sum(-1).clamp(min=1)
    loc = (v * s).sum(-1) / count
    var = (((v - loc[..., None]) ** 2) * s).sum(-1) / count
    scale = var.sqrt().clamp(min=SCALE_FLOOR) + SCALE_FLOOR * loc.abs()
    return loc, scale


def _rotary(positions: torch.Tensor, dim: int, base: float) -> tuple[torch.Tensor, ...]:
    """Return ``(cos, sin)`` ``(1, N, dim)`` of positions ``(N,)``."""
    inv = 1.0 / base ** (torch.arange(0, dim, 2, device=positions.device).float() / dim)
    freqs = positions.float()[:, None] * inv[None]
    emb = torch.cat([freqs, freqs], -1)[None]
    return emb.cos(), emb.sin()


class Lpm(nn.Module):
    """Tokenizer, alternating time and group blocks, nine-quantile head."""

    def __init__(self, config: LpmConfig) -> None:
        """Build every part; output maps of the blocks and the head start at zero."""
        super().__init__()
        self.config = c = config
        self.patch_in = nn.Sequential(
            nn.Linear(2 * c.patch, c.width), nn.SiLU(), nn.Linear(c.width, c.width)
        )
        self.level_in = nn.Linear(2, c.width)
        self.role = nn.Embedding(2, c.width)
        self.future = nn.Embedding(2, c.width)
        self.names = nn.EmbeddingBag(c.name_buckets, c.width, mode="mean", padding_idx=0)
        self.step_in = nn.Linear(1, c.width)
        self.blocks = nn.ModuleList(
            PhysicalBlock(c.width, c.heads, c.head_dim, c.ffn) for _ in range(c.blocks)
        )
        self.norm = nn.RMSNorm(c.width, eps=1e-6)
        # latent predictor: alternating blocks with zero output maps, so a new
        # predictor returns its input (the latent ``z`` plus a learned change)
        self.predictor = nn.ModuleList(
            PhysicalBlock(c.width, c.heads, c.head_dim, c.ffn)
            for _ in range(c.predictor_blocks)
        )
        self.head = nn.Linear(c.width, c.patch * len(LEVELS))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def tokens(self, batch: dict, loc: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        """Return the tokens ``(B, V, P, width)`` of a batch (see ``forward``)."""
        c = self.config
        values, seen = batch["values"], batch["seen"]
        b, v, t = values.shape
        p = t // c.patch
        z = ((values - loc[..., None]) / scale[..., None]).clamp(-Z_CLIP, Z_CLIP)
        z = torch.where(seen, z, torch.zeros_like(z))
        patches = torch.cat(
            [z.view(b, v, p, c.patch), seen.float().view(b, v, p, c.patch)], -1
        )
        tok = self.patch_in(patches)
        level = torch.stack([torch.asinh(loc), torch.log(scale)], -1)
        tok = tok + self.level_in(level)[:, :, None]
        tok = tok + self.role(batch["role"])[:, :, None]
        names = self.names(batch["names"].reshape(b * v, -1)).view(b, v, 1, -1)
        tok = tok + names
        step = torch.log10(batch["step_s"].clamp(min=1e-3))[:, None]
        tok = tok + self.step_in(step)[:, None, None]
        is_future = torch.arange(p, device=values.device) >= p - batch["n_future"]
        return tok + self.future(is_future.long())[None, None]

    def _mix(
        self,
        blocks: nn.ModuleList,
        h: torch.Tensor,
        valid: torch.Tensor,
        keep: list | None = None,
    ) -> torch.Tensor:
        """Run ``blocks`` on ``h`` (B, V, P, d): even along time, odd across series."""
        c = self.config
        b, v, p, _ = h.shape
        cos, sin = _rotary(torch.arange(p, device=h.device), c.head_dim, c.rotary_base)
        none_cos = torch.ones(1, v, c.head_dim, device=h.device)
        none_sin = torch.zeros(1, v, c.head_dim, device=h.device)
        time_mask = torch.ones(1, 1, p, p, dtype=torch.bool, device=h.device)
        keys = valid[:, None, :].expand(b, p, v).reshape(b * p, 1, 1, v)
        group_mask = keys.expand(b * p, 1, v, v)
        for i, block in enumerate(blocks):
            if i % 2 == 0:  # along the patches of one series
                x = h.reshape(b * v, p, -1)
                x = block(x, (cos.to(x.dtype), sin.to(x.dtype)), time_mask)
                h = x.view(b, v, p, -1)
            else:  # across the series of one patch step
                x = h.transpose(1, 2).reshape(b * p, v, -1)
                x = block(x, (none_cos.to(x.dtype), none_sin.to(x.dtype)), group_mask)
                h = x.view(b, p, v, -1).transpose(1, 2)
            if keep is not None:
                keep.append(h)
        return h

    def predict(self, h: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Return the predicted guess of the latents ``(B, V, P, d)`` from ``h``."""
        if not len(self.predictor):
            raise ValueError("this tower has no predictor (predictor_blocks = 0)")
        return self._mix(self.predictor, h, valid)

    def quantiles(self, h: torch.Tensor, loc: torch.Tensor, scale: torch.Tensor) -> dict:
        """Return the nine monotone quantiles of every step decoded from latents ``h``."""
        c = self.config
        b, v, p, _ = h.shape
        raw = self.head(h).view(b, v, p, c.patch, len(LEVELS))
        mid = raw[..., len(LEVELS) // 2 : len(LEVELS) // 2 + 1]
        steps = F.softplus(raw) * 0.5 + 1e-3  # monotone: the median plus cumulative gaps
        up = torch.cumsum(steps[..., len(LEVELS) // 2 + 1 :], -1)
        down = torch.flip(
            torch.cumsum(torch.flip(steps[..., : len(LEVELS) // 2], [-1]), -1), [-1]
        )
        zq = torch.cat([mid - down, mid, mid + up], -1).reshape(b, v, p * c.patch, -1)
        q = zq * scale[..., None, None] + loc[..., None, None]
        return {"q": q, "zq": zq, "loc": loc, "scale": scale}

    def encode(self, batch: dict) -> dict:
        """Return the final token states ``h`` ``(B, V, P, width)`` and the series scale.

        ``batch``: ``values`` ``(B, V, T)`` float, ``seen`` ``(B, V, T)`` bool (False:
        unknown to the model), ``valid`` ``(B, V)`` bool (False: padded series), ``role``
        ``(B, V)`` long (``FORECAST`` or ``KNOWN``), ``names`` ``(B, V, words)`` long,
        ``step_s`` ``(B,)`` float, ``n_future`` int (future patches at the end) and
        ``context`` int (steps before the future: the scale reads only those).
        Optional ``loc`` and ``scale`` ``(B, V)``: where finite they replace the scale
        read from the window (a reference period, or a series with no seen value).
        """
        loc, scale = series_scale(batch["values"], batch["seen"], batch["context"])
        if "loc" in batch:
            given = torch.isfinite(batch["loc"]) & torch.isfinite(batch["scale"])
            loc = torch.where(given, batch["loc"], loc)
            scale = torch.where(given, batch["scale"].clamp(min=SCALE_FLOOR), scale)
        h = self.tokens(batch, loc, scale)
        states: list = []
        h = self._mix(self.blocks, h, batch["valid"], states)
        return {"h": self.norm(h), "loc": loc, "scale": scale, "blocks": states}

    def forward(self, batch: dict, latent: bool = False) -> dict:
        """Return quantiles of every step in physical and scaled units (``encode``).

        ``latent`` decodes the latent predictor's guess instead of the encoder state.
        The result also holds the encoder latents ``h``.
        """
        enc = self.encode(batch)
        h = self.predict(enc["h"], batch["valid"]) if latent else enc["h"]
        return self.quantiles(h, enc["loc"], enc["scale"]) | {"h": enc["h"]}


def pinball(zq: torch.Tensor, truth_z: torch.Tensor, where: torch.Tensor) -> torch.Tensor:
    """Return the mean pinball loss over the nine levels where ``where`` is True."""
    levels = torch.tensor(LEVELS, device=zq.device, dtype=zq.dtype)
    diff = truth_z[..., None] - zq
    loss = torch.maximum(levels * diff, (levels - 1) * diff).mean(-1)
    w = where.float()
    return (loss * w).sum() / w.sum().clamp(min=1)


def parameter_count(model: nn.Module) -> int:
    """Return the number of parameters."""
    return sum(p.numel() for p in model.parameters())


def round_up(steps: int, patch: int) -> int:
    """Return ``steps`` rounded up to whole patches."""
    return int(math.ceil(steps / patch) * patch)
