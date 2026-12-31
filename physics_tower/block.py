"""One transformer block: pre-norm attention with QK-norm, then a gated SiLU MLP.

The output maps (``o_proj`` and the MLP ``down_proj``) start at zero, so a new block
returns its input and the inner weights get gradient after the first step.
"""

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn


class RMSNorm(nn.Module):
    """Root-mean-square norm, computed in float32.

    The learned scale is ``1 + weight``, so weight decay pulls it toward one.
    """

    def __init__(self, width: int, eps: float = 1e-6) -> None:
        """Start ``weight`` at zero: a scale of one."""
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(width))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return ``x`` over its root mean square, in the dtype of ``x``."""
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * (1.0 + self.weight.float())).type_as(x)


class GatedMlp(nn.Module):
    """The gated MLP ``down(silu(gate(x)) * up(x))``."""

    def __init__(self, width: int, ffn_width: int) -> None:
        """Build the three maps."""
        super().__init__()
        self.gate_proj = nn.Linear(width, ffn_width, bias=False)
        self.up_proj = nn.Linear(width, ffn_width, bias=False)
        self.down_proj = nn.Linear(ffn_width, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the MLP output of ``x``."""
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply the rotary embedding to ``x`` ``(B, heads, N, head_dim)``."""
    a, b = x.chunk(2, -1)
    return x * cos[:, None] + torch.cat([-b, a], -1) * sin[:, None]


class PhysicalBlock(nn.Module):
    """A pre-norm attention and gated-MLP block with zeroed output maps."""

    def __init__(self, width: int, heads: int, head_dim: int, ffn_width: int) -> None:
        """Build the block."""
        super().__init__()
        self.head_dim = head_dim
        self.input_layernorm = RMSNorm(width)
        self.q_proj = nn.Linear(width, heads * head_dim, bias=False)
        self.k_proj = nn.Linear(width, heads * head_dim, bias=False)
        self.v_proj = nn.Linear(width, heads * head_dim, bias=False)
        self.o_proj = nn.Linear(heads * head_dim, width, bias=False)
        self.q_norm = RMSNorm(head_dim)
        self.k_norm = RMSNorm(head_dim)
        self.post_attention_layernorm = RMSNorm(width)
        self.mlp = GatedMlp(width, ffn_width)
        nn.init.zeros_(self.o_proj.weight)
        nn.init.zeros_(self.mlp.down_proj.weight)

    def keys(self, hidden: torch.Tensor, cos_sin: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the keys and values that ``forward`` gives, without the rest of the block."""
        x = self.input_layernorm(hidden)
        split = (*x.shape[:-1], -1, self.head_dim)
        k = self.k_norm(self.k_proj(x).view(split)).transpose(1, 2)
        return _rotate(k, *cos_sin), self.v_proj(x).view(split).transpose(1, 2)

    def forward(
        self,
        hidden: torch.Tensor,
        cos_sin: tuple[torch.Tensor, torch.Tensor] | None,
        mask: torch.Tensor | None,
        more: tuple[torch.Tensor, torch.Tensor] | None = None,
        give: bool = False,
    ) -> torch.Tensor | tuple:
        """Return ``hidden`` ``(B, N, width)`` after attention and the MLP.

        ``cos_sin`` is the rotary pair, each ``(1, N, head_dim)``. ``mask`` is boolean
        and broadcasts to ``(B, heads, N, N)``, True where a query may read a key; None:
        every key. ``cos_sin`` None: no turning (the series have no order).
        ``more``: keys and values ``(B, heads, M, head_dim)`` of other tokens that are read
        beside the own ones (the machine memory). ``give``: also return the own keys and values.
        """
        x = self.input_layernorm(hidden)
        split = (*x.shape[:-1], -1, self.head_dim)
        q = self.q_norm(self.q_proj(x).view(split)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(split)).transpose(1, 2)
        v = self.v_proj(x).view(split).transpose(1, 2)
        if cos_sin is not None:
            q, k = _rotate(q, *cos_sin), _rotate(k, *cos_sin)
        own = k, v
        if more is not None:
            k, v = (torch.cat([a, b.to(a.dtype)], 2) for a, b in zip(own, more, strict=True))
        out = F.scaled_dot_product_attention(
            q, k.to(q.dtype), v.to(q.dtype), attn_mask=mask
        )
        hidden = hidden + self.o_proj(out.transpose(1, 2).flatten(2))
        hidden = hidden + self.mlp(self.post_attention_layernorm(hidden))
        return (hidden, own) if give else hidden
