"""SIGReg: a sketched test that pulls embeddings toward an isotropic Gaussian.

LeJEPA (arXiv 2511.08544) puts this term beside a latent prediction loss, in place of
an EMA teacher, to stop the embeddings from collapsing. Each call draws ``projections``
random unit directions, projects the ``(N, D)`` embeddings on them, and takes the
Epps-Pulley statistic of each 1-D projection against N(0, 1): the weighted squared
distance between the empirical characteristic function and ``exp(-t^2 / 2)``, with the
Gaussian weight ``exp(-t^2 / 2)``, by the trapezoid rule on ``POINTS`` values of ``t``
in ``[-T_MAX, T_MAX]``, times the row count ``N`` (as the LeJEPA reference code does).
The result is the mean over the directions.

For N(0, I) samples the value is of order 1 at any ``N`` (the squared distance is about
``1 / N``). For a constant it is about ``0.41 * N``, and a wrong scale or rank also grows
with ``N``. So the weight of the term (LeJEPA: 0.05) does not depend on the batch size
when the embeddings are near N(0, I).
"""

import torch
import torch.nn.functional as F  # noqa: N812

PROJECTIONS = 256
T_MAX = 5.0
POINTS = 17


def _trapezoid_weights(t: torch.Tensor) -> torch.Tensor:
    """Return the trapezoid weights of the equally spaced points ``t``."""
    step = (t[-1] - t[0]) / (len(t) - 1)
    weights = torch.full_like(t, float(step))
    weights[0] = weights[-1] = step / 2
    return weights


def sigreg(
    embeddings: torch.Tensor,
    projections: int = PROJECTIONS,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Return ``N`` times the mean Epps-Pulley statistic of ``(N, D)`` embeddings.

    The directions are drawn again at each call (from ``generator`` when given). The
    statistic is computed in float32 and keeps the gradient of ``embeddings``.
    """
    if embeddings.ndim != 2 or len(embeddings) < 2:  # noqa: PLR2004 (a spread needs two)
        raise ValueError(
            f"sigreg needs (N, D) embeddings with N >= 2, got {tuple(embeddings.shape)}"
        )
    x = embeddings.float()
    directions = torch.randn(
        x.shape[1], projections, device=x.device, generator=generator
    )
    lines = x @ F.normalize(directions, dim=0)  # (N, M)
    t = torch.linspace(-T_MAX, T_MAX, POINTS, device=x.device)
    gauss = torch.exp(-0.5 * t * t)
    xt = lines[..., None] * t  # (N, M, T)
    real = torch.cos(xt).mean(0) - gauss  # (M, T)
    imag = torch.sin(xt).mean(0)
    distance = real * real + imag * imag
    return (distance @ (_trapezoid_weights(t) * gauss)).mean() * len(x)
