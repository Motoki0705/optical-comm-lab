"""Physics-informed attention mask of Behinaein Hamgini et al. (arXiv:2304.13119v3).

Individual mask (Eq. 8) for one target at the centre of ``ell + 1`` tokens,
relative coordinates ``m`` (query) and ``n`` (key) in ``-q ... q`` with
``q = ell / 2``: allowed iff ``|n| <= min(rho * ceil(ell/2) / |m|, ell/2)``.
For ``m = 0`` Eq. 8 divides by zero and Algorithm 1 (condition ``m != 0``)
leaves the whole centre row masked, which makes the centre query's softmax
undefined. We take the limit ``|m| -> 0`` (``min(inf, ell/2)``: the full row),
which equals the product form ``|m n| <= rho q``; this reproduces the mask
densities of Fig. 4a (0.308 vs 0.31) and Fig. 5 (0.343 / 0.314 vs 0.34 / 0.31).

Block mask (Algorithm 2): the union of the individual masks of the ``b``
targets, target ``i`` centred on token ``center0 + i``.
"""

from __future__ import annotations

from typing import ClassVar

import torch
from torch import Tensor

from optical_comm.models.components.attention.softmax import SoftmaxAttention


def hamgini_individual_mask(half_width: int, rho: float) -> Tensor:
    """``[2q+1, 2q+1]`` bool mask, rows = query offset ``m``, columns = key offset ``n``."""
    if half_width < 1:
        raise ValueError("half_width must be positive")
    if rho <= 0:
        raise ValueError("rho must be positive")
    m = torch.arange(-half_width, half_width + 1, dtype=torch.float64)
    return (m[:, None] * m[None, :]).abs() <= rho * half_width


def hamgini_block_mask(
    n_tokens: int, out: int, *, center0: int, half_width: int, rho: float
) -> Tensor:
    """Union of the individual masks of targets centred on ``center0 ... center0 + out - 1``."""
    lo, hi = center0 - half_width, center0 + out - 1 + half_width
    if lo < 0 or hi > n_tokens - 1:
        raise ValueError(
            f"individual masks span tokens [{lo}, {hi}] outside [0, {n_tokens - 1}]; "
            "the context must be symmetric (left == right)"
        )
    individual = hamgini_individual_mask(half_width, rho)
    width = 2 * half_width + 1
    block = torch.zeros(n_tokens, n_tokens, dtype=torch.bool)
    for i in range(out):
        a = lo + i
        block[a : a + width, a : a + width] |= individual
    return block


class MaskedSoftmaxAttention(SoftmaxAttention):
    """Dense softmax attention with the Hamgini block mask applied before the softmax.

    ``count`` reports the unmasked score/value products as theoretical (Eq. 6
    scaled by the mask density) and the dense computation as executed.
    """

    kind: ClassVar[str] = "masked"

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        *,
        mask: Tensor,
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__(d_model, n_heads, head_dim, dropout=dropout, mask=mask, bias=bias)

    @property
    def density(self) -> float:
        assert self.mask is not None
        return float(self.mask.float().mean())
