"""Multi-Scale Segment-Correlation attention (Preformer; Du et al., arXiv:2202.11356).

Encoder-only adaptation following the author code (github.com/ddz16/Preformer,
commit 6836905e): for segment length ``L_s`` the per-head queries, keys and
values ``[N, dh]`` are cut into ``n = N / L_s`` segments; the score of segment
pair ``(i, j)`` is the Frobenius product ``<Q_i, K_j>_F / sqrt(L_s * dh)``; a
softmax over ``j`` gives ``Y_i = sum_j c_ij V_j``. Scales ``L_l = 2^l L0``,
``l = 0 ... K`` (``N = L0 2^K``, optionally capped) are averaged with weights
``2^{-l} / sum 2^{-l}``; projections are shared by all scales.

``predictive=True`` (ablation only) uses the one-segment-shifted rule of the
PreMSSC decoder (Eq. 8), ``Y_i = sum_j c(Q_{i-1}, K_j) V_{j+1}`` for
``i >= 1``; segment 0 has no predecessor and keeps the ordinary rule.
"""

from __future__ import annotations

import math
from typing import ClassVar

import torch
from torch import Tensor

from optical_comm.models.components.attention.base import SelfAttention
from optical_comm.models.components.ops import OpTally


def segment_scales(n_tokens: int, base_segment: int, max_scales: int = 0) -> list[int]:
    """Segment lengths ``L0, 2 L0, ..., N`` (the first ``max_scales`` if positive)."""
    if base_segment < 1 or n_tokens % base_segment:
        raise ValueError(f"{n_tokens} tokens are not a multiple of L0={base_segment}")
    ratio = n_tokens // base_segment
    if ratio & (ratio - 1):
        raise ValueError(f"tokens N={n_tokens} must equal L0 * 2^K with L0={base_segment}")
    lengths = [base_segment * 2**level for level in range(ratio.bit_length())]
    if max_scales < 0:
        raise ValueError("max_scales must be >= 0 (0 = all scales)")
    return lengths[:max_scales] if max_scales else lengths


class SegmentCorrelationAttention(SelfAttention):
    """MSSC over ``N`` tokens; ``N`` is fixed at construction (``N = L0 2^K``)."""

    kind: ClassVar[str] = "segment"

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        *,
        n_tokens: int,
        base_segment: int,
        max_scales: int = 0,
        predictive: bool = False,
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__(d_model, n_heads, head_dim, dropout=dropout, bias=bias)
        self.n_tokens = n_tokens
        self.segment_lengths = segment_scales(n_tokens, base_segment, max_scales)
        raw = [2.0**-level for level in range(len(self.segment_lengths))]
        self.scale_weights = [w / sum(raw) for w in raw]
        self.predictive = predictive

    def _scale(self, q: Tensor, k: Tensor, v: Tensor, seg: int) -> Tensor:
        b, h, n, dh = q.shape
        count = n // seg
        qs, ks, vs = (t.reshape(b, h, count, seg * dh) for t in (q, k, v))
        scale = 1.0 / math.sqrt(seg * dh)
        if self.predictive and count >= 2:
            first = self.attn_drop(((qs[:, :, :1] @ ks.transpose(-2, -1)) * scale).softmax(-1))
            shifted = (qs[:, :, :-1] @ ks[:, :, :-1].transpose(-2, -1)) * scale
            rest = self.attn_drop(shifted.softmax(-1)) @ vs[:, :, 1:]
            ys = torch.cat([first @ vs, rest], dim=2)
        else:
            weights = self.attn_drop(((qs @ ks.transpose(-2, -1)) * scale).softmax(-1))
            ys = weights @ vs
        return ys.reshape(b, h, n, dh)

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[1] != self.n_tokens:
            raise ValueError(f"built for {self.n_tokens} tokens, got {x.shape[1]}")
        q, k, v = self.project(x)
        y = torch.zeros_like(q)
        for seg, weight in zip(self.segment_lengths, self.scale_weights, strict=True):
            y = y + weight * self._scale(q, k, v, seg)
        return self.merge(y)

    def segment_pairs(self, seg: int) -> int:
        count = self.n_tokens // seg
        if self.predictive and count >= 2:
            return (count - 1) ** 2 + count
        return count * count

    def count(self, tally: OpTally, n_tokens: int) -> None:
        self.count_projections(tally, n_tokens)
        h, dh = self.n_heads, self.head_dim
        mults = flops = 0
        for seg in self.segment_lengths:
            pairs = self.segment_pairs(seg)
            # Frobenius scores + weighted sum (seg*dh each), softmax 3/score, scale weight
            mults += pairs * (2 * seg * dh + 3) + n_tokens * dh
            flops += pairs * (4 * seg * dh + 5) + 2 * n_tokens * dh
        tally.add("attention_core", h * mults, flops=h * flops)
