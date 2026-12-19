"""Exact scaled dot-product softmax attention over all token pairs."""

from __future__ import annotations

import math
from typing import ClassVar

import torch
from torch import Tensor, nn

from optical_comm.models.components.attention.base import SelfAttention
from optical_comm.models.components.ops import OpTally


class SoftmaxAttention(SelfAttention):
    """``softmax(Q K^T / sqrt(dh)) V`` per head, optionally with a boolean mask.

    ``mask[i, j]`` (``[N, N]``, True = allowed) is applied to the dense score
    matrix with ``-inf`` before the softmax, so the executed cost stays dense.

    ``rel_positions = N > 0`` adds a learned relative-position bias per head,
    ``B_h[i, j] = table_h[j - i]`` (``2N - 1`` entries per head, zero init),
    to the scores before the softmax (NLEformer Eq. 8, ``B_rel``).
    """

    kind: ClassVar[str] = "softmax"

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        *,
        n_kv_heads: int | None = None,
        dropout: float = 0.0,
        mask: Tensor | None = None,
        bias: bool = True,
        rel_positions: int = 0,
    ) -> None:
        super().__init__(
            d_model, n_heads, head_dim, n_kv_heads=n_kv_heads, dropout=dropout, bias=bias
        )
        self.scale = 1.0 / math.sqrt(head_dim)
        self.rel_positions = rel_positions
        self.rel_table: nn.Parameter | None = None
        self.rel_index: Tensor | None
        if rel_positions > 0:
            self.rel_table = nn.Parameter(torch.zeros(n_heads, 2 * rel_positions - 1))
            idx = torch.arange(rel_positions)
            index = idx[None, :] - idx[:, None] + rel_positions - 1
            self.register_buffer("rel_index", index, persistent=False)
        else:
            self.register_buffer("rel_index", None, persistent=False)
        if mask is not None:
            if mask.dtype != torch.bool or mask.ndim != 2 or mask.shape[0] != mask.shape[1]:
                raise ValueError("mask must be a square bool tensor")
            if not bool(mask.any(dim=1).all()):
                raise ValueError("mask has a query row with no allowed key")
        self.mask: Tensor | None
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        q, k, v = self.project(x)
        scores = (q @ k.transpose(-2, -1)) * self.scale
        if self.rel_table is not None and self.rel_index is not None:
            if self.rel_positions != x.shape[1]:
                raise ValueError(f"relative bias is for {self.rel_positions} tokens")
            scores = scores + self.rel_table[:, self.rel_index].to(scores.dtype)
        if self.mask is not None:
            if self.mask.shape[0] != x.shape[1]:
                raise ValueError(f"mask is for {self.mask.shape[0]} tokens, got {x.shape[1]}")
            scores = scores.masked_fill(~self.mask, float("-inf"))
        weights = self.attn_drop(scores.softmax(dim=-1))
        return self.merge(weights @ v)

    def allowed_pairs(self, n_tokens: int) -> int:
        return n_tokens * n_tokens if self.mask is None else int(self.mask.sum())

    def count(self, tally: OpTally, n_tokens: int) -> None:
        self.count_projections(tally, n_tokens)
        h, dh = self.n_heads, self.head_dim
        dense = n_tokens * n_tokens
        # Eq. 6 convention: QK^T and AV (2 dh per score) + softmax (3 per score)
        tally.add(
            "attention_core",
            h * self.allowed_pairs(n_tokens) * (2 * dh + 3),
            executed=h * dense * (2 * dh + 3),
            flops=h * dense * (4 * dh + 5),
        )
        if self.rel_table is not None:
            tally.elementwise("relative_position_bias", h * dense)
