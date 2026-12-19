"""Grouped-query attention: ``n_heads`` query heads share ``n_kv_heads`` key/value heads."""

from __future__ import annotations

from typing import ClassVar

from optical_comm.models.components.attention.softmax import SoftmaxAttention


class GroupedQueryAttention(SoftmaxAttention):
    """Ainslie et al. (2023) GQA; query head ``j`` uses key/value group ``j // (h / g)``.

    (0-based; equals NLEformer Eq. 7, ``g(i) = ceil(i h_kv / h_q)`` for 1-based ``i``.)

    Only the key/value projections shrink; the score matrix stays ``N x N``
    per query head, so the attention core is still quadratic in ``N``.
    """

    kind: ClassVar[str] = "gqa"

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        *,
        n_kv_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
        rel_positions: int = 0,
    ) -> None:
        if not 1 <= n_kv_heads < n_heads:
            raise ValueError("grouped-query attention needs 1 <= n_kv_heads < n_heads")
        super().__init__(
            d_model,
            n_heads,
            head_dim,
            n_kv_heads=n_kv_heads,
            dropout=dropout,
            bias=bias,
            rel_positions=rel_positions,
        )
