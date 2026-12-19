"""Shared projections of every self-attention variant.

All variants use the same parameter names (``q_proj``, ``k_proj``, ``v_proj``,
``out_proj``) so that two models differing only in the attention rule have
matching state-dict keys wherever the parameters coincide.
"""

from __future__ import annotations

from typing import ClassVar

from torch import Tensor, nn

from optical_comm.models.components.ops import OpTally


class SelfAttention(nn.Module):
    """``[B, N, d_model] -> [B, N, d_model]``; subclasses define the mixing rule."""

    kind: ClassVar[str] = "abstract"

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        *,
        n_kv_heads: int | None = None,
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        kv = n_heads if n_kv_heads is None else n_kv_heads
        if kv < 1 or n_heads % kv:
            raise ValueError(f"n_heads={n_heads} must be a multiple of n_kv_heads={kv}")
        self.d_model, self.n_heads, self.head_dim, self.n_kv_heads = d_model, n_heads, head_dim, kv
        self.q_proj = nn.Linear(d_model, n_heads * head_dim, bias=bias)
        self.k_proj = nn.Linear(d_model, kv * head_dim, bias=bias)
        self.v_proj = nn.Linear(d_model, kv * head_dim, bias=bias)
        self.out_proj = nn.Linear(n_heads * head_dim, d_model, bias=bias)
        self.attn_drop = nn.Dropout(dropout)

    def project(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Queries ``[B, h, N, dh]`` and keys/values expanded to the ``h`` query heads."""
        b, n, _ = x.shape
        h, kv, dh = self.n_heads, self.n_kv_heads, self.head_dim
        q = self.q_proj(x).view(b, n, h, dh).transpose(1, 2)
        k = self.k_proj(x).view(b, n, kv, dh).transpose(1, 2)
        v = self.v_proj(x).view(b, n, kv, dh).transpose(1, 2)
        if kv != h:
            k = k.repeat_interleave(h // kv, dim=1)
            v = v.repeat_interleave(h // kv, dim=1)
        return q, k, v

    def merge(self, y: Tensor) -> Tensor:
        b, _, n, _ = y.shape
        return self.out_proj(y.transpose(1, 2).reshape(b, n, self.n_heads * self.head_dim))

    def count_projections(self, tally: OpTally, n_tokens: int) -> None:
        h, kv, dh, d = self.n_heads, self.n_kv_heads, self.head_dim, self.d_model
        bias = self.q_proj.bias is not None
        for fan_in, fan_out in ((d, h * dh), (d, kv * dh), (d, kv * dh), (h * dh, d)):
            tally.linear("attention_projections", n_tokens, fan_in, fan_out, bias=bias)

    def count(self, tally: OpTally, n_tokens: int) -> None:
        raise NotImplementedError
