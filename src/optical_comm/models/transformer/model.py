"""Standard Transformer: softmax attention over every token of the window."""

from __future__ import annotations

from typing import ClassVar

import torch
from torch import Tensor, nn

from optical_comm.models.components.attention.base import SelfAttention
from optical_comm.models.components.attention.softmax import SoftmaxAttention
from optical_comm.models.components.backbone import EncoderEqualizer
from optical_comm.models.components.feedforward import FeedForwardBlock
from optical_comm.models.components.ops import OpTally
from optical_comm.models.components.positional_encoding import sinusoidal_table
from optical_comm.models.registry import register_model
from optical_comm.models.transformer.config import TransformerConfig


class RotarySoftmaxAttention(SoftmaxAttention):
    """Rotate Q and K in each head before the usual scaled dot product."""

    def __init__(self, cfg: TransformerConfig, n_tokens: int) -> None:
        super().__init__(
            cfg.d_model,
            cfg.n_heads,
            cfg.head_dim,
            dropout=cfg.dropout,
            bias=cfg.attn_bias,
            rel_positions=n_tokens if cfg.rel_pos_bias else 0,
        )
        # The shared table interleaves sin and cos at base 10000, starting at token 0.
        table = sinusoidal_table(n_tokens, cfg.head_dim)
        self.sin: Tensor
        self.cos: Tensor
        self.register_buffer("sin", table[:, 0::2].contiguous(), persistent=False)
        self.register_buffer("cos", table[:, 1::2].contiguous(), persistent=False)

    def _rotate(self, x: Tensor) -> Tensor:
        # Pair coordinate i with i + head_dim / 2 (half-split RoPE).
        a, b = x.chunk(2, dim=-1)
        cos, sin = self.cos.to(x.dtype), self.sin.to(x.dtype)
        return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)

    def project(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        q, k, v = super().project(x)
        return self._rotate(q), self._rotate(k), v

    def count(self, tally: OpTally, n_tokens: int) -> None:
        super().count(tally, n_tokens)
        # Each coordinate of Q and K costs two real products and one add/subtract.
        # Precomputing the tables costs nothing per window.
        tally.elementwise("rope", 2 * n_tokens * self.n_heads * self.head_dim, mults=2, flops=3)


class SwiGLU(FeedForwardBlock):
    """Three biased projections, each using the full configured FFN width."""

    kind: ClassVar[str] = "swiglu"

    def __init__(self, d_model: int, d_ff: int, dropout: float) -> None:
        super().__init__()
        self.lin1 = nn.Linear(d_model, d_ff)
        self.lin3 = nn.Linear(d_model, d_ff)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(dropout)
        self.lin2 = nn.Linear(d_ff, d_model)

    def forward(self, x: Tensor) -> Tensor:
        return self.lin2(self.drop(self.act(self.lin1(x)) * self.lin3(x)))

    def count(self, tally: OpTally, n_tokens: int) -> None:
        for projection in (self.lin1, self.lin3, self.lin2):
            tally.linear("ffn", n_tokens, projection.in_features, projection.out_features)
        # As for GatedFeedForward, the activation (SiLU) costs one elementwise FLOP
        # and no RMPS. Multiplying by the other branch costs one real multiplication.
        elements = n_tokens * self.lin1.out_features
        tally.elementwise("ffn_activation", elements)
        tally.elementwise("ffn_gate", elements, mults=1)


@register_model("transformer", TransformerConfig)
class TransformerEqualizer(EncoderEqualizer[TransformerConfig]):
    """Encoder backbone with exact softmax attention (the shared default)."""

    def build_attention(self, layer: int) -> SelfAttention:
        if self.config.pos_encoding == "rope":
            return RotarySoftmaxAttention(self.config, self.n_tokens)
        return super().build_attention(layer)

    def build_ffn(self, layer: int) -> FeedForwardBlock:
        cfg = self.config
        if cfg.ffn_activation == "swiglu":
            return SwiGLU(cfg.d_model, cfg.d_ff, cfg.dropout)
        return super().build_ffn(layer)
