"""NLEformer: grouped-query attention and the gated EfficientFFN on the shared backbone."""

from __future__ import annotations

from optical_comm.models.components.attention.base import SelfAttention
from optical_comm.models.components.attention.gqa import GroupedQueryAttention
from optical_comm.models.components.backbone import EncoderEqualizer
from optical_comm.models.components.feedforward import FeedForwardBlock, GatedFeedForward
from optical_comm.models.nleformer.config import NLEformerConfig
from optical_comm.models.registry import register_model


@register_model("nleformer", NLEformerConfig)
class NLEformerEqualizer(EncoderEqualizer[NLEformerConfig]):
    """The four ablation conditions are the two config switches only."""

    def build_attention(self, layer: int) -> SelfAttention:
        cfg = self.config
        if not cfg.use_gqa:
            return super().build_attention(layer)
        return GroupedQueryAttention(
            cfg.d_model,
            cfg.n_heads,
            cfg.head_dim,
            n_kv_heads=cfg.n_kv_groups,
            dropout=cfg.dropout,
            bias=cfg.attn_bias,
            rel_positions=self.n_tokens if cfg.rel_pos_bias else 0,
        )

    def build_ffn(self, layer: int) -> FeedForwardBlock:
        cfg = self.config
        return GatedFeedForward(cfg.d_model, cfg.ffn_hidden, cfg.dropout)

    def op_count_notes(self) -> list[str]:
        cfg = self.config
        kv = cfg.n_kv_groups if cfg.use_gqa else cfg.n_heads
        return [
            f"{'GQA' if cfg.use_gqa else 'MHSA'} {cfg.n_heads} query / {kv} key-value heads",
            f"gated FFN M={cfg.ffn_hidden} "
            f"({'EfficientFFN' if cfg.use_efficient_ffn else 'standard size'})",
        ]
