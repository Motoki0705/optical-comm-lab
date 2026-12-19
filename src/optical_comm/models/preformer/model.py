"""Preformer: the common backbone with Multi-Scale Segment-Correlation attention."""

from __future__ import annotations

from optical_comm.models.components.attention.base import SelfAttention
from optical_comm.models.components.attention.segment import SegmentCorrelationAttention
from optical_comm.models.components.backbone import EncoderEqualizer
from optical_comm.models.preformer.config import PreformerConfig
from optical_comm.models.registry import register_model


@register_model("preformer", PreformerConfig)
class PreformerEqualizer(EncoderEqualizer[PreformerConfig]):
    """Encoder-only MSSC with a per-position head (no series decomposition)."""

    def build_attention(self, layer: int) -> SelfAttention:
        cfg = self.config
        self.require_plain_attention_options("segment-correlation")
        return SegmentCorrelationAttention(
            cfg.d_model,
            cfg.n_heads,
            cfg.head_dim,
            n_tokens=self.n_tokens,
            base_segment=cfg.segment_base,
            max_scales=cfg.max_scales,
            predictive=cfg.predictive,
            dropout=cfg.dropout,
            bias=cfg.attn_bias,
        )

    def segment_lengths(self) -> list[int]:
        layer = self.layers[0]
        attention = getattr(layer, "attention")  # noqa: B009
        assert isinstance(attention, SegmentCorrelationAttention)
        return list(attention.segment_lengths)

    def op_count_notes(self) -> list[str]:
        return [
            f"MSSC segment lengths {self.segment_lengths()} (weights 2^-l / sum), "
            f"{'predictive one-segment shift' if self.config.predictive else 'non-predictive'}"
        ]
