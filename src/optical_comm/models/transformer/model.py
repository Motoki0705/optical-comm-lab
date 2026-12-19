"""Standard Transformer: softmax attention over every token of the window."""

from __future__ import annotations

from optical_comm.models.components.backbone import EncoderEqualizer
from optical_comm.models.registry import register_model
from optical_comm.models.transformer.config import TransformerConfig


@register_model("transformer", TransformerConfig)
class TransformerEqualizer(EncoderEqualizer[TransformerConfig]):
    """Encoder backbone with exact softmax attention (the shared default)."""
