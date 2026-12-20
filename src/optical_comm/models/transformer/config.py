"""Configuration of the standard Transformer (full softmax attention)."""

from __future__ import annotations

from dataclasses import dataclass

from optical_comm.models.components.config import EncoderConfig


@dataclass(frozen=True)
class TransformerConfig(EncoderConfig):
    """Common-track defaults; paper-4 settings in ``configs/model/transformer_gautam.yaml``."""

    _extra_choices = {"pos_encoding": ("rope",), "ffn_activation": ("swiglu",)}

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.pos_encoding == "rope" and self.head_dim % 2:
            raise ValueError("RoPE needs an even head_dim")
