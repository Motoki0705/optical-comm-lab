"""Configuration of the standard Transformer (full softmax attention)."""

from __future__ import annotations

from dataclasses import dataclass

from optical_comm.models.components.config import EncoderConfig


@dataclass(frozen=True)
class TransformerConfig(EncoderConfig):
    """Common-track defaults; paper-4 settings in ``configs/model/transformer_gautam.yaml``."""
