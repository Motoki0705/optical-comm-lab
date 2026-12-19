"""Configuration of the encoder-only MSSC equalizer (Du et al., arXiv:2202.11356)."""

from __future__ import annotations

from dataclasses import dataclass

from optical_comm.models.components.config import EncoderConfig


@dataclass(frozen=True)
class PreformerConfig(EncoderConfig):
    """Common backbone with MSSC attention; ``segment_base`` is ``L0``.

    The token count must equal ``L0 * 2^K`` (256 with the common context).
    ``max_scales = 0`` uses every scale ``l = 0 ... K``.
    """

    segment_base: int = 4
    max_scales: int = 0
    predictive: bool = False

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.tokenizer == "float32_bits" or self.cls_token:
            raise ValueError("segments are cut along symbol-position tokens (no CLS token)")
        if self.segment_base < 1 or self.max_scales < 0:
            raise ValueError("need segment_base >= 1 and max_scales >= 0")
