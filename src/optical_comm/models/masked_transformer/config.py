"""Configuration of the masked Transformer (Hamgini et al., arXiv:2304.13119v3)."""

from __future__ import annotations

from dataclasses import dataclass

from optical_comm.models.components.config import EncoderConfig


@dataclass(frozen=True)
class MaskedTransformerConfig(EncoderConfig):
    """Common track = ``TransformerConfig`` defaults plus the mask (``rho = 2.6``)."""

    mask: bool = True
    mask_rho: float = 2.6

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.tokenizer == "float32_bits" or self.cls_token:
            raise ValueError("the Hamgini mask is defined on symbol-position tokens")
        if self.left != self.right:
            raise ValueError("the Hamgini mask centres each target: need left == right")
        if not float(self.mask_rho) > 0:
            raise ValueError("mask_rho must be positive")
