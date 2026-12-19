"""Configuration of LTNE (Fang et al.; SSRN 5525077 preprint, Sec. 3.1 and Table 2)."""

from __future__ import annotations

from dataclasses import dataclass

from optical_comm.models.components.config import (
    EmbeddingKind,
    EncoderConfig,
    OutputModeName,
    Polarization,
    PositionalEncoding,
    Tokenizer,
)


@dataclass(frozen=True)
class LTNEConfig(EncoderConfig):
    """Table 2 sizes: window w = 29 (centre output), I/Q input, d 64, 8 heads, FFN 256, 2 layers."""

    left: int = 14
    out: int = 1
    right: int = 14
    output_mode: OutputModeName = "symbol"
    polarization: Polarization = "swap"
    tokenizer: Tokenizer = "own_pol"
    embedding: EmbeddingKind = "linear"
    pos_encoding: PositionalEncoding = "learned"
    d_model: int = 64
    n_heads: int = 8
    head_dim: int = 8
    n_layers: int = 2
    d_ff: int = 256

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.out != 1 or self.left != self.right:
            raise ValueError("LTNE recovers the centre of a symmetric window: out=1, left=right")
        if self.tokenizer == "float32_bits" or self.head != "position":
            raise ValueError("LTNE uses position tokens and the centre-token head")
