"""Flat configuration fields shared by every encoder-family equalizer.

Each model package subclasses :class:`EncoderConfig` (adding its own flat
fields and defaults); the subclass is what the registry stores.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, Literal

OutputModeName = Literal["symbol", "distortion"]
Polarization = Literal["joint", "swap"]
Tokenizer = Literal["symbols", "own_pol", "float32_bits"]
EmbeddingKind = Literal["linear", "conv1d", "none"]
EmbedPadding = Literal["same", "valid"]
EmbedActivation = Literal["none", "leaky_relu"]
PositionalEncoding = Literal["sinusoidal", "learned", "none", "rope"]
Activation = Literal["relu", "gelu", "leaky_relu", "swiglu"]
HeadKind = Literal["position", "window", "flatten", "cls"]

_CHOICES: dict[str, tuple[str, ...]] = {
    "output_mode": ("symbol", "distortion"),
    "polarization": ("joint", "swap"),
    "tokenizer": ("symbols", "own_pol", "float32_bits"),
    "embedding": ("linear", "conv1d", "none"),
    "embed_padding": ("same", "valid"),
    "embed_activation": ("none", "leaky_relu"),
    "pos_encoding": ("sinusoidal", "learned", "none"),
    "ffn_activation": ("relu", "gelu", "leaky_relu"),
    "head": ("position", "window", "flatten", "cls"),
}


@dataclass(frozen=True)
class EncoderConfig:
    """Common-track defaults (docs/architecture: Transformer family).

    Tokens: ``symbols`` = one token per position with the 4 real features
    ``(Re X, Im X, Re Y, Im Y)`` (own polarization first in swap mode);
    ``own_pol`` = one token per position with only the own polarization's
    ``(I, Q)`` (LTNE); ``float32_bits`` = one token per scalar of the own
    polarization, expanded to its 32 bits (Gautam et al.).
    """

    # Subclasses opt in only to options their attention and FFN implement.
    _extra_choices: ClassVar[dict[str, tuple[str, ...]]] = {}

    left: int = 64
    out: int = 128
    right: int = 64
    output_mode: OutputModeName = "distortion"
    polarization: Polarization = "joint"
    tokenizer: Tokenizer = "symbols"
    embedding: EmbeddingKind = "conv1d"
    embed_kernel: int = 9
    embed_padding: EmbedPadding = "same"
    embed_activation: EmbedActivation = "none"
    pos_encoding: PositionalEncoding = "sinusoidal"
    d_model: int = 64
    n_heads: int = 4
    head_dim: int = 16
    n_layers: int = 2
    d_ff: int = 128
    ffn_activation: Activation = "relu"
    dropout: float = 0.0
    norm_first: bool = False
    head: HeadKind = "position"
    head_window: int = 15
    head_hidden1: int = 2
    head_hidden2: int = 10
    attn_bias: bool = True
    rel_pos_bias: bool = False
    cls_token: bool = False

    def __post_init__(self) -> None:
        for name, choices in _CHOICES.items():
            choices += self._extra_choices.get(name, ())
            value = getattr(self, name)
            if value not in choices:
                raise ValueError(f"{name}={value!r} is not one of {choices}")
        ints = (
            "left out right embed_kernel d_model n_heads head_dim n_layers d_ff "
            "head_window head_hidden1 head_hidden2"
        ).split()
        for name in ints:
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"{name} must be int, got {type(value).__name__}")
        if self.left < 0 or self.right < 0 or self.out < 1:
            raise ValueError("need left, right >= 0 and out >= 1")
        positive = "embed_kernel d_model n_heads head_dim n_layers d_ff head_hidden1 head_hidden2"
        for name in positive.split():
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if not 0.0 <= float(self.dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.embedding == "conv1d" and self.embed_kernel % 2 == 0:
            raise ValueError("embed_kernel must be odd so token centres stay on symbol positions")
        if self.head_window < 1 or self.head_window % 2 == 0:
            raise ValueError("head_window must be a positive odd number (W = 2w + 1)")
        if self.pos_encoding == "sinusoidal" and self.d_model % 2:
            raise ValueError("sinusoidal positional encoding needs an even d_model")
        for name in ("norm_first", "attn_bias", "rel_pos_bias", "cls_token"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be bool")
        if self.cls_token != (self.head == "cls"):
            raise ValueError("a CLS token needs head=cls and head=cls needs cls_token=true")
        if self.head == "cls" and self.out != 1:
            raise ValueError("the CLS head recovers one position: out must be 1")
        if self.tokenizer == "own_pol" and self.polarization != "swap":
            raise ValueError("own_pol tokens carry one polarization: set polarization=swap")
        if self.tokenizer == "float32_bits":
            if self.polarization != "swap":
                raise ValueError("float32_bits tokens use one polarization: set polarization=swap")
            if self.embedding != "none" or self.d_model != 32:
                raise ValueError(
                    "float32_bits tokens enter without embedding: embedding=none, d_model=32"
                )
            if self.head != "flatten":
                raise ValueError("float32_bits tokens are scalars, not positions: use head=flatten")
            if self.cls_token:
                raise ValueError("float32_bits tokens use the flatten head, not a CLS token")
        elif self.embedding == "none" and self.d_model != self.token_features:
            raise ValueError(
                f"embedding=none feeds the {self.token_features} real features directly: "
                f"d_model must be {self.token_features}"
            )

    @property
    def length(self) -> int:
        return self.left + self.out + self.right

    @property
    def token_features(self) -> int:
        return {"symbols": 4, "own_pol": 2, "float32_bits": 32}[self.tokenizer]
