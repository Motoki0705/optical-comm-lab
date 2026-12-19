"""Configuration of NLEformer (Shi et al., Opt. Express 34(19), 35272, 2026)."""

from __future__ import annotations

from dataclasses import dataclass

from optical_comm.models.components.config import Activation, EncoderConfig


@dataclass(frozen=True)
class NLEformerConfig(EncoderConfig):
    """Common-track backbone with the paper's two switches (defaults: both on).

    The feed-forward block is always the gated FFN of Eqs. 11-14; its hidden
    size is ``M = d_ff`` (standard, paper ``M = 4D``) or ``M = effn_hidden``
    (EfficientFFN, paper ``M = 2D``). Attention uses ``n_heads`` query heads
    and ``n_kv_groups`` key/value heads with GQA, or ``n_heads`` key/value
    heads without it. The four conditions standard / GQA-only / EFFN-only /
    both differ only in ``use_gqa`` and ``use_efficient_ffn``.
    """

    d_ff: int = 256
    ffn_activation: Activation = "gelu"
    use_gqa: bool = True
    n_kv_groups: int = 2
    use_efficient_ffn: bool = True
    effn_hidden: int = 128

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.tokenizer == "float32_bits":
            raise ValueError("NLEformer tokens are symbol positions")
        if self.ffn_activation != "gelu":
            raise ValueError("the gated FFN uses GELU (Eq. 13): ffn_activation must be gelu")
        if self.use_gqa and not (1 <= self.n_kv_groups < self.n_heads):
            raise ValueError("use_gqa needs 1 <= n_kv_groups < n_heads")
        if self.use_gqa and self.n_heads % self.n_kv_groups:
            raise ValueError("n_heads must be a multiple of n_kv_groups")
        if self.use_efficient_ffn and not 1 <= self.effn_hidden < self.d_ff:
            raise ValueError("effn_hidden (EfficientFFN M) must be smaller than d_ff (standard M)")

    @property
    def ffn_hidden(self) -> int:
        """The gated FFN's ``M`` for this condition."""
        return self.effn_hidden if self.use_efficient_ffn else self.d_ff
