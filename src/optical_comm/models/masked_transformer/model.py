"""Masked Transformer: dense softmax attention restricted by the Hamgini block mask."""

from __future__ import annotations

from torch import Tensor

from optical_comm.models.components.attention.base import SelfAttention
from optical_comm.models.components.attention.masked import (
    MaskedSoftmaxAttention,
    hamgini_block_mask,
)
from optical_comm.models.components.backbone import EncoderEqualizer
from optical_comm.models.masked_transformer.config import MaskedTransformerConfig
from optical_comm.models.registry import register_model


@register_model("masked_transformer", MaskedTransformerConfig)
class MaskedTransformerEqualizer(EncoderEqualizer[MaskedTransformerConfig]):
    """``mask=False`` is the same architecture as ``transformer`` (mask on/off ablation)."""

    _block_mask: Tensor | None = None

    def block_mask(self) -> Tensor:
        """Bool ``[N, N]`` union mask (Algorithm 2) shared by every layer."""
        if self._block_mask is None:
            cfg = self.config
            assert self.center0 is not None
            ell = self.n_tokens - cfg.out
            if ell % 2:
                raise ValueError(f"ell = N - b = {ell} must be even for the mask coordinates")
            self._block_mask = hamgini_block_mask(
                self.n_tokens,
                cfg.out,
                center0=self.center0,
                half_width=ell // 2,
                rho=float(cfg.mask_rho),
            )
        return self._block_mask

    def build_attention(self, layer: int) -> SelfAttention:
        cfg = self.config
        if not cfg.mask:
            return super().build_attention(layer)
        self.require_plain_attention_options("masked")
        return MaskedSoftmaxAttention(
            cfg.d_model,
            cfg.n_heads,
            cfg.head_dim,
            mask=self.block_mask(),
            dropout=cfg.dropout,
            bias=cfg.attn_bias,
        )

    def mask_density(self) -> float:
        return float(self.block_mask().float().mean()) if self.config.mask else 1.0

    def op_count_notes(self) -> list[str]:
        if not self.config.mask:
            return ["mask off: dense attention"]
        ell = self.n_tokens - self.config.out
        return [
            f"Hamgini block mask rho={self.config.mask_rho}, ell={ell}, "
            f"density={self.mask_density():.6f}; theoretical counts only unmasked score/value "
            "products (Eq. 6 x density), executed is the dense score matrix masked afterwards"
        ]
