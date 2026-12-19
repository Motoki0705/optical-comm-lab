"""Performer: the common backbone with bidirectional FAVOR+ attention."""

from __future__ import annotations

from optical_comm.models.components.attention.base import SelfAttention
from optical_comm.models.components.attention.favor import FavorAttention
from optical_comm.models.components.backbone import EncoderEqualizer
from optical_comm.models.performer.config import PerformerConfig
from optical_comm.models.registry import register_model


@register_model("performer", PerformerConfig)
class PerformerEqualizer(EncoderEqualizer[PerformerConfig]):
    """Random features are buffers: fixed in eval mode and saved with the weights."""

    def build_attention(self, layer: int) -> SelfAttention:
        cfg = self.config
        self.require_plain_attention_options("FAVOR+")
        return FavorAttention(
            cfg.d_model,
            cfg.n_heads,
            cfg.head_dim,
            n_features=cfg.n_features,
            redraw_interval=cfg.redraw_interval,
            orthogonal=cfg.orthogonal_features,
            stabilizer=float(cfg.feature_stabilizer),
            bias=cfg.attn_bias,
        )

    def op_count_notes(self) -> list[str]:
        cfg = self.config
        return [
            f"FAVOR+ m={cfg.n_features} per head (theoretical 4Nmd + 3Nm + 3Nd per head, "
            "linear in N), redraw every "
            f"{cfg.redraw_interval} training calls, no attention-weight dropout"
        ]
