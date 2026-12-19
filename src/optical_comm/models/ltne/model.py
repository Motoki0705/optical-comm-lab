"""LTNE: encoder-only softmax self-attention over a local window, centre-token output."""

from __future__ import annotations

from optical_comm.models.components.backbone import EncoderEqualizer
from optical_comm.models.ltne.config import LTNEConfig
from optical_comm.models.registry import register_model


@register_model("ltne", LTNEConfig)
class LTNEEqualizer(EncoderEqualizer[LTNEConfig]):
    """Windows may contain ``pad_mode="zero"`` positions (OFDM band edges) as zero inputs."""

    def op_count_notes(self) -> list[str]:
        k = self.config.left
        return [f"window 2k+1={2 * k + 1} positions, centre output; zero-padded positions count"]
