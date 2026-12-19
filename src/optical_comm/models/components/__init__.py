"""Building blocks shared by the Transformer-family equalizers (not a model package)."""

from optical_comm.models.components.backbone import EncoderEqualizer
from optical_comm.models.components.config import EncoderConfig
from optical_comm.models.components.ops import OpTally

__all__ = ["EncoderConfig", "EncoderEqualizer", "OpTally"]
