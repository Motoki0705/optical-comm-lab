"""Self-attention variants sharing the projections of ``attention.base``."""

from optical_comm.models.components.attention.base import SelfAttention
from optical_comm.models.components.attention.favor import FavorAttention
from optical_comm.models.components.attention.gqa import GroupedQueryAttention
from optical_comm.models.components.attention.masked import (
    MaskedSoftmaxAttention,
    hamgini_block_mask,
    hamgini_individual_mask,
)
from optical_comm.models.components.attention.segment import (
    SegmentCorrelationAttention,
    segment_scales,
)
from optical_comm.models.components.attention.softmax import SoftmaxAttention

__all__ = [
    "FavorAttention",
    "GroupedQueryAttention",
    "MaskedSoftmaxAttention",
    "SegmentCorrelationAttention",
    "SelfAttention",
    "SoftmaxAttention",
    "hamgini_block_mask",
    "hamgini_individual_mask",
    "segment_scales",
]
