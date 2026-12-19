"""One encoder layer with pluggable attention and feed-forward blocks."""

from __future__ import annotations

from torch import Tensor, nn

from optical_comm.models.components.attention.base import SelfAttention
from optical_comm.models.components.feedforward import FeedForwardBlock
from optical_comm.models.components.ops import OpTally


class EncoderLayer(nn.Module):
    """Post-LN ``LN(x + Drop(Att(x)))``, ``LN(y + Drop(FFN(y)))`` or the Pre-LN variant."""

    def __init__(
        self,
        attention: SelfAttention,
        ffn: FeedForwardBlock,
        d_model: int,
        *,
        norm_first: bool,
        dropout: float,
    ) -> None:
        super().__init__()
        self.attention = attention
        self.ffn = ffn
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)
        self.norm_first = norm_first
        self.d_model = d_model

    def forward(self, x: Tensor) -> Tensor:
        if self.norm_first:
            x = x + self.drop1(self.attention(self.norm1(x)))
            return x + self.drop2(self.ffn(self.norm2(x)))
        x = self.norm1(x + self.drop1(self.attention(x)))
        return self.norm2(x + self.drop2(self.ffn(x)))

    def count(self, tally: OpTally, n_tokens: int) -> None:
        self.attention.count(tally, n_tokens)
        self.ffn.count(tally, n_tokens)
        for _ in range(2):
            tally.layer_norm("layer_norm", n_tokens, self.d_model)
            tally.elementwise("residual", n_tokens * self.d_model)
