"""FDD Co-LSTM with independent left and right stacks and inference state reuse."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from optical_comm.forward.models.base import (
    SpanContext,
    SpanSurrogate,
    WindowOps,
    linear_ops,
    lstm_ops,
)


@dataclass(frozen=True)
class CoLSTMConfig:
    fdd: bool = True
    half_window: int = 2
    block: int = 512
    hidden: int = 80
    layers: int = 2


class CoLSTMSpan(SpanSurrogate):
    name = "co_lstm"

    def __init__(self, config: CoLSTMConfig, sps: int) -> None:
        super().__init__(config, sps)
        self.left = nn.LSTM(self.features, config.hidden, config.layers, batch_first=True)
        self.right = nn.LSTM(self.features, config.hidden, config.layers, batch_first=True)
        self.head = nn.Linear(2 * config.hidden, self.features)

    def context(self) -> SpanContext:
        m = self.config.half_window
        return SpanContext(m, 1 if self.training else self.config.block, m)

    def forward(self, x: Tensor) -> Tensor:
        # With B=1 both are final states. For B>1 a state already contains
        # the preceding symbols in its direction, all the way to the margin.
        m = self.config.half_window
        left, _ = self.left(x[:, : x.shape[1] - m])
        right, _ = self.right(x[:, m:].flip(1))
        return self.head(torch.cat((left[:, m:], right[:, m:].flip(1)), dim=-1))

    def op_count(self) -> WindowOps:
        ctx, c = self.context(), self.config
        mults, evals = lstm_ops(ctx.left + ctx.out, self.features, c.hidden, c.layers, False)
        head = linear_ops(ctx.out, 2 * c.hidden, self.features)
        return WindowOps(
            2 * mults + head,
            2 * evals,
            self.n_params(),
            ctx.out,
            f"Two independent unidirectional scans of {ctx.left + ctx.out} steps per block.",
        )
