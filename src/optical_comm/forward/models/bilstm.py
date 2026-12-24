"""BiLSTM span surrogates: window BiLSTM (pure or FDD) and Seq2Seq-FDD.

* ``bilstm`` (Yang et al. 2022, FDD-BiLSTM, Fig. 1(d); Shi et al. 2026, Table VI):
  stacked BiLSTM over ``2m + 1`` symbol steps, the outputs of **all** steps are
  concatenated and one linear layer without activation gives the centre symbol.
  ``fdd = True`` is FDD-BiLSTM; ``fdd = False`` the non-decoupled (distributed)
  BiLSTM of the comparison paper.
* ``seq2seq`` (Shi et al. 2025, OL 50, 2286): stacked BiLSTM over ``m + k + m``
  steps; a per-step linear head returns the ``k`` central symbols at once. The
  block length ``k`` can change between training stages (weights do not depend
  on it): the transfer schedule is set by the training configuration.
* ``staged_seq2seq`` (same paper, original windows): the two training stages and
  inference each have their own margins and block length.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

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
class BiLSTMConfig:
    fdd: bool = True
    half_window: int = 2  # m: window 2m + 1 symbols
    hidden: int = 80
    layers: int = 3


class BiLSTMSpan(SpanSurrogate):
    name = "bilstm"

    def __init__(self, config: BiLSTMConfig, sps: int) -> None:
        super().__init__(config, sps)
        self.lstm = nn.LSTM(
            self.features, config.hidden, config.layers, batch_first=True, bidirectional=True
        )
        self.head = nn.Linear((2 * config.half_window + 1) * 2 * config.hidden, self.features)

    def context(self) -> SpanContext:
        m = self.config.half_window
        return SpanContext(m, 1, m)

    def forward(self, x: Tensor) -> Tensor:
        h, _ = self.lstm(x)
        return self.head(h.flatten(1)).unsqueeze(1)

    def op_count(self) -> WindowOps:
        c = self.config
        length = 2 * c.half_window + 1
        mults, evals = lstm_ops(length, self.features, c.hidden, c.layers, True)
        mults += linear_ops(1, length * 2 * c.hidden, self.features)
        return WindowOps(mults, evals, self.n_params(), 1, "cuDNN LSTM; biases are additions")


@dataclass(frozen=True)
class Seq2SeqConfig:
    fdd: bool = True
    pad: int = 2  # m on each side of the output block
    block: int = 512  # k output symbols per window (inference and final training stage)
    hidden: int = 80
    layers: int = 3


class Seq2SeqSpan(SpanSurrogate):
    name = "seq2seq"
    code_width = 0

    def __init__(self, config: Seq2SeqConfig, sps: int) -> None:
        super().__init__(config, sps)
        self.lstm = nn.LSTM(
            self.features + self.code_width,
            config.hidden,
            config.layers,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Linear(2 * config.hidden, self.features)
        self.block = config.block

    def set_block(self, block: int) -> None:
        """Change the training block length. Evaluation always uses config.block."""
        if block < 1:
            raise ValueError("block must be >= 1")
        self.block = block

    def start_stage(self, transfer: bool, initial_block: int) -> None:
        """Set the training window of stage 1 or 2. Here both use the inference margins."""
        self.set_block(self.config.block if transfer else initial_block)

    def context(self) -> SpanContext:
        out = self.block if self.training else self.config.block
        return SpanContext(self.config.pad, out, self.config.pad)

    def forward(self, x: Tensor) -> Tensor:
        h, _ = self.lstm(x)
        pad = self.context().left
        return self.head(h[:, pad : h.shape[1] - pad])

    def op_count(self) -> WindowOps:
        c = self.config
        ctx = self.context()
        mults, evals = lstm_ops(ctx.length, self.lstm.input_size, c.hidden, c.layers, True)
        mults += linear_ops(ctx.out, 2 * c.hidden, self.features)
        return WindowOps(mults, evals, self.n_params(), ctx.out, "block output")


@dataclass(frozen=True)
class StagedSeq2SeqConfig(Seq2SeqConfig):
    """``pad`` and ``block`` describe inference and validation only. Stage 1 is
    ``initial_pad`` around the training config's ``initial_block``."""

    initial_pad: int = 20
    transfer_block: int = 600
    transfer_pad: int = 20


class StagedSeq2SeqSpan(Seq2SeqSpan):
    name = "staged_seq2seq"

    def __init__(self, config: StagedSeq2SeqConfig, sps: int) -> None:
        super().__init__(config, sps)
        if min(config.pad, config.initial_pad, config.transfer_pad) < 0:
            raise ValueError("margins must be non-negative")
        self.start_stage(True, config.transfer_block)

    def start_stage(self, transfer: bool, initial_block: int) -> None:
        c = self.config
        self.margin = c.transfer_pad if transfer else c.initial_pad
        self.set_block(c.transfer_block if transfer else initial_block)

    def context(self) -> SpanContext:
        if not self.training:
            return super().context()
        return SpanContext(self.margin, self.block, self.margin)


class ParamSeq2SeqSpan(Seq2SeqSpan):
    """Encode the nominal launch power once per block, including its two margins."""

    name = "param_seq2seq"
    requires_power = True
    code_width = 4

    def __init__(self, config: Seq2SeqConfig, sps: int) -> None:
        super().__init__(config, sps)
        if not config.fdd:
            raise ValueError("param_seq2seq requires FDD")
        self.encode = nn.Linear(1, self.code_width)

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-1] != self.features + 1:
            raise ValueError("expected waveform features and nominal launch power in mW")
        code = self.encode(x[:, 0, -1:]).unsqueeze(1)
        return super().forward(torch.cat((x[..., :-1], code.expand(-1, x.shape[1], -1)), dim=-1))

    def op_count(self) -> WindowOps:
        ops = super().op_count()
        return replace(
            ops,
            real_mults=ops.real_mults + linear_ops(1, 1, self.code_width),
            notes="One power projection per block, broadcast to all BiLSTM inputs.",
        )
