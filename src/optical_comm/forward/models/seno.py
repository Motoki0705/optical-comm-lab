"""SENO adaptation: a shared local rule unrolled under a single span loss."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.utils.checkpoint import checkpoint

from optical_comm.forward.models.base import SpanContext, SpanSurrogate, WindowOps
from optical_comm.forward.models.transformer import TransformerConfig, encoder_ops, encoder_stack

_KERNELS = (3, 5, 7, 9)


@dataclass(frozen=True)
class SENOConfig(TransformerConfig):
    fdd: bool = False
    half_window: int = 6
    layers: int = 2
    width: int = 128
    ffn: int = 512
    head_width: int = 32
    steps: int = 1
    block: int = 512


class SENOSpan(SpanSurrogate):
    name = "seno"
    sample_tokens = False

    def __init__(self, config: SENOConfig, sps: int) -> None:
        super().__init__(config, sps)
        c = config
        if c.fdd or (not self.sample_tokens and c.half_window < max(_KERNELS) // 2):
            raise ValueError("SENO needs pure coordinates and a window covering all kernels")
        if min(c.steps, c.block, c.layers, c.width, c.heads, c.ffn, c.head_width) < 1:
            raise ValueError("SENO dimensions and step count must be positive")
        if c.width % len(_KERNELS) or c.width % c.heads:
            raise ValueError("width must be divisible by the branch and attention head counts")
        channels = 4 if self.sample_tokens else self.features
        self.branches = nn.ModuleList(
            nn.Conv1d(
                channels, c.width // len(_KERNELS), k, padding=k // 2 if self.sample_tokens else 0
            )
            for k in _KERNELS
        )
        self.encoder = encoder_stack(c)
        self.head = nn.Sequential(
            nn.Linear(c.width, c.head_width), nn.ReLU(), nn.Linear(c.head_width, channels)
        )

    def context(self) -> SpanContext:
        margin = self.config.steps * self.config.half_window
        return SpanContext(margin, self.config.block, margin)

    @property
    def tokens(self) -> int:
        return 2 * self.config.half_window + 2 - max(_KERNELS)

    def _step(self, x: Tensor) -> Tensor:
        # Align all valid convolutions on the same centres. Neighbouring
        # windows share CNN outputs, but attention stays local to each window.
        samples = x.transpose(1, 2)
        features = []
        for k, conv in zip(_KERNELS, self.branches, strict=True):
            trim = (max(_KERNELS) - k) // 2
            features.append(conv(samples[:, :, trim : samples.shape[2] - trim]))
        h = torch.cat(features, dim=1).relu()
        windows = h.unfold(2, self.tokens, 1).permute(0, 2, 3, 1)
        encoded = self.encoder(windows.flatten(0, 1))
        return self.head(encoded[:, self.tokens // 2]).reshape(len(x), -1, self.features)

    def forward(self, x: Tensor) -> Tensor:
        for _ in range(self.config.steps):
            if self.training and self.config.steps > 1 and torch.is_grad_enabled():
                x = checkpoint(self._step, x, use_reentrant=False)
            else:
                x = self._step(x)
        return x

    def op_count(self) -> WindowOps:
        c = self.config
        # To supply the next step's margin, earlier stages predict extra centres.
        centres = sum(c.block + 2 * i * c.half_window for i in range(c.steps))
        cnn_rows = centres + c.steps * (self.tokens - 1)
        cnn = cnn_rows * self.features * (c.width // len(_KERNELS)) * sum(_KERNELS)
        encoder, nonlinear = encoder_ops(c, self.tokens)
        head = c.head_width * (c.width + self.features)
        return WindowOps(
            cnn + centres * (encoder + head),
            cnn_rows * c.width + centres * (nonlinear + c.head_width),
            self.n_params(),
            c.block,
            "Shared valid CNNs, local attention and centre head, including intermediate margins.",
        )


@dataclass(frozen=True)
class SampleSENOConfig(SENOConfig):
    """Explicit checkpoint variant. Legacy SENOConfig stays byte-for-byte unchanged."""

    half_window: int = 3  # symbols on each side of the central four
    window_samples: int = 40
    output_samples: int = 16


class SampleSENOSpan(SENOSpan):
    """Table S1 backbone with sample tokens and one shared, checkpointed local map."""

    name = "seno_samples"
    sample_tokens = True

    def __init__(self, config: SampleSENOConfig, sps: int) -> None:
        if (
            sps != 4
            or config.half_window != 3
            or config.block % 4
            or (config.window_samples, config.output_samples) != (40, 16)
            or config.norm_first
        ):
            raise ValueError(
                "sample SENO needs 4 sps, 12+16+12 samples, post-norm and 4-symbol tiles"
            )
        super().__init__(config, sps)
        self.norm = nn.LayerNorm(config.width)

    def context(self) -> SpanContext:
        # The first window needs three symbols per side. Each additional
        # application requires one entire four-symbol output block per side.
        margin = self.config.half_window + (self.config.steps - 1) * 4
        return SpanContext(margin, self.config.block, margin)

    @property
    def tokens(self) -> int:
        return self.config.window_samples

    def _step(self, x: Tensor) -> Tensor:
        # field_to_steps already stores (Re X, Im X, Re Y, Im Y) in sample order.
        samples = x.reshape(len(x), -1, 4)
        windows = samples.unfold(1, self.tokens, self.config.output_samples).flatten(0, 1)
        h = torch.cat([conv(windows) for conv in self.branches], dim=1).relu()
        encoded = self.encoder(self.norm(h.transpose(1, 2)))
        y = self.head(encoded[:, 12:28]).reshape(len(x), -1, self.features)
        # Intermediate stages produced 16 samples per margin. Retain 12
        # so the next stride starts on the same global 16-sample grid.
        return y if y.shape[1] == self.config.block else y[:, 1:-1]

    def op_count(self) -> WindowOps:
        c = self.config
        windows = sum(c.block // 4 + 2 * i for i in range(c.steps))
        cnn = self.tokens * 4 * (c.width // len(_KERNELS)) * sum(_KERNELS)
        norm = self.tokens * (3 * c.width + 2)
        encoder, nonlinear = encoder_ops(c, self.tokens)
        head = c.output_samples * c.head_width * (c.width + 4)
        return WindowOps(
            windows * (cnn + norm + encoder + head),
            windows * (self.tokens * (c.width + 1) + nonlinear + c.output_samples * c.head_width),
            self.n_params(),
            c.block,
            "40 samples per zero-padded CNN and post-norm encoder window, "
            "extra LayerNorm before encoder, 16 central predictions including margin blocks.",
        )
