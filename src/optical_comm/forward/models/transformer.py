"""Encoder-only span maps with the all-steps linear head of the BiLSTM.

Shi et al. Table VI fixes depth, width and FFN size. See the model YAML files
for the choices made when adapting the architecture to the common channel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import ClassVar

import torch
from torch import Tensor, nn

from optical_comm.forward.models.base import SpanContext, SpanSurrogate, WindowOps, linear_ops


@dataclass(frozen=True)
class TransformerConfig:
    fdd: bool = True
    half_window: int = 2
    layers: int = 3
    width: int = 80
    ffn: int = 320
    heads: int = 4
    norm_first: bool = False


def _sinusoidal(length: int, width: int) -> Tensor:
    positions = torch.arange(length)[:, None]
    frequencies = torch.exp(torch.arange(0, width, 2) * (-math.log(10000.0) / width))
    angles = positions * frequencies
    return torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)[:, :width]


def encoder_stack(c: TransformerConfig) -> nn.Sequential:
    # Independently initialized layers, two norms per layer, no final norm.
    return nn.Sequential(
        *(
            nn.TransformerEncoderLayer(
                c.width,
                c.heads,
                c.ffn,
                dropout=0.0,
                activation="relu",
                batch_first=True,
                norm_first=c.norm_first,
            )
            for _ in range(c.layers)
        )
    )


def encoder_ops(c: TransformerConfig, length: int) -> tuple[float, float]:
    d = c.width
    projections = 4 * linear_ops(length, d, d)  # Q, K, V, output
    attention = 2 * length**2 * d  # Q K^T and A V, summed over heads
    ffn = 2 * linear_ops(length, d, c.ffn)
    scores = c.heads * length**2
    # Each LayerNorm uses d squares, two means, d divisions and d affine products.
    norm = 2 * length * (3 * d + 2)
    per_layer = projections + attention + ffn + 2 * scores + norm
    nonlinear = scores + length * c.ffn + 2 * length  # exp, ReLU, sqrt
    return c.layers * per_layer, c.layers * nonlinear


class TransformerSpan(SpanSurrogate):
    name = "transformer"

    def __init__(self, config: TransformerConfig, sps: int) -> None:
        super().__init__(config, sps)
        c = config
        if min(c.layers, c.width, c.heads, c.ffn) < 1 or c.width % c.heads:
            raise ValueError("need positive dimensions and width divisible by heads")
        length = self.context().length
        self.embed = nn.Linear(self.features, c.width)
        self.register_buffer("position", _sinusoidal(length, c.width), persistent=False)
        self.encoder = encoder_stack(c)
        self.head = nn.Linear(length * c.width, self.features)

    def context(self) -> SpanContext:
        m = self.config.half_window
        return SpanContext(m, 1, m)

    def forward(self, x: Tensor) -> Tensor:
        h = self.encoder(self.embed(x) + self.position)
        return self.head(h.flatten(1)).unsqueeze(1)

    def op_count(self) -> WindowOps:
        c = self.config
        length, d = self.context().length, c.width
        embed_head = 2 * linear_ops(length, self.features, d)
        mults, nonlinear = encoder_ops(c, length)
        return WindowOps(
            embed_head + mults,
            nonlinear,
            self.n_params(),
            1,
            "Per attention score: scale and softmax division. Two affine LayerNorms per "
            "layer. Nonlinear: exp, ReLU, sqrt. Fixed positions precomputed.",
        )


@dataclass(frozen=True)
class OFDMTransformerConfig:
    fdd: bool = True
    half_window: int = 5
    width: int = 256
    ffn: int = 1024


class OFDMTransformerSpan(SpanSurrogate):
    """Single-carrier adaptation of Zhang's attention-free encoder."""

    name = "ofdm_transformer"

    def __init__(self, config: OFDMTransformerConfig, sps: int) -> None:
        super().__init__(config, sps)
        d = config.width
        if not config.fdd or min(d, config.ffn) < 1 or d % 8:
            raise ValueError("need FDD, positive dimensions and eight equal projection groups")
        # Eight independent projections of the entire window, packed into one matrix.
        self.project = nn.Linear(self.context().length * self.features, d)
        self.mix: nn.Module = nn.Linear(d, d)
        self.norm1 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, config.ffn), nn.ReLU(), nn.Linear(config.ffn, d))
        self.norm2 = nn.LayerNorm(d)
        self.head = nn.Linear(d, self.features)

    def context(self) -> SpanContext:
        m = self.config.half_window
        return SpanContext(m, 1, m)

    def forward(self, x: Tensor) -> Tensor:
        h = self.project(x.flatten(1))
        h = self.norm1(h + self.mix(h))
        return self.head(self.norm2(h + self.ffn(h))).unsqueeze(1)

    def op_count(self) -> WindowOps:
        d, f = self.config.width, self.features
        dense = d * (self.context().length * f + d + 2 * self.config.ffn + f)
        return WindowOps(
            dense + 2 * (3 * d + 2),
            self.config.ffn + 2,
            self.n_params(),
            1,
            "Eight linear groups, mixing, FFN, two affine LayerNorms and head. No attention.",
        )


class ScalarOFDMTransformerSpan(OFDMTransformerSpan):
    """Study 5's own encoder: X only, with two ``width x width`` projections instead of one.

    The reported multiplications fit the head block of an encoder without its attention: the
    projection of the eight heads, then the one that joins them. The adaptation above has one.
    """

    name = "ofdm_transformer_sp"
    polarizations: ClassVar[int] = 1

    def __init__(self, config: OFDMTransformerConfig, sps: int) -> None:
        super().__init__(config, sps)
        d = config.width
        self.mix = nn.Sequential(nn.Linear(d, d), nn.Linear(d, d))

    def loss(self, predicted: Tensor, target: Tensor) -> Tensor:
        """Relative squared error of the batch, Eq. (8) of the paper."""
        return (predicted - target).square().sum() / target.square().sum()

    def matrix_products(self) -> int:
        """Multiplications of one output position by the paper's rule: weight matrices only."""
        layers = (m for m in self.modules() if isinstance(m, nn.Linear))
        return sum(m.in_features * m.out_features for m in layers)

    def op_count(self) -> WindowOps:
        ops = super().op_count()
        return replace(ops, real_mults=ops.real_mults + self.config.width**2)
