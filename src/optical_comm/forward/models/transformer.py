"""Encoder-only span maps with the all-steps linear head of the BiLSTM.

Shi et al. Table VI fixes depth, width and FFN size. See the model YAML files
for the choices made when adapting the architecture to the common channel.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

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
        # Independently initialized layers, two norms per layer, no final norm.
        self.encoder = nn.Sequential(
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
        projections = 4 * linear_ops(length, d, d)  # Q, K, V, output
        attention = 2 * length**2 * d  # Q K^T and A V, summed over heads
        ffn = 2 * linear_ops(length, d, c.ffn)
        scores = c.heads * length**2
        # Each LayerNorm uses d squares, two means, d divisions and d affine products.
        norm = 2 * length * (3 * d + 2)
        per_layer = projections + attention + ffn + 2 * scores + norm
        nonlinear = scores + length * c.ffn + 2 * length  # exp, ReLU, sqrt
        return WindowOps(
            embed_head + c.layers * per_layer,
            c.layers * nonlinear,
            self.n_params(),
            1,
            "Per attention score: scale and softmax division. Two affine LayerNorms per "
            "layer. Nonlinear: exp, ReLU, sqrt. Fixed positions precomputed.",
        )
