"""Unstacked DeepONet with one branch per window and a shared time basis."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from optical_comm.forward.models.base import SpanContext, SpanSurrogate, WindowOps, linear_ops


@dataclass(frozen=True)
class DeepONetConfig:
    fdd: bool = False
    half_window: int = 6
    trunk_width: int = 256
    layers: int = 5


def _mlp(inputs: int, hidden: list[int], outputs: int) -> nn.Sequential:
    layers: list[nn.Module] = []
    for width in hidden:
        layers.extend((nn.Linear(inputs, width), nn.GELU()))
        inputs = width
    return nn.Sequential(*layers, nn.Linear(inputs, outputs))


class BasisSpan(SpanSurrogate):
    """Shared time basis for each of the four real field components."""

    trunk: nn.Sequential
    queries: Tensor

    def coefficients(self, x: Tensor) -> Tensor:
        raise NotImplementedError

    def _combine(self, x: Tensor, basis: Tensor) -> Tensor:
        samples = self.coefficients(x) @ basis.T
        return samples.transpose(1, 2).reshape(len(x), self.context().out, self.features)

    def forward(self, x: Tensor) -> Tensor:
        return self._combine(x, self.trunk(self.queries))

    def inference_map(self, n_symbols: int) -> Callable[[Tensor], Tensor]:
        # All windows ask for the same local times at the end of an 80 km span.
        basis = self.trunk(self.queries)
        return lambda x: self._combine(x, basis)


class DeepONetSpan(BasisSpan):
    name = "deeponet"

    def __init__(self, config: DeepONetConfig, sps: int) -> None:
        super().__init__(config, sps)
        if min(config.layers, config.trunk_width, sps) < 1:
            raise ValueError("need positive depth, trunk width and sps")
        inputs = self.context().length * self.features
        # Shi Table VI lists five widths, each half the previous dimension.
        # Preserve at least the output dimension in the single-channel port.
        widths = [max(self.features, inputs >> i) for i in range(1, config.layers + 1)]
        self.branch = _mlp(inputs, widths, self.features)
        self.trunk = _mlp(2, [config.trunk_width] * config.layers, sps)
        time = torch.arange(sps) / sps
        self.register_buffer("queries", torch.stack((time, torch.ones_like(time)), dim=1))

    def context(self) -> SpanContext:
        return SpanContext(self.config.half_window, 1, self.config.half_window)

    def coefficients(self, x: Tensor) -> Tensor:
        return self.branch(x.flatten(1)).reshape(len(x), 4, self.sps)

    def op_count(self) -> WindowOps:
        dense = sum(
            linear_ops(1, layer.in_features, layer.out_features)
            for layer in self.branch
            if isinstance(layer, nn.Linear)
        )
        gelu = sum(layer.out_features for layer in self.branch[:-1] if isinstance(layer, nn.Linear))
        return WindowOps(
            dense + linear_ops(4, self.sps, self.sps),
            gelu,
            self.n_params(),
            1,
            "Branch and four sets of time-basis products. Trunk precomputed before timing.",
        )
