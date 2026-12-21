"""Whole-link window maps. Only the generator is needed at CGAN inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import Tensor, nn

from optical_comm.forward.models.base import Kind, SpanContext, SpanSurrogate, WindowOps
from optical_comm.forward.models.bilstm import BiLSTMConfig, BiLSTMSpan


@dataclass(frozen=True)
class DirectConfig(BiLSTMConfig):
    fdd: bool = False
    half_window: int = 123


class DirectBiLSTM(BiLSTMSpan):
    name = "direct_bilstm"
    kind: ClassVar[Kind] = "link"

    def __init__(self, config: DirectConfig, sps: int) -> None:
        if config.fdd:
            raise ValueError("direct BiLSTM requires pure data coordinates")
        super().__init__(config, sps)


@dataclass(frozen=True)
class CGANConfig:
    fdd: bool = False
    half_window: int = 100
    latent: int = 10
    width: int = 288
    discriminator_lr: float = 0.0005
    l1_weight: float = 1.0


def _network(inputs: int, outputs: int, width: int) -> nn.Sequential:
    modules: list[nn.Module] = []
    for _ in range(3):
        modules.extend([nn.Linear(inputs, width), nn.BatchNorm1d(width), nn.LeakyReLU(0.2)])
        inputs = width
    modules.append(nn.Linear(inputs, outputs))
    for layer in modules:
        if isinstance(layer, nn.Linear):
            nn.init.kaiming_normal_(layer.weight, a=0.2)
            nn.init.zeros_(layer.bias)
    return nn.Sequential(*modules)


class CGAN(SpanSurrogate):
    name = "cgan"
    kind: ClassVar[Kind] = "link"
    requires_power = True

    def __init__(self, config: CGANConfig, sps: int) -> None:
        super().__init__(config, sps)
        if config.fdd or config.latent < 1 or config.l1_weight <= 0:
            raise ValueError("CGAN needs direct coordinates, latent noise and L1")
        self.condition_size = self.context().length * self.features + 1
        self.generator = _network(self.condition_size + config.latent, self.features, config.width)

    def context(self) -> SpanContext:
        m = self.config.half_window
        return SpanContext(m, 1, m)

    def discriminator(self) -> nn.Sequential:
        """Fresh training-only network, with one logit per conditional example."""
        return _network(self.condition_size + self.features, 1, self.config.width)

    def condition(self, x: Tensor) -> Tensor:
        if x.shape[-1] != self.features + 1:
            raise ValueError("CGAN needs the nominal power in mW")
        return torch.cat((x[..., :-1].flatten(1), x[:, 0, -1:]), dim=1)

    def forward(self, x: Tensor, z: Tensor | None = None) -> Tensor:
        if z is None:
            z = torch.randn(len(x), self.config.latent, device=x.device)
        return self.generator(torch.cat((self.condition(x), z), dim=1)).unsqueeze(1)

    def op_count(self) -> WindowOps:
        h = self.config.width
        dense = h * (self.condition_size + self.config.latent + 2 * h + self.features)
        # Inference BN is affine (one product), LeakyReLU counts one slope product.
        return WindowOps(
            dense + 6 * h,
            3 * h,
            self.n_params(),
            1,
            "Generator only. Affine BN and LeakyReLU each cost one product.",
        )
