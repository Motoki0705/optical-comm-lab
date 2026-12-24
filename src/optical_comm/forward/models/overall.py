"""Whole-link window maps. Only the generator is needed at CGAN inference."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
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
    windows_per_pass: ClassVar[int] = 128  # gradients are accumulated over a longer batch

    def __init__(self, config: DirectConfig, sps: int) -> None:
        if config.fdd:
            raise ValueError("direct BiLSTM requires pure data coordinates")
        super().__init__(config, sps)


class ScalarDirectBiLSTM(DirectBiLSTM):
    """X only, for one short span. Its windows are short enough for one pass per batch."""

    name = "direct_bilstm_sp"
    polarizations: ClassVar[int] = 1
    windows_per_pass: ClassVar[int] = 4096


@dataclass(frozen=True)
class CGANConfig:
    fdd: bool = False
    half_window: int = 100
    latent: int = 10
    width: int = 288
    discriminator_lr: float = 0.0005
    l1_weight: float = 1.0


@dataclass(frozen=True)
class ScalarCGANConfig:
    """Hidden widths of Yang 2021, Fig. 6. Eq. (10) gives the reported counts with them."""

    fdd: bool = False
    half_window: int = 20
    latent: int = 10
    widths: Sequence[int] = (288, 256, 64)
    discriminator_widths: Sequence[int] = (256, 256, 64)
    discriminator_lr: float = 0.0005
    l1_weight: float = 1.0


def _network(inputs: int, outputs: int, widths: Sequence[int]) -> nn.Sequential:
    modules: list[nn.Module] = []
    for width in widths:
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

    def __init__(self, config: CGANConfig | ScalarCGANConfig, sps: int) -> None:
        super().__init__(config, sps)
        if config.fdd or config.latent < 1 or config.l1_weight <= 0:
            raise ValueError("CGAN needs direct coordinates, latent noise and L1")
        self.condition_size = self.context().length * self.features + 1
        self.generator = _network(
            self.condition_size + config.latent, self.features, self.hidden_widths()[0]
        )

    def hidden_widths(self) -> tuple[Sequence[int], Sequence[int]]:
        """Generator and discriminator."""
        return (self.config.width,) * 3, (self.config.width,) * 3

    def context(self) -> SpanContext:
        m = self.config.half_window
        return SpanContext(m, 1, m)

    def discriminator(self) -> nn.Sequential:
        """Fresh training-only network, with one logit per conditional example."""
        return _network(self.condition_size + self.features, 1, self.hidden_widths()[1])

    def condition(self, x: Tensor) -> Tensor:
        if x.shape[-1] != self.features + 1:
            raise ValueError("CGAN needs the nominal power in mW")
        return torch.cat((x[..., :-1].flatten(1), x[:, 0, -1:]), dim=1)

    def forward(self, x: Tensor, z: Tensor | None = None) -> Tensor:
        if z is None:
            z = torch.randn(len(x), self.config.latent, device=x.device)
        return self.generator(torch.cat((self.condition(x), z), dim=1)).unsqueeze(1)

    def op_count(self) -> WindowOps:
        hidden = self.hidden_widths()[0]
        sizes = (self.condition_size + self.config.latent, *hidden, self.features)
        dense = sum(a * b for a, b in pairwise(sizes))
        # Inference BN is affine (one product), LeakyReLU counts one slope product.
        return WindowOps(
            dense + 2 * sum(hidden),
            sum(hidden),
            self.n_params(),
            1,
            "Generator only. Affine BN and LeakyReLU each cost one product.",
        )


class ScalarCGAN(CGAN):
    """CGAN of one polarization with the paper's own layer widths."""

    name = "cgan_sp"
    polarizations: ClassVar[int] = 1

    def hidden_widths(self) -> tuple[Sequence[int], Sequence[int]]:
        return self.config.widths, self.config.discriminator_widths
