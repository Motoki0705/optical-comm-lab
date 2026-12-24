"""Physics-informed DeepONet for one lossy span (README §5 E), or for each span of a link."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, fields, replace
from typing import ClassVar

import torch
from torch import Tensor, nn
from torch.func import jvp

from optical_comm.forward.models.base import (
    SpanContext,
    SpanSurrogate,
    WindowOps,
    linear_ops,
)
from optical_comm.forward.models.deeponet import BasisSpan, _mlp
from optical_comm.forward.models.ssfm import _common
from optical_comm.simulation.fiber.ssfm import FiberSpan


@dataclass(frozen=True)
class PINOConfig:
    fdd: bool = False
    pad: int = 6
    width: int = 128
    layers: int = 3
    basis: int = 64
    points: int = 64
    refresh: int = 100
    physics: dict[str, float] = field(default_factory=_common)


def manakov_residual(
    field_at: Callable[[Tensor, Tensor], Tensor],
    z: Tensor,
    t: Tensor,
    physics: dict[str, float],
) -> Tensor:
    """Residual of A/s in span and symbol units, shape [..., points, 2] complex.

    Pointwise trunk queries are independent. All-ones tangents differentiate
    every point in parallel, keeping parameter gradients for both derivatives.
    """
    params = physics.copy()
    rate, scale = params.pop("symbol_rate"), params.pop("scale")
    span = FiberSpan(**params)
    if span.beta3 != 0:
        raise ValueError("PINO requires beta3 = 0")
    u, dz = jvp(lambda r: field_at(r, t), (z,), (torch.ones_like(z),))

    def dt(time: Tensor) -> Tensor:
        return jvp(lambda r: field_at(z, r), (time,), (torch.ones_like(time),))[1]

    _, dtt = jvp(dt, (t,), (torch.ones_like(t),))
    power = (u.real.square() + u.imag.square()).sum(-1, keepdim=True)
    return dz + span.length * (
        (span.alpha / 2) * u
        + (0.5j * span.beta2 * rate**2) * dtt
        - (1j * span.gamma_manakov * scale**2) * power * u
    )


class PINOSpan(BasisSpan):
    name = "pino"

    def __init__(self, config: PINOConfig, sps: int) -> None:
        super().__init__(config, sps)
        if (
            config.fdd
            or min(config.width, config.layers, config.basis, config.points, config.refresh, sps)
            < 1
        ):
            raise ValueError("PINO needs direct coordinates and positive dimensions and intervals")
        ctx = self.context()
        widths = [config.width] * config.layers
        self.branches = nn.ModuleList(
            _mlp(ctx.length * self.features, widths, self.polarizations * config.basis)
            for _ in range(2)
        )
        self.trunk = _mlp(2, widths, config.basis)
        self.attenuation = config.physics["alpha"] * config.physics["length"] / 2
        times = torch.arange(ctx.length * sps) / sps - ctx.length / 2
        self.register_buffer("boundary", torch.stack((torch.zeros_like(times), times), dim=1))
        central = times[ctx.left * sps : (ctx.left + ctx.out) * sps]
        self.register_buffer("queries", torch.stack((torch.ones_like(central), central), dim=1))

    def context(self) -> SpanContext:
        return SpanContext(self.config.pad, 8, self.config.pad)

    def coefficients(self, x: Tensor) -> Tensor:
        # Both I and Q branches see every polarization. Interleave XI, XQ, YI, YQ.
        pols = self.polarizations
        parts = [branch(x.flatten(1)).reshape(len(x), pols, -1) for branch in self.branches]
        return torch.stack(parts, dim=2).flatten(1, 2)

    def losses(self, x: Tensor, generator: torch.Generator) -> tuple[Tensor, Tensor]:
        coeff = self.coefficients(x)
        initial = coeff @ self.trunk(self.boundary).T
        samples = x.reshape(len(x), -1, 2 * self.polarizations)
        boundary = nn.functional.mse_loss(initial.transpose(1, 2), samples)

        def physical(z: Tensor, t: Tensor) -> Tensor:
            # Branch × trunk predicts the gain-compensated field. Undo the
            # local gain *inside* autodiff to use the lossy equation for A/s.
            basis = self.trunk(torch.stack((z, t), dim=1))
            basis = basis * torch.exp(-self.attenuation * z[:, None])
            parts = (coeff @ basis.T).transpose(1, 2)
            return torch.complex(parts[..., ::2], parts[..., 1::2])

        z, t = torch.rand(
            2, self.config.points, generator=generator, device=x.device, dtype=x.dtype
        )
        t = (t - 0.5) * self.context().length
        residual = manakov_residual(physical, z, t, self.config.physics)
        return torch.view_as_real(residual).square().mean(), boundary

    def op_count(self) -> WindowOps:
        dense = sum(
            linear_ops(1, layer.in_features, layer.out_features)
            for layer in self.branches.modules()
            if isinstance(layer, nn.Linear)
        )
        out = self.context().out
        return WindowOps(
            dense + linear_ops(2 * self.polarizations, self.config.basis, out * self.sps),
            2 * self.config.layers * self.config.width,
            self.n_params(),
            out,
            f"I/Q branches and {('two', 'four')[self.polarizations - 1]} basis products per "
            "sample. Trunk frozen at z=1.",
        )


class ScalarPINOSpan(PINOSpan):
    """With Y absent and 9/8 of the scalar gamma, the residual is the scalar NLSE."""

    name = "pino_sp"
    polarizations: ClassVar[int] = 1


@dataclass(frozen=True)
class LinkPINOConfig(PINOConfig):
    n_spans: int = 4
    launch_symbols: int = 808  # training signal per power, without any propagated reference


class ScalarPINOLink(SpanSurrogate):
    """One network for each span (Song 2022), trained in turn by ``forward.transfer_training``."""

    name = "pino_link"
    polarizations: ClassVar[int] = 1

    def __init__(self, config: LinkPINOConfig, sps: int) -> None:
        super().__init__(config, sps)
        if min(config.n_spans, config.launch_symbols) < 1:
            raise ValueError("PINO needs at least one span and one launch symbol")
        self.spans = nn.ModuleList(
            ScalarPINOSpan(self.span_config(), sps) for _ in range(config.n_spans)
        )

    def span_config(self) -> PINOConfig:
        return PINOConfig(**{f.name: getattr(self.config, f.name) for f in fields(PINOConfig)})

    def first(self) -> ScalarPINOSpan:
        network = self.spans[0]
        assert isinstance(network, ScalarPINOSpan)
        return network

    def context(self) -> SpanContext:
        return self.first().context()

    def span_rules(
        self, n_symbols: int, n_spans: int
    ) -> Callable[[int], Callable[[Tensor], Tensor]]:
        if n_spans != self.config.n_spans:
            raise ValueError(f"trained for {self.config.n_spans} spans, not {n_spans}")
        maps = [span.inference_map(n_symbols) for span in self.spans]
        return lambda index: maps[index]

    def inference_map(self, n_symbols: int) -> Callable[[Tensor], Tensor]:
        raise ValueError("the network depends on the span, use span_rules")

    def op_count(self) -> WindowOps:
        # The same work in every span. Parameters are those of the whole link.
        return replace(self.first().op_count(), params=self.n_params())
