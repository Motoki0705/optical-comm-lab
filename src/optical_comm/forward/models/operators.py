"""Full-frame Fourier and Koopman operators for a single carrier."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from optical_comm.forward import complexity
from optical_comm.forward.models.base import (
    FieldConfig,
    FieldSpan,
    WindowOps,
    field_to_steps,
    linear_ops,
    steps_to_field,
)


@dataclass(frozen=True)
class FNOConfig(FieldConfig):
    layers: int = 4
    width: int = 16


@dataclass(frozen=True)
class KNOConfig(FNOConfig):
    width: int = 32


def _modes(symbols: int) -> int:
    # DC and positive bins through the RRC band edge (1 + 0.1) Rs / 2.
    return 1 + 11 * symbols // 20


class _Spectral(nn.Module):
    """Mix channels with a complex matrix per retained frequency.

    Both transforms are full complex FFTs. Real features imply a conjugate
    negative half so only the nonnegative bins need matrix products.
    """

    def __init__(self, symbols: int, width: int) -> None:
        super().__init__()
        self.symbols = symbols
        # Real pairs keep parameter counts, optimizer state and dtype conversions real.
        weights = torch.randn(_modes(symbols), width, width, 2) / math.sqrt(2 * width)
        self.weights = nn.Parameter(weights)

    def _mix(self, bins: Tensor, symbols: int) -> Tensor:
        """Multiply [frequency, batch, width] by the nearest learned matrices."""
        weights = torch.view_as_complex(self.weights)
        if symbols == self.symbols:
            return torch.bmm(bins, weights)
        # Matrix 0 also serves the bins next to DC on a longer frame. On the training crop it serves
        # DC alone, where the inverse FFT drops the imaginary part of a real signal's response.
        # That part is never trained, so only the real part may act.
        dc = weights[:1].real
        weights = torch.cat((torch.complex(dc, torch.zeros_like(dc)), weights[1:]))
        # The physical frequency is bin * Rs / symbols. Limit the temporary
        # expanded weights to 2048 matrices (16 MiB at width 32, complex64).
        # Only split the products: the FFT period is always the whole frame.
        freq = torch.arange(len(bins), device=bins.device)
        indices = (freq * self.symbols + symbols // 2) // symbols
        indices.clamp_max_(len(weights) - 1)
        return torch.cat(
            [
                torch.bmm(x, weights.index_select(0, index))
                for x, index in zip(bins.split(2048), indices.split(2048), strict=True)
            ]
        )

    def forward(self, x: Tensor, symbols: int) -> Tensor:
        modes = _modes(symbols)
        spectrum = torch.fft.fft(x.to(torch.view_as_complex(self.weights).dtype), dim=1)
        low = self._mix(spectrum[:, :modes].transpose(0, 1), symbols).transpose(0, 1)
        result = torch.zeros_like(spectrum)
        result[:, :modes] = low
        if modes > 1:
            result[:, 1 - modes :] = low[:, 1:].flip(1).conj()
        return torch.fft.ifft(result, dim=1).real


class _Operator(FieldSpan):
    """One real 4-vector per *sample* (2-vector for X only), keeping the physical time
    axis for the FFT."""

    def __init__(self, config: FNOConfig, sps: int) -> None:
        super().__init__(config, sps)
        if min(config.width, config.layers) < 1 or sps < 2:
            raise ValueError("need positive width and depth, and at least two samples/symbol")
        self.lift = nn.Linear(2 * self.polarizations, config.width)
        self.project = nn.Linear(config.width, 2 * self.polarizations)

    def evolve(self, h: Tensor, symbols: int) -> Tensor:
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        n = x.shape[-1]
        if n % self.sps:
            raise ValueError("field must contain whole symbols")
        samples = field_to_steps(x, 1).reshape(-1, n, 2 * self.polarizations)
        h = self.evolve(self.lift(samples.to(self.lift.weight.dtype)), n // self.sps)
        return steps_to_field(self.project(h), 1).reshape_as(x)

    def _count(self, symbols: int, local_maps: int, activations: int) -> WindowOps:
        n = symbols * self.sps
        modes, width, layers = _modes(symbols), self.config.width, self.config.layers
        ends = 2 * linear_ops(n, 2 * self.polarizations, width)
        dense = ends + local_maps * linear_ops(n, width, width)
        fft = 2 * width * complexity.fft_real_mults(n)
        spectral = complexity.COMPLEX_MULT * modes * width**2
        return WindowOps(
            dense + layers * (fft + spectral),
            activations * n * width,
            self.n_params(),
            symbols,
            f"{layers} pairs of {width} complex FFTs of length {n}, {modes} nonnegative "
            f"bins per layer (conjugate reflection). GELU counted separately.",
        )


class FNOSpan(_Operator):
    name = "fno"

    def __init__(self, config: FNOConfig, sps: int) -> None:
        super().__init__(config, sps)
        self.spectral = nn.ModuleList(
            _Spectral(self.context().length, config.width) for _ in range(config.layers)
        )
        self.local = nn.ModuleList(
            nn.Linear(config.width, config.width) for _ in range(config.layers)
        )

    def evolve(self, h: Tensor, symbols: int) -> Tensor:
        for kernel, linear in zip(self.spectral, self.local, strict=True):
            h = F.gelu(kernel(h, symbols) + linear(h))
        return h

    def _frame_ops(self, n_symbols: int) -> WindowOps:
        return self._count(n_symbols, self.config.layers, self.config.layers)


class ScalarFNOSpan(FNOSpan):
    """The same operator on a single polarization, with 2 real numbers per sample."""

    name = "fno_sp"
    polarizations = 1


class KNOSpan(_Operator):
    """Nonlinear lift, recurrent Koopman kernel, pointwise bypass and decoder."""

    name = "kno"

    def __init__(self, config: KNOConfig, sps: int) -> None:
        super().__init__(config, sps)
        self.koopman = _Spectral(self.context().length, config.width)
        self.bypass = nn.Linear(config.width, config.width)

    def evolve(self, h: Tensor, symbols: int) -> Tensor:
        encoded = F.gelu(h)
        state = encoded
        for _ in range(self.config.layers):
            state = F.gelu(state + self.koopman(state, symbols))
        return F.gelu(state + self.bypass(encoded))

    def _frame_ops(self, n_symbols: int) -> WindowOps:
        return self._count(n_symbols, 1, self.config.layers + 2)
