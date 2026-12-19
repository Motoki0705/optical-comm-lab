"""Manakov split-step Fourier propagation and its inverse (for DBP), in PyTorch.

Model (Agrawal sign convention, both polarizations ``A = (A_x, A_y)``):

    dA/dz = -(alpha/2) A - (i beta2/2) d2A/dt2 + (beta3/6) d3A/dt3 + i (8/9) gamma |A|^2 A

with ``|A|^2 = |A_x|^2 + |A_y|^2``. The linear operator is applied exactly in the
frequency domain (``dsp.dispersion``); loss is part of it. The boundary is
periodic (FFT), so each frame is one period of a cyclic signal.

Every propagation is the operator sequence ``L(l_0) N(c_1) L(l_1) ... N(c_K) L(l_K)``:
``L(l)`` is linear propagation over the signed length ``l`` (negative inverts loss
and dispersion) and ``N(c)`` multiplies by ``exp(i c P)``, ``P`` the (optionally
low-pass filtered) total intensity. A step ``[z_a, z_a + h]`` whose nonlinear
operator sits at ``z_a + r h`` receives ``c = gamma_eff * exp(alpha r h) L_eff(h)``,
which equals the exact integral of the power over the step in the absence of
dispersion. The forward model uses symmetric steps (``r = 1/2``); the inverse
places the nonlinear operator at the power-weighted centroid of each step.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from optical_comm.dsp.dispersion import angular_frequency_grid, dispersion_phase
from optical_comm.simulation.config import MANAKOV_FACTOR, LinkQuantities, Precision

TORCH_DTYPES: dict[str, torch.dtype] = {
    "complex128": torch.complex128,
    "complex64": torch.complex64,
}
MAX_STEPS_PER_SPAN = 200_000


@dataclass(frozen=True)
class FiberSpan:
    """One fibre span in SI units."""

    length: float  # m
    alpha: float  # power attenuation [1/m]
    beta2: float  # s^2/m
    beta3: float  # s^3/m
    gamma: float  # Kerr coefficient [1/(W m)]; propagation uses (8/9) gamma

    @classmethod
    def from_channel(cls, channel: LinkQuantities) -> FiberSpan:
        return cls(channel.span_length, channel.alpha, channel.beta2, channel.beta3, channel.gamma)

    @property
    def gamma_manakov(self) -> float:
        return MANAKOV_FACTOR * self.gamma


def effective_length(h: float, alpha: float) -> float:
    """``L_eff(h) = (1 - exp(-alpha h)) / alpha`` [m]."""
    return h if alpha == 0 else -math.expm1(-alpha * h) / alpha


def nonlinear_weight(h: float, alpha: float, position: float) -> float:
    """Integral of ``exp(-alpha (z - z_n))`` over a step of length ``h``, ``z_n = r h``."""
    return math.exp(alpha * position * h) * effective_length(h, alpha)


def nonlinear_centroid(h: float, alpha: float) -> float:
    """Power-weighted centroid of a step as a fraction of ``h`` (1/2 without loss)."""
    x = alpha * h
    if abs(x) < 1e-3:
        return 0.5 - x / 12.0 + x**3 / 720.0
    return 1.0 / x - 1.0 / math.expm1(x)


def nonlinear_phase_steps(
    span: FiberSpan, power_w: float, max_phase_rad: float, max_step: float | None = None
) -> np.ndarray:
    """Step lengths [m] bounding the nonlinear phase of every step.

    Each step satisfies ``(8/9) gamma P(z_a) L_eff(h) <= max_phase_rad`` with the
    deterministic mean power ``P(z) = power_w exp(-alpha z)`` at the step start
    (``power_w`` is the mean launch power summed over polarizations and channels),
    and ``h <= max_step``. Without nonlinearity and cap, one step covers the span.
    """
    rate = span.gamma_manakov * power_w
    limit = math.inf if max_step is None else max_step
    steps: list[float] = []
    z = 0.0
    while z < span.length * (1.0 - 1e-12):
        local = rate * math.exp(-span.alpha * z)
        if local <= 0:
            h = math.inf
        elif span.alpha == 0:
            h = max_phase_rad / local
        else:
            argument = span.alpha * max_phase_rad / local
            h = -math.log1p(-argument) / span.alpha if argument < 1 else math.inf
        h = min(h, limit, span.length - z)
        steps.append(h)
        z += h
        if len(steps) > MAX_STEPS_PER_SPAN:
            raise ValueError("step rule requires more than MAX_STEPS_PER_SPAN steps")
    steps[-1] += span.length - sum(steps)
    return np.asarray(steps)


def equal_phase_steps(span: FiberSpan, n_steps: int) -> np.ndarray:
    """``n_steps`` step lengths with equal ``exp(-alpha z_a) L_eff(h)`` (equal nonlinear phase)."""
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")
    fraction = np.arange(n_steps + 1) / n_steps
    if span.alpha == 0:
        boundaries = fraction * span.length
    else:
        boundaries = -np.log1p(fraction * np.expm1(-span.alpha * span.length)) / span.alpha
    boundaries[-1] = span.length
    return np.diff(boundaries)


class ManakovPropagator:
    """Split-step propagation of ``[2, n]`` fields through one span type on a device."""

    def __init__(
        self,
        n_samples: int,
        sample_rate: float,
        span: FiberSpan,
        device: str | torch.device = "cuda",
        precision: Precision = "complex128",
    ) -> None:
        self.span = span
        self.n_samples = n_samples
        self.sample_rate = sample_rate
        self.device = torch.device(device)
        self.dtype = TORCH_DTYPES[precision]
        omega = angular_frequency_grid(n_samples, sample_rate)
        exponent = -0.5 * span.alpha + 1j * dispersion_phase(omega, span.beta2, span.beta3)
        self._exponent = torch.as_tensor(exponent, dtype=torch.complex128, device=self.device)
        self._cached: tuple[float, torch.Tensor] | None = None

    def to_tensor(self, field: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(field, device=self.device).to(self.dtype)

    def gaussian_intensity_filter(self, bandwidth_hz: float) -> torch.Tensor:
        """Gaussian low-pass for the intensity: ``|H(f)|^2 = 1/2`` at ``f = bandwidth_hz``."""
        freq = np.fft.rfftfreq(self.n_samples, d=1.0 / self.sample_rate)
        response = np.exp(-0.5 * math.log(2.0) * (freq / bandwidth_hz) ** 2)
        real_dtype = torch.float64 if self.dtype == torch.complex128 else torch.float32
        return torch.as_tensor(response, dtype=real_dtype, device=self.device)

    def _linear(self, field: torch.Tensor, length: float) -> torch.Tensor:
        if length == 0.0:
            return field
        if self._cached is None or self._cached[0] != length:
            self._cached = (length, torch.exp(self._exponent * length).to(self.dtype))
        return torch.fft.ifft(torch.fft.fft(field, dim=-1) * self._cached[1], dim=-1)

    def _nonlinear(
        self, field: torch.Tensor, coefficient: float, intensity_filter: torch.Tensor | None
    ) -> torch.Tensor:
        power = (field.real**2 + field.imag**2).sum(dim=0)
        if intensity_filter is not None:
            power = torch.fft.irfft(torch.fft.rfft(power) * intensity_filter, n=self.n_samples)
        phase = coefficient * power
        return field * torch.polar(torch.ones_like(phase), phase)

    def run(
        self,
        field: torch.Tensor,
        linear_lengths: Sequence[float],
        nl_coefficients: Sequence[float],
        intensity_filter: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply ``L(l_0) N(c_1) L(l_1) ... N(c_K) L(l_K)`` (``len(l) = len(c) + 1``)."""
        if len(linear_lengths) != len(nl_coefficients) + 1:
            raise ValueError("need exactly one more linear length than nonlinear coefficients")
        if field.shape != (2, self.n_samples) or field.dtype != self.dtype:
            raise ValueError(f"field must be {self.dtype} [2, {self.n_samples}]")
        field = self._linear(field, float(linear_lengths[0]))
        for coefficient, length in zip(nl_coefficients, linear_lengths[1:], strict=True):
            if coefficient != 0.0:
                field = self._nonlinear(field, float(coefficient), intensity_filter)
            field = self._linear(field, float(length))
        return field

    def forward(self, field: torch.Tensor, steps: np.ndarray) -> torch.Tensor:
        """Symmetric split-step propagation through the span (``sum(steps)`` = span length)."""
        steps = np.asarray(steps, dtype=np.float64)
        linear = np.concatenate(([steps[0] / 2], (steps[:-1] + steps[1:]) / 2, [steps[-1] / 2]))
        alpha, gamma = self.span.alpha, self.span.gamma_manakov
        coefficients = [gamma * nonlinear_weight(h, alpha, 0.5) for h in steps]
        return self.run(field, linear.tolist(), coefficients)

    def backward(
        self,
        field: torch.Tensor,
        steps: np.ndarray,
        xi: float = 1.0,
        intensity_filter: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Inverse propagation (loss, dispersion and ``xi``-scaled Kerr phase) of the span.

        ``steps`` are forward-ordered step lengths from the span input; the
        nonlinear operator of each step sits at its power-weighted centroid.
        """
        steps = np.asarray(steps, dtype=np.float64)[::-1]
        alpha, gamma = self.span.alpha, self.span.gamma_manakov
        position = np.array([nonlinear_centroid(h, alpha) for h in steps])
        linear = np.zeros(steps.size + 1)
        linear[:-1] -= (1.0 - position) * steps
        linear[1:] -= position * steps
        coefficients = [
            -xi * gamma * nonlinear_weight(h, alpha, r)
            for h, r in zip(steps, position, strict=True)
        ]
        return self.run(field, linear.tolist(), coefficients, intensity_filter)
