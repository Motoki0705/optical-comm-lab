"""Split-step maps in loss-compensated coordinates, shared across spans unless noted.

With u(z) = exp(alpha*z/2) A(z) / s the linear step is dispersion alone.
Each equal-phase step has the same nonlinear coefficient in u, regardless
of its length. Use the simulator's step rule, effective length and phase.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from optical_comm.dsp.dispersion import angular_frequency_grid, dispersion_phase
from optical_comm.forward import complexity
from optical_comm.forward.models.base import FieldConfig, FieldSpan, WindowOps
from optical_comm.forward.models.operators import FNOConfig, FNOSpan
from optical_comm.simulation.config import ChannelConfig, load_channel_config
from optical_comm.simulation.fiber.ssfm import FiberSpan, effective_length, equal_phase_steps


def span_parameters(channel: ChannelConfig, scale: float) -> dict[str, float]:
    """Keep the physical constants with the checkpoint, independent of the channel YAML."""
    return dict(
        asdict(FiberSpan.from_channel(channel)), symbol_rate=channel.symbol_rate, scale=scale
    )


def _common() -> dict[str, float]:
    return span_parameters(load_channel_config("sc_dp16qam_32gbd_20x80km"), math.sqrt(0.007 / 6))


@dataclass(frozen=True)
class LearnedSSFMConfig(FieldConfig):
    steps: int = 1
    taps: int = 17
    physics: dict[str, float] = field(default_factory=_common)


@dataclass(frozen=True)
class LinkSSFMConfig(LearnedSSFMConfig):
    n_spans: int = 10
    shared: bool = False  # one set of coefficients for every span instead of one per span


@dataclass(frozen=True)
class SSFMFNOConfig(FNOConfig):
    fdd: bool = True
    physics: dict[str, float] = field(default_factory=_common)


class _SplitStep(nn.Module):
    """K symmetric steps, optionally followed by inverse dispersion for FDD."""

    training_phase: Tensor
    fractions: Tensor
    coefficients: Tensor

    def __init__(self, config: LearnedSSFMConfig | SSFMFNOConfig, sps: int) -> None:
        super().__init__()
        params = config.physics.copy()
        self.rate = sps * params.pop("symbol_rate")
        scale = params.pop("scale")
        self.span = span = FiberSpan(**params)
        self.fdd = config.fdd
        self.samples = (2 * config.pad + config.block) * sps
        self.register_buffer("training_phase", self._phase(self.samples), persistent=False)
        k = config.steps if isinstance(config, LearnedSSFMConfig) else 1
        fractions = torch.from_numpy(equal_phase_steps(span, k) / span.length)
        coefficient = span.gamma_manakov * effective_length(span.length, span.alpha) * scale**2 / k
        coefficients = torch.full((k,), coefficient, dtype=torch.float64)
        self.taps: nn.Parameter | None = None
        if isinstance(config, LearnedSSFMConfig):
            self.fractions = nn.Parameter(fractions)
            self.coefficients = nn.Parameter(coefficients)
            weights = torch.zeros(k, 1, 1, config.taps, dtype=torch.float64)
            weights[:, 0, 0, config.taps // 2] = 1
            self.taps = nn.Parameter(weights)
        else:
            self.register_buffer("fractions", fractions)
            self.register_buffer("coefficients", coefficients)

    def _phase(self, n: int) -> Tensor:
        omega = angular_frequency_grid(n, self.rate)
        phi = dispersion_phase(omega, self.span.beta2, self.span.beta3)
        return torch.from_numpy(phi * self.span.length)

    def transfers(self, n: int) -> Tensor:
        # Merge adjacent half steps. The hybrid's last half step and the
        # inverse FDD step combine into one negative half step.
        phase = self.training_phase if n == self.samples else self._phase(n).to(self.fractions)
        half = self.fractions * 0.5
        lengths = F.pad(half, (0, 1)) + F.pad(half, (1, 0))
        if self.fdd:
            lengths[-1] -= 1
        angles = lengths[:, None] * phase
        return torch.polar(torch.ones_like(angles), angles)

    def forward(self, x: Tensor, transfers: Tensor) -> Tensor:
        def linear(v: Tensor, transfer: Tensor) -> Tensor:
            return torch.fft.ifft(torch.fft.fft(v) * transfer)

        u = linear(x.to(transfers.dtype), transfers[0])
        for i, coefficient in enumerate(self.coefficients.unbind()):
            power = (u.real.square() + u.imag.square()).sum(dim=-2)
            if self.taps is not None:
                kernel = self.taps[i]
                m = kernel.shape[-1] // 2
                rows = power.reshape(-1, 1, power.shape[-1])
                padded = F.pad(rows, (m, m), mode="circular")
                power = F.conv1d(padded, kernel).reshape_as(power)
            phase = coefficient * power
            rotated = u * torch.polar(torch.ones_like(phase), phase).unsqueeze(-2)
            u = linear(rotated, transfers[i + 1])
        return u.to(x.dtype)


class LearnedSSFMSpan(FieldSpan):
    name = "learned_ssfm"
    input_dtype = torch.complex128

    def __init__(self, config: LearnedSSFMConfig, sps: int) -> None:
        super().__init__(config, sps)
        if config.fdd or config.taps < 1 or config.taps % 2 == 0:
            raise ValueError("Learned SSFM needs an odd positive tap count and fdd=False")
        self.ssfm = _SplitStep(config, sps)

    def forward(self, x: Tensor) -> Tensor:
        return self.ssfm(x, self.ssfm.transfers(x.shape[-1]))

    def inference_map(self, n_symbols: int) -> Callable[[Tensor], Tensor]:
        transfers = self.ssfm.transfers(n_symbols * self.sps)
        return lambda x: self.ssfm(x, transfers)

    def _frame_ops(self, n_symbols: int) -> WindowOps:
        n, k = n_symbols * self.sps, self.config.steps
        counts = complexity.ssfm_span_mults(n, k)
        return WindowOps(
            counts["linear"] + counts["kerr"] + k * n * self.config.taps,
            2 * k * n,
            self.n_params(),
            n_symbols,
            f"{k + 1} dual-pol linear steps (precomputed transfers), {k} Kerr steps "
            f"with {self.config.taps} real intensity taps each. One sin/cos pair per phase.",
        )


class LinkSSFMSpan(FieldSpan):
    """Learned SSFM rules of a fixed link, for training through every span at once."""

    name = "learned_ssfm_link"
    input_dtype = torch.complex128

    def __init__(self, config: LinkSSFMConfig, sps: int) -> None:
        super().__init__(config, sps)
        if config.n_spans < 1:
            raise ValueError("a link needs at least one span")
        rules = 1 if config.shared else config.n_spans
        self.rules = nn.ModuleList(LearnedSSFMSpan(config, sps) for _ in range(rules))

    def span_rules(
        self, n_symbols: int, n_spans: int
    ) -> Callable[[int], Callable[[Tensor], Tensor]]:
        if n_spans != self.config.n_spans:
            raise ValueError(f"trained for {self.config.n_spans} spans, not {n_spans}")
        maps = [rule.inference_map(n_symbols) for rule in self.rules]
        return lambda index: maps[0 if self.config.shared else index]

    def inference_map(self, n_symbols: int) -> Callable[[Tensor], Tensor]:
        raise ValueError("the rule depends on the span, use span_rules")

    def _frame_ops(self, n_symbols: int) -> WindowOps:
        # The same work in every span. Parameters are those of the whole link.
        return replace(self.rules[0].op_count(n_symbols), params=self.n_params())


class SSFMFNOSpan(FNOSpan):
    name = "ssfm_fno"
    input_dtype = torch.complex128

    def __init__(self, config: SSFMFNOConfig, sps: int) -> None:
        super().__init__(config, sps)
        if not config.fdd:
            raise ValueError("SSFM+FNO requires FDD coordinates")
        self.ssfm = _SplitStep(config, sps)
        # The untrained residual is zero, so this starts at the coarse solution.
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def _correct(self, x: Tensor, transfers: Tensor) -> Tensor:
        coarse = self.ssfm(x, transfers)
        return coarse + super().forward(coarse)

    def forward(self, x: Tensor) -> Tensor:
        return self._correct(x, self.ssfm.transfers(x.shape[-1]))

    def inference_map(self, n_symbols: int) -> Callable[[Tensor], Tensor]:
        transfers = self.ssfm.transfers(n_symbols * self.sps)
        return lambda x: self._correct(x, transfers)

    def _frame_ops(self, n_symbols: int) -> WindowOps:
        fno = super()._frame_ops(n_symbols)
        n = fno.out * self.sps
        counts = complexity.ssfm_span_mults(n, 1)
        return WindowOps(
            fno.real_mults + counts["linear"] + counts["kerr"],
            fno.nonlinear_evals + 2 * n,
            fno.params,
            fno.out,
            fno.notes + " Fixed Kerr step (sin/cos), two linear steps incl. fused inverse "
            "dispersion. The wrapper adds the forward FDD step.",
        )
