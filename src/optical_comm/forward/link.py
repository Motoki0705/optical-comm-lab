"""Span-by-span forward propagation through the common testbed with a replaceable span model.

The reference chain of :func:`optical_comm.simulation.pipeline.simulate_frame` is

    transmit -> n_spans x (Manakov SSFM span -> EDFA gain -> + ASE) -> coherent front-end -> DSP

:class:`ForwardLink` rebuilds that loop from the same shared parts
(``transmit``, ``ManakovPropagator``, ``nonlinear_phase_steps``, ``ase_noise`` and
the ASE seed stream ``spawn_key + (1, amplifier, pol)``) so that the span
propagation can be replaced by a surrogate while the transmitter, every
amplifier, every ASE realization and the receiver stay those of the reference.
It does not reimplement any physics: with the precise span function it
reproduces ``simulate_frame`` (checked in ``tests/forward/test_link.py``).

Notation used throughout ``optical_comm.forward`` (``docs/forward/README.md``):

* ``x_k``: field at the input of span ``k`` (0-based), ``[2, n]`` in sqrt(W) at
  ``sps_sim``; ``x_0`` is the launched field.
* ``y_k``: field at the output of span ``k`` *before* its EDFA (no new ASE).
* ``x_{k+1} = sqrt(G) y_k + n_k`` with ``n_k`` the ASE of amplifier ``k``.

A span function maps ``(x_k, k) -> y_k``. It must not add noise.

Fields of a :class:`SinglePolarization` channel have the same shape with ``Y = 0``. Their
bits and symbols have one row. On an OFDM channel one symbol of the link is one DAC sample,
and the labels are those of the data subcarriers (``forward.ofdm``). The labels of an
intensity-modulated channel are its bits and intensities (``forward.intensity``).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch

from optical_comm.forward import intensity, ofdm
from optical_comm.forward.single_polarization import (
    SinglePolarization,
    intensity_levels,
    polarizations,
    scalar_launch,
)
from optical_comm.simulation.amplifier.edfa import ase_noise, ase_psd_per_polarization
from optical_comm.simulation.channels import AnyChannelConfig
from optical_comm.simulation.fiber.ssfm import FiberSpan, ManakovPropagator, nonlinear_phase_steps
from optical_comm.simulation.ofdm.config import OfdmChannelConfig
from optical_comm.simulation.pipeline import STREAM_ASE, stream_seed, transmit
from optical_comm.simulation.receiver.coherent import coherent_frontend, frontend_cutoff_hz

SpanFn = Callable[[torch.Tensor, int], torch.Tensor]
SpanHook = Callable[[int, torch.Tensor, torch.Tensor], None]


def total_launch_power_w(channel: AnyChannelConfig, launch_power_dbm: float) -> float:
    """Mean launch power summed over polarizations and WDM channels [W]."""
    return channel.signal.n_channels * 1e-3 * 10.0 ** (launch_power_dbm / 10.0)


def reference_steps(channel: AnyChannelConfig, launch_power_dbm: float) -> np.ndarray:
    """Step lengths [m] of the reference SSFM (the rule of ``simulate_frame``)."""
    span = FiberSpan.from_channel(channel)
    max_step = None if channel.ssfm.max_step_km is None else channel.ssfm.max_step_km * 1e3
    return nonlinear_phase_steps(
        span,
        total_launch_power_w(channel, launch_power_dbm),
        math.radians(channel.ssfm.max_nonlinear_phase_deg),
        max_step,
    )


@dataclass
class ForwardLink:
    """One channel, launch power and frame length on one device."""

    channel: AnyChannelConfig
    launch_power_dbm: float
    n_symbols: int  # DAC samples of an OFDM frame
    propagator: ManakovPropagator
    steps: np.ndarray  # reference step lengths [m] of one span
    gain: float  # EDFA power gain (= span loss)
    ase_psd: float  # W/Hz per polarization

    @classmethod
    def build(
        cls,
        channel: AnyChannelConfig,
        launch_power_dbm: float,
        n_symbols: int,
        device: str | torch.device = "cuda",
    ) -> ForwardLink:
        if not math.isfinite(launch_power_dbm):
            raise ValueError("launch_power_dbm must be finite")
        if n_symbols < 16:
            raise ValueError("n_symbols must be >= 16")
        if isinstance(channel, OfdmChannelConfig) and polarizations(channel) != 1:
            raise ValueError("forward OFDM links are implemented for a single polarization only")
        device = torch.device(device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available; pass device='cpu'")
        signal = channel.signal
        n_samples = n_symbols * signal.sps_sim
        span = FiberSpan.from_channel(channel)
        propagator = ManakovPropagator(
            n_samples, signal.sps_sim * channel.symbol_rate, span, device, channel.ssfm.precision
        )
        gain = channel.span_gain
        psd = ase_psd_per_polarization(
            channel.amplifier.noise_figure_db, gain, channel.carrier_frequency
        )
        steps = reference_steps(channel, launch_power_dbm)
        return cls(channel, float(launch_power_dbm), n_symbols, propagator, steps, gain, psd)

    # ------------------------------------------------------------------ geometry
    @property
    def device(self) -> torch.device:
        return self.propagator.device

    @property
    def n_spans(self) -> int:
        return self.channel.fiber.n_spans

    @property
    def polarizations(self) -> int:
        """Polarizations that carry a signal. Fields always have two rows."""
        return polarizations(self.channel)

    @property
    def n_samples(self) -> int:
        return self.propagator.n_samples

    @property
    def sample_rate(self) -> float:
        return self.propagator.sample_rate

    @property
    def amplitude_gain(self) -> float:
        return math.sqrt(self.gain)

    # ------------------------------------------------------------------ chain parts
    def launch(self, seed: np.random.SeedSequence) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
        """Bits, symbols and the launched field ``x_0`` (same as ``simulate_frame``)."""
        if levels := intensity_levels(self.channel):
            power = total_launch_power_w(self.channel, self.launch_power_dbm)
            sps = self.channel.signal.sps_sim
            bits, symbols, field_tx = intensity.transmit(levels, sps, power, self.n_symbols, seed)
            return bits, symbols, self.propagator.to_tensor(field_tx)
        args = (self.launch_power_dbm, self.n_symbols, seed)
        if isinstance(self.channel, OfdmChannelConfig):
            bits, symbols, field_tx = ofdm.transmit(self.channel, *args)
        else:
            bits, symbols, field_tx = transmit(self.channel, *args)
        if isinstance(self.channel, SinglePolarization):
            power = total_launch_power_w(self.channel, self.launch_power_dbm)
            bits, symbols, field_tx = scalar_launch(
                self.channel, (bits, symbols, field_tx), power, seed
            )
        return bits, symbols, self.propagator.to_tensor(field_tx)

    def ase(self, seed: np.random.SeedSequence, amplifier: int) -> torch.Tensor:
        """ASE ``n_k`` of amplifier ``k`` (0-based) on the device; zero when ASE is off."""
        if not self.channel.amplifier.ase:
            return torch.zeros((2, self.n_samples), dtype=self.propagator.dtype, device=self.device)
        generators = [
            np.random.default_rng(stream_seed(seed, STREAM_ASE, amplifier, pol))
            for pol in range(self.polarizations)
        ]
        noise = ase_noise(self.n_samples, self.sample_rate, self.ase_psd, generators)
        if self.polarizations == 1:
            noise = np.concatenate((noise, np.zeros_like(noise)))
        return self.propagator.to_tensor(noise)

    def reference_span(self, field: torch.Tensor, index: int) -> torch.Tensor:
        """Precise SSFM over one span (``index`` is unused: all spans are identical)."""
        del index
        return self.propagator.forward(field, self.steps)

    def amplify(
        self, y: torch.Tensor, seed: np.random.SeedSequence, amplifier: int
    ) -> torch.Tensor:
        """``x_{k+1} = sqrt(G) y_k + n_k`` (the order of operations of ``simulate_frame``)."""
        field = y * self.amplitude_gain
        if self.channel.amplifier.ase:
            field = field + self.ase(seed, amplifier)
        return field

    def propagate(
        self,
        field: torch.Tensor,
        seed: np.random.SeedSequence,
        span_fn: SpanFn | None = None,
        n_spans: int | None = None,
        first_span: int = 0,
        on_span: SpanHook | None = None,
    ) -> torch.Tensor:
        """Field after the EDFA (and ASE) of the last propagated span.

        ``span_fn`` defaults to the precise SSFM. ``on_span(k, x_k, y_k)`` sees the
        input and the pre-EDFA output of every span. ``first_span`` lets a chain
        start inside the link (the ASE indices stay those of the absolute spans).
        """
        span_fn = self.reference_span if span_fn is None else span_fn
        last = self.n_spans if n_spans is None else first_span + n_spans
        if not 0 <= first_span <= last <= self.n_spans:
            raise ValueError(f"span range [{first_span}, {last}) outside 0..{self.n_spans}")
        for index in range(first_span, last):
            y = span_fn(field, index)
            if y.shape != field.shape:
                raise ValueError(f"span function changed the field shape {field.shape}->{y.shape}")
            if on_span is not None:
                on_span(index, field, y)
            field = self.amplify(y, seed, index)
        return field

    def receive(self, field_rx: torch.Tensor | np.ndarray) -> np.ndarray:
        """Ideal coherent front-end: ``rx_predsp`` ``complex64 [2, N * sps_store]`` in sqrt(W)."""
        signal = self.channel.signal
        if isinstance(field_rx, torch.Tensor):
            field_rx = field_rx.cpu().numpy()
        cutoff = frontend_cutoff_hz(
            self.channel.symbol_rate,
            signal.sps_store,
            signal.n_channels,
            signal.channel_spacing_ghz * 1e9,
        )
        return coherent_frontend(
            np.asarray(field_rx, dtype=np.complex128),
            self.sample_rate,
            self.channel.symbol_rate,
            signal.sps_store,
            cutoff,
        ).astype(np.complex64)
