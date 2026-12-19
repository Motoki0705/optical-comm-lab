"""The common receiver DSP shared by every method.

``common_dsp`` = frequency-domain CDC of the dispersion remaining after any
transmitter pre-compensation, followed by ``recover_symbols``. DBP replaces the
CDC by back-propagation and then calls the same ``recover_symbols``:
RRC matched filter -> decimation to 1 sample/symbol -> delay synchronisation ->
one constant phase per frame and polarization (fourth power, pi/2 ambiguity from
the reference, blind decision-directed refinement) -> blind amplitude
normalization (decision-aided M2M4).

Label use: the transmitted symbols are used only for the delay search and for
resolving the pi/2 ambiguity of the blind phase estimate; both are recorded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from optical_comm.dsp.dispersion import compensate_dispersion
from optical_comm.dsp.filtering import apply_frequency_response, rrc_frequency_response
from optical_comm.dsp.normalization import decision_aided_m2m4
from optical_comm.dsp.phase import (
    decision_directed_phase,
    fourth_power_phase,
    resolve_quadrant,
)
from optical_comm.dsp.synchronization import align, estimate_delay
from optical_comm.simulation.config import ChannelConfig

LABEL_USE = {
    "delay_synchronisation": True,
    "phase_ambiguity_resolution": True,
    "phase_estimate": False,
    "amplitude_normalization": False,
}


@dataclass(frozen=True)
class DspOutput:
    """Recovered symbols ``complex128 [2, N]`` and per-polarization DSP estimates."""

    symbols: np.ndarray
    delay_symbols: tuple[int, ...]
    phase_blind_rad: tuple[float, ...]
    quadrant: tuple[int, ...]
    phase_refinement_rad: tuple[float, ...]
    signal_power: tuple[float, ...]
    noise_power: tuple[float, ...]
    normalization_valid: tuple[bool, ...]

    @property
    def phase_rad(self) -> tuple[float, ...]:
        """Total removed phase ``blind + quadrant * pi/2 + refinement`` per polarization."""
        parts = zip(self.phase_blind_rad, self.quadrant, self.phase_refinement_rad, strict=True)
        return tuple(p + q * np.pi / 2 + r for p, q, r in parts)

    def to_meta(self) -> dict[str, Any]:
        snr = [
            float(10 * np.log10(s / n)) if n > 0 else None
            for s, n in zip(self.signal_power, self.noise_power, strict=True)
        ]
        return {
            "delay_symbols": list(self.delay_symbols),
            "phase_blind_rad": list(self.phase_blind_rad),
            "phase_quadrant": list(self.quadrant),
            "phase_refinement_rad": list(self.phase_refinement_rad),
            "phase_rad": list(self.phase_rad),
            "normalization_signal_power": list(self.signal_power),
            "normalization_noise_power": list(self.noise_power),
            "normalization_valid": list(self.normalization_valid),
            "snr_m2m4_db": snr,
            "label_use": dict(LABEL_USE),
        }


def recover_symbols(
    waveform: np.ndarray, tx_symbols: np.ndarray, channel: ChannelConfig, sps: int | None = None
) -> DspOutput:
    """Matched filter, decimation, synchronisation, phase and amplitude normalization.

    ``waveform`` is a dispersion-compensated (or back-propagated) ``[2, N * sps]``
    field; ``sps`` defaults to ``channel.signal.sps_store``.
    """
    signal = channel.signal
    sps = signal.sps_store if sps is None else sps
    tx_symbols = np.asarray(tx_symbols, dtype=np.complex128)
    n_pol, n_symbols = tx_symbols.shape
    if waveform.shape != (n_pol, n_symbols * sps):
        raise ValueError(
            f"waveform shape {waveform.shape} does not match {n_pol} x {n_symbols} x {sps}"
        )
    response = rrc_frequency_response(n_symbols * sps, sps, signal.rolloff, signal.rrc_span_symbols)
    decimated = apply_frequency_response(np.asarray(waveform, dtype=np.complex128), response)[
        :, ::sps
    ]

    out = np.empty_like(decimated)
    order = signal.modulation_order
    delays, blind, quadrants, refinements, powers, noises, valid = [], [], [], [], [], [], []
    for pol in range(n_pol):
        delay = estimate_delay(decimated[pol], tx_symbols[pol])
        aligned = align(decimated[pol], delay)
        phase = fourth_power_phase(aligned)
        quadrant = resolve_quadrant(aligned, tx_symbols[pol], phase)
        rotated = aligned * np.exp(-1j * (phase + quadrant * np.pi / 2))
        refinement = decision_directed_phase(rotated, order)
        rotated = rotated * np.exp(-1j * refinement)
        estimate = decision_aided_m2m4(rotated, order)
        out[pol] = rotated / np.sqrt(estimate.signal_power)
        delays.append(delay)
        blind.append(phase)
        quadrants.append(quadrant)
        refinements.append(refinement)
        powers.append(estimate.signal_power)
        noises.append(estimate.noise_power)
        valid.append(estimate.valid)
    return DspOutput(
        symbols=out,
        delay_symbols=tuple(delays),
        phase_blind_rad=tuple(blind),
        quadrant=tuple(quadrants),
        phase_refinement_rad=tuple(refinements),
        signal_power=tuple(powers),
        noise_power=tuple(noises),
        normalization_valid=tuple(valid),
    )


def residual_dispersion_length(channel: ChannelConfig) -> float:
    """Fibre length [m] whose dispersion the receiver CDC removes."""
    return (1.0 - channel.signal.precompensation_fraction) * channel.link_length


def common_dsp(rx_predsp: np.ndarray, tx_symbols: np.ndarray, channel: ChannelConfig) -> DspOutput:
    """CDC of the remaining accumulated dispersion followed by :func:`recover_symbols`."""
    sample_rate = channel.signal.sps_store * channel.symbol_rate
    compensated = compensate_dispersion(
        np.asarray(rx_predsp, dtype=np.complex128),
        sample_rate,
        residual_dispersion_length(channel),
        channel.beta2,
        channel.beta3,
    )
    return recover_symbols(compensated, tx_symbols, channel)
