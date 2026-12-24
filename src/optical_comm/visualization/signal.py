"""Waveform views: power inside the fibre, spectra along the link, receiver stages.

Fields come from :class:`ForwardLink` and the common DSP; this module only looks
at them between the operations.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from optical_comm.dsp.chain import recover_symbols, residual_dispersion_length
from optical_comm.dsp.dispersion import compensate_dispersion
from optical_comm.dsp.filtering import apply_frequency_response, resample, rrc_frequency_response
from optical_comm.forward.link import ForwardLink
from optical_comm.simulation.config import ChannelConfig

STAGES = ("frontend", "cdc", "matched", "output")


@dataclass(frozen=True)
class FibrePower:
    """Total power (both polarizations) at every SSFM step of the first spans."""

    distance_m: np.ndarray  # [Z]; an amplifier appears as two rows at one distance
    time_symbols: np.ndarray  # [T], shown window, relative to its start
    power_w: np.ndarray  # [Z, T]
    mean_w: np.ndarray  # [Z], over the whole frame
    high_w: np.ndarray  # [Z], exceeded 1 % of the time over the whole frame


def fibre_power(
    link: ForwardLink,
    seed: np.random.SeedSequence,
    spans: int,
    shown_symbols: int,
    samples_per_symbol: int = 16,
) -> FibrePower:
    """Follow one frame through ``spans`` spans, one reference SSFM step at a time.

    Single steps compose to the same operator sequence as the whole span.
    """
    if not 1 <= spans <= link.n_spans or not 1 <= shown_symbols <= link.n_symbols:
        raise ValueError(f"need 1..{link.n_spans} spans and at most {link.n_symbols} symbols")
    window = slice(0, shown_symbols * samples_per_symbol)
    distance, rows, mean, high = [], [], [], []

    def record(z: float, field: torch.Tensor) -> None:
        fine = resample(field.cpu().numpy(), link.n_symbols * samples_per_symbol)
        power = np.sum(np.abs(fine) ** 2, axis=0)
        distance.append(z)
        rows.append(power[window])
        mean.append(power.mean())
        high.append(np.quantile(power, 0.99))

    _, _, field = link.launch(seed)
    for span in range(spans):
        start = span * link.channel.span_length
        record(start, field)
        for step, z in zip(link.steps, np.cumsum(link.steps), strict=True):
            field = link.propagator.forward(field, np.array([step]))
            record(start + float(z), field)
        field = link.amplify(field, seed, span)
    return FibrePower(
        np.array(distance),
        np.arange(window.stop) / samples_per_symbol,
        np.array(rows),
        np.array(mean),
        np.array(high),
    )


@dataclass(frozen=True)
class Spectra:
    """Power spectral density summed over polarizations, averaged over frames."""

    frequency_hz: np.ndarray  # [B], bin centres
    psd: dict[int, np.ndarray]  # spans travelled (0 = launched) -> [B], W/Hz

    def power_outside(self, half_band_hz: float) -> dict[int, float]:
        """Power [W] of the bins with ``|f| > half_band_hz``."""
        outside = np.abs(self.frequency_hz) > half_band_hz
        width = self.frequency_hz[1] - self.frequency_hz[0]
        return {k: float(v[outside].sum() * width) for k, v in self.psd.items()}


def power_density(field: torch.Tensor, sample_rate: float, bins: int) -> np.ndarray:
    """Power spectral density [W/Hz] of one field, summed over polarizations."""
    spectrum = np.fft.fftshift(np.fft.fft(field.cpu().numpy(), axis=-1), axes=-1)
    density = np.sum(np.abs(spectrum) ** 2, axis=0) / (spectrum.shape[-1] * sample_rate)
    return density.reshape(bins, -1).mean(axis=1)


def bin_centres(link: ForwardLink, bins: int) -> np.ndarray:
    """Frequency [Hz] of every bin of :func:`power_density`."""
    if bins < 2 or link.n_samples % bins:
        raise ValueError(f"bins must divide the {link.n_samples} samples of a frame")
    # A bin averages the FFT frequencies from its lower edge up to one before its upper edge.
    width = link.sample_rate / bins
    return (np.arange(bins) - bins / 2 + 0.5) * width - link.sample_rate / link.n_samples / 2


def spectra_by_distance(
    link: ForwardLink, seeds: Sequence[np.random.SeedSequence], spans: Sequence[int], bins: int
) -> Spectra:
    """Spectra at the launch (0) and after the EDFA of each of ``spans`` spans."""
    wanted = set(spans)
    if not wanted or min(wanted) < 0 or max(wanted) > link.n_spans:
        raise ValueError(f"spans must lie in 0..{link.n_spans}, got {sorted(wanted)}")
    centres = bin_centres(link, bins)
    last = max(wanted)
    total = {k: np.zeros(bins) for k in sorted(wanted)}
    for seed in seeds:
        _, _, launched = link.launch(seed)

        def keep(index: int, field: torch.Tensor, _: torch.Tensor) -> None:
            if index in wanted:
                total[index] += power_density(field, link.sample_rate, bins)

        end = link.propagate(launched, seed, n_spans=last, on_span=keep)
        total[last] += power_density(end, link.sample_rate, bins)
    return Spectra(centres, {k: v / len(seeds) for k, v in total.items()})


def receiver_stages(
    rx_predsp: np.ndarray, tx_symbols: np.ndarray, channel: ChannelConfig
) -> dict[str, np.ndarray]:
    """Waveform ``[2, N * sps_store]`` after every stage of the common DSP.

    Symbol ``n`` is sample ``n * sps_store``. The estimates of delay, phase and
    amplitude are those of :func:`recover_symbols`; the delay is removed from
    every stage so that all of them line up with ``tx_symbols``.
    """
    sps = channel.signal.sps_store
    received = np.asarray(rx_predsp, dtype=np.complex128)
    compensated = compensate_dispersion(
        received,
        sps * channel.symbol_rate,
        residual_dispersion_length(channel),
        channel.beta2,
        channel.beta3,
    )
    estimate = recover_symbols(compensated, tx_symbols, channel)
    response = rrc_frequency_response(
        received.shape[-1], sps, channel.signal.rolloff, channel.signal.rrc_span_symbols
    )
    matched = apply_frequency_response(compensated, response)
    scale = np.exp(-1j * np.array(estimate.phase_rad)) / np.sqrt(estimate.signal_power)
    stages = (received, compensated, matched, matched * scale[:, None])
    return {
        name: np.stack(
            [np.roll(w, -d * sps) for w, d in zip(wave, estimate.delay_symbols, strict=True)]
        )
        for name, wave in zip(STAGES, stages, strict=True)
    }


def matched_snr_db(received: np.ndarray, sent: np.ndarray) -> float:
    """SNR after removing the best complex gain per polarization ``[2, n]``.

    It does not depend on the phase or scale of ``received``, so it can be
    compared between stages before and after phase and amplitude recovery.
    """
    gain = np.sum(received * np.conj(sent), axis=-1) / np.sum(np.abs(sent) ** 2, axis=-1)
    scaled = received / gain[:, None]
    return float(10 * np.log10(np.sum(np.abs(sent) ** 2) / np.sum(np.abs(scaled - sent) ** 2)))
