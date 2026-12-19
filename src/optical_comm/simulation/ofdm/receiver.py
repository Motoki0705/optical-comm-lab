"""PDM CO-OFDM receiver DSP (no labels: only the known training and pilot symbols).

``ofdm_dsp`` = frequency-domain CDC of the whole frame at the stored rate, then
``ofdm_recover``:

1. ideal decimation to the DAC rate (keep the central ``sample_rate`` band);
2. timing: circular cross-correlation with the known training waveform, summed
   over the four receive/transmit polarization pairs (``sum |c_pq(d)|^2``); the
   integer delay with the largest metric is undone (it is 0 in this testbed);
3. CP removal and FFT of every OFDM symbol;
4. 2x2 channel per used subcarrier from the training pairs, averaged over the
   pairs and over ``2 m + 1`` neighbouring used subcarriers (truncated at the band
   edges; ``m = estimate_half_width``), then zero-forcing ``H^-1 Y``;
5. one common phase per data OFDM symbol, ``arg sum_{p, pilots} Z conj(P)`` over
   both polarizations' pilots, removed from all subcarriers of that symbol;
6. the data subcarriers ``[2, S, K]`` in ascending frequency.

DBP replaces step 0 (CDC) and then calls the same ``ofdm_recover``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from optical_comm.dsp.dispersion import compensate_dispersion
from optical_comm.dsp.filtering import resample
from optical_comm.simulation.ofdm.config import OfdmChannelConfig, OfdmSignalConfig
from optical_comm.simulation.ofdm.transmitter import (
    ofdm_demodulate,
    pilot_symbols,
    preamble_waveform,
    subcarrier_plan,
    training_sequences,
)

LABEL_USE = "none: timing, channel and phase use only the known training and pilot symbols"


@dataclass
class OfdmDspOutput:
    """Recovered data subcarriers and the receiver's estimates."""

    symbols: np.ndarray  # complex128 [2, S, K]
    delay_samples: int
    channel: np.ndarray  # complex128 [n_used, 2 (rx), 2 (tx)] smoothed estimate
    common_phase_rad: np.ndarray  # float64 [S]

    def to_meta(self) -> dict[str, Any]:
        diagonal = np.abs(self.channel[:, [0, 1], [0, 1]]) ** 2
        cross = np.abs(self.channel[:, [0, 1], [1, 0]]) ** 2
        condition = np.linalg.cond(self.channel)
        phase = self.common_phase_rad
        return {
            "delay_samples": int(self.delay_samples),
            "channel_diagonal_power_mean": float(diagonal.mean()),
            "channel_cross_to_diagonal_db": float(
                10 * np.log10(max(cross.mean(), 1e-300) / diagonal.mean())
            ),
            "channel_condition_max": float(condition.max()),
            "channel_diagonal_phase_rad": [
                float(np.angle(self.channel[:, p, p].mean())) for p in range(2)
            ],
            "common_phase_mean_rad": float(phase.mean()),
            "common_phase_std_rad": float(phase.std()),
            "common_phase_max_abs_rad": float(np.abs(phase).max()),
            "label_use": LABEL_USE,
        }


def estimate_timing(samples: np.ndarray, cfg: OfdmSignalConfig) -> int:
    """Circular delay ``d`` in ``(-n/2, n/2]`` of the training symbols (``roll(y, -d)`` aligns)."""
    reference = np.zeros_like(samples)
    preamble = preamble_waveform(cfg)
    reference[:, : preamble.shape[-1]] = preamble
    y, r = np.fft.fft(samples, axis=-1), np.fft.fft(reference, axis=-1)
    metric = np.zeros(samples.shape[-1])
    for p in range(2):
        for q in range(2):
            metric += np.abs(np.fft.ifft(y[p] * np.conj(r[q]))) ** 2
    n = samples.shape[-1]
    delay = int(np.argmax(metric))
    return delay - n if delay > n // 2 else delay


def _moving_average(values: np.ndarray, half_width: int) -> np.ndarray:
    """Mean over ``[k - m, k + m]`` along the last axis, truncated at both ends."""
    if half_width == 0:
        return values.copy()
    n = values.shape[-1]
    padded = np.concatenate([np.zeros(values.shape[:-1] + (1,)), np.cumsum(values, axis=-1)], -1)
    k = np.arange(n)
    lo, hi = np.maximum(k - half_width, 0), np.minimum(k + half_width, n - 1) + 1
    return (padded[..., hi] - padded[..., lo]) / (hi - lo)


def estimation_window(cfg: OfdmSignalConfig) -> np.ndarray:
    """Number of used subcarriers averaged into each subcarrier's estimate ``[n_used]``."""
    k = np.arange(cfg.n_used)
    m = cfg.estimate_half_width
    return np.minimum(k + m, cfg.n_used - 1) - np.maximum(k - m, 0) + 1


def estimate_channel(cfg: OfdmSignalConfig, training: np.ndarray) -> np.ndarray:
    """2x2 channel ``[n_used, rx, tx]`` from the received training symbols ``[2, N_T, n_used]``."""
    sequences = training_sequences(cfg)  # [n_pairs, 2 (tx), n_used]
    first, second = training[:, 0::2], training[:, 1::2]  # [rx, n_pairs, n_used]
    column_x = ((first + second) / (2.0 * sequences[:, 0])).mean(axis=1)
    column_y = ((first - second) / (2.0 * sequences[:, 1])).mean(axis=1)
    channel = np.stack([column_x, column_y], axis=1)  # [rx, tx, n_used]
    smoothed = _moving_average(channel, cfg.estimate_half_width)
    return np.ascontiguousarray(np.moveaxis(smoothed, -1, 0))


def zero_forcing(channel: np.ndarray, received: np.ndarray) -> np.ndarray:
    """``H_k^-1 y`` per used subcarrier: ``channel [n_used, 2, 2]``, ``received [2, S, n_used]``."""
    a, b = channel[:, 0, 0], channel[:, 0, 1]
    c, d = channel[:, 1, 0], channel[:, 1, 1]
    det = a * d - b * c
    inverse = np.stack([np.stack([d, -b], -1), np.stack([-c, a], -1)], -2) / det[:, None, None]
    return np.einsum("kpq,qsk->psk", inverse, received)


def common_phase(cfg: OfdmSignalConfig, equalized: np.ndarray) -> np.ndarray:
    """Common phase per data symbol from both polarizations' pilots, ``float64 [S]``."""
    plan = subcarrier_plan(cfg)
    reference = pilot_symbols(cfg, equalized.shape[1])
    correlation = np.sum(equalized[..., plan.pilot_pos] * np.conj(reference), axis=(0, 2))
    return np.angle(correlation)


def ofdm_recover(field: np.ndarray, channel: OfdmChannelConfig) -> OfdmDspOutput:
    """Steps 1-6 on a dispersion-compensated field ``[2, n_frame * sps_store]``."""
    cfg = channel.ofdm
    n_frame, remainder = divmod(field.shape[-1], cfg.oversampling_store)
    if field.ndim != 2 or field.shape[0] != 2 or remainder:
        raise ValueError("field must be [2, n_frame * oversampling_store]")
    n_ofdm, remainder = divmod(n_frame, cfg.symbol_samples)
    if remainder or n_ofdm <= cfg.training_symbols:
        raise ValueError(f"frame of {n_frame} samples does not hold training and data symbols")
    samples = resample(np.asarray(field, dtype=np.complex128), n_frame)
    delay = estimate_timing(samples, cfg)
    samples = np.roll(samples, -delay, axis=-1)
    spectrum = ofdm_demodulate(cfg, samples)  # [2, N_T + S, n_used]
    estimate = estimate_channel(cfg, spectrum[:, : cfg.training_symbols])
    equalized = zero_forcing(estimate, spectrum[:, cfg.training_symbols :])
    phase = common_phase(cfg, equalized)
    equalized = equalized * np.exp(-1j * phase)[None, :, None]
    symbols = np.ascontiguousarray(equalized[..., subcarrier_plan(cfg).data_pos])
    return OfdmDspOutput(symbols, delay, estimate, phase)


def ofdm_dsp(rx_predsp: np.ndarray, channel: OfdmChannelConfig) -> OfdmDspOutput:
    """CDC of the whole link (no pre-compensation) followed by :func:`ofdm_recover`."""
    sample_rate = channel.ofdm.oversampling_store * channel.symbol_rate
    compensated = compensate_dispersion(
        np.asarray(rx_predsp, dtype=np.complex128),
        sample_rate,
        channel.link_length,
        channel.beta2,
        channel.beta3,
    )
    return ofdm_recover(compensated, channel)


def predicted_awgn_snr_db(snr_db: float, cfg: OfdmSignalConfig) -> float:
    """First-order SNR after this DSP for white noise of in-band SNR ``snr_db``.

    The channel estimate adds ``1 / (n_pairs W_k)`` (two columns, each averaged over
    ``2 n_pairs W_k`` noisy samples) and the pilot phase ``1 / (2 * 2 n_pilots)``
    times the noise power, averaged over the data subcarriers.
    """
    window = estimation_window(cfg)[subcarrier_plan(cfg).data_pos]
    excess = np.mean(1.0 / ((cfg.training_symbols // 2) * window))
    excess += 1.0 / (2.0 * 2 * cfg.pilot_subcarriers)
    return float(snr_db - 10.0 * np.log10(1.0 + excess))
