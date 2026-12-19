"""EDFA gain and amplified-spontaneous-emission (ASE) noise.

Per polarization, the ASE added at the amplifier output is white circular
Gaussian noise with power spectral density

    S_ASE = n_sp (G - 1) h nu = (F G - 1) h nu / 2        [W/Hz]

using the quantum-limited noise-figure relation ``F = (1 + 2 n_sp (G - 1)) / G``.
It occupies the whole simulation bandwidth ``f_s``; each sample therefore has
variance ``S_ASE * f_s``. After the RRC matched filter (noise-equivalent
bandwidth ``Rs``) the ASE of ``N_span`` amplifiers gives
``SNR = (P / 2) / (N_span S_ASE Rs)`` for total launch power ``P``.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from optical_comm.simulation.config import PLANCK_CONSTANT


def ase_psd_per_polarization(noise_figure_db: float, gain: float, frequency: float) -> float:
    """ASE power spectral density per polarization [W/Hz]."""
    if gain < 1:
        raise ValueError("EDFA gain must be >= 1")
    noise_figure = 10.0 ** (noise_figure_db / 10.0)
    return max(noise_figure * gain - 1.0, 0.0) * PLANCK_CONSTANT * frequency / 2.0


def ase_snr_db(launch_power_w: float, psd: float, n_amplifiers: int, symbol_rate: float) -> float:
    """Theoretical SNR after matched filtering for ASE only (per-polarization power ``P/2``)."""
    return float(10.0 * np.log10(launch_power_w / 2.0 / (n_amplifiers * psd * symbol_rate)))


def spectral_draw_order(n_samples: int) -> np.ndarray:
    """Index of each FFT bin in a centre-out draw order (0, +1, -1, +2, -2, ...).

    Frames of equal duration but different oversampling share the same bin
    spacing, so drawing bins in this order gives identical noise in their common
    band (used to compare ``sps_sim`` settings with the same seed).
    """
    k = np.fft.fftfreq(n_samples, d=1.0 / n_samples).astype(np.int64)
    return np.where(k > 0, 2 * k - 1, -2 * k)


def ase_noise(
    n_samples: int, sample_rate: float, psd: float, generators: Sequence[np.random.Generator]
) -> np.ndarray:
    """White ASE ``complex128 [len(generators), n_samples]``, one generator per polarization."""
    order = spectral_draw_order(n_samples)
    amplitude = np.sqrt(n_samples * psd * sample_rate / 2.0)
    noise = np.empty((len(generators), n_samples), dtype=np.complex128)
    for row, generator in enumerate(generators):
        draws = generator.standard_normal((int(order.max()) + 1, 2))[order]
        noise[row] = np.fft.ifft(amplitude * (draws[:, 0] + 1j * draws[:, 1]))
    return noise
