"""Ideal coherent receiver front-end.

Detection is ideal (no LO phase noise, no frequency offset, unit responsivity):
the detected complex baseband equals the optical field of the channel of
interest in sqrt(W). An ideal channel-selection/anti-aliasing low-pass then
reduces the sampling to ``sps_store`` samples per symbol.
"""

from __future__ import annotations

import numpy as np

from optical_comm.dsp.filtering import ideal_lowpass, resample


def frontend_cutoff_hz(
    symbol_rate: float, sps_store: int, n_channels: int, spacing_hz: float
) -> float:
    """Front-end brick-wall cutoff: the stored Nyquist band, or half the WDM spacing."""
    cutoff = sps_store * symbol_rate / 2.0
    return min(cutoff, spacing_hz / 2.0) if n_channels > 1 else cutoff


def coherent_frontend(
    field: np.ndarray,
    sample_rate: float,
    symbol_rate: float,
    sps_store: int,
    cutoff_hz: float,
) -> np.ndarray:
    """Filter the received field and resample it to ``sps_store`` samples per symbol.

    ``field`` is ``[2, N * sps_sim]`` at ``sample_rate``; the result is
    ``complex128 [2, N * sps_store]`` in sqrt(W).
    """
    n_symbols = round(field.shape[-1] * symbol_rate / sample_rate)
    filtered = field
    if cutoff_hz < sps_store * symbol_rate / 2.0:
        filtered = ideal_lowpass(field, sample_rate, cutoff_hz)
    return resample(filtered, n_symbols * sps_store)
