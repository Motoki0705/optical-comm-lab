"""RRC pulse shaping of symbol frames at the simulation oversampling.

Upsampling by zero insertion replicates the symbol spectrum ``sps`` times; the
transmit filter ``sps * H_rrc`` then gives unit mean power for unit-energy
symbols, and the receiver's matched filter ``H_rrc`` followed by decimation
returns the symbols exactly (raised-cosine cascade, Nyquist criterion).
"""

from __future__ import annotations

import numpy as np

from optical_comm.dsp.filtering import rrc_frequency_response


def shape_symbols(
    symbols: np.ndarray, sps: int, rolloff: float, span_symbols: int | None = None
) -> np.ndarray:
    """Pulse-shaped waveform ``[..., N * sps]`` with unit mean power per row.

    The frame is periodic: the pulse tails wrap around the frame boundary.
    """
    n_symbols = symbols.shape[-1]
    spectrum = np.tile(np.fft.fft(symbols, axis=-1), sps)
    response = sps * rrc_frequency_response(n_symbols * sps, sps, rolloff, span_symbols)
    return np.fft.ifft(spectrum * response, axis=-1)
