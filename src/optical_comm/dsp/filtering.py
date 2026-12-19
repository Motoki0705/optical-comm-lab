"""Frequency-domain filters and resampling on periodic frames.

All signals are periodic frames (the SSFM uses an FFT boundary), so filtering
is circular and exact. Arrays use NumPy's FFT ordering and a sample axis last.
"""

from __future__ import annotations

import numpy as np


def frequency_grid(n_samples: int, sample_rate: float) -> np.ndarray:
    """Baseband frequency of every FFT bin [Hz] (NumPy ordering)."""
    return np.fft.fftfreq(n_samples, d=1.0 / sample_rate)


def raised_cosine_spectrum(freq: np.ndarray, symbol_rate: float, rolloff: float) -> np.ndarray:
    """Raised-cosine spectrum with unit passband, ``R(f)`` in [0, 1].

    It satisfies the Nyquist criterion ``sum_l R(f + l Rs) = 1``.
    """
    f = np.abs(np.asarray(freq, dtype=np.float64)) / symbol_rate
    low, high = (1.0 - rolloff) / 2.0, (1.0 + rolloff) / 2.0
    if rolloff == 0:  # brick wall; the band-edge bin gets 1/2 so the folded sum is 1
        return np.where(f < 0.5, 1.0, np.where(f == 0.5, 0.5, 0.0))
    out = np.where(f <= low, 1.0, 0.0)
    band = (f > low) & (f < high)
    return np.where(band, 0.5 * (1.0 + np.cos(np.pi / rolloff * (f - low))), out)


def rrc_impulse_response(sps: int, rolloff: float, span_symbols: int) -> np.ndarray:
    """Root-raised-cosine taps over ``span_symbols`` symbols (``span * sps + 1`` taps, centred)."""
    t = np.arange(-(span_symbols * sps // 2), span_symbols * sps // 2 + 1) / sps
    taps = np.empty_like(t)
    beta = rolloff
    centre = np.isclose(t, 0.0)
    special = np.isclose(np.abs(t), 1.0 / (4.0 * beta)) if beta > 0 else np.zeros_like(centre)
    regular = ~(centre | special)
    tr = t[regular]
    taps[regular] = (
        np.sin(np.pi * tr * (1 - beta)) + 4 * beta * tr * np.cos(np.pi * tr * (1 + beta))
    ) / (np.pi * tr * (1 - (4 * beta * tr) ** 2))
    taps[centre] = 1.0 - beta + 4.0 * beta / np.pi
    if beta > 0:
        taps[special] = (beta / np.sqrt(2.0)) * (
            (1 + 2 / np.pi) * np.sin(np.pi / (4 * beta))
            + (1 - 2 / np.pi) * np.cos(np.pi / (4 * beta))
        )
    return taps


def rrc_frequency_response(
    n_samples: int, sps: int, rolloff: float, span_symbols: int | None = None
) -> np.ndarray:
    """Real RRC response on an ``n_samples`` grid at ``sps`` samples per symbol.

    ``span_symbols=None`` gives the exact response ``sqrt(R(f))``. Otherwise the
    truncated impulse response is placed circularly and transformed; it is scaled
    to the same energy ``sum |H|^2`` as the exact response. The receiver uses
    ``H`` as matched filter and the transmitter ``sps * H`` (unit mean power).
    """
    if n_samples % sps:
        raise ValueError("n_samples must be a multiple of sps")
    freq = frequency_grid(n_samples, float(sps))  # symbol rate normalised to 1
    exact = np.sqrt(raised_cosine_spectrum(freq, 1.0, rolloff))
    if span_symbols is None:
        return exact
    taps = rrc_impulse_response(sps, rolloff, span_symbols)
    if taps.size > n_samples:
        raise ValueError("RRC span longer than the frame")
    half = taps.size // 2
    circular = np.zeros(n_samples)
    circular[: half + 1] = taps[half:]
    circular[-half:] = taps[:half]
    response = np.fft.fft(circular).real  # symmetric taps: real response
    return response * np.sqrt(np.sum(exact**2) / np.sum(response**2))


def apply_frequency_response(x: np.ndarray, response: np.ndarray) -> np.ndarray:
    """Circular filtering ``ifft(fft(x) * H)`` along the last axis."""
    return np.fft.ifft(np.fft.fft(x, axis=-1) * response, axis=-1)


def ideal_lowpass(x: np.ndarray, sample_rate: float, cutoff_hz: float) -> np.ndarray:
    """Brick-wall low-pass keeping bins with ``|f| <= cutoff_hz``."""
    mask = np.abs(frequency_grid(x.shape[-1], sample_rate)) <= cutoff_hz
    return apply_frequency_response(x, mask.astype(np.float64))


def resample(x: np.ndarray, n_out: int) -> np.ndarray:
    """Ideal band-limited resampling of a periodic frame to ``n_out`` samples.

    Downsampling keeps the central ``n_out`` bins (an ideal anti-aliasing
    low-pass); upsampling zero-pads. Sample amplitudes of band-limited signals are
    preserved; up- then down-sampling returns the input exactly.
    """
    n_in = x.shape[-1]
    if n_out == n_in:
        return np.array(x, dtype=np.complex128)
    spectrum = np.fft.fft(x, axis=-1)
    k_in = np.fft.fftfreq(n_in, d=1.0 / n_in).astype(np.int64)
    k_out = np.fft.fftfreq(n_out, d=1.0 / n_out).astype(np.int64)
    out = np.zeros(x.shape[:-1] + (n_out,), dtype=np.complex128)
    if n_out < n_in:
        lookup = np.mod(k_out, n_in)
        out[...] = spectrum[..., lookup]
    else:
        out[..., np.mod(k_in, n_out)] = spectrum
    return np.fft.ifft(out, axis=-1) * (n_out / n_in)
