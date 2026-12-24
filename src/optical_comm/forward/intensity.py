"""OOK and PAM4 by intensity modulation, received by direct detection (study 1).

The shared simulator has square QAM and a coherent receiver only. A channel with
``intensity_levels`` launches this waveform into X instead, at the whole power:

* ``M`` equally spaced intensities ``I_k = 0, 1/(M-1), ..., 1`` with Gray-mapped bits, drawn
  from the simulator's bit stream ``(0, 0)``;
* a rectangular (NRZ) drive ``v`` with ``sin(pi v / 2)^2 = I_k``, through a Gaussian low-pass of
  ``BANDWIDTH`` symbol rates;
* the real field ``E = sin(pi v / 2) >= 0`` of a chirp-free push-pull modulator, scaled to
  ``E^2 = P I(t) / mean(I)``. Modulating the drive keeps ``E`` smooth where ``I`` is zero.

The frame is periodic and symbol ``k`` has its centre at sample ``k sps``. The samples are
those of one continuous waveform, whatever ``sps`` is. The receiver is a square-law detector
with the same Gaussian low-pass on the current, sampled at the symbol centres.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import erf

from optical_comm.simulation.pipeline import STREAM_TX_BITS, stream_seed

BANDWIDTH = 0.75  # 3 dB bandwidth of both electrical low-passes, in symbol rates
TRANSMITTER = (
    "Equally spaced intensities, NRZ drive through a Gaussian low-pass (3 dB at "
    f"{BANDWIDTH:g} symbol rates), field sin(pi v/2) of a chirp-free modulator. "
    "signal.modulation_order, rolloff and rrc_span_symbols do not enter the waveform"
)


def _levels(bits: np.ndarray) -> np.ndarray:
    """Gray map of ``[..., b]`` bits, most significant first, to the index of the intensity."""
    binary = np.bitwise_xor.accumulate(bits, axis=-1)
    return binary @ (1 << np.arange(bits.shape[-1])[::-1])


def intensities(bits: np.ndarray) -> np.ndarray:
    return _levels(bits) / (2 ** bits.shape[-1] - 1)


def check_labels(bits: np.ndarray, symbols: np.ndarray) -> None:
    if not np.array_equal(intensities(bits), symbols):
        raise ValueError("tx_symbols are not the intensities of tx_bits")


def _low_pass_drive(drive: np.ndarray, sps: int) -> np.ndarray:
    """Exact samples of the Gaussian-filtered NRZ waveform, one step response per edge."""
    n = drive.size * sps
    time = (np.arange(n) + n // 2) % n - n // 2  # in samples, zero at the first symbol centre
    width = math.sqrt(2 * math.log(2)) / (2 * math.pi * BANDWIDTH)  # sqrt(2) sigma / T
    pulse = (erf((time / sps + 0.5) / width) - erf((time / sps - 0.5) / width)) / 2
    train = np.zeros(n)
    train[::sps] = drive
    # The pulse is positive and sums to one, so only rounding leaves [0, 1].
    return np.clip(np.fft.irfft(np.fft.rfft(train) * np.fft.rfft(pulse), n), 0, 1)


def transmit(
    levels: int, sps: int, power_w: float, n_symbols: int, seed: np.random.SeedSequence
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bits ``[1, N, b]``, intensities ``[1, N]`` and the field ``[2, N sps]`` with ``Y = 0``."""
    generator = np.random.default_rng(stream_seed(seed, STREAM_TX_BITS, 0))
    bits = generator.integers(0, 2, (n_symbols, levels.bit_length() - 1), dtype=np.uint8)[None]
    symbols = intensities(bits)
    wave = np.sin(np.pi / 2 * _low_pass_drive(2 / np.pi * np.arcsin(np.sqrt(symbols[0])), sps))
    field = np.zeros((2, wave.size), dtype=np.complex128)
    field[0] = wave * math.sqrt(power_w / np.mean(wave**2))
    return bits, symbols.astype(np.complex128), field


def detect(field: np.ndarray, sps: int) -> np.ndarray:
    """Low-passed ``|E|^2`` at the symbol centres, ``[..., N sps]`` to ``[..., N]``, in W."""
    n = field.shape[-1]
    frequency = np.fft.rfftfreq(n, 1 / sps)  # in symbol rates
    response = np.exp(-math.log(2) / 2 * (frequency / BANDWIDTH) ** 2)
    return np.fft.irfft(np.fft.rfft(np.abs(field) ** 2) * response, n)[..., ::sps]
