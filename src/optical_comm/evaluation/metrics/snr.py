"""Data-aided error-vector metrics without any label-based rescaling of ``y``."""

from __future__ import annotations

import math

import numpy as np


def mse(y: np.ndarray, x: np.ndarray) -> float:
    """``E|y - x|^2`` over all given symbols (complex MSE)."""
    diff = np.asarray(y, dtype=np.complex128) - np.asarray(x, dtype=np.complex128)
    return float(np.mean(diff.real**2 + diff.imag**2))


def mean_power(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.complex128)
    return float(np.mean(x.real**2 + x.imag**2))


def snr_db(y: np.ndarray, x: np.ndarray) -> float | None:
    """``10 log10(E|x|^2 / E|y - x|^2)``; ``None`` for an error-free ``y``."""
    error = mse(y, x)
    return None if error == 0 else 10.0 * math.log10(mean_power(x) / error)


def evm_rms_percent(y: np.ndarray, x: np.ndarray) -> float:
    """RMS EVM relative to the mean reference power, in percent."""
    return 100.0 * math.sqrt(mse(y, x) / mean_power(x))
