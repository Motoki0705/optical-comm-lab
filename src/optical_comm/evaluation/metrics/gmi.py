"""Bit-wise generalized mutual information under a Gaussian auxiliary channel.

``GMI = m - (1/K) sum_k sum_i log2( sum_s q(y_k|s) / sum_{s: c_i(s) = b_ki} q(y_k|s) )``
with ``q(y|s) = exp(-|y - s|^2 / sigma^2)``, uniform symbol priors, and the
noise variance ``sigma^2`` taken from the MSE. Log-sum-exp is evaluated exactly
over the whole constellation.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

_CHUNK = 65536


def gmi_bitwise(
    y: np.ndarray,
    bits: np.ndarray,
    points: np.ndarray,
    point_bits: np.ndarray,
    noise_variance: float,
) -> float:
    """GMI in bits per (single-polarization) symbol.

    ``y`` is complex ``[K]``, ``bits`` uint8 ``[K, m]`` the transmitted bits,
    ``points`` complex ``[M]`` and ``point_bits`` uint8 ``[M, m]`` the labelled
    constellation.
    """
    y = np.asarray(y, dtype=np.complex128).ravel()
    m = point_bits.shape[1]
    if bits.shape != (y.size, m):
        raise ValueError(f"bits must be [{y.size}, {m}], got {bits.shape}")
    sigma2 = max(float(noise_variance), np.finfo(np.float64).tiny)
    ones = point_bits.astype(bool)
    penalty = 0.0
    for start in range(0, y.size, _CHUNK):
        yc = y[start : start + _CHUNK, None]
        with np.errstate(over="ignore"):  # -inf for points ruled out at tiny sigma^2
            metric = -(np.abs(yc - points[None, :]) ** 2) / sigma2
        total = logsumexp(metric, axis=1)
        for i in range(m):
            with_one = logsumexp(np.where(ones[None, :, i], metric, -np.inf), axis=1)
            with_zero = logsumexp(np.where(ones[None, :, i], -np.inf, metric), axis=1)
            matched = np.where(bits[start : start + _CHUNK, i] == 1, with_one, with_zero)
            penalty += float(np.sum(total - matched))
    return float(m - penalty / (y.size * np.log(2.0)))
