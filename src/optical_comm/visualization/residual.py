"""Shape and memory of the error ``rx - tx`` that remains after the common DSP.

Errors are split at every symbol into the direction of the transmitted symbol
(amplitude) and the direction perpendicular to it (phase, positive =
counter-clockwise). Symbols have unit mean energy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from optical_comm.simulation.transmitter.modulation import constellation


def error_components(rx: np.ndarray, tx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Radial and tangential error of every symbol."""
    rotated = (rx - tx) * np.conj(tx) / np.abs(tx)
    return rotated.real, rotated.imag


@dataclass(frozen=True)
class RingErrors:
    """Error spread on every ring ``|tx|`` of the constellation."""

    radius: np.ndarray
    count: np.ndarray
    radial_std: np.ndarray
    tangential_std: np.ndarray


def ring_errors(rx: np.ndarray, tx: np.ndarray) -> RingErrors:
    radial, tangential = error_components(rx, tx)
    radius, ring = np.unique(np.round(np.abs(tx), 5), return_inverse=True)
    ring = ring.reshape(tx.shape)
    groups = [ring == i for i in range(radius.size)]
    return RingErrors(
        radius,
        np.array([int(g.sum()) for g in groups]),
        np.array([radial[g].std() for g in groups]),
        np.array([tangential[g].std() for g in groups]),
    )


@dataclass(frozen=True)
class PointErrors:
    """Mean and covariance (I, Q) of the error at every constellation point."""

    point: np.ndarray  # complex [M]
    mean: np.ndarray  # [M, 2]
    covariance: np.ndarray  # [M, 2, 2]


def point_errors(rx: np.ndarray, tx: np.ndarray) -> PointErrors:
    points, index = np.unique(np.round(tx, 5), return_inverse=True)
    index = index.reshape(tx.shape)
    error = rx - tx
    iq = [np.stack([error[index == i].real, error[index == i].imag]) for i in range(points.size)]
    return PointErrors(
        points, np.array([e.mean(axis=1) for e in iq]), np.array([np.cov(e) for e in iq])
    )


def correlation(a: np.ndarray, b: np.ndarray, max_lag: int) -> np.ndarray:
    """``corr(a[n], b[n + lag])`` for ``lag = -max_lag .. max_lag``, per leading index.

    Means are removed over the last axis; each lag is averaged over the pairs
    that exist, so the frame is not treated as periodic.
    """
    n = a.shape[-1]
    if a.shape != b.shape or not 0 <= max_lag < n:
        raise ValueError("need equal shapes and 0 <= max_lag < length")
    a = a - a.mean(axis=-1, keepdims=True)
    b = b - b.mean(axis=-1, keepdims=True)
    size = 2 ** int(np.ceil(np.log2(n + max_lag)))
    spectrum = np.conj(np.fft.rfft(a, size)) * np.fft.rfft(b, size)
    lags = np.arange(-max_lag, max_lag + 1)
    sums = np.fft.irfft(spectrum, size)[..., lags]
    scale = np.sqrt(np.mean(a**2, axis=-1) * np.mean(b**2, axis=-1))
    return sums / (n - np.abs(lags)) / scale[..., None]


def relative_errors(rx: np.ndarray, tx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Amplitude error and phase error [rad, small-angle] relative to ``|tx|``."""
    radial, tangential = error_components(rx, tx)
    return radial / np.abs(tx), tangential / np.abs(tx)


def exceedance(values: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Fraction of ``values`` above each level."""
    ordered = np.sort(values, axis=None)
    return 1 - np.searchsorted(ordered, levels, side="right") / ordered.size


def boundary_distance(error: np.ndarray, order: int) -> np.ndarray:
    """``|I|`` and ``|Q|`` error in units of the distance to the decision boundary.

    1 is the boundary next to the sent point, 2 the neighbouring point.
    """
    levels = np.unique(np.round(constellation(order).real, 9))
    return np.abs(np.stack([error.real, error.imag])) / (np.diff(levels).min() / 2)
