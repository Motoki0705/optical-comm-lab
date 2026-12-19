"""Frame delay synchronisation against the transmitted symbols (simulation convenience).

This step uses the labels: it is a stand-in for a pilot-based timing recovery,
and the estimated delay is recorded in the frame metadata.
"""

from __future__ import annotations

import numpy as np


def estimate_delay(received: np.ndarray, reference: np.ndarray) -> int:
    """Circular delay ``d`` maximising ``|sum_k y[k + d] conj(x[k])|`` (phase-insensitive).

    Returns ``d`` in ``(-N/2, N/2]``; ``np.roll(received, -d)`` aligns the frame.
    """
    if received.shape != reference.shape or received.ndim != 1:
        raise ValueError("received and reference must be 1-D arrays of the same length")
    n = received.size
    correlation = np.fft.ifft(np.fft.fft(received) * np.conj(np.fft.fft(reference)))
    delay = int(np.argmax(np.abs(correlation)))
    return delay - n if delay > n // 2 else delay


def align(received: np.ndarray, delay: int) -> np.ndarray:
    """Undo a circular delay found by :func:`estimate_delay`."""
    return np.roll(received, -delay)
