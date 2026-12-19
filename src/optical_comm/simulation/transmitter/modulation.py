"""Gray-mapped square M-QAM with unit mean energy (pure NumPy).

Label convention: a symbol's integer label ``k`` has ``b = log2(M)`` bits,
most significant bit first. The first ``b/2`` bits select the in-phase level
and the last ``b/2`` bits the quadrature level; each half is a binary-reflected
Gray code of the level index (levels ``-(L-1), ..., -1, +1, ..., L-1`` with
``L = sqrt(M)``, scaled to unit mean energy). Neighbouring points therefore
differ in exactly one bit. These functions are shared by the transmitter and
the evaluation code.
"""

from __future__ import annotations

import math
from functools import cache

import numpy as np


def bits_per_symbol(order: int) -> int:
    """Bits per symbol for a square M-QAM order (4, 16, 64, ...)."""
    side = math.isqrt(order)
    bits = order.bit_length() - 1
    if order < 4 or side * side != order or (1 << bits) != order or bits % 2:
        raise ValueError(f"unsupported square QAM order {order}")
    return bits


def _side(order: int) -> int:
    return 1 << (bits_per_symbol(order) // 2)


def _gray(index: np.ndarray) -> np.ndarray:
    return index ^ (index >> 1)


@cache
def _pam_level_of_label(side: int) -> np.ndarray:
    """PAM level (odd integer) for each Gray label of one dimension."""
    index = np.arange(side)
    levels = np.empty(side, dtype=np.float64)
    levels[_gray(index)] = 2 * index - (side - 1)
    return levels


def _scale(order: int) -> float:
    """Amplitude scale giving unit mean energy: E|a|^2 = 2 (M - 1) / 3 before scaling."""
    return 1.0 / math.sqrt(2.0 * (order - 1) / 3.0)


def constellation(order: int) -> np.ndarray:
    """Unit-mean-energy constellation, ``complex128 [M]`` indexed by label."""
    side = _side(order)
    half = bits_per_symbol(order) // 2
    labels = np.arange(order)
    levels = _pam_level_of_label(side)
    points = levels[labels >> half] + 1j * levels[labels & (side - 1)]
    return (points * _scale(order)).astype(np.complex128)


def constellation_kurtosis(order: int) -> float:
    """``E|a|^4`` of the unit-energy constellation (used by the M2M4 estimator)."""
    return float(np.mean(np.abs(constellation(order)) ** 4))


def bits_to_labels(bits: np.ndarray) -> np.ndarray:
    """``uint8 [..., b]`` bits (MSB first) to ``int64 [...]`` labels."""
    bits = np.asarray(bits)
    weights = 1 << np.arange(bits.shape[-1] - 1, -1, -1, dtype=np.int64)
    return (bits.astype(np.int64) * weights).sum(axis=-1)


def labels_to_bits(labels: np.ndarray, order: int) -> np.ndarray:
    """``int [...]`` labels to ``uint8 [..., b]`` bits (MSB first)."""
    b = bits_per_symbol(order)
    shifts = np.arange(b - 1, -1, -1, dtype=np.int64)
    return ((np.asarray(labels, dtype=np.int64)[..., None] >> shifts) & 1).astype(np.uint8)


def bits_to_symbols(bits: np.ndarray, order: int) -> np.ndarray:
    """Gray mapping of ``uint8 [..., b]`` bits to unit-energy ``complex128 [...]`` symbols."""
    bits = np.asarray(bits)
    if bits.shape[-1] != bits_per_symbol(order):
        raise ValueError(f"last axis must hold {bits_per_symbol(order)} bits, got {bits.shape[-1]}")
    if bits.size and (bits.min() < 0 or bits.max() > 1):
        raise ValueError("bits must be 0 or 1")
    return constellation(order)[bits_to_labels(bits)]


def demodulate(received: np.ndarray, order: int) -> np.ndarray:
    """Minimum-distance hard decision, returning ``int64`` labels.

    For a square grid the Voronoi regions are rectangles, so the 2-D minimum
    distance decision separates into independent nearest-level decisions on the
    in-phase and quadrature axes (ties at decision boundaries round half to even).
    """
    side = _side(order)
    half = bits_per_symbol(order) // 2
    received = np.asarray(received) / _scale(order)

    def nearest(component: np.ndarray) -> np.ndarray:
        index = np.clip(np.rint((component + (side - 1)) / 2.0), 0, side - 1).astype(np.int64)
        return _gray(index)

    return (nearest(received.real) << half) | nearest(received.imag)


def symbols_to_bits(received: np.ndarray, order: int) -> np.ndarray:
    """Hard-decision bits ``uint8 [..., b]`` of (possibly noisy) symbols."""
    return labels_to_bits(demodulate(received, order), order)
