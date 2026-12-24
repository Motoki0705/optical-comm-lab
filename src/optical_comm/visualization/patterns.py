"""Which sent symbols and neighbours lead to wrong decisions, and what a method changes.

A symbol is wrong when the hard decision of the output is not the sent point.
Neighbours are read from the whole row, so the first and last evaluated symbols
have theirs too. Symbols have unit mean energy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from optical_comm.evaluation.metrics.ber import clopper_pearson
from optical_comm.simulation.transmitter.modulation import constellation, demodulate


def wrong_decisions(rx: np.ndarray, tx: np.ndarray, order: int) -> np.ndarray:
    return demodulate(rx, order) != demodulate(tx, order)


def approach(rx: np.ndarray, tx: np.ndarray, order: int) -> np.ndarray:
    """How far each output moved toward the nearest wrong decision, 1 = on the boundary.

    Only directions that have a neighbouring point count: beyond an outer point
    there is no boundary. The value exceeds 1 exactly when the decision is wrong.
    """
    levels = np.unique(np.round(constellation(order).real, 9))
    half = np.diff(levels).min() / 2
    toward = []
    for sent, error in ((tx.real, (rx - tx).real), (tx.imag, (rx - tx).imag)):
        toward.append(np.where(sent < levels[-1] - half, error, -np.inf))
        toward.append(np.where(sent > levels[0] + half, -error, -np.inf))
    return np.max(toward, axis=0) / half


@dataclass(frozen=True)
class Rates:
    """Wrong decisions per group; groups without symbols have no rate."""

    wrong: np.ndarray
    count: np.ndarray

    @property
    def rate(self) -> np.ndarray:
        return np.where(self.count > 0, self.wrong / np.maximum(self.count, 1), np.nan)

    def interval(self) -> np.ndarray:
        """Clopper-Pearson 95 % range, ``[2, groups]``. It treats symbols as independent."""
        ends = [
            clopper_pearson(int(k), int(n)) if n else (np.nan, np.nan)
            for k, n in zip(self.wrong, self.count, strict=True)
        ]
        return np.array(ends).T


def rates(wrong: np.ndarray, group: np.ndarray, groups: int) -> Rates:
    """Count per group ``0 .. groups - 1``; other values of ``group`` are left out."""
    chosen = (group >= 0) & (group < groups)
    count = np.bincount(group[chosen], minlength=groups)
    return Rates(np.bincount(group[chosen & wrong], minlength=groups), count)


def ring_patterns(tx: np.ndarray, window: slice) -> tuple[np.ndarray, list[tuple[int, int]]]:
    """Group of every symbol by its own ring and the rings of the symbols next to it.

    Returns ``ring * len(pairs) + pair`` over the window. ``pairs`` lists the
    unordered neighbour rings from the lowest to the highest summed energy.
    """
    energy, ring = np.unique(np.round(np.abs(tx) ** 2, 6), return_inverse=True)
    ring = ring.reshape(tx.shape)
    pairs = [(i, j) for i in range(energy.size) for j in range(i, energy.size)]
    pairs.sort(key=lambda p: (round(energy[p[0]] + energy[p[1]], 6), p[1] - p[0]))
    number = np.zeros((energy.size, energy.size), dtype=np.int64)
    for index, (i, j) in enumerate(pairs):
        number[i, j] = number[j, i] = index
    before, after = (_shifted(ring, window, k) for k in (-1, 1))
    return ring[..., window] * len(pairs) + number[before, after], pairs


def _shifted(values: np.ndarray, window: slice, offset: int) -> np.ndarray:
    start, stop = window.start + offset, window.stop + offset
    if start < 0 or stop > values.shape[-1]:
        raise ValueError("the neighbours must lie inside the row")
    return values[..., start:stop]


def neighbour_energy(tx: np.ndarray, window: slice, reach: int) -> np.ndarray:
    """Mean energy of the symbols within ``reach`` of each symbol, both polarizations.

    ``tx`` is ``[R, 2, N]``. The symbol itself is left out; the one sent at the
    same time on the other polarization is included.
    """
    energy = np.abs(tx) ** 2
    total = np.sum([_shifted(energy, window, k) for k in range(-reach, reach + 1)], axis=0)
    return (total + total[:, ::-1] - energy[..., window]) / (4 * reach + 1)


def energy_around_errors(
    wrong: np.ndarray, tx: np.ndarray, window: slice, max_offset: int
) -> dict[str, np.ndarray]:
    """Mean energy of the symbols ``-max_offset .. max_offset`` away from wrong decisions.

    Relative to the mean over all symbols, for the same and the other polarization.
    """
    if not wrong.any():
        raise ValueError("no wrong decision to average over")
    energy = np.abs(tx) ** 2
    out: dict[str, list[float]] = {"same": [], "other": []}
    for offset in range(-max_offset, max_offset + 1):
        near = _shifted(energy, window, offset)
        for name, values in (("same", near), ("other", near[:, ::-1])):
            out[name].append(float(values[wrong].mean() - values.mean()))
    return {name: np.array(values) for name, values in out.items()}


def fates(wrong: np.ndarray, reference: np.ndarray) -> dict[str, int]:
    """Wrong decisions of the reference that a method kept or removed, and new ones."""
    return {
        "kept": int(np.sum(wrong & reference)),
        "removed": int(np.sum(~wrong & reference)),
        "new": int(np.sum(wrong & ~reference)),
    }
