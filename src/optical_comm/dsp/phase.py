"""One constant carrier phase per frame and polarization.

1. Blind fourth-power estimate: square QAM has negative real ``E[a^4]``, so
   ``theta_4 = arg(-sum y^4) / 4`` in (-pi/4, pi/4], ambiguous by multiples of pi/2.
2. The ambiguity ``m`` is resolved with the transmitted symbols (the only label
   use in this step).
3. Blind decision-directed refinement ``delta = arg sum y conj(d)`` with ``d`` the
   minimum-distance decisions of the rotated frame. The sample fourth moment of a
   finite frame is not exactly real (pattern self-noise of about 0.4 mrad for 2^16
   16-QAM symbols); the refinement removes it and is exact without noise.

The total removed phase is ``theta_4 + m pi/2 + delta``; all three are recorded.
"""

from __future__ import annotations

import numpy as np

from optical_comm.dsp.normalization import m2m4
from optical_comm.simulation.transmitter.modulation import (
    constellation,
    constellation_kurtosis,
    demodulate,
)


def fourth_power_phase(received: np.ndarray) -> float:
    """Blind phase estimate in (-pi/4, pi/4] for square QAM."""
    return float(np.angle(-np.sum(received.astype(np.complex128) ** 4)) / 4.0)


def resolve_quadrant(received: np.ndarray, reference: np.ndarray, phase: float) -> int:
    """Multiple ``m`` of pi/2 maximising ``Re sum conj(x) y exp(-i(phase + m pi/2))``."""
    correlation = np.sum(np.conj(reference) * received) * np.exp(-1j * phase)
    scores = [np.real(correlation * (-1j) ** m) for m in range(4)]
    return int(np.argmax(scores))


def decision_directed_phase(received: np.ndarray, order: int) -> float:
    """Residual phase ``arg sum y conj(d)`` from blind minimum-distance decisions ``d``.

    Decisions use the plain M2M4 scale (phase-invariant); no labels are used.
    """
    scale = np.sqrt(m2m4(received, constellation_kurtosis(order)).signal_power)
    decisions = constellation(order)[demodulate(received / scale, order)]
    return float(np.angle(np.sum(received * np.conj(decisions))))
