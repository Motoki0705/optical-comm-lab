"""Blind amplitude normalization with a decision-aided M2M4 moment estimator.

For ``y = g a + n`` with circular Gaussian ``n`` independent of the symbols,
``M2 = E|y|^2 = s + N`` and ``M4 = E|y|^4 = k s^2 + 4 s N + 2 N^2`` with
``s = g^2 E|a|^2`` and kurtosis ``k = E|a|^4 / (E|a|^2)^2``. Hence
``s = sqrt((2 M2^2 - M4) / (2 - k))`` and ``N = M2 - s``.

Plain M2M4 uses the ideal constellation kurtosis; its error is then limited by
the finite-sample moments of the transmitted symbols (about 0.15 % in amplitude
for 2^16 16-QAM symbols even without noise). The decision-aided variant first
scales with plain M2M4, takes minimum-distance decisions of the receiver's own
output (no labels), and repeats M2M4 with the sample moments of those decisions.
It is exact without noise and nearly unbiased down to 8 dB SNR (see
``docs/physics/README.md``). Dividing by ``sqrt(S)`` gives the signal part, not
signal plus noise, unit mean energy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from optical_comm.simulation.transmitter.modulation import (
    constellation,
    constellation_kurtosis,
    demodulate,
)


@dataclass(frozen=True)
class M2M4Estimate:
    """Moment-based signal power ``S = g^2`` and noise power of one polarization."""

    signal_power: float
    noise_power: float
    valid: bool  # False when 2 M2^2 <= M4 (estimate falls back to S = M2)

    @property
    def snr_db(self) -> float:
        if not self.valid:
            return float("nan")
        if self.noise_power <= 0:
            return float("inf")
        return float(10.0 * np.log10(self.signal_power / self.noise_power))


def m2m4(received: np.ndarray, kurtosis: float) -> M2M4Estimate:
    """M2M4 estimate of ``s = g^2 E|a|^2`` for a constellation of the given kurtosis."""
    power = np.abs(received.astype(np.complex128)) ** 2
    m2 = float(np.mean(power))
    m4 = float(np.mean(power**2))
    numerator = 2.0 * m2**2 - m4
    if numerator <= 0 or kurtosis >= 2.0:
        return M2M4Estimate(signal_power=m2, noise_power=0.0, valid=False)
    signal = min(float(np.sqrt(numerator / (2.0 - kurtosis))), m2)
    return M2M4Estimate(signal_power=signal, noise_power=m2 - signal, valid=True)


def decision_aided_m2m4(received: np.ndarray, order: int) -> M2M4Estimate:
    """Blind estimate of ``S = g^2`` for unit-energy M-QAM symbols ``y = g a + n``."""
    initial = m2m4(received, constellation_kurtosis(order))
    scaled = received / np.sqrt(initial.signal_power)
    decisions = constellation(order)[demodulate(scaled, order)]
    power = np.abs(decisions) ** 2
    m2_decisions = float(np.mean(power))
    refined = m2m4(scaled, float(np.mean(power**2)) / m2_decisions**2)
    return M2M4Estimate(
        signal_power=initial.signal_power * refined.signal_power / m2_decisions,
        noise_power=initial.signal_power * refined.noise_power,
        valid=initial.valid and refined.valid,
    )
