"""Q factor from BER: ``Q = 20 log10(sqrt(2) erfcinv(2 BER))`` [dB]."""

from __future__ import annotations

import math

from scipy.special import erfcinv


def q_from_ber(ber: float) -> float | None:
    """Q in dB, or ``None`` where it is undefined (``BER <= 0`` or ``BER >= 0.5``)."""
    if not 0.0 < ber < 0.5:
        return None
    return float(20.0 * math.log10(math.sqrt(2.0) * float(erfcinv(2.0 * ber))))
