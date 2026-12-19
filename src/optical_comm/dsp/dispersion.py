"""Fibre dispersion relation and frequency-domain chromatic-dispersion compensation.

Sign convention (Agrawal): the slowly varying envelope ``A(z, t)`` multiplies
the carrier ``exp(i (beta0 z - omega0 t))`` and obeys
``dA/dz = -(alpha/2) A - (i beta2/2) d2A/dt2 + (beta3/6) d3A/dt3 + i gamma |A|^2 A``.
With NumPy's FFT (``A(t) = sum_k A_k exp(+i omega_k t)``) the linear operator over
a length ``z`` is ``exp[(-alpha/2 + i phi(omega)) z]`` with
``phi(omega) = beta2 omega^2 / 2 - beta3 omega^3 / 6`` [rad/m]. Both the SSFM and the
receiver CDC use :func:`dispersion_phase`, so CDC is the exact inverse of the
fibre's dispersive operator.
"""

from __future__ import annotations

import numpy as np

from optical_comm.dsp.filtering import frequency_grid


def angular_frequency_grid(n_samples: int, sample_rate: float) -> np.ndarray:
    """Baseband angular frequency omega = 2 pi f of every FFT bin [rad/s]."""
    return 2.0 * np.pi * frequency_grid(n_samples, sample_rate)


def dispersion_phase(omega: np.ndarray, beta2: float, beta3: float = 0.0) -> np.ndarray:
    """Dispersive phase per metre ``beta2 w^2/2 - beta3 w^3/6`` [rad/m]."""
    return 0.5 * beta2 * omega**2 - beta3 * omega**3 / 6.0


def propagate_dispersion(
    x: np.ndarray, sample_rate: float, length: float, beta2: float, beta3: float = 0.0
) -> np.ndarray:
    """Apply the lossless dispersive propagation of ``length`` metres (negative inverts)."""
    phase = dispersion_phase(angular_frequency_grid(x.shape[-1], sample_rate), beta2, beta3)
    return np.fft.ifft(np.fft.fft(x, axis=-1) * np.exp(1j * phase * length), axis=-1)


def compensate_dispersion(
    x: np.ndarray, sample_rate: float, length: float, beta2: float, beta3: float = 0.0
) -> np.ndarray:
    """Frequency-domain CDC: undo the dispersion accumulated over ``length`` metres."""
    return propagate_dispersion(x, sample_rate, -length, beta2, beta3)
