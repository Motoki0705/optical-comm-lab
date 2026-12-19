"""Analytic limits of the Manakov split-step propagator and its step rules."""

import math

import numpy as np
import pytest
import torch

from optical_comm.simulation.config import MANAKOV_FACTOR
from optical_comm.simulation.fiber.ssfm import (
    FiberSpan,
    ManakovPropagator,
    effective_length,
    equal_phase_steps,
    nonlinear_centroid,
    nonlinear_phase_steps,
)

BETA2 = -21.68e-27  # s^2/m (SSMF at 1550 nm)
ALPHA = 0.2 * math.log(10) / 10 / 1e3  # 1/m


def _propagate(field: np.ndarray, sample_rate: float, span: FiberSpan, steps) -> np.ndarray:
    propagator = ManakovPropagator(field.shape[-1], sample_rate, span, "cpu")
    return propagator.forward(propagator.to_tensor(field), np.asarray(steps)).numpy()


def _gaussian(n=4096, dt=0.25e-12, t0=5e-12, carrier=0.0):
    t = (np.arange(n) - n // 2) * dt
    pulse = np.exp(-(t**2) / (2 * t0**2) - 1j * carrier * t)
    return t, np.stack([pulse, np.zeros_like(pulse)])


def test_gaussian_dispersion_matches_analytic_field():
    t, field = _gaussian()
    t0, z = 5e-12, 3 * (5e-12) ** 2 / abs(BETA2)
    span = FiberSpan(length=z, alpha=0.0, beta2=BETA2, beta3=0.0, gamma=0.0)
    out = _propagate(field, 1 / 0.25e-12, span, [z])
    q = t0**2 - 1j * BETA2 * z
    expected = t0 / np.sqrt(q) * np.exp(-(t**2) / (2 * q))
    assert np.max(np.abs(out[0] - expected)) < 1e-12
    width = np.sqrt(np.sum(t**2 * np.abs(out[0]) ** 2) / np.sum(np.abs(out[0]) ** 2))
    assert width == pytest.approx(
        t0 / math.sqrt(2) * math.sqrt(1 + (z * BETA2 / t0**2) ** 2), rel=1e-9
    )


@pytest.mark.parametrize("beta3", [0.0, 0.1e-39 * 1e3])
def test_group_delay_of_frequency_offset_pulse(beta3):
    """Envelope exp(-i dw t) is optical frequency w0 + dw: delay z (b2 dw + b3 <dw^2> / 2)."""
    dw, t0 = 2 * math.pi * 50e9, 5e-12
    t, field = _gaussian(n=16384, dt=0.25e-12, t0=t0, carrier=dw)
    z = 10e3
    span = FiberSpan(length=z, alpha=0.0, beta2=BETA2, beta3=beta3, gamma=0.0)
    out = np.abs(_propagate(field, 1 / 0.25e-12, span, [z])[0]) ** 2
    centroid = np.sum(t * out) / np.sum(out)
    expected = z * (BETA2 * dw + beta3 * (dw**2 + 1 / (2 * t0**2)) / 2)
    assert centroid == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("alpha", [0.0, ALPHA])
def test_spm_limit_is_exact_manakov_rotation(alpha):
    rng = np.random.default_rng(0)
    field = 0.05 * (rng.standard_normal((2, 2048)) + 1j * rng.standard_normal((2, 2048)))
    gamma, length = 1.3e-3, 80e3
    span = FiberSpan(length=length, alpha=alpha, beta2=0.0, beta3=0.0, gamma=gamma)
    steps = nonlinear_phase_steps(span, 0.005, math.radians(0.05))
    out = _propagate(field, 128e9, span, steps)
    intensity = np.sum(np.abs(field) ** 2, axis=0)
    phase = MANAKOV_FACTOR * gamma * intensity * effective_length(length, alpha)
    expected = field * math.exp(-alpha * length / 2) * np.exp(1j * phase)
    assert np.max(np.abs(out - expected)) < 1e-12 * np.max(np.abs(field))


def test_lossless_energy_conservation_with_dispersion_and_kerr():
    rng = np.random.default_rng(1)
    field = 0.1 * (rng.standard_normal((2, 8192)) + 1j * rng.standard_normal((2, 8192)))
    span = FiberSpan(length=80e3, alpha=0.0, beta2=BETA2, beta3=0.0, gamma=1.3e-3)
    steps = nonlinear_phase_steps(
        span, float(np.mean(np.sum(np.abs(field) ** 2, 0))), math.radians(0.1)
    )
    out = _propagate(field, 128e9, span, steps)
    energy_in, energy_out = np.sum(np.abs(field) ** 2), np.sum(np.abs(out) ** 2)
    assert abs(energy_out / energy_in - 1) < 1e-12
    assert np.max(np.abs(out - field)) > 0.1 * np.max(np.abs(field))  # the field did evolve


def test_fundamental_soliton_keeps_its_shape():
    """Anomalous dispersion balances the Kerr phase: checks the relative signs of both operators."""
    t0, dt, n = 10e-12, 0.2e-12, 4096
    t = (np.arange(n) - n // 2) * dt
    gamma = 1.3e-3
    peak = abs(BETA2) / (MANAKOV_FACTOR * gamma * t0**2)
    field = np.stack([np.sqrt(peak) / np.cosh(t / t0), np.zeros(n)]).astype(np.complex128)
    dispersion_length = t0**2 / abs(BETA2)
    z = 4 * dispersion_length
    span = FiberSpan(length=z, alpha=0.0, beta2=BETA2, beta3=0.0, gamma=gamma)
    out = _propagate(field, 1 / dt, span, np.full(4000, z / 4000))
    expected = field[0] * np.exp(1j * z / (2 * dispersion_length))
    assert np.max(np.abs(out[0] - expected)) < 1e-4 * np.sqrt(peak)
    # The same pulse with the dispersion sign flipped (normal dispersion) broadens strongly.
    normal = FiberSpan(length=z, alpha=0.0, beta2=-BETA2, beta3=0.0, gamma=gamma)
    broadened = _propagate(field, 1 / dt, normal, np.full(4000, z / 4000))
    assert np.max(np.abs(broadened[0])) < 0.8 * np.sqrt(peak)


def test_nonlinear_phase_step_rule():
    span = FiberSpan(length=80e3, alpha=ALPHA, beta2=BETA2, beta3=0.0, gamma=1.3e-3)
    power, limit = 5e-3, math.radians(0.05)
    steps = nonlinear_phase_steps(span, power, limit)
    starts = np.concatenate(([0.0], np.cumsum(steps)[:-1]))
    phases = [
        span.gamma_manakov * power * math.exp(-ALPHA * z) * effective_length(h, ALPHA)
        for z, h in zip(starts, steps, strict=True)
    ]
    assert np.sum(steps) == pytest.approx(80e3, abs=1e-6)
    assert max(phases) <= limit * (1 + 1e-9)
    assert np.allclose(
        phases[:-1], limit, rtol=1e-9
    )  # every step but the last uses the full budget
    capped = nonlinear_phase_steps(span, power, limit, max_step=1e3)
    assert capped.max() <= 1e3 * (1 + 1e-12) and capped.size > steps.size
    linear = FiberSpan(length=80e3, alpha=ALPHA, beta2=BETA2, beta3=0.0, gamma=0.0)
    assert nonlinear_phase_steps(linear, power, limit).tolist() == [80e3]


def test_equal_phase_steps_and_centroid():
    span = FiberSpan(length=80e3, alpha=ALPHA, beta2=BETA2, beta3=0.0, gamma=1.3e-3)
    steps = equal_phase_steps(span, 8)
    starts = np.concatenate(([0.0], np.cumsum(steps)[:-1]))
    weights = [
        math.exp(-ALPHA * z) * effective_length(h, ALPHA)
        for z, h in zip(starts, steps, strict=True)
    ]
    assert np.sum(steps) == pytest.approx(80e3)
    assert np.allclose(weights, weights[0], rtol=1e-12)
    z = np.linspace(0, 80e3, 200001)
    density = np.exp(-ALPHA * z)
    centroid = np.trapezoid(z * density, z) / np.trapezoid(density, z) / 80e3
    assert nonlinear_centroid(80e3, ALPHA) == pytest.approx(centroid, rel=1e-6)
    assert nonlinear_centroid(1.0, ALPHA) == pytest.approx(0.5, abs=1e-5)


def test_backward_inverts_forward_without_noise():
    rng = np.random.default_rng(2)
    field = 0.05 * (rng.standard_normal((2, 4096)) + 1j * rng.standard_normal((2, 4096)))
    span = FiberSpan(length=80e3, alpha=ALPHA, beta2=BETA2, beta3=0.0, gamma=1.3e-3)
    propagator = ManakovPropagator(4096, 128e9, span, "cpu")
    steps = equal_phase_steps(span, 400)
    out = propagator.backward(propagator.forward(propagator.to_tensor(field), steps), steps)
    error = np.max(np.abs(out.numpy() - field)) / np.max(np.abs(field))
    assert error < 1e-4


def test_periodic_propagation_is_circularly_shift_equivariant():
    """A cyclic frame has no special edge: rotating the input rotates the output."""
    rng = np.random.default_rng(3)
    field = 0.05 * (rng.standard_normal((2, 4096)) + 1j * rng.standard_normal((2, 4096)))
    span = FiberSpan(length=80e3, alpha=ALPHA, beta2=BETA2, beta3=0.0, gamma=1.3e-3)
    steps = nonlinear_phase_steps(span, 5e-3, math.radians(0.1), 1e3)
    out = _propagate(field, 128e9, span, steps)
    rotated = _propagate(np.roll(field, 1000, axis=-1), 128e9, span, steps)
    assert np.max(np.abs(rotated - np.roll(out, 1000, axis=-1))) < 1e-12


def test_propagator_validates_field():
    span = FiberSpan(length=1e3, alpha=0.0, beta2=BETA2, beta3=0.0, gamma=0.0)
    propagator = ManakovPropagator(64, 128e9, span, "cpu")
    with pytest.raises(ValueError):
        propagator.forward(torch.zeros(2, 32, dtype=torch.complex128), np.array([1e3]))
    with pytest.raises(ValueError):
        propagator.run(torch.zeros(2, 64, dtype=torch.complex128), [1.0], [1.0])
