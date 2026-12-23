"""Error decomposition and correlation on signals whose answer is known."""

import numpy as np
import pytest

from optical_comm.simulation.transmitter.modulation import constellation
from optical_comm.visualization import residual

RNG = np.random.default_rng(3)
N = 200_000


def _symbols(shape):
    return RNG.choice(constellation(16), shape)


def test_rotation_and_gain_are_separated():
    tx = _symbols((2, 500))
    radial, tangential = residual.error_components(1.1 * tx, tx)
    assert np.allclose(radial, 0.1 * np.abs(tx)) and np.allclose(tangential, 0)
    radial, tangential = residual.error_components(tx * np.exp(0.2j), tx)
    assert np.allclose(radial, np.abs(tx) * (np.cos(0.2) - 1))
    assert np.allclose(tangential, np.abs(tx) * np.sin(0.2))


def test_phase_noise_grows_with_the_ring_and_white_noise_does_not():
    tx = _symbols((2, N))
    white = 0.05 * (RNG.standard_normal(tx.shape) + 1j * RNG.standard_normal(tx.shape))
    rings = residual.ring_errors(tx * np.exp(0.1j * RNG.standard_normal(tx.shape)) + white, tx)
    assert np.allclose(rings.radius, np.sqrt([0.2, 1.0, 1.8]), atol=1e-4)
    assert rings.count.sum() == tx.size
    assert np.allclose(rings.radial_std, 0.05, rtol=0.05)
    assert np.allclose(rings.tangential_std, np.hypot(0.05, 0.1 * rings.radius), rtol=0.03)


def test_point_covariance_recovers_the_applied_noise():
    tx = _symbols((2, N))
    noise = 0.02 + 0.1 * RNG.standard_normal(tx.shape) + 0.03j * RNG.standard_normal(tx.shape)
    points = residual.point_errors(tx + noise, tx)
    assert points.point.size == 16
    assert np.allclose(points.mean, [0.02, 0.0], atol=0.004)
    assert np.allclose(points.covariance, np.diag([0.1**2, 0.03**2]), atol=5e-4)


def test_correlation_of_an_ar1_process_decays_geometrically():
    rho, drive = 0.8, RNG.standard_normal((4, N))
    x = np.empty_like(drive)
    x[:, 0] = drive[:, 0]
    for n in range(1, N):
        x[:, n] = rho * x[:, n - 1] + drive[:, n]
    corr = residual.correlation(x, x, 10)
    assert corr.shape == (4, 21)
    assert np.allclose(corr[:, 10], 1.0)
    assert np.allclose(corr, corr[:, ::-1])
    assert np.allclose(corr[:, 10:], rho ** np.arange(11), atol=0.03)


def test_correlation_lag_sign_and_input_checks():
    a = RNG.standard_normal((1, 5000))
    delayed = np.roll(a, 3, axis=-1)  # delayed[n + 3] = a[n]
    corr = residual.correlation(a, delayed, 5)
    assert int(np.argmax(corr[0])) - 5 == 3
    with pytest.raises(ValueError):
        residual.correlation(a, a[:, :10], 5)
    with pytest.raises(ValueError):
        residual.correlation(a, a, 5000)


def test_exceedance_counts_values_above_each_level():
    values = np.array([[0.5, 1.0], [1.5, 2.5]])
    assert residual.exceedance(values, np.array([0.0, 1.0, 2.0, 3.0])).tolist() == [
        1.0,
        0.5,
        0.25,
        0.0,
    ]


def test_boundary_distance_is_one_at_the_boundary_and_two_at_the_neighbour():
    levels = np.unique(constellation(16).real)
    step = levels[1] - levels[0]
    error = np.array([step / 2 - 1j * step, 0.25j * step])
    assert np.allclose(residual.boundary_distance(error, 16), [[1.0, 0.0], [2.0, 0.5]])
