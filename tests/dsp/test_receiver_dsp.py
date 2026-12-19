"""Delay synchronisation, carrier phase and blind amplitude normalization."""

import numpy as np
import pytest

from optical_comm.dsp.chain import common_dsp, recover_symbols
from optical_comm.dsp.normalization import decision_aided_m2m4, m2m4
from optical_comm.dsp.phase import decision_directed_phase, fourth_power_phase, resolve_quadrant
from optical_comm.dsp.synchronization import align, estimate_delay
from optical_comm.simulation.config import load_channel_config
from optical_comm.simulation.transmitter.modulation import constellation, constellation_kurtosis
from optical_comm.simulation.transmitter.pulse_shaping import shape_symbols


def _qam(n, seed=0, order=16):
    return constellation(order)[np.random.default_rng(seed).integers(0, order, n)]


def _noise(n, snr_db, seed=1):
    rng = np.random.default_rng(seed)
    return np.sqrt(10 ** (-snr_db / 10) / 2) * (
        rng.standard_normal(n) + 1j * rng.standard_normal(n)
    )


@pytest.mark.parametrize("delay", [0, 7, -13, 1000])
def test_delay_estimate_is_phase_insensitive(delay):
    x = _qam(4096)
    y = np.roll(x, delay) * np.exp(1j * 2.1) + _noise(4096, 10)
    estimate = estimate_delay(y, x)
    assert estimate == delay
    assert np.allclose(align(np.roll(x, delay), estimate), x)


@pytest.mark.parametrize("order", [4, 16, 64])
@pytest.mark.parametrize("theta", [0.0, 0.3, 2.3, -2.9])
def test_phase_estimate_and_ambiguity(order, theta):
    x = _qam(8192, order=order)
    y = x * np.exp(1j * theta) + _noise(8192, 25)
    blind = fourth_power_phase(y)
    assert -np.pi / 4 < blind <= np.pi / 4
    quadrant = resolve_quadrant(y, x, blind)
    rotated = y * np.exp(-1j * (blind + quadrant * np.pi / 2))
    total = blind + quadrant * np.pi / 2 + decision_directed_phase(rotated, order)
    assert np.angle(np.exp(1j * (total - theta))) == pytest.approx(0.0, abs=5e-3)


def test_decision_directed_phase_is_exact_without_noise():
    x = _qam(2048)
    blind = fourth_power_phase(x * np.exp(1j * 0.2))
    assert abs(blind - 0.2) > 1e-4  # finite-frame self-noise of the fourth-power estimate
    rotated = x * np.exp(1j * (0.2 - blind))
    assert blind + decision_directed_phase(rotated, 16) == pytest.approx(0.2, abs=1e-12)


def test_decision_aided_m2m4_is_exact_without_noise_and_unbiased_with_noise():
    x = _qam(2**16)
    assert decision_aided_m2m4(3.0 * x, 16).signal_power == pytest.approx(9.0, rel=1e-12)
    plain = m2m4(3.0 * x, constellation_kurtosis(16)).signal_power
    assert abs(plain / 9.0 - 1) > 1e-5  # plain M2M4 is limited by the sample kurtosis
    gains = []
    for seed in range(8):
        y = 2.0 * _qam(2**16, seed=seed) + 2.0 * _noise(2**16, 12.0, seed=100 + seed)
        estimate = decision_aided_m2m4(y, 16)
        gains.append(np.sqrt(estimate.signal_power) / 2.0 - 1)
        assert estimate.snr_db == pytest.approx(12.0, abs=0.15)
    assert abs(np.mean(gains)) < 1e-3


def test_common_dsp_is_circularly_shift_equivariant():
    channel = load_channel_config("test_dp16qam_32gbd_3x80km")
    x = np.stack([_qam(4096, seed=6), _qam(4096, seed=7)])
    rx = 0.03 * shape_symbols(x, 2, channel.signal.rolloff) + 1e-3 * np.stack(
        [_noise(8192, 0.0, seed=8), _noise(8192, 0.0, seed=9)]
    )
    out = common_dsp(rx, x, channel).symbols
    shifted = common_dsp(np.roll(rx, 2 * 700, axis=-1), np.roll(x, 700, axis=-1), channel).symbols
    assert np.max(np.abs(shifted - np.roll(out, 700, axis=-1))) < 1e-10


def test_recover_symbols_undoes_delay_phase_and_gain():
    channel = load_channel_config("test_dp16qam_32gbd_3x80km")
    x = np.stack([_qam(4096, seed=4), _qam(4096, seed=5)])
    waveform = 0.03 * shape_symbols(x, 2, channel.signal.rolloff)
    waveform = np.roll(waveform, 2 * 5, axis=-1) * np.exp(1j * np.array([[1.0], [-2.5]]))
    out = recover_symbols(waveform, x, channel)
    assert out.delay_symbols == (5, 5)
    assert np.max(np.abs(out.symbols - x)) < 1e-10
    assert np.angle(np.exp(1j * (np.array(out.phase_rad) - [1.0, -2.5]))) == pytest.approx(
        [0, 0], abs=1e-10
    )
    assert out.signal_power == pytest.approx((0.03**2, 0.03**2), rel=1e-10)
    with pytest.raises(ValueError):
        recover_symbols(waveform[:, :-2], x, channel)
