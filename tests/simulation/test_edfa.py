"""ASE power spectral density, noise statistics and oversampling-consistent noise draws."""

import math

import numpy as np
import pytest

from optical_comm.dsp.filtering import resample
from optical_comm.simulation.amplifier.edfa import (
    ase_noise,
    ase_psd_per_polarization,
    ase_snr_db,
    spectral_draw_order,
)
from optical_comm.simulation.config import PLANCK_CONSTANT, SPEED_OF_LIGHT


def test_psd_formula():
    nu = SPEED_OF_LIGHT / 1550e-9
    gain, nf_db = 10**1.6, 5.0
    expected = (10**0.5 * gain - 1) * PLANCK_CONSTANT * nu / 2
    assert ase_psd_per_polarization(nf_db, gain, nu) == pytest.approx(expected, rel=1e-14)
    assert ase_psd_per_polarization(0.0, 1.0, nu) == 0.0  # noiseless unit-gain amplifier
    with pytest.raises(ValueError):
        ase_psd_per_polarization(5.0, 0.5, nu)


def test_snr_formula_for_common_channel():
    nu = SPEED_OF_LIGHT / 1550e-9
    psd = ase_psd_per_polarization(5.0, 10**1.6, nu)
    snr = ase_snr_db(1e-3, psd, 20, 32e9)
    assert snr == pytest.approx(10 * math.log10(0.5e-3 / (20 * psd * 32e9)), abs=1e-12)
    assert snr == pytest.approx(19.895, abs=0.01)


def test_noise_statistics():
    n, fs, psd = 2**16, 128e9, 1e-17
    generators = [np.random.default_rng(s) for s in (1, 2)]
    noise = ase_noise(n, fs, psd, generators)
    variance = psd * fs
    # mean |n|^2 of 2^16 exponential samples: relative standard error 1/256; allow 5 sigma.
    assert np.mean(np.abs(noise) ** 2, axis=1) == pytest.approx([variance, variance], rel=5 / 256)
    assert abs(np.mean(noise[0] ** 2)) < 5 * variance / 256  # circular
    assert abs(np.mean(noise[0] * np.conj(noise[1]))) < 5 * variance / 256  # independent pols
    spectrum = np.abs(np.fft.fft(noise[0])) ** 2
    low, high = spectrum[: n // 4].mean(), spectrum[n // 4 : n // 2].mean()
    assert low == pytest.approx(high, rel=0.05)  # white


def test_draw_order_is_a_centre_out_ranking():
    order = spectral_draw_order(8)  # bins 0..3, -4..-1
    assert order.tolist() == [0, 1, 3, 5, 8, 6, 4, 2]


def test_same_seed_gives_same_noise_in_common_band_for_any_oversampling():
    n_symbols, rs, psd = 1024, 32e9, 1e-17
    low = ase_noise(4 * n_symbols, 4 * rs, psd, [np.random.default_rng(7)])
    high = ase_noise(8 * n_symbols, 8 * rs, psd, [np.random.default_rng(7)])
    assert np.allclose(resample(high, 4 * n_symbols), low, rtol=0, atol=1e-12 * np.abs(low).max())
