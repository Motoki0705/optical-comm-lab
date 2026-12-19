"""RRC pulse shaping / matched filtering and ideal resampling."""

import numpy as np
import pytest

from optical_comm.dsp.filtering import (
    apply_frequency_response,
    ideal_lowpass,
    raised_cosine_spectrum,
    resample,
    rrc_frequency_response,
    rrc_impulse_response,
)
from optical_comm.simulation.transmitter.modulation import constellation
from optical_comm.simulation.transmitter.pulse_shaping import shape_symbols


def _symbols(n=2048, seed=0):
    return constellation(16)[np.random.default_rng(seed).integers(0, 16, (2, n))]


def _matched(waveform, sps, rolloff, span=None):
    response = rrc_frequency_response(waveform.shape[-1], sps, rolloff, span)
    return apply_frequency_response(waveform, response)[:, ::sps]


@pytest.mark.parametrize("sps", [2, 4, 8])
@pytest.mark.parametrize("rolloff", [0.0, 0.1, 0.5, 1.0])
def test_exact_rrc_is_nyquist_and_unit_power(sps, rolloff):
    symbols = _symbols()
    waveform = shape_symbols(symbols, sps, rolloff)
    assert np.mean(np.abs(waveform) ** 2) == pytest.approx(np.mean(np.abs(symbols) ** 2), rel=1e-12)
    assert np.max(np.abs(_matched(waveform, sps, rolloff) - symbols)) < 1e-12


def test_raised_cosine_folds_to_one():
    f = np.linspace(-0.5, 0.5, 1001)
    folded = sum(raised_cosine_spectrum(f + shift, 1.0, 0.3) for shift in (-2, -1, 0, 1, 2))
    assert np.allclose(folded, 1.0, atol=1e-14)


def test_truncated_rrc_converges_to_exact():
    symbols = _symbols(4096)
    errors = []
    for span in (16, 64, 256):
        waveform = shape_symbols(symbols, 4, 0.1, span)
        errors.append(np.mean(np.abs(_matched(waveform, 4, 0.1, span) - symbols) ** 2))
    assert errors[0] > errors[1] > errors[2]
    assert errors[0] < 1e-2 and errors[2] < 1e-4


def _rrc_regular(t, beta):
    return (np.sin(np.pi * t * (1 - beta)) + 4 * beta * t * np.cos(np.pi * t * (1 + beta))) / (
        np.pi * t * (1 - (4 * beta * t) ** 2)
    )


def test_rrc_taps_are_continuous_at_singular_points():
    sps, beta = 4, 0.25  # t = 1/(4 beta) = 1 symbol lands on a tap
    taps = rrc_impulse_response(sps, beta, 8)
    centre = taps.size // 2
    for t, value in [(1.0, taps[centre + sps]), (-1.0, taps[centre - sps]), (0.0, taps[centre])]:
        nearby = (
            0.5 * (_rrc_regular(t + 1e-6, beta) + _rrc_regular(t - 1e-6, beta))
            if t
            else (_rrc_regular(1e-7, beta))
        )
        assert value == pytest.approx(nearby, abs=1e-6)


def test_resample_round_trip_and_band_limited_samples():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((2, 512)) + 1j * rng.standard_normal((2, 512))
    up = resample(x, 2048)
    assert np.allclose(up[:, ::4], x, atol=1e-12)
    assert np.allclose(resample(up, 512), x, atol=1e-12)


def test_ideal_lowpass_removes_out_of_band_tone():
    n, fs = 1024, 128e9
    t = np.arange(n) / fs
    inband = np.exp(2j * np.pi * 10e9 * t)
    outband = np.exp(2j * np.pi * 40e9 * t)
    filtered = ideal_lowpass(np.stack([inband + outband]), fs, 32e9)
    assert np.allclose(filtered[0], inband, atol=1e-12)
