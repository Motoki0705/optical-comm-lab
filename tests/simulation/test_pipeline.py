"""End-to-end frame simulation: analytic limits, noise theory, determinism and contract."""

import json
import math

import numpy as np
import pytest

from optical_comm.dsp.chain import common_dsp, recover_symbols
from optical_comm.dsp.filtering import apply_frequency_response, rrc_frequency_response
from optical_comm.simulation.config import load_channel_config
from optical_comm.simulation.pipeline import simulate_frame
from optical_comm.simulation.transmitter.pulse_shaping import shape_symbols

TEST = load_channel_config("test_dp16qam_32gbd_3x80km")
N = 4096
NO_NOISE = {"amplifier": {"ase": False}}
LINEAR = {"fiber": {"gamma_per_w_km": 0.0}}


def _channel(*overrides):
    merged: dict = {}
    for override in overrides:
        for section, values in override.items():
            merged.setdefault(section, {}).update(values)
    return TEST.with_overrides(merged)


def _nmse(y, x):
    return float(np.mean(np.abs(y - x) ** 2) / np.mean(np.abs(x) ** 2))


def _snr_db(y, x):
    return -10 * math.log10(_nmse(y, x))


def test_contract_shapes_dtypes_and_meta():
    frame = simulate_frame(TEST, 2.0, N, np.random.SeedSequence(1), device="cpu")
    assert frame.tx_bits.shape == (2, N, 4) and frame.tx_bits.dtype == np.uint8
    assert frame.tx_symbols.shape == (2, N) and frame.tx_symbols.dtype == np.complex128
    assert frame.rx_predsp.shape == (2, 2 * N) and frame.rx_predsp.dtype == np.complex64
    assert frame.rx_dsp.shape == (2, N) and frame.rx_dsp.dtype == np.complex64
    assert np.mean(np.abs(frame.tx_symbols) ** 2) == pytest.approx(1.0, abs=0.02)
    meta = json.loads(json.dumps(frame.meta))
    assert meta["config_hash"] == TEST.config_hash()
    assert meta["dsp"]["delay_symbols"] == [0, 0]
    assert meta["dsp"]["label_use"]["amplitude_normalization"] is False
    assert meta["seed"]["spawn_key"] == [] and meta["seed"]["entropy"] == "1"


def test_identity_channel_returns_transmitted_symbols():
    channel = _channel(
        {"fiber": {"alpha_db_per_km": 0.0, "dispersion_ps_per_nm_km": 0.0, "gamma_per_w_km": 0.0}},
        NO_NOISE,
    )
    power_dbm = 3.0
    frame = simulate_frame(channel, power_dbm, N, np.random.SeedSequence(2), device="cpu")
    assert np.max(np.abs(frame.rx_dsp - frame.tx_symbols)) < 1e-6
    # rx_predsp is the launched field at sps_store in sqrt(W) (complex64 storage precision).
    amplitude = math.sqrt(1e-3 * 10 ** (power_dbm / 10) / 2)
    expected = amplitude * shape_symbols(frame.tx_symbols, 2, channel.signal.rolloff)
    assert np.max(np.abs(frame.rx_predsp - expected)) < 1e-6 * amplitude
    # The matched filter at sps_store round-trips it to the symbols.
    response = rrc_frequency_response(2 * N, 2, channel.signal.rolloff)
    back = apply_frequency_response(frame.rx_predsp.astype(np.complex128), response)[:, ::2]
    assert np.max(np.abs(back / amplitude - frame.tx_symbols)) < 1e-6


@pytest.mark.parametrize("precision,limit", [("complex128", 1e-12), ("complex64", 1e-9)])
def test_linear_limit_cdc_recovers_symbols(precision, limit):
    channel = _channel(LINEAR, NO_NOISE, {"ssfm": {"precision": precision}})
    frame = simulate_frame(channel, 4.0, N, np.random.SeedSequence(3), device="cpu")
    assert _nmse(frame.rx_dsp, frame.tx_symbols) < limit
    # Without CDC the dispersion of 3 x 80 km destroys the constellation.
    raw = recover_symbols(frame.rx_predsp, frame.tx_symbols, channel)
    assert _nmse(raw.symbols, frame.tx_symbols) > 0.1


def test_precompensation_splits_dispersion_between_tx_and_rx():
    channel = _channel(LINEAR, NO_NOISE, {"signal": {"precompensation_fraction": 0.5}})
    frame = simulate_frame(channel, 0.0, N, np.random.SeedSequence(4), device="cpu")
    assert frame.meta["receiver"]["cdc_length_m"] == pytest.approx(channel.link_length / 2)
    assert _nmse(frame.rx_dsp, frame.tx_symbols) < 1e-8


def test_noise_only_snr_matches_ase_theory():
    """gamma = 0 with ASE: SNR after the common DSP equals (P/2) / (N_span S_ASE Rs).

    With n = 2 x 2^15 complex samples, the mean error power has relative standard
    error 1/sqrt(n), i.e. 4.343/sqrt(n) = 0.017 dB; blind normalization and phase
    estimation add < 0.002 dB at 22 dB SNR. Tolerance: 4 sigma = 0.07 dB.
    """
    n_symbols = 2**15
    frame = simulate_frame(
        _channel(LINEAR), -6.0, n_symbols, np.random.SeedSequence(5), device="cpu"
    )
    theory = frame.meta["amplifier"]["snr_ase_theory_db"]
    sigma = 10 / math.log(10) / math.sqrt(2 * n_symbols)
    assert _snr_db(frame.rx_dsp, frame.tx_symbols) == pytest.approx(theory, abs=4 * sigma)
    assert np.mean(frame.meta["dsp"]["snr_m2m4_db"]) == pytest.approx(theory, abs=0.15)


def test_same_seed_is_bit_identical_and_seed_object_is_not_consumed():
    seed = np.random.SeedSequence(11)
    first = simulate_frame(TEST, 3.0, N, seed, device="cpu")
    seed.spawn(3)  # caller-side spawning must not change the frame
    second = simulate_frame(TEST, 3.0, N, seed, device="cpu")
    for name in ("tx_bits", "tx_symbols", "rx_predsp", "rx_dsp"):
        assert np.array_equal(getattr(first, name), getattr(second, name)), name


def test_different_frames_have_independent_bits_and_noise():
    channel = _channel(LINEAR)
    a = simulate_frame(channel, 0.0, N, np.random.SeedSequence(21), device="cpu")
    b = simulate_frame(channel, 0.0, N, np.random.SeedSequence(22), device="cpu")
    n_bits = a.tx_bits.size
    for left, right in [(a.tx_bits, b.tx_bits), (a.tx_bits[0], a.tx_bits[1])]:
        agreement = np.mean(left == right)
        assert abs(agreement - 0.5) < 4 * 0.5 / math.sqrt(left.size)
    noise_a, noise_b = a.rx_dsp - a.tx_symbols, b.rx_dsp - b.tx_symbols
    n = noise_a.size
    rho = np.abs(np.vdot(noise_a, noise_b)) / np.sqrt(
        np.vdot(noise_a, noise_a).real * np.vdot(noise_b, noise_b).real
    )
    assert rho < 4 / math.sqrt(n)
    rho_pol = np.abs(np.vdot(noise_a[0], noise_a[1])) / np.sqrt(
        np.vdot(noise_a[0], noise_a[0]).real * np.vdot(noise_a[1], noise_a[1]).real
    )
    assert rho_pol < 4 / math.sqrt(n / 2)
    assert n_bits == 2 * N * 4


def test_rx_dsp_is_reproducible_from_stored_rx_predsp():
    frame = simulate_frame(TEST, 5.0, N, np.random.SeedSequence(6), device="cpu")
    again = common_dsp(frame.rx_predsp, frame.tx_symbols, TEST)
    assert np.array_equal(again.symbols.astype(np.complex64), frame.rx_dsp)


def test_kerr_distortion_grows_with_power_and_mean_phase_is_positive():
    channel = _channel(NO_NOISE)
    low = simulate_frame(channel, 0.0, N, np.random.SeedSequence(7), device="cpu")
    high = simulate_frame(channel, 6.0, N, np.random.SeedSequence(7), device="cpu")
    assert _snr_db(high.rx_dsp, high.tx_symbols) < _snr_db(low.rx_dsp, low.tx_symbols) - 10
    # Removed phase ~ +1.5 (8/9) gamma P L_eff N_span for dispersed (Gaussian-like) signals.
    leff = -math.expm1(-channel.alpha * channel.span_length) / channel.alpha
    mean_phase = 8 / 9 * channel.gamma * 1e-3 * 10**0.6 * leff * channel.fiber.n_spans
    removed = np.mean(high.meta["dsp"]["phase_rad"])
    assert 1.2 * mean_phase < removed < 1.6 * mean_phase


def test_wdm_neighbours_are_filtered_and_cause_xpm():
    wdm = {"signal": {"n_channels": 3, "channel_spacing_ghz": 50.0, "sps_sim": 8}}
    single = {"signal": {"sps_sim": 8}}
    linear_wdm = simulate_frame(
        _channel(wdm, LINEAR, NO_NOISE), 0.0, N, np.random.SeedSequence(8), device="cpu"
    )
    assert _nmse(linear_wdm.rx_dsp, linear_wdm.tx_symbols) < 1e-8
    seed = np.random.SeedSequence(9)
    one = simulate_frame(_channel(single, NO_NOISE), 4.0, N, seed, device="cpu")
    three = simulate_frame(_channel(wdm, NO_NOISE), 4.0, N, seed, device="cpu")
    assert np.array_equal(one.tx_symbols, three.tx_symbols)
    assert _snr_db(three.rx_dsp, three.tx_symbols) < _snr_db(one.rx_dsp, one.tx_symbols) - 1.0


def test_invalid_requests_raise():
    with pytest.raises(ValueError):
        simulate_frame(TEST, float("nan"), N, np.random.SeedSequence(1), device="cpu")
    with pytest.raises(ValueError):
        simulate_frame(TEST, 0.0, 8, np.random.SeedSequence(1), device="cpu")
    wdm = _channel({"signal": {"n_channels": 3, "channel_spacing_ghz": 50.0, "sps_sim": 8}})
    with pytest.raises(ValueError, match="integer number of frequency bins"):
        simulate_frame(wdm, 0.0, 1000, np.random.SeedSequence(1), device="cpu")


@pytest.mark.gpu
def test_gpu_matches_cpu_and_is_deterministic():
    seed = np.random.SeedSequence(12)
    cpu = simulate_frame(TEST, 5.0, N, seed, device="cpu")
    gpu = simulate_frame(TEST, 5.0, N, seed, device="cuda")
    gpu_again = simulate_frame(TEST, 5.0, N, seed, device="cuda")
    assert np.array_equal(gpu.rx_predsp, gpu_again.rx_predsp)
    assert np.array_equal(cpu.tx_bits, gpu.tx_bits)
    assert np.max(np.abs(cpu.rx_dsp - gpu.rx_dsp)) < 1e-5
