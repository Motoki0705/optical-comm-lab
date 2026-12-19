"""PDM CO-OFDM: configuration, subcarrier plan, transmitter, receiver DSP, pipeline and DBP."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from optical_comm.baselines.dbp import DbpConfig, dbp_equalize, select_dbp_parameters
from optical_comm.dsp.filtering import resample
from optical_comm.simulation.channels import load_channel, simulator_for
from optical_comm.simulation.config import ChannelConfig, load_channel_config
from optical_comm.simulation.ofdm.config import OfdmChannelConfig, load_ofdm_channel_config
from optical_comm.simulation.ofdm.pipeline import simulate_ofdm_frame
from optical_comm.simulation.ofdm.receiver import (
    estimate_timing,
    estimation_window,
    ofdm_dsp,
    ofdm_recover,
    predicted_awgn_snr_db,
)
from optical_comm.simulation.ofdm.transmitter import (
    frame_grid,
    frame_samples,
    ofdm_demodulate,
    ofdm_modulate,
    pilot_symbols,
    subcarrier_plan,
    training_sequences,
    transmit_ofdm,
)
from optical_comm.simulation.pipeline import simulate_frame
from optical_comm.simulation.transmitter.modulation import bits_to_symbols

TEST = "ofdm_test_16qam_20gsps_2x100km"
PAPER = "ofdm_ltne_16qam_20gsps_5x100km"
COMMON = "ofdm_dp16qam_32gsps_20x80km"
LOSSLESS = {"alpha_db_per_km": 0.0, "dispersion_ps_per_nm_km": 0.0, "gamma_per_w_km": 0.0}


def _channel(**overrides: dict) -> OfdmChannelConfig:
    channel = load_ofdm_channel_config(TEST)
    return channel.with_overrides(overrides) if overrides else channel


def _seed(*keys: int) -> np.random.SeedSequence:
    return np.random.SeedSequence(20261219, spawn_key=(7, *keys))


def _nmse_db(y: np.ndarray, x: np.ndarray) -> float:
    return float(10 * np.log10(np.sum(np.abs(y - x) ** 2) / np.sum(np.abs(x) ** 2)))


def _snr_db(y: np.ndarray, x: np.ndarray) -> float:
    return -_nmse_db(y, x)


K = load_ofdm_channel_config(TEST).ofdm.n_data


# ----- configuration -----------------------------------------------------------------
def test_channel_files_load_as_ofdm_and_single_carrier_loader_refuses():
    for name in (TEST, PAPER, COMMON):
        channel = load_channel(name)
        assert isinstance(channel, OfdmChannelConfig)
        assert channel == load_ofdm_channel_config(name)
        assert simulator_for(channel) is simulate_ofdm_frame
        with pytest.raises(ValueError, match="OFDM channel"):
            load_channel_config(name)
    single = load_channel("sc_dp16qam_32gbd_20x80km")
    assert isinstance(single, ChannelConfig) and simulator_for(single) is simulate_frame
    assert single == load_channel_config("sc_dp16qam_32gbd_20x80km")
    with pytest.raises(ValueError, match="no 'ofdm' section"):
        load_ofdm_channel_config("sc_dp16qam_32gbd_20x80km")


def test_paper_condition_numbers():
    channel = load_ofdm_channel_config(PAPER)
    cfg = channel.ofdm
    assert (cfg.fft_size, cfg.n_used, cfg.n_data, cfg.pilot_subcarriers) == (256, 216, 196, 20)
    assert cfg.subcarrier_spacing_hz == pytest.approx(78.125e6)
    assert cfg.occupied_bandwidth_hz == pytest.approx(16.875e9)
    assert channel.carrier_frequency == pytest.approx(193.1e12, abs=0.1e9)
    gamma = 2 * math.pi * 2.6e-20 * channel.carrier_frequency / (299_792_458.0 * 80e-12)
    assert channel.gamma == pytest.approx(gamma, rel=1e-4)
    assert channel.span_gain == pytest.approx(100.0)  # 20 dB per 100 km span
    assert (cfg.n_channels, cfg.channel_spacing_ghz) == (5, 50.0)
    common = load_ofdm_channel_config(COMMON)
    single = load_channel_config("sc_dp16qam_32gbd_20x80km")
    assert common.to_dict()["fiber"] == single.to_dict()["fiber"]
    assert common.amplifier == single.amplifier and common.ssfm == single.ssfm
    assert common.beta2 == single.beta2 and common.symbol_rate == 32e9


def test_ofdm_hash_is_stable_and_physical():
    channel = _channel()
    data = channel.to_dict()
    renamed = OfdmChannelConfig.from_dict({**data, "name": "other", "description": "x"})
    assert renamed.config_hash() == channel.config_hash()
    data["ofdm"]["sample_rate_gsps"] = 20  # int vs float
    assert OfdmChannelConfig.from_dict(data).config_hash() == channel.config_hash()
    for section, field, value in (
        ("ofdm", "cyclic_prefix", 16),
        ("ofdm", "estimate_half_width", 4),
        ("fiber", "n_spans", 3),
        ("ssfm", "precision", "complex64"),
    ):
        changed = channel.with_overrides({section: {field: value}})
        assert changed.config_hash() != channel.config_hash()


def test_ofdm_config_rejects_invalid_and_unmodelled_requests():
    data = _channel().to_dict()
    for field, value in (
        ("training_symbols", 3),
        ("pilot_subcarriers", 216),
        ("cyclic_prefix", 256),
        ("oversampling_store", 1),
    ):
        bad = json.loads(json.dumps(data))
        bad["ofdm"][field] = value
        with pytest.raises(ValueError):
            OfdmChannelConfig.from_dict(bad)
    wdm = json.loads(json.dumps(data))
    wdm["ofdm"].update(n_channels=5, oversampling_sim=8)  # 4 x 50 + 20 GHz > 160 GS/s
    with pytest.raises(ValueError, match="does not fit"):
        OfdmChannelConfig.from_dict(wdm)
    impaired = json.loads(json.dumps(data))
    impaired["ofdm"]["laser_linewidth_hz"] = 2e5
    with pytest.raises(ValueError, match="not modelled"):
        OfdmChannelConfig.from_dict(impaired)
    impaired["ofdm"]["laser_linewidth_hz"] = 0.0
    assert OfdmChannelConfig.from_dict(impaired) == _channel()
    with pytest.raises(ValueError, match="unknown"):
        OfdmChannelConfig.from_dict({**data, "ofdm": {**data["ofdm"], "extra": 1}})


# ----- subcarrier plan and modulation -------------------------------------------------
def test_subcarrier_plan():
    cfg = _channel().ofdm
    plan = subcarrier_plan(cfg)
    assert plan.used[0] == -108 and plan.used[-1] == 107 and plan.used.size == 216
    assert 0 in plan.used  # no DC null
    assert plan.pilots.size == 20 and plan.data.size == 196
    assert np.all(np.diff(plan.data) > 0)  # ascending frequency
    assert set(plan.pilots) | set(plan.data) == set(plan.used)
    assert not set(plan.pilots) & set(plan.data)
    assert set(np.diff(plan.pilot_pos)) <= {10, 11}


def test_modulation_round_trip_power_and_cyclic_prefix():
    cfg = _channel().ofdm
    rng = np.random.default_rng(0)
    grid = rng.standard_normal((2, 6, cfg.n_used)) + 1j * rng.standard_normal((2, 6, cfg.n_used))
    samples = ofdm_modulate(cfg, grid)
    assert samples.shape == (2, 6 * cfg.symbol_samples)
    np.testing.assert_allclose(ofdm_demodulate(cfg, samples), grid, atol=1e-12)
    blocks = samples.reshape(2, 6, cfg.symbol_samples)
    np.testing.assert_array_equal(
        blocks[..., : cfg.cyclic_prefix], blocks[..., -cfg.cyclic_prefix :]
    )
    # unit-modulus subcarriers: unit power per sample over each FFT window (Parseval)
    unit = np.exp(2j * np.pi * rng.random((2, 6, cfg.n_used)))
    useful = ofdm_modulate(cfg, unit).reshape(2, 6, cfg.symbol_samples)[..., cfg.cyclic_prefix :]
    np.testing.assert_allclose(np.mean(np.abs(useful) ** 2, axis=-1), 1.0, rtol=1e-12)


def test_known_sequences_are_fixed_unit_modulus_and_prefix_stable():
    cfg = _channel().ofdm
    training = training_sequences(cfg)
    assert training.shape == (4, 2, cfg.n_used)
    np.testing.assert_allclose(np.abs(training), 1.0)
    np.testing.assert_array_equal(training, training_sequences(cfg))
    np.testing.assert_array_equal(pilot_symbols(cfg, 5), pilot_symbols(cfg, 12)[:, :5])
    pilots = pilot_symbols(cfg, 12)
    assert not np.allclose(pilots[:, 0], pilots[:, 1])  # pilots change between symbols
    grid = frame_grid(cfg, np.zeros((2, 3, cfg.n_data), np.complex128))
    np.testing.assert_array_equal(grid[0, 0], grid[0, 1])  # (Tx, Ty) then (Tx, -Ty)
    np.testing.assert_array_equal(grid[1, 0], -grid[1, 1])


def test_transmitter_shapes_power_labels_and_band():
    channel = _channel()
    cfg = channel.ofdm
    bits, symbols, field = transmit_ofdm(channel, 3.0, 16 * K, _seed(1))
    n_frame = frame_samples(cfg, 16)
    assert bits.shape == (2, 16, K, 4) and symbols.shape == (2, 16, K)
    assert field.shape == (2, n_frame * cfg.oversampling_sim)
    np.testing.assert_array_equal(bits_to_symbols(bits, 16), symbols)
    power = np.mean(np.sum(np.abs(field) ** 2, axis=0))
    assert power == pytest.approx(1e-3 * 10**0.3, rel=0.03)
    spectrum = np.abs(np.fft.fft(field, axis=-1)) ** 2
    freq = np.fft.fftfreq(field.shape[-1], d=1.0 / (cfg.oversampling_sim * channel.symbol_rate))
    assert spectrum[:, np.abs(freq) > cfg.sample_rate_hz / 2].max() < 1e-20 * spectrum.max()
    with pytest.raises(ValueError, match="multiple"):
        transmit_ofdm(channel, 0.0, 16 * K + 1, _seed(1))


# ----- receiver -----------------------------------------------------------------------
def _stored_rate(channel: OfdmChannelConfig, symbols: np.ndarray, power_dbm: float) -> np.ndarray:
    cfg = channel.ofdm
    baseband = math.sqrt(1e-3 * 10 ** (power_dbm / 10) / 2) * ofdm_modulate(
        cfg, frame_grid(cfg, symbols)
    )
    return resample(baseband, baseband.shape[-1] * cfg.oversampling_store)


def test_receiver_is_exact_without_impairments_and_undoes_timing_rotation_and_phase():
    channel = _channel()
    cfg = channel.ofdm
    _, symbols, _ = transmit_ofdm(channel, 0.0, 12 * K, _seed(2))
    field = _stored_rate(channel, symbols, 0.0)
    out = ofdm_recover(field, channel)
    assert out.symbols.shape == (2, 12, K) and out.delay_samples == 0
    assert np.abs(out.symbols - symbols).max() < 1e-12

    theta, chi = 0.7, -0.4  # polarization rotation and a common phase
    rotation = np.array(
        [[np.cos(theta), -np.sin(theta) * np.exp(1j * chi)], [np.sin(theta), np.cos(theta)]]
    )
    rotated = np.exp(0.9j) * (rotation @ field)
    assert np.abs(ofdm_recover(rotated, channel).symbols - symbols).max() < 1e-10

    for delay in (37, -201):
        shifted = np.roll(field, delay * cfg.oversampling_store, axis=-1)
        decimated = resample(shifted, shifted.shape[-1] // cfg.oversampling_store)
        assert estimate_timing(decimated, cfg) == delay
        assert np.abs(ofdm_recover(shifted, channel).symbols - symbols).max() < 1e-10

    phases = np.random.default_rng(3).uniform(-0.5, 0.5, 12)
    per_sample = np.concatenate(
        [np.zeros(cfg.training_symbols * cfg.symbol_samples), np.repeat(phases, cfg.symbol_samples)]
    )
    dac = resample(field, field.shape[-1] // cfg.oversampling_store) * np.exp(1j * per_sample)
    out = ofdm_recover(resample(dac, field.shape[-1]), channel)
    np.testing.assert_allclose(out.common_phase_rad, phases, atol=1e-10)
    assert np.abs(out.symbols - symbols).max() < 1e-10


def test_estimation_window_and_awgn_prediction():
    cfg = load_ofdm_channel_config(PAPER).ofdm
    window = estimation_window(cfg)
    assert window[0] == 9 and window[8] == 17 and window[100] == 17 and window[-1] == 9
    penalty = 20.0 - predicted_awgn_snr_db(20.0, cfg)
    assert 0.10 < penalty < 0.13
    more = load_ofdm_channel_config(PAPER).with_overrides({"ofdm": {"training_symbols": 16}})
    assert 20.0 - predicted_awgn_snr_db(20.0, more.ofdm) < penalty


# ----- pipeline -------------------------------------------------------------------------
def test_back_to_back_and_linear_limit_are_exact():
    b2b = _channel(fiber=LOSSLESS, amplifier={"ase": False})
    frame = simulate_ofdm_frame(b2b, 3.0, 12 * K, _seed(4), "cpu")
    assert frame.rx_dsp.shape == (2, 12, K) and frame.rx_dsp.dtype == np.complex64
    assert np.abs(frame.rx_dsp - frame.tx_symbols).max() < 1e-5
    linear = _channel(fiber={"gamma_per_w_km": 0.0}, amplifier={"ase": False})
    frame = simulate_ofdm_frame(linear, 3.0, 12 * K, _seed(4), "cpu")
    assert _nmse_db(frame.rx_dsp, frame.tx_symbols) < -90.0


def test_noise_only_snr_matches_the_prediction():
    noisy = _channel(fiber={"gamma_per_w_km": 0.0})
    frames = [simulate_ofdm_frame(noisy, -6.0, 64 * K, _seed(5, j), "cpu") for j in range(2)]
    error = sum(np.sum(np.abs(f.rx_dsp - f.tx_symbols) ** 2) for f in frames)
    signal = sum(np.sum(np.abs(f.tx_symbols) ** 2) for f in frames)
    snr = 10 * np.log10(signal / error)
    predicted = frames[0].meta["amplifier"]["snr_awgn_after_dsp_predicted_db"]
    theory = frames[0].meta["amplifier"]["snr_ase_theory_db"]
    assert predicted == pytest.approx(theory - 0.118, abs=0.01)
    assert abs(snr - predicted) < 0.12  # about 4 sigma for 2 x 2 x 12544 symbols


def test_determinism_seed_use_and_meta():
    channel = _channel()
    seed = _seed(6)
    first = simulate_ofdm_frame(channel, 4.0, 8 * K, seed, "cpu")
    second = simulate_ofdm_frame(channel, 4.0, 8 * K, seed, "cpu")
    for name in ("tx_bits", "tx_symbols", "rx_predsp", "rx_dsp"):
        np.testing.assert_array_equal(getattr(first, name), getattr(second, name))
    assert seed.n_children_spawned == 0
    other = simulate_ofdm_frame(channel, 4.0, 8 * K, _seed(7), "cpu")
    assert 0.4 < np.mean(other.tx_bits == first.tx_bits) < 0.6
    meta = json.loads(json.dumps(first.meta))
    assert meta["waveform"] == "pdm_co_ofdm" and meta["ofdm_symbols"] == 8
    assert meta["dsp"]["label_use"].startswith("none")
    assert meta["config_hash"] == channel.config_hash()
    np.testing.assert_array_equal(
        ofdm_dsp(first.rx_predsp, channel).symbols.astype(np.complex64), first.rx_dsp
    )


def test_kerr_distortion_grows_with_power_and_wdm_neighbours():
    clean = _channel(fiber={"n_spans": 1}, amplifier={"ase": False})
    low = simulate_ofdm_frame(clean, 2.0, 8 * K, _seed(8), "cpu")
    high = simulate_ofdm_frame(clean, 8.0, 8 * K, _seed(8), "cpu")
    assert _snr_db(high.rx_dsp, high.tx_symbols) < _snr_db(low.rx_dsp, low.tx_symbols) - 8
    wdm = clean.with_overrides({"ofdm": {"n_channels": 3, "oversampling_sim": 8}})
    linear = wdm.with_overrides({"fiber": {"gamma_per_w_km": 0.0}})
    frame = simulate_ofdm_frame(linear, 8.0, 8 * K, _seed(8), "cpu")
    assert _nmse_db(frame.rx_dsp, frame.tx_symbols) < -90.0  # neighbours removed exactly
    loaded = simulate_ofdm_frame(wdm, 8.0, 8 * K, _seed(8), "cpu")
    assert _snr_db(loaded.rx_dsp, loaded.tx_symbols) < _snr_db(high.rx_dsp, high.tx_symbols) - 0.5
    assert loaded.meta["wdm"]["frame_bins_per_spacing"] == pytest.approx(
        round(loaded.meta["wdm"]["frame_bins_per_spacing"])
    )


def test_invalid_requests_are_rejected():
    channel = _channel()
    with pytest.raises(ValueError, match="multiple"):
        simulate_ofdm_frame(channel, 0.0, 100, _seed(9), "cpu")
    with pytest.raises(ValueError, match="finite"):
        simulate_ofdm_frame(channel, math.nan, 8 * K, _seed(9), "cpu")
    with pytest.raises(TypeError):
        simulate_ofdm_frame(
            load_channel_config("test_dp16qam_32gbd_3x80km"), 0.0, K, _seed(9), "cpu"
        )


# ----- DBP ----------------------------------------------------------------------------
def test_dbp_on_ofdm_frames():
    channel = _channel(fiber={"n_spans": 1}, amplifier={"ase": False})
    frame = simulate_ofdm_frame(channel, 8.0, 8 * K, _seed(10), "cpu")
    cdc = dbp_equalize(frame.rx_predsp, frame.tx_symbols, channel, DbpConfig(1, xi=0.0), "cpu")
    assert cdc.symbols.shape == (2, 8, K)
    np.testing.assert_allclose(cdc.symbols, ofdm_dsp(frame.rx_predsp, channel).symbols, atol=1e-9)
    ideal = dbp_equalize(
        frame.rx_predsp, frame.tx_symbols, channel, DbpConfig(16, sps=4), "cpu"
    ).symbols
    nmse_cdc = _nmse_db(frame.rx_dsp, frame.tx_symbols)
    assert _nmse_db(ideal, frame.tx_symbols) < nmse_cdc - 15
    mask = np.ones((8, K), dtype=bool)
    selection = select_dbp_parameters(
        [(frame.rx_predsp, frame.tx_symbols)], channel, DbpConfig(1), [0.0, 0.8], (None,),
        "val", mask, "cpu",
    )  # fmt: skip
    assert selection.best.xi == 0.8 and len(selection.grid) == 2
    with pytest.raises(ValueError, match="selected on"):
        select_dbp_parameters(
            [(frame.rx_predsp, frame.tx_symbols)], channel, DbpConfig(1), [0.8], split="test"
        )
    with pytest.raises(ValueError, match="OFDM output"):
        dbp_equalize(frame.rx_predsp, frame.tx_symbols[:, :4], channel, DbpConfig(1), "cpu")


def test_dbp_rows_match_frame_dbp_for_ofdm_and_single_carrier():
    from optical_comm.baselines.dbp import dbp_rows, frame_pairs
    from optical_comm.data.generation import frame_rows

    channel = _channel(fiber={"n_spans": 1}, amplifier={"ase": False})
    frames = [simulate_ofdm_frame(channel, 6.0, 4 * K, _seed(11, j), "cpu") for j in range(2)]
    rows = [frame_rows(f, 0) for f in frames]
    tx = np.concatenate([r["tx"] for r in rows])
    row_frame = np.repeat([0, 1], 4)
    predsp = np.stack([f.rx_predsp for f in frames])
    config = DbpConfig(2, xi=0.9)
    out = dbp_rows(predsp, tx, row_frame, channel, config, "cpu")
    assert out.shape == (8, 2, K)
    for j, frame in enumerate(frames):
        direct = dbp_equalize(frame.rx_predsp, frame.tx_symbols, channel, config, "cpu").symbols
        np.testing.assert_array_equal(out[4 * j : 4 * j + 4], np.moveaxis(direct, 1, 0))
    pairs = frame_pairs(predsp, tx, row_frame, channel)
    np.testing.assert_array_equal(pairs[1][1], frames[1].tx_symbols)
    with pytest.raises(ValueError, match="row_frame"):
        dbp_rows(predsp, tx, row_frame[::-1], channel, config, "cpu")

    single = load_channel_config("test_dp16qam_32gbd_3x80km")
    sc = simulate_frame(single, 0.0, 1024, _seed(12), "cpu")
    sc_rows = frame_rows(sc, 0)
    out = dbp_rows(sc.rx_predsp[None], sc_rows["tx"], np.array([0]), single, config, "cpu")
    direct = dbp_equalize(sc.rx_predsp, sc.tx_symbols, single, config, "cpu").symbols
    np.testing.assert_array_equal(out[0], direct)
    with pytest.raises(ValueError, match="one row per frame"):
        frame_pairs(predsp, tx, row_frame, single)
