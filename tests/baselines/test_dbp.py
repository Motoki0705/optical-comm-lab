"""DBP: linear limit, deterministic Kerr compensation and validation-only parameter selection."""

import numpy as np
import pytest

from optical_comm.baselines.dbp import DbpConfig, backpropagate, dbp_equalize, select_dbp_parameters
from optical_comm.dsp.chain import common_dsp
from optical_comm.simulation.config import load_channel_config
from optical_comm.simulation.pipeline import simulate_frame

TEST = load_channel_config("test_dp16qam_32gbd_3x80km")
NOISE_FREE = TEST.with_overrides({"amplifier": {"ase": False}})
N = 4096


def _nmse_db(y, x):
    return float(10 * np.log10(np.mean(np.abs(y - x) ** 2) / np.mean(np.abs(x) ** 2)))


@pytest.fixture(scope="module")
def nonlinear_frame():
    return simulate_frame(NOISE_FREE, 8.0, N, np.random.SeedSequence(31), device="cpu")


def test_xi_zero_dbp_equals_cdc(nonlinear_frame):
    frame = nonlinear_frame
    dbp = dbp_equalize(frame.rx_predsp, frame.tx_symbols, NOISE_FREE, DbpConfig(4, xi=0.0), "cpu")
    cdc = common_dsp(frame.rx_predsp, frame.tx_symbols, NOISE_FREE)
    assert np.max(np.abs(dbp.symbols - cdc.symbols)) < 1e-9


def test_noise_free_multistep_dbp_compensates_kerr_far_better_than_cdc(nonlinear_frame):
    frame, x = nonlinear_frame, nonlinear_frame.tx_symbols
    cdc = _nmse_db(frame.rx_dsp, x)
    filtered = _nmse_db(
        dbp_equalize(
            frame.rx_predsp, x, NOISE_FREE, DbpConfig(1, xi=0.7, intensity_bandwidth_ghz=8.0), "cpu"
        ).symbols,
        x,
    )
    ideal = _nmse_db(
        dbp_equalize(frame.rx_predsp, x, NOISE_FREE, DbpConfig(16, sps=4), "cpu").symbols, x
    )
    # Measured on this frame: CDC -16.7 dB, filtered 1-step -22.9 dB, 16 steps/span -55 dB.
    assert cdc > -18
    assert cdc - 4 > filtered > ideal + 20
    assert ideal < -50


def test_dbp_with_transmitter_precompensation():
    channel = NOISE_FREE.with_overrides({"signal": {"precompensation_fraction": 0.5}})
    frame = simulate_frame(channel, 8.0, N, np.random.SeedSequence(32), device="cpu")
    ideal = dbp_equalize(frame.rx_predsp, frame.tx_symbols, channel, DbpConfig(16, sps=4), "cpu")
    assert _nmse_db(ideal.symbols, frame.tx_symbols) < -50
    assert (
        backpropagate(frame.rx_predsp, channel, DbpConfig(1), "cpu").shape == frame.rx_predsp.shape
    )


def test_selection_returns_grid_and_minimum_and_refuses_test(nonlinear_frame):
    frames = [(nonlinear_frame.rx_predsp, nonlinear_frame.tx_symbols)]
    mask = np.zeros(N, dtype=bool)
    mask[256:-256] = True
    selection = select_dbp_parameters(
        frames,
        NOISE_FREE,
        DbpConfig(1),
        xi_grid=np.array([0.0, 0.5, 0.8]),
        bandwidth_grid=[None, 8.0],
        split="val",
        mask=mask,
        device="cpu",
    )
    assert len(selection.grid) == 6
    mses = [row["mse"] for row in selection.grid]
    assert selection.best_mse == min(mses)
    best_row = selection.grid[int(np.argmin(mses))]
    assert (selection.best.xi, selection.best.intensity_bandwidth_ghz) == (
        best_row["xi"],
        best_row["intensity_bandwidth_ghz"],
    )
    assert selection.best.xi > 0
    assert selection.to_dict()["split"] == "val"
    with pytest.raises(ValueError, match="only be selected"):
        select_dbp_parameters(frames, NOISE_FREE, DbpConfig(1), [1.0], split="test", device="cpu")


def test_invalid_configs_raise():
    with pytest.raises(ValueError):
        DbpConfig(0)
    with pytest.raises(ValueError):
        DbpConfig(1, intensity_bandwidth_ghz=0.0)
    frame_shape = np.zeros((2, 2 * 64), dtype=np.complex64)
    with pytest.raises(ValueError):
        backpropagate(frame_shape[:, :-1], TEST, DbpConfig(1), "cpu")
    with pytest.raises(ValueError):
        backpropagate(
            frame_shape,
            TEST.with_overrides({"signal": {"sps_store": 4}}),
            DbpConfig(1, sps=2),
            "cpu",
        )
