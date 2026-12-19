"""Heavy checks on the frozen common channel (GPU, excluded from the quick suite)."""

import math

import numpy as np
import pytest

from optical_comm.baselines.dbp import DbpConfig, dbp_equalize
from optical_comm.simulation.config import load_channel_config
from optical_comm.simulation.pipeline import simulate_frame

COMMON = load_channel_config("sc_dp16qam_32gbd_20x80km")
N = 2**16

pytestmark = [pytest.mark.slow, pytest.mark.gpu]


def _snr_db(y, x):
    return float(10 * np.log10(np.mean(np.abs(x) ** 2) / np.mean(np.abs(y - x) ** 2)))


def test_noise_only_snr_matches_ase_theory_on_twenty_spans():
    """Tolerance 4 sigma with sigma = 4.343 / sqrt(2 N) = 0.012 dB (exponential error power)."""
    linear = COMMON.with_overrides({"fiber": {"gamma_per_w_km": 0.0}})
    frame = simulate_frame(linear, 0.0, N, np.random.SeedSequence(41), device="cuda")
    sigma = 10 / math.log(10) / math.sqrt(2 * N)
    theory = frame.meta["amplifier"]["snr_ase_theory_db"]
    assert theory == pytest.approx(19.895, abs=0.01)
    assert _snr_db(frame.rx_dsp, frame.tx_symbols) == pytest.approx(theory, abs=4 * sigma)


def test_kerr_distortion_is_deterministic_and_compensable_at_highest_power():
    clean = COMMON.with_overrides({"amplifier": {"ase": False}})
    frame = simulate_frame(clean, 7.0, N, np.random.SeedSequence(42), device="cuda")
    ideal = dbp_equalize(frame.rx_predsp, frame.tx_symbols, clean, DbpConfig(32, sps=4), "cuda")
    assert _snr_db(frame.rx_dsp, frame.tx_symbols) < 10  # CDC only: strongly Kerr-limited
    assert _snr_db(ideal.symbols, frame.tx_symbols) > 50  # back-propagation removes it
