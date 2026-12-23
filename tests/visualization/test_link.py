"""Distance views and the cause split against the pipeline and theory."""

import numpy as np
import pytest

from optical_comm.forward.link import ForwardLink
from optical_comm.simulation.config import load_channel_config
from optical_comm.simulation.pipeline import simulate_frame
from optical_comm.visualization.link import cause_errors, symbols_by_distance

TEST = load_channel_config("test_dp16qam_32gbd_3x80km")
IDEAL = TEST.with_overrides({"fiber": {"gamma_per_w_km": 0.0}, "amplifier": {"ase": False}})
N = 2048


def test_last_distance_is_the_pipeline_output():
    seed = np.random.SeedSequence(11)
    link = ForwardLink.build(TEST, 3.0, N, "cpu")
    tx, symbols = symbols_by_distance(link, seed, [1, 2, 3])
    frame = simulate_frame(TEST, 3.0, N, seed, device="cpu")
    assert list(symbols) == [1, 2, 3]
    assert np.array_equal(tx, frame.tx_symbols)
    assert np.allclose(symbols[3], frame.rx_dsp, atol=1e-6)


@pytest.mark.parametrize("fraction", [0.0, 0.5])
def test_dispersion_is_removed_at_every_distance(fraction):
    channel = IDEAL.with_overrides({"signal": {"precompensation_fraction": fraction}})
    tx, symbols = symbols_by_distance(
        ForwardLink.build(channel, 0.0, N, "cpu"), np.random.SeedSequence(1), [1, 2, 3]
    )
    for value in symbols.values():
        assert np.allclose(value, tx, atol=1e-5)


def test_span_range_is_checked():
    link = ForwardLink.build(TEST, 0.0, N, "cpu")
    for spans in ([], [0], [4]):
        with pytest.raises(ValueError):
            symbols_by_distance(link, np.random.SeedSequence(1), spans)


def test_ase_only_matches_theory_and_kerr_only_falls_2_db_per_db():
    seeds = [np.random.SeedSequence(5, spawn_key=(i,)) for i in range(2)]
    n, guard = 8192, 256
    low = cause_errors(TEST, -4.0, n, seeds, "cpu", guard)
    high = cause_errors(TEST, -2.0, n, seeds, "cpu", guard)
    theory = simulate_frame(TEST, -4.0, 1024, seeds[0], device="cpu").meta["amplifier"]
    sigma = 10 / np.log(10) / np.sqrt(2 * 2 * (n - 2 * guard))
    assert abs(low.snr_db("ase") - theory["snr_ase_theory_db"]) < 5 * sigma
    assert high.snr_db("ase") - low.snr_db("ase") == pytest.approx(2.0, abs=0.02)
    assert low.snr_db("kerr") - high.snr_db("kerr") == pytest.approx(4.0, abs=0.1)
    assert low.share("ase") + low.share("kerr") == pytest.approx(1.0, abs=0.1)
    with pytest.raises(ValueError):
        cause_errors(TEST, 0.0, 512, seeds, "cpu", 256)
