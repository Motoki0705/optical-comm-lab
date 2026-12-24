"""Wrong decisions and their neighbourhood on sequences whose answer is known."""

import numpy as np
import pytest

from optical_comm.simulation.transmitter.modulation import constellation
from optical_comm.visualization import patterns

RNG = np.random.default_rng(8)
LEVEL = 1 / np.sqrt(10)  # 16QAM levels are -3, -1, 1, 3 times this
INNER, MIDDLE, OUTER = LEVEL * (1 + 1j), LEVEL * (3 + 1j), LEVEL * (3 + 3j)


def test_approach_exceeds_one_exactly_for_wrong_decisions():
    tx = RNG.choice(constellation(16), (2, 2, 20_000))
    rx = tx + 0.2 * (RNG.standard_normal(tx.shape) + 1j * RNG.standard_normal(tx.shape))
    wrong = patterns.wrong_decisions(rx, tx, 16)
    assert 0.1 < wrong.mean() < 0.9
    assert np.array_equal(patterns.approach(rx, tx, 16) > 1, wrong)


def test_approach_ignores_the_side_without_a_neighbour():
    tx = np.array([OUTER, OUTER, INNER])
    rx = tx + LEVEL * np.array([5 + 0j, -0.5 + 5j, 0.25 - 0.75j])
    assert np.allclose(patterns.approach(rx, tx, 16), [0.0, 0.5, 0.75])
    assert not patterns.wrong_decisions(rx, tx, 16).any()


def test_ring_patterns_do_not_depend_on_the_order_of_the_neighbours():
    row = np.array([INNER, MIDDLE, OUTER, INNER, OUTER, MIDDLE, INNER])
    tx = np.stack([row, row[::-1]])[None]
    group, pairs = patterns.ring_patterns(tx, slice(1, 6))
    assert pairs == [(0, 0), (0, 1), (1, 1), (0, 2), (1, 2), (2, 2)]
    assert np.array_equal(group[0, 0], group[0, 1][::-1])
    own, pair = np.divmod(group[0, 0], len(pairs))
    assert own.tolist() == [1, 2, 0, 2, 1]
    assert [pairs[p] for p in pair] == [(0, 2), (0, 1), (2, 2), (0, 1), (0, 2)]
    with pytest.raises(ValueError, match="inside the row"):
        patterns.ring_patterns(tx, slice(0, 6))


def test_neighbour_energy_leaves_out_only_the_symbol_itself():
    tx = np.zeros((1, 2, 7), dtype=complex)
    tx[0, 0, 3] = 3.0  # energy 9
    energy = patterns.neighbour_energy(tx, slice(2, 5), 2)
    assert np.allclose(energy[0, 0], [1.0, 0.0, 1.0])  # nine neighbours
    assert np.allclose(energy[0, 1], [1.0, 1.0, 1.0])  # seen from the other polarization


def test_energy_around_errors_finds_the_offset_and_polarization():
    tx = RNG.choice(constellation(16), (4, 2, 20_000))
    outer = np.abs(tx) ** 2 > 1.5
    window = slice(10, 19_990)
    wrong = outer[:, ::-1, 13:19_993]  # wrong when 3 symbols later the other one is an outer point
    around = patterns.energy_around_errors(wrong, tx, window, 5)
    assert int(np.argmax(around["other"])) - 5 == 3
    assert around["other"][8] == pytest.approx(0.8, abs=0.02)
    assert np.abs(np.delete(around["other"], 8)).max() < 0.03
    assert np.abs(around["same"]).max() < 0.03
    with pytest.raises(ValueError, match="no wrong"):
        patterns.energy_around_errors(np.zeros_like(wrong), tx, window, 5)


def test_rates_count_per_group_and_leave_out_the_rest():
    wrong = np.array([True, False, True, True, False, True])
    rates = patterns.rates(wrong, np.array([0, 0, 0, 2, 2, 7]), 3)
    assert rates.wrong.tolist() == [2, 0, 1] and rates.count.tolist() == [3, 0, 2]
    assert rates.rate[[0, 2]].tolist() == [2 / 3, 0.5] and np.isnan(rates.rate[1])
    low, high = rates.interval()
    assert low[2] < 0.5 < high[2] and np.isnan(low[1])


def test_fates_split_the_errors_of_the_reference_and_of_the_method():
    reference = np.array([True, True, True, False, False])
    wrong = np.array([True, False, False, True, False])
    assert patterns.fates(wrong, reference) == {"kept": 1, "removed": 2, "new": 1}
