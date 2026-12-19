"""Gray-mapped square QAM: energy, Gray property, round trips and minimum-distance decisions."""

import numpy as np
import pytest

from optical_comm.simulation.transmitter.modulation import (
    bits_per_symbol,
    bits_to_labels,
    bits_to_symbols,
    constellation,
    constellation_kurtosis,
    demodulate,
    labels_to_bits,
    symbols_to_bits,
)

ORDERS = [4, 16, 64, 256]


@pytest.mark.parametrize("order", ORDERS)
def test_unit_energy_and_square_grid(order):
    points = constellation(order)
    assert points.shape == (order,) and points.dtype == np.complex128
    assert np.mean(np.abs(points) ** 2) == pytest.approx(1.0, abs=1e-12)
    assert len(np.unique(np.round(points, 12))) == order
    side = int(np.sqrt(order))
    assert len(np.unique(np.round(points.real, 12))) == side


@pytest.mark.parametrize("order", ORDERS)
def test_gray_neighbours_differ_in_one_bit(order):
    points = constellation(order)
    bits = labels_to_bits(np.arange(order), order)
    spacing = np.min(np.abs(points[1:] - points[0]))
    distance = np.abs(points[:, None] - points[None, :])
    neighbours = np.isclose(distance, spacing)
    hamming = (bits[:, None, :] != bits[None, :, :]).sum(-1)
    assert np.all(hamming[neighbours] == 1)
    assert neighbours.sum() == 2 * 2 * int(np.sqrt(order)) * (int(np.sqrt(order)) - 1)


@pytest.mark.parametrize("order", ORDERS)
def test_bits_symbols_round_trip(order):
    rng = np.random.default_rng(0)
    bits = rng.integers(0, 2, (2, 500, bits_per_symbol(order)), dtype=np.uint8)
    symbols = bits_to_symbols(bits, order)
    assert symbols.shape == (2, 500)
    assert np.array_equal(symbols_to_bits(symbols, order), bits)
    assert np.array_equal(labels_to_bits(bits_to_labels(bits), order), bits)


@pytest.mark.parametrize("order", [4, 16, 64])
def test_demodulate_equals_brute_force_minimum_distance(order):
    rng = np.random.default_rng(1)
    received = 1.6 * (rng.standard_normal(4000) + 1j * rng.standard_normal(4000)) / np.sqrt(2)
    points = constellation(order)
    brute = np.argmin(np.abs(received[:, None] - points[None, :]), axis=1)
    assert np.array_equal(demodulate(received, order), brute)


def test_kurtosis_of_16qam():
    assert constellation_kurtosis(16) == pytest.approx(1.32, abs=1e-12)


@pytest.mark.parametrize("order", [2, 8, 32, 12])
def test_rejects_non_square_orders(order):
    with pytest.raises(ValueError):
        bits_per_symbol(order)


def test_rejects_wrong_bit_shape_and_values():
    with pytest.raises(ValueError):
        bits_to_symbols(np.zeros((10, 3), dtype=np.uint8), 16)
    with pytest.raises(ValueError):
        bits_to_symbols(np.full((10, 4), 2, dtype=np.uint8), 16)
