"""Metric formulas against known values and independent computations."""

import math

import numpy as np
import pytest
from scipy import integrate
from scipy.stats import binomtest

from optical_comm.evaluation.metrics import (
    ber_report,
    clopper_pearson,
    evm_rms_percent,
    gmi_bitwise,
    mse,
    q_from_ber,
    snr_db,
    zero_error_upper_bound,
)
from optical_comm.simulation.transmitter.modulation import (
    bits_to_symbols,
    constellation,
    labels_to_bits,
)


def test_q_factor_known_values():
    assert q_from_ber(1e-3) == pytest.approx(9.7998, abs=1e-3)
    assert q_from_ber(3.8e-3) == pytest.approx(8.53, abs=0.01)  # 7% HD-FEC threshold
    assert q_from_ber(0.0) is None and q_from_ber(0.5) is None and q_from_ber(0.7) is None
    assert q_from_ber(1e-4) > q_from_ber(1e-3)


@pytest.mark.parametrize(("k", "n"), [(1, 50), (5, 1000), (370, 100000), (50, 50)])
def test_clopper_pearson_matches_exact_binomial_interval(k, n):
    reference = binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
    low, high = clopper_pearson(k, n)
    assert low == pytest.approx(reference.low, rel=1e-9, abs=1e-15)
    assert high == pytest.approx(reference.high, rel=1e-9)


def test_zero_error_rule_gives_upper_bound_and_q_lower_bound():
    n = 1_000_000
    report = ber_report(0, n)
    assert report["zero_errors"] and report["ci_kind"] == "one_sided_upper"
    assert report["ber"] == 0.0 and report["ber_ci_low"] == 0.0
    assert report["ber_ci_high"] == pytest.approx(1 - 0.05 ** (1 / n))
    assert report["ber_ci_high"] == pytest.approx(-math.log(0.05) / n, rel=1e-5)  # ~3/n
    assert report["q_is_lower_bound"] and report["q_db"] == q_from_ber(report["ber_ci_high"])
    assert report["q_db_ci_high"] is None
    assert zero_error_upper_bound(n) == report["ber_ci_high"]


def test_ber_report_interval_orders_q():
    report = ber_report(120, 100_000)
    assert report["ber"] == pytest.approx(1.2e-3)
    assert report["q_db_ci_low"] < report["q_db"] < report["q_db_ci_high"]
    assert not report["q_is_lower_bound"]


def test_snr_and_evm_of_known_noise():
    rng = np.random.default_rng(0)
    order = 16
    x = bits_to_symbols(rng.integers(0, 2, (400_000, 4), dtype=np.uint8), order)
    sigma2 = 0.01
    noise = np.sqrt(sigma2 / 2) * (rng.standard_normal(x.size) + 1j * rng.standard_normal(x.size))
    y = x + noise
    assert mse(y, x) == pytest.approx(sigma2, rel=0.01)
    assert snr_db(y, x) == pytest.approx(20.0, abs=0.05)
    assert evm_rms_percent(y, x) == pytest.approx(10.0, rel=0.01)
    assert snr_db(x, x) is None


def _labelled(order):
    return constellation(order), labels_to_bits(np.arange(order), order)


def test_gmi_of_noiseless_16qam_is_four_bits():
    rng = np.random.default_rng(1)
    bits = rng.integers(0, 2, (20_000, 4), dtype=np.uint8)
    x = bits_to_symbols(bits, 16)
    points, point_bits = _labelled(16)
    assert gmi_bitwise(x, bits, points, point_bits, 0.0) == 4.0
    noisy = x + 1e-3 * (rng.standard_normal(x.size) + 1j * rng.standard_normal(x.size))
    assert gmi_bitwise(noisy, bits, points, point_bits, mse(noisy, x)) == pytest.approx(
        4.0, abs=1e-9
    )


def _bpsk_capacity(snr_per_dim):
    """Binary-input AWGN capacity (bits) for amplitude 1 and noise variance 1/snr."""
    sigma = 1 / math.sqrt(snr_per_dim)

    def integrand(z):
        y = 1 + sigma * z
        llr = 2 * y / sigma**2
        return math.exp(-z * z / 2) / math.sqrt(2 * math.pi) * math.log2(1 + math.exp(-llr))

    return 1 - integrate.quad(integrand, -12, 12, limit=200)[0]


def test_gmi_of_gray_qpsk_equals_two_bpsk_capacities():
    rng = np.random.default_rng(2)
    n, es_n0 = 400_000, 10 ** (6.0 / 10)
    bits = rng.integers(0, 2, (n, 2), dtype=np.uint8)
    x = bits_to_symbols(bits, 4)
    sigma2 = 1.0 / es_n0
    y = x + np.sqrt(sigma2 / 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))
    points, point_bits = _labelled(4)
    gmi = gmi_bitwise(y, bits, points, point_bits, sigma2)
    # Each Gray QPSK bit is BPSK with amplitude 1/sqrt(2) per dimension, noise var sigma2/2.
    expected = 2 * _bpsk_capacity((0.5) / (sigma2 / 2))
    assert gmi == pytest.approx(expected, abs=5e-3)


def test_gmi_decreases_with_noise():
    rng = np.random.default_rng(3)
    bits = rng.integers(0, 2, (50_000, 4), dtype=np.uint8)
    x = bits_to_symbols(bits, 16)
    points, point_bits = _labelled(16)
    values = []
    for sigma2 in (0.01, 0.05, 0.2):
        y = x + np.sqrt(sigma2 / 2) * (
            rng.standard_normal(x.size) + 1j * rng.standard_normal(x.size)
        )
        values.append(gmi_bitwise(y, bits, points, point_bits, mse(y, x)))
    assert 4 > values[0] > values[1] > values[2] > 0
