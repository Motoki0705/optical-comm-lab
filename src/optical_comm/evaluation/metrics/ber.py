"""Bit error counts, Clopper-Pearson intervals and their Q conversion.

The interval treats bits as independent Bernoulli trials. Bit errors are in fact
correlated (several bits per symbol, channel memory), so the interval is a lower
bound on the true uncertainty; the per-frame spread reported by the evaluator is
the empirical complement. With zero errors the BER is summarised by its
one-sided upper bound ``1 - (1 - confidence)^(1/n)`` and Q is a lower bound.
"""

from __future__ import annotations

from typing import Any

from scipy.stats import beta

from optical_comm.evaluation.metrics.q import q_from_ber


def clopper_pearson(errors: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    """Two-sided exact binomial interval for ``errors / trials``."""
    if trials <= 0 or not 0 <= errors <= trials:
        raise ValueError(f"invalid counts errors={errors}, trials={trials}")
    alpha = 1.0 - confidence
    low = 0.0 if errors == 0 else float(beta.ppf(alpha / 2, errors, trials - errors + 1))
    high = 1.0 if errors == trials else float(beta.ppf(1 - alpha / 2, errors + 1, trials - errors))
    return low, high


def zero_error_upper_bound(trials: int, confidence: float = 0.95) -> float:
    """One-sided upper confidence bound on BER when no error was observed."""
    return float(1.0 - (1.0 - confidence) ** (1.0 / trials))


def ber_report(errors: int, bits: int, confidence: float = 0.95) -> dict[str, Any]:
    """BER with its interval and Q (dB); ``None`` marks an undefined/unbounded Q."""
    errors, bits = int(errors), int(bits)
    zero = errors == 0
    if zero:
        low, high = 0.0, zero_error_upper_bound(bits, confidence)
        q_db = q_from_ber(high)
    else:
        low, high = clopper_pearson(errors, bits, confidence)
        q_db = q_from_ber(errors / bits)
    return {
        "errors": errors,
        "bits": bits,
        "ber": errors / bits,
        "ber_ci_low": low,
        "ber_ci_high": high,
        "ci_kind": "one_sided_upper" if zero else "two_sided",
        "zero_errors": zero,
        "q_db": q_db,
        "q_is_lower_bound": zero,
        "q_db_ci_low": q_from_ber(high),
        "q_db_ci_high": None if zero else q_from_ber(low),
    }
