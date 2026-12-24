"""Real-multiplication counts of 1,600 km forward propagation (docs/forward/README.md §7).

Unit: real multiplications per **polarization symbol** (total for the dual-
polarization frame over all spans, divided by ``2 N``), the convention of the
compensation study's RMPS. Rules (fixed before any learned result):

* complex multiplication = 4 real; real x complex = 2 real;
* a length-``n`` FFT (or inverse) = ``(n/2) log2 n`` complex multiplications
  (radix 2), ``n`` the length actually used (the whole periodic frame);
* matrix products count their multiply-accumulates; element-wise products and
  divisions count once each; exp/sin/cos/tanh/sigmoid/softmax exponentials are
  not multiplications and are reported separately when a model uses them;
* split-step nonlinear operator per sample: ``|A_x|²+|A_y|²`` (4 real), phase
  scaling (1 real, shared by both polarizations), ``A_p·e^{jφ}`` (4 real per
  polarization); the phasor itself (cos/sin) is not counted (as in the
  compensation study's DBP convention);
* every span ends with the EDFA amplitude gain (real x complex per sample and
  polarization); adding ASE is an addition.

Single-polarization studies pass ``polarizations=1``. The same rules then count
one polarization and divide by its ``N`` symbols, with ``|A_x|²`` at 2 real.
"""

from __future__ import annotations

import math
from typing import Any

COMPLEX_MULT = 4
REAL_TIMES_COMPLEX = 2


def countable_fft(n: int) -> bool:
    """The radix-2 rule covers powers of two only."""
    return n >= 2 and not n & (n - 1)


def fft_real_mults(n: int) -> float:
    """Real multiplications of one length-``n`` complex FFT (radix-2 count)."""
    if not countable_fft(n):
        raise ValueError("the counting rule assumes a power-of-two FFT length")
    return COMPLEX_MULT * (n / 2) * math.log2(n)


def linear_operator_mults(n: int) -> float:
    """FFT, frequency-domain transfer function and inverse FFT, per polarization."""
    return 2 * fft_real_mults(n) + COMPLEX_MULT * n


def nonlinear_operator_mults(n: int, polarizations: int = 2) -> float:
    """One Kerr phase step on the whole field (both polarizations by default)."""
    return n * (2 * polarizations + 1 + polarizations * COMPLEX_MULT)


def gain_mults(n: int, polarizations: int = 2) -> float:
    """EDFA amplitude gain on both polarizations."""
    return polarizations * REAL_TIMES_COMPLEX * n


def ssfm_span_mults(n: int, n_steps: int, polarizations: int = 2) -> dict[str, float]:
    """Symmetric SSFM over one span: ``n_steps + 1`` linear and ``n_steps`` Kerr operators
    (``n_steps = 0``: one exact linear step, the linear-only model)."""
    linear = (n_steps + 1 if n_steps else 1) * polarizations * linear_operator_mults(n)
    kerr = n_steps * nonlinear_operator_mults(n, polarizations)
    gain = gain_mults(n, polarizations)
    return {"linear": linear, "kerr": kerr, "gain": gain, "total": linear + kerr + gain}


def per_pol_symbol(total: float, n_symbols: int, polarizations: int = 2) -> float:
    return total / (polarizations * n_symbols)


def ssfm_link_count(
    n_symbols: int, sps: int, n_steps: int, n_spans: int, polarizations: int = 2
) -> dict[str, Any]:
    """Counts of a physics chain (precise, coarse or linear) over ``n_spans`` spans."""
    n = n_symbols * sps
    span = ssfm_span_mults(n, n_steps, polarizations)
    return {
        "unit": "real multiplications per polarization symbol, all spans",
        "n_symbols": n_symbols,
        "fft_length": n,
        "steps_per_span": n_steps,
        "n_spans": n_spans,
        "per_span": {k: per_pol_symbol(v, n_symbols, polarizations) for k, v in span.items()},
        "total": per_pol_symbol(span["total"] * n_spans, n_symbols, polarizations),
    }
