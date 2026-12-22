"""Measured values next to the paper values of ``docs/papers/reported_values.csv``.

Paper values stay in their own columns (``paper_*``); measured values are computed
only from the saved ``paper_reproduction`` runs. Each comparison names the CSV row
it answers (paper, source, condition, method, metric) and how the measured value is
obtained (:class:`Measure`); ``measured_basis`` states the convention, because the
paper and the measurement often differ in it (per polarization symbol vs per DP
slot, MI vs GMI, Tx- vs Rx-side NN). CSV rows without a comparison are listed as
``not measured`` with the reason; a CSV row is never dropped.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from optical_comm.data.storage import repo_root
from optical_comm.experiments.spec import power_tag
from optical_comm.reporting.records import RunRecord, invalid_reasons, lookup
from optical_comm.reporting.tables import (
    complexity_value,
    delta_q,
    frame,
    metric,
    q_value,
    sign_differs,
)

TRACK = "paper_reproduction"
KEY_COLUMNS = ("paper", "source", "condition", "method", "metric")

Key = tuple[int, str, str, str, str]


def default_path() -> Path:
    return repo_root() / "docs" / "papers" / "reported_values.csv"


def load_reported_values(path: Path | None = None) -> pd.DataFrame:
    """The CSV as text (values keep their original notation), ``paper`` as int."""
    table = pd.read_csv(path or default_path(), dtype=str, keep_default_na=False)
    table["paper"] = table["paper"].astype(int)
    duplicated = table.duplicated(list(KEY_COLUMNS), keep=False)
    if duplicated.any():
        raise ValueError(f"duplicate reported-value keys:\n{table[duplicated]}")
    return table


@dataclass(frozen=True)
class Measure:
    """How a measured value is computed from ``paper_reproduction`` runs.

    ``kind``: ``q`` (test Q of ``run``), ``delta_q`` / ``delta_gmi`` (``run`` minus
    ``reference`` at the same power), ``complexity`` (``quantity`` of
    ``complexity.json`` times ``scale``), ``reduction`` (100 (1 - run / reference) of
    ``quantity``), ``ber`` / ``ber_reduction`` (test BER or its percentage reduction),
    ``speedup`` (inference throughput ratio). Multiple test powers are averaged.
    """

    kind: str
    run: str
    basis: str
    reference: str | None = None
    powers: tuple[float, ...] = ()
    quantity: str | None = None
    scale: float = 1.0
    unit: str | None = None


@dataclass(frozen=True)
class Comparison:
    key: Key
    measure: Measure


def _c(key: Key, kind: str, run: str, basis: str, **kwargs: Any) -> Comparison:
    return Comparison(key, Measure(kind=kind, run=run, basis=basis, **kwargs))


_P1 = "lab 2800 km DP-16QAM 32 GBd"
_P2 = "(ii) 15x100 km 16QAM 28 GBd 4 dBm"
_P5 = "16QAM 32 GBd 40x80 km 2 dBm"
_P6 = "5ch WDM 50 GHz 16-QAM 20 GBd 5x100 km 4 dBm"
_P6_SOURCE = "SSRN Sec. 4.1; Fig. 4"
_P6_PUBLISHED = "Abstract (published version; via supplementary check)"
_P6_POWERS = (-2.0,)  # Predeclared counterpart in p6_ltne_fang.yaml.
_P6_BASIS = (
    "Test BER at -2 dBm per channel, the declared counterpart of the paper's 4 dBm "
    "(power definition unspecified)"
)
_P7 = "100 GBd DP-16QAM 5x100 km"
_P7_7 = "100 GBd DP-16QAM 5x100 km 7 dBm"
_T3 = "T=23 D=128 N=2"
_POL = "per polarization symbol (one pass = rmps_theoretical_per_pol_symbol)"
_FLOPS = "FLOPs per polarization symbol (one pass) = flops_per_symbol / 2, MAC = 2 FLOPs"
_RX = "Rx-side triplet NN (Nt 1929, no pruning) at 3 dBm on the simulated 40x80 km link"
_SHI_POWERS = "mean over the run's 7 and 10 dBm (paper: mean over its launch-power sweep)"
_GMI_RUN = "p7_nleformer_shi_gmi (paper's GMI loss)"

COMPARISONS: tuple[Comparison, ...] = (
    _c(
        (1, "Abstract", _P1, "Tx-side NN-NLC vs CDC", "delta_Q"),
        "delta_q",
        "p1_triplet_nn_zhang",
        f"{_RX} vs common DSP (CDC); the paper value is Tx-side",
        reference="p1_dsp_only",
        powers=(3.0,),
    ),
    _c(
        (1, "Introduction; Fig. 9b", _P1, "Tx-side NN-NLC vs single-step filtered DBP", "delta_Q"),
        "delta_q",
        "p1_triplet_nn_zhang",
        f"{_RX} vs 1-step/span filtered DBP; the paper value is Tx-side",
        reference="p1_dbp_1step_filtered",
        powers=(3.0,),
    ),
    _c(
        (1, "Fig. 7", "lab 2800 km", "Rx-side NN-NLC vs CDC (kappa<-15 dB)", "delta_Q"),
        "delta_q",
        "p1_triplet_nn_zhang",
        f"{_RX} vs common DSP; the paper value is a lower bound (> 0.5 dB) after pruning",
        reference="p1_dsp_only",
        powers=(3.0,),
    ),
    _c(
        (1, "Eq. 6; Fig. 6", "triplets Nt=615", "NN-NLC", "RMPS"),
        "complexity",
        "p1_triplet_nn_zhang",
        f"{_POL}; includes triplet generation (Eq. 6 does not) with Nt 1929 (paper 615)",
        quantity="rmps_theoretical_per_pol_symbol",
    ),
    _c(
        (2, "Table I", _P2, "reference (no NN)", "Q"),
        "q",
        "p2_dsp_only",
        "common DSP only, test Q at 4 dBm",
        powers=(4.0,),
    ),
    _c(
        (2, "Table I", _P2, "biLSTM", "Q"),
        "q",
        "p2_bilstm_freire",
        "test Q at 4 dBm",
        powers=(4.0,),
    ),
    _c((2, "Table I", _P2, "MLP", "Q"), "q", "p2_mlp_freire", "test Q at 4 dBm", powers=(4.0,)),
    _c(
        (2, "Eq. 10", "n_s=51 n_h=226", "biLSTM", "RMPS"),
        "complexity",
        "p2_bilstm_freire",
        _POL,
        quantity="rmps_theoretical_per_pol_symbol",
    ),
    _c(
        (2, "Eq. 10", "n_s=51 481/31/263", "MLP", "RMPS"),
        "complexity",
        "p2_mlp_freire",
        _POL,
        quantity="rmps_theoretical_per_pol_symbol",
    ),
    _c(
        (
            3,
            "Sec. 4",
            "B 34.4 GBd 16QAM 5x50 km (experiment)",
            "synthetic-only CNN+biLSTM vs no NN",
            "delta_MI",
        ),
        "delta_gmi",
        "p3_cnn_bilstm_freire",
        "GMI gain (bit/symbol per polarization) at 9 dBm on the simulated link, trained on it "
        "directly; the paper reports an MI lower bound on measured data after synthetic training",
        reference="p3_dsp_only",
        powers=(9.0,),
        unit="bit/symbol",
    ),
    _c(
        (4, "Fig. 6 text", "640 km 3 dBm DP-16QAM 10 GBd", "Transformer vs LE", "delta_Q"),
        "delta_q",
        "p4_transformer_gautam",
        "vs the 31-tap 2x2 linear equalizer at 3 dBm",
        reference="p4_linear",
        powers=(3.0,),
    ),
    _c(
        (4, "Fig. 6 text", "640 km 3 dBm DP-16QAM 10 GBd", "Transformer vs DBP", "delta_Q"),
        "delta_q",
        "p4_transformer_gautam",
        "vs DBP 10 steps/span at 3 dBm",
        reference="p4_dbp_10stps",
        powers=(3.0,),
    ),
    _c(
        (5, "Table II", _P5, "no NLC", "Q"),
        "q",
        "p5_dsp_only",
        "common DSP only at 2 dBm",
        powers=(2.0,),
    ),
    _c(
        (5, "Table VI", _P5, "b=128 unmasked", "Q"),
        "q",
        "p5_transformer_t6_nomask",
        "test Q at 2 dBm (3 encoder layers)",
        powers=(2.0,),
    ),
    _c(
        (5, "Table VI", _P5, "b=128 masked", "Q"),
        "q",
        "p5_masked_transformer_t6",
        "test Q at 2 dBm (3 encoder layers)",
        powers=(2.0,),
    ),
    _c(
        (5, "Table VI", _P5, "b=128 unmasked", "RMPS"),
        "complexity",
        "p5_transformer_t6_nomask",
        _POL,
        quantity="rmps_theoretical_per_pol_symbol",
    ),
    _c(
        (5, "Table VI", _P5, "b=128 masked", "RMPS"),
        "complexity",
        "p5_masked_transformer_t6",
        _POL,
        quantity="rmps_theoretical_per_pol_symbol",
    ),
    _c((6, _P6_SOURCE, _P6, "LTNE", "BER"), "ber", "p6_ltne_fang", _P6_BASIS, powers=_P6_POWERS),
    *(
        _c(
            (6, _P6_SOURCE, _P6, f"LTNE vs {label}", "BER reduction"),
            "ber_reduction",
            "p6_ltne_fang",
            f"{_P6_BASIS}. Reduction = 100 (1 - BER LTNE / observed BER {label})",
            reference=ref,
            powers=_P6_POWERS,
        )
        for label, ref in (
            ("standard Transformer", "p6_transformer_ofdm"),
            ("Performer", "p6_performer_ofdm"),
        )
    ),
    _c(
        (
            6,
            _P6_PUBLISHED,
            "WDM PDM CO-OFDM",
            "LTNE vs standard Transformer",
            "parameter reduction",
        ),
        "reduction",
        "p6_ltne_fang",
        "100 (1 - params LTNE / params transformer_ofdm) at -2 dBm. "
        "The transformer_ofdm configuration is assumed.",
        reference="p6_transformer_ofdm",
        quantity="params",
        powers=_P6_POWERS,
    ),
    *(
        _c(
            (6, source, "WDM PDM CO-OFDM", "LTNE vs standard Transformer", "inference speed-up"),
            "speedup",
            "p6_ltne_fang",
            "Throughput ratio (LTNE / transformer_ofdm, symbols/s) at -2 dBm. "
            "The complexity.json benchmark measured our implementations right after training.",
            reference="p6_transformer_ofdm",
            powers=_P6_POWERS,
        )
        for source in (_P6_PUBLISHED, "SSRN Sec. 4.4")
    ),
    *(
        _c(
            (7, "Sec. 4; Fig. 8", _P7, f"NLEformer vs {label}", "delta_Q"),
            "delta_q",
            run,
            f"{_SHI_POWERS}{'' if run == 'p7_nleformer_shi' else '; ' + _GMI_RUN}",
            reference=ref,
            powers=(7.0, 10.0),
        )
        for label, ref in (
            ("conventional Transformer", "p7_transformer_shi"),
            ("BiLSTM", "p7_bilstm_shi"),
        )
        for run in ("p7_nleformer_shi", "p7_nleformer_shi_gmi")
    ),
    *(
        _c(
            (7, "Sec. 4; Fig. 10", _P7_7, f"NLEformer vs {label}", "delta_Q"),
            "delta_q",
            run,
            "at 7 dBm and nominal n2 (paper: mean over an n2 sweep)"
            f"{'' if run == 'p7_nleformer_shi' else '; ' + _GMI_RUN}",
            reference=ref,
            powers=(7.0,),
        )
        for label, ref in (
            ("conventional Transformer", "p7_transformer_shi"),
            ("DBP-32-StPs", "p7_dbp_32stps"),
        )
        for run in ("p7_nleformer_shi", "p7_nleformer_shi_gmi")
    ),
    _c(
        (7, "Table 3", _T3, "conventional Transformer", "params"),
        "complexity",
        "p7_transformer_shi",
        "trainable parameters",
        quantity="params",
    ),
    _c(
        (7, "Table 3", _T3, "NLEformer", "params"),
        "complexity",
        "p7_nleformer_shi",
        "trainable parameters",
        quantity="params",
    ),
    _c(
        (7, "Table 3", "T=23", "BiLSTM (100 per direction)", "params"),
        "complexity",
        "p7_bilstm_shi",
        "trainable parameters (PyTorch: separate b_ih and b_hh)",
        quantity="params",
    ),
    _c(
        (7, "Table 3", _T3, "conventional Transformer", "FLOPs per symbol"),
        "complexity",
        "p7_transformer_shi",
        f"{_FLOPS}; Table 3 Transformer values are close to MAC counts",
        quantity="flops_per_symbol",
        scale=0.5,
    ),
    _c(
        (7, "Table 3", _T3, "NLEformer", "FLOPs per symbol"),
        "complexity",
        "p7_nleformer_shi",
        f"{_FLOPS}; Table 3 Transformer values are close to MAC counts",
        quantity="flops_per_symbol",
        scale=0.5,
    ),
    _c(
        (7, "Table 3", "T=23", "BiLSTM (100 per direction)", "FLOPs per symbol"),
        "complexity",
        "p7_bilstm_shi",
        _FLOPS,
        quantity="flops_per_symbol",
        scale=0.5,
    ),
    _c(
        (
            7,
            "Abstract; Table 3",
            _T3,
            "NLEformer vs conventional Transformer",
            "parameter reduction",
        ),
        "reduction",
        "p7_nleformer_shi",
        "100 (1 - params NLEformer / params Transformer)",
        reference="p7_transformer_shi",
        quantity="params",
    ),
    _c(
        (
            7,
            "Abstract; Table 3",
            _T3,
            "NLEformer vs conventional Transformer",
            "FLOPs per symbol reduction",
        ),
        "reduction",
        "p7_nleformer_shi",
        "100 (1 - FLOPs NLEformer / FLOPs Transformer)",
        reference="p7_transformer_shi",
        quantity="flops_per_symbol",
    ),
)


def not_measured_reason(row: Mapping[str, Any]) -> str:
    """Why a reported value has no measured counterpart."""
    paper, cond, method = int(row["paper"]), str(row["condition"]), str(row["method"])
    if paper == 2:
        return f"condition {cond.split()[0]} not run (only condition (ii) is reproduced)"
    if paper == 3:
        return "measured-data result; transfer learning to measured data not reproduced (no data)"
    if paper == 4 and "1120 km" in cond:
        return "1120 km condition not run"
    if paper == 4:
        return "no BiLSTM run at the paper-4 condition"
    if paper == 5 and "model A" in method:
        return "Table II model A not run"
    if paper == 5:
        return (
            "only b = 128 is in paper_reproduction; the mask ablation at b = 32 and 64 runs on "
            "the common dataset (ablation table), not at this condition"
        )
    if paper == 7 and row["metric"] == "optimal launch power":
        return "learned runs only at 7 and 10 dBm; no launch-power scan"
    return "no comparison defined in optical_comm.reporting.paper_values"


PAPER_COLUMNS = [
    "paper",
    "source",
    "condition",
    "paper_method",
    "metric",
    "paper_value",
    "paper_unit",
    "paper_note",
    "status",
    "measured_value",
    "measured_kind",
    "measured_value_raw",
    "measured_kind_raw",
    "sign_differs",
    "measured_unit",
    "measured_basis",
    "measured_runs",
    "reference_runs",
    "measured_powers_dbm",
    "measured_dataset",
    "measured_flags",
    "changes_from_paper",
    "reason",
]

PAPER_COLUMN_DOCS = {
    "paper": "Paper number (docs/papers).",
    "source": "Table / figure / section of the paper value.",
    "condition": "Paper condition as recorded in reported_values.csv.",
    "paper_method": "Method or comparison as named in the CSV.",
    "metric": "Metric name in the CSV.",
    "paper_value": "Value reported by the paper (text as in the CSV).",
    "paper_unit": "Unit of the paper value.",
    "paper_note": "Note of the CSV row (approximate, lower bound, ...).",
    "status": "measured, not run, incomplete, running, failed, invalid (training coverage "
    "below 95% in at least one epoch) or not measured.",
    "measured_value": "Value computed from this repository's runs (never a paper value).",
    "measured_kind": "exact, lower_bound, upper_bound or undetermined (zero-error bounds).",
    "measured_value_raw": "Q and delta Q measures: the same value from raw Q (no gain "
    "correction; delta Q raw vs raw). measured_value stays the primary (gain-corrected) value.",
    "measured_kind_raw": "Bound kind of measured_value_raw.",
    "sign_differs": "Delta Q measures: measured_value and measured_value_raw have opposite signs.",
    "measured_unit": "Unit of the measured value.",
    "measured_basis": "What exactly was measured and how it differs from the paper metric.",
    "measured_runs": "Runs the value comes from (track/run).",
    "reference_runs": "Reference runs of a difference or ratio.",
    "measured_powers_dbm": "Launch powers used [dBm].",
    "measured_dataset": "Dataset config name of the runs.",
    "measured_flags": "Caveats of the runs used (MSE not below zero compensation, zero errors, "
    "time limit, ...).",
    "changes_from_paper": "Declared deviations of the runs from the paper condition.",
    "reason": "Why a value is not measured, or which run is missing.",
}


def _index(records: Sequence[RunRecord]) -> dict[str, RunRecord]:
    return {r.name: r for r in records if r.track == TRACK}


def _runs_at(entry: str, powers: Sequence[float]) -> list[str]:
    if not powers:
        return [entry]
    return [f"{entry}__{power_tag(p)}" for p in powers]


def _complexity_run(
    index: Mapping[str, RunRecord], entry: str, powers: Sequence[float]
) -> RunRecord | None:
    if powers:
        (name,) = _runs_at(entry, powers)
        return index.get(name)
    candidates = sorted(
        (r for name, r in index.items() if r.base_name == entry), key=lambda r: r.name
    )
    done = [r for r in candidates if r.complete]
    return done[0] if done else (candidates[0] if candidates else None)


def _combine_kinds(kinds: Sequence[str]) -> str:
    unique = set(kinds)
    if unique <= {"exact"}:
        return "exact"
    if unique <= {"exact", "lower_bound"}:
        return "lower_bound"
    if unique <= {"exact", "upper_bound"}:
        return "upper_bound"
    return "undetermined"


def _test_ber(run: RunRecord) -> tuple[float | None, bool]:
    ber = metric(run, "ber.total.ber")
    if (
        ber == 0
        or metric(run, "ber.total.errors") == 0
        or lookup(run.test, "ber.total.zero_errors")
    ):
        bound = metric(run, "ber.total.ber_ci_high")
        if lookup(run.test, "ber.total.ci_kind") not in (None, "one_sided_upper"):
            return None, True
        return (bound if bound is not None and 0 < bound <= 1 else None), True
    return ber, False


def _ber_measurement(
    run: RunRecord, ref: RunRecord | None, power: float
) -> tuple[float | None, str | None, str]:
    """A reference with zero errors supplies no observed denominator, even for a bound."""
    ber, upper = _test_ber(run)
    base, ref_upper = _test_ber(ref) if ref is not None else (None, False)
    if ref is not None and ref_upper:
        bits = metric(run, "ber.total.bits")
        reason = f"{ref.base_name} had 0 test errors"
        if upper and bits and bits == metric(ref, "ber.total.bits"):
            reason = f"LTNE and {ref.base_name} both had 0 errors in {bits:,.0f} test bits"
        return None, "undetermined", f"{reason} at {power:g} dBm"
    if ber is None:
        return None, None, f"{run.name} lacks test BER or its one-sided bound"
    if ref is None:
        return ber, "upper_bound" if upper else "exact", ""
    if base is None or base <= 0:
        return None, None, f"{ref.name} lacks a positive observed test BER"
    return 100.0 * (1.0 - ber / base), "lower_bound" if upper else "exact", ""


def _test_mismatch(run: RunRecord, ref: RunRecord, power: float | None) -> str:
    """Check saved test identities independently of run names and experiment specs."""
    for key in ("dataset_id", "power_dbm", "split", "ber.total.bits"):
        a, b = lookup(run.test, key), lookup(ref.test, key)
        if a is None or b is None:
            return f"missing test {key} for {run.name if a is None else ref.name}"
        if a != b:
            return f"test {key} mismatch ({run.name} = {a}, {ref.name} = {b})"
    if lookup(run.test, "split") != "test":
        return "the saved split is not test"
    if power is not None and lookup(run.test, "power_dbm") != power:
        return f"saved power_dbm differs from the declared {power:g} dBm"
    return ""


def _inference_speedup(
    run: RunRecord, ref: RunRecord, *, idle: bool = False
) -> tuple[float | None, str]:
    benchmarks = [
        r.idle_benchmark if idle else lookup(r.complexity, "benchmark") for r in (run, ref)
    ]
    rates = []
    for record, benchmark in zip((run, ref), benchmarks, strict=True):
        error = lookup(benchmark, "error")
        rate = lookup(benchmark, "throughput_symbols_per_s")
        if (
            error
            or isinstance(rate, bool)
            or not isinstance(rate, (float, int))
            or not math.isfinite(rate)
            or rate <= 0
        ):
            reason = error or "no valid inference throughput"
            return None, f"{record.name} inference benchmark failed ({reason})"
        rates.append(rate)
    for key in ("device_name", "precision", "protocol"):
        value = lookup(benchmarks[0], key)
        if not value or value != lookup(benchmarks[1], key):
            return None, f"inference benchmarks have missing or different {key}"
    return rates[0] / rates[1], ""


def _speedup_basis(run: RunRecord, ref: RunRecord) -> str:
    window = complexity_value(run, "input_length")
    carriers = lookup(ref.complexity, "context.out")
    batch = lookup(run.complexity, "benchmark.batch_positions")
    ref_batch = lookup(ref.complexity, "benchmark.batch_positions")
    basis = ""
    if batch and ref_batch:
        symbols = ""
        if carriers and ref_batch % carriers == 0:
            symbols = f" ({ref_batch // carriers} OFDM symbols)"
        basis += (
            f" Batches contained {batch} positions for LTNE and {ref_batch} positions"
            f"{symbols} for transformer_ofdm."
        )
    if window and carriers:
        basis += (
            f" LTNE evaluates one {window:g}-position window per output position with "
            "2 network passes per window (one per polarization) and no computation shared "
            "across positions. transformer_ofdm outputs a whole OFDM symbol "
            f"({carriers} data subcarriers) per polarization pass."
        )
    ltne = complexity_value(run, "rmps_theoretical_per_pol_symbol")
    transformer = complexity_value(ref, "rmps_theoretical_per_pol_symbol")
    if ltne is not None and transformer is not None:
        basis += (
            f" RMPS per polarization symbol are {ltne:,.12g} for LTNE "
            f"and {transformer:,.12g} for transformer_ofdm."
        )
    idle, _ = _inference_speedup(run, ref, idle=True)
    if idle is not None:
        basis += f" The idle-GPU check (analysis/benchmark_idle.json) gave {idle:.4g}x."
    return basis


def _ber_basis(measure: Measure, run: RunRecord, index: Mapping[str, RunRecord]) -> str:
    basis = measure.basis
    if _test_ber(run)[1]:
        confidence = metric(run, "confidence")
        level = f" {100 * confidence:g}%" if confidence is not None else ""
        basis += f". With 0 errors, we report the recorded one-sided{level} BER upper bound."
        dsp = index.get(_runs_at("p6_dsp_only", measure.powers)[0])
        if dsp and dsp.complete:
            mismatch = _test_mismatch(run, dsp, measure.powers[0])
            if mismatch:
                basis += f" DSP-only comparison omitted due to {mismatch}."
            elif metric(dsp, "ber.total.errors") == 1:
                basis += " DSP-only had 1 test error, so this test cannot resolve LTNE vs DSP-only."
    return basis


def _evaluate(
    measure: Measure, index: Mapping[str, RunRecord], split: str = "test"
) -> tuple[float | None, str | None, list[RunRecord], list[RunRecord], str]:
    """(value, kind, runs, references, problem) for one comparison.

    ``split`` selects the metrics file of ``q`` and ``delta_q`` measures (``test`` =
    gain-corrected, ``test_raw`` = without the gain correction; ΔQ compares like with like).
    """
    if measure.kind in ("complexity", "reduction"):
        run = _complexity_run(index, measure.run, measure.powers)
        ref = (
            None
            if measure.reference is None
            else _complexity_run(index, measure.reference, measure.powers)
        )
        used = [r for r in (run,) if r is not None]
        refs = [r for r in (ref,) if r is not None]
        value = complexity_value(run, str(measure.quantity)) if run and run.complete else None
        if value is None:
            if measure.powers and run and run.complete:
                reason = f"{run.name} lacks {measure.quantity} in complexity.json"
                return None, None, used, refs, reason
            return None, None, used, refs, f"{measure.run}: no complete run"
        if measure.kind == "complexity":
            return value * measure.scale, "exact", used, refs, ""
        if run and ref and ref.complete:
            power = measure.powers[0] if measure.powers else None
            if mismatch := _test_mismatch(run, ref, power):
                return None, None, used, refs, mismatch
        base = complexity_value(ref, str(measure.quantity)) if ref and ref.complete else None
        if not base:
            if measure.powers and ref and ref.complete:
                reason = f"{ref.name} lacks valid {measure.quantity} in complexity.json"
                return None, None, used, refs, reason
            return None, None, used, refs, f"{measure.reference}: no complete run"
        return 100.0 * (1.0 - value / base), "exact", used, refs, ""
    runs = [index.get(n) for n in _runs_at(measure.run, measure.powers)]
    refs_ = (
        [index.get(n) for n in _runs_at(measure.reference, measure.powers)]
        if measure.reference
        else []
    )
    used = [r for r in runs if r is not None]
    used_refs = [r for r in refs_ if r is not None]
    names = _runs_at(measure.run, measure.powers)
    ref_names = _runs_at(measure.reference, measure.powers) if measure.reference else []
    missing = [
        n
        for n, r in zip(names + ref_names, runs + refs_, strict=True)
        if r is None or not r.complete
    ]
    if missing:
        return None, None, used, used_refs, "not complete: " + ", ".join(missing)
    if measure.kind in ("ber_reduction", "speedup"):
        for run, ref, power in zip(used, used_refs, measure.powers, strict=True):
            if mismatch := _test_mismatch(run, ref, power):
                return None, None, used, used_refs, mismatch
    if measure.kind == "speedup":
        speedup, problem = _inference_speedup(used[0], used_refs[0])
        return speedup, "exact" if not problem else None, used, used_refs, problem
    values: list[float] = []
    kinds: list[str] = []
    for i, run in enumerate(runs):
        assert run is not None
        if measure.kind in ("ber", "ber_reduction"):
            reference = used_refs[i] if measure.kind == "ber_reduction" else None
            value, ber_kind, problem = _ber_measurement(run, reference, measure.powers[i])
            if value is None or ber_kind is None:
                return None, ber_kind, used, used_refs, problem
            values.append(value)
            kinds.append(ber_kind)
            continue
        if measure.kind == "q":
            q, bound = q_value(run, split)
            if q is None:
                return None, "undefined", used, used_refs, f"{run.name}: Q undefined"
            values.append(q)
            kinds.append("lower_bound" if bound else "exact")
            continue
        ref = refs_[i]
        if measure.kind == "delta_q":
            d, kind = delta_q(q_value(run, split), q_value(ref, split))
        else:
            a = metric(run, "gmi_bits_per_symbol.total")
            b = metric(ref, "gmi_bits_per_symbol.total")
            d, kind = (None, "undefined") if a is None or b is None else (a - b, "exact")
        if d is None:
            return None, kind, used, used_refs, f"{run.name}: {kind}"
        values.append(d)
        kinds.append(kind)
    return statistics.fmean(values), _combine_kinds(kinds), used, used_refs, ""


def paper_table(
    records: Sequence[RunRecord],
    reported: pd.DataFrame,
    flags_by_key: Mapping[str, str] | None = None,
    comparisons: Sequence[Comparison] = COMPARISONS,
) -> pd.DataFrame:
    """One row per (reported value, comparison); unmatched reported values as not measured."""
    flags_by_key = flags_by_key or {}
    index = _index(records)
    by_key: dict[Key, list[Comparison]] = {}
    for comparison in comparisons:
        by_key.setdefault(comparison.key, []).append(comparison)
    known = {tuple(row[c] for c in KEY_COLUMNS) for row in reported.to_dict("records")}
    stale = [c.key for c in comparisons if c.key not in known]
    if stale:
        raise ValueError(f"comparisons without a reported_values.csv row: {stale}")
    rows: list[dict[str, Any]] = []
    for paper_row in reported.to_dict("records"):
        key = tuple(paper_row[c] for c in KEY_COLUMNS)
        base = {
            "paper": paper_row["paper"],
            "source": paper_row["source"],
            "condition": paper_row["condition"],
            "paper_method": paper_row["method"],
            "metric": paper_row["metric"],
            "paper_value": paper_row["value"],
            "paper_unit": paper_row["unit"],
            "paper_note": paper_row["note"],
        }
        if key not in by_key:
            rows.append(
                {**base, "status": "not measured", "reason": not_measured_reason(paper_row)}
            )
            continue
        for comparison in by_key[key]:
            m = comparison.measure
            value, kind, used, refs, problem = _evaluate(m, index)
            raw, raw_kind = None, None
            if m.kind in ("q", "delta_q") and not problem:
                raw, raw_kind, *_ = _evaluate(m, index, "test_raw")
            involved = used + refs
            statuses = {r.status for r in involved}
            if "invalid" in statuses:
                status = "invalid"
                problem = invalid_reasons(involved) or problem
            elif not problem:
                status = "measured"
            elif (
                (key[0] == 6 or m.kind == "reduction")
                and statuses == {"complete"}
                and used
                and (not m.reference or refs)
            ):
                status = "not measured"
            elif not involved or statuses == {"not_run"}:
                status = "not run"
            else:
                status = next(
                    (
                        s.replace("_", " ")
                        for s in ("failed", "running", "incomplete", "not_run")
                        if s in statuses
                    ),
                    "incomplete",
                )
            basis: str | None = m.basis
            if status in ("invalid", "not measured") or (key[0] == 6 and problem):
                basis = None  # Markdown shows the reason instead.
            elif key[0] == 6:
                if m.kind in ("ber", "ber_reduction"):
                    basis = _ber_basis(m, used[0], index)
                elif m.kind == "speedup":
                    basis = m.basis + _speedup_basis(used[0], refs[0])
            changes = []
            for r in used:
                changes += [c for c in r.changes_from_paper if c not in changes]
            flags = [f"{r.key}: {flags_by_key[r.key]}" for r in involved if flags_by_key.get(r.key)]
            rows.append(
                {
                    **base,
                    "status": status,
                    "measured_value": value,
                    "measured_kind": kind,
                    "measured_value_raw": raw,
                    "measured_kind_raw": raw_kind if raw is not None else None,
                    "sign_differs": sign_differs(value, raw) if m.kind == "delta_q" else None,
                    "measured_unit": m.unit or paper_row["unit"],
                    "measured_basis": basis,
                    "measured_runs": "; ".join(_keys(m.run, m.powers, used)),
                    "reference_runs": (
                        "; ".join(_keys(m.reference, m.powers, refs)) if m.reference else None
                    ),
                    "measured_powers_dbm": ",".join(f"{p:g}" for p in m.powers) or None,
                    "measured_dataset": used[0].dataset if used else None,
                    "measured_flags": " | ".join(flags) or None,
                    "changes_from_paper": "; ".join(changes) or None,
                    "reason": problem or None,
                }
            )
    return frame(rows, PAPER_COLUMNS)


def _keys(entry: str, powers: Sequence[float], records: Sequence[RunRecord]) -> list[str]:
    if records and not powers:
        return [r.key for r in records]
    return [f"{TRACK}/{n}" for n in _runs_at(entry, powers)]


def paper_markdown(table: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for row in table.to_dict("records"):
        value = row["measured_value"]
        prefix = {"lower_bound": ">=", "upper_bound": "<="}.get(str(row["measured_kind"]), "")
        rows.append(
            {
                "paper": row["paper"],
                "source": row["source"],
                "condition": row["condition"],
                "method / metric": f"{row['paper_method']} / {row['metric']}",
                "paper value": f"{row['paper_value']} {row['paper_unit']}".strip(),
                "measured": "" if value is None else f"{prefix}{value:.4g} {row['measured_unit']}",
                "measured raw": ""
                if row["measured_value_raw"] is None
                else {"lower_bound": ">=", "upper_bound": "<="}.get(
                    str(row["measured_kind_raw"]), ""
                )
                + f"{row['measured_value_raw']:.4g}"
                + (" !" if row["sign_differs"] else ""),
                "status": row["status"],
                "basis / reason": row["measured_basis"] or row["reason"] or "",
                "flags": row["measured_flags"] or "",
            }
        )
    columns = [
        "paper",
        "source",
        "condition",
        "method / metric",
        "paper value",
        "measured",
        "measured raw",
        "status",
        "basis / reason",
        "flags",
    ]
    return frame(rows, columns)
