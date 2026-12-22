"""Tables built only from saved run outputs (``runs``, per-track summaries).

Every expected run has a row, whatever its status. Measured values come from the
run directories; paper values live in :mod:`optical_comm.reporting.paper_values`
and are never put into these columns.

Reference for every Δ: the complete ``dsp_only`` run with the same ``dataset_id``
and launch power (any track). Bounds are kept explicit: with zero test errors the
BER is the one-sided 95 % upper bound and Q a lower bound, so ΔQ is a lower bound;
when the reference Q is itself a lower bound, ΔQ is an upper bound.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from optical_comm.evaluation.metrics import q_from_ber
from optical_comm.experiments.spec import original_run, power_tag
from optical_comm.experiments.tracking import markdown_table
from optical_comm.reporting.records import RunRecord, lookup

REFERENCE_METHOD = "dsp_only"
SIGNIFICANT_DELTA_Q_DB = 0.1  # protocol: smaller ΔQ differences are not claimed
LEARNED_TOLERANCE = 1e-3  # TrainingConfig.learned_tolerance default (protocol)

RUN_COLUMNS: dict[str, str] = {
    "track": "Namespace: paper_reproduction, common_comparison, common_extended or ablation.",
    "run": "Run directory name (<entry>__p<power>dBm).",
    "original_run": "Source of the fixed learning rate (track/run) for extended runs.",
    "entry": "Experiment-file entry name (run without the power tag).",
    "expected": "True when an experiment file declares the run; False for stray directories.",
    "method": "Runner method: learned, dsp_only, linear or dbp.",
    "model": "Registry model name (learned) or method label (baselines).",
    "model_config": "configs/model/<name>.yaml of a learned run.",
    "papers": "Paper numbers the run refers to (docs/papers).",
    "references": "Paper tables/figures/equations the run follows.",
    "dataset": "Dataset config name (configs/dataset).",
    "dataset_id": "Content-hashed dataset id of the evaluated data.",
    "power_dbm": "Launch power per channel [dBm].",
    "seed": "Run seed.",
    "status": "complete, capped, invalid (training coverage below 95% in any epoch), "
    "incomplete, running, failed or not_run.",
    "missing": "Expected files absent from the run directory.",
    "error": "Error message of a failed run.",
    "flags": "Human-readable caveats (training coverage invalid or not verifiable, "
    "MSE not below zero compensation, time limit, zero "
    "errors, bounds, sign of delta Q changing with the gain correction, ...).",
    "mse_below_zero_comp": "MSE below zero compensation: best validation MSE < (1 - 1e-3) x "
    "zero-compensation MSE. Training success only, NOT a compensation claim (an MSE-trained "
    "output can lower the MSE without raising Q); compensation = delta_q_db / val_delta_q_db.",
    "mse_margin_vs_zero_comp": "1 - best validation MSE ratio (positive = below zero "
    "compensation).",
    "best_val_mse_ratio": "Best validation MSE / zero-compensation MSE during training.",
    "val_mse_ratio_raw": "Validation MSE ratio of the selected output before gain correction.",
    "selected_lr": "Learning rate chosen on validation MSE.",
    "lr_candidates": "Candidate learning rates with their best validation MSE ratio.",
    "epochs_completed": "Epochs of the main training run.",
    "best_epoch": "Epoch of the selected (minimum validation MSE) weights.",
    "stop_reason": "early_stopping, max_epochs, time_limit or diverged.",
    "train_wall_time_s": "Wall time of the main training run [s].",
    "run_wall_time_s": "Wall time of the whole run incl. LR selection and evaluation [s].",
    "reload_ok": "best.pt reloaded and reproduced the logged validation MSE.",
    "val_q_db": "Validation Q after gain correction [dB].",
    "val_q_db_raw": "Validation Q before gain correction [dB].",
    "test_bit_errors": "Test bit errors (after gain correction).",
    "test_bits": "Test bits evaluated.",
    "test_ber": "Test BER = errors / bits.",
    "test_ber_ci_low": "Lower end of the 95 % Clopper-Pearson interval (0 with zero errors).",
    "test_ber_ci_high": "Upper end (one-sided 95 % upper bound with zero errors).",
    "test_zero_errors": "No test bit error: BER is an upper bound, Q a lower bound.",
    "test_q_db": "Test Q from BER [dB] (lower bound when test_q_is_lower_bound).",
    "test_q_is_lower_bound": "Q computed from the zero-error BER upper bound.",
    "test_q_db_ci_low": "Q at test_ber_ci_high [dB].",
    "test_q_db_ci_high": "Q at test_ber_ci_low [dB] (empty with zero errors).",
    "reference_run": "dsp_only run used for the deltas (same dataset_id and power).",
    "delta_q_db": "Test Q minus the reference test Q, both gain-corrected (primary) [dB].",
    "delta_q_kind": "exact, lower_bound, upper_bound, undetermined, undefined or no_reference.",
    "delta_q_ge_0p1_db": "|delta_q_db| >= 0.1 dB (smaller differences are not claimed).",
    "delta_q_raw_db": "Raw test Q minus the reference's raw test Q (no gain correction) [dB].",
    "delta_q_kind_raw": "Bound kind of delta_q_raw_db.",
    "delta_q_sign_differs": "delta_q_db and delta_q_raw_db have opposite signs (any size; see "
    "delta_q_claim_differs for differences at the 0.1 dB claim level).",
    "delta_q_claim": "Claim from delta_q_db: gain (>= +0.1 dB), loss (<= -0.1 dB), below 0.1 dB "
    "(not claimed) or undetermined (a bound on the wrong side, or undefined).",
    "delta_q_claim_raw": "The same claim from delta_q_raw_db.",
    "delta_q_claim_differs": "delta_q_claim and delta_q_claim_raw differ: the conclusion depends "
    "on the gain correction.",
    "val_delta_q_db": "Validation Q minus the reference validation Q, gain-corrected [dB].",
    "val_delta_q_kind": "Bound kind of val_delta_q_db.",
    "val_delta_q_raw_db": "Same without gain correction (val_raw.json) [dB].",
    "val_delta_q_kind_raw": "Bound kind of val_delta_q_raw_db.",
    "delta_snr_db": "Test SNR minus the reference SNR [dB].",
    "delta_gmi": "Test GMI minus the reference GMI [bit/symbol per polarization].",
    "test_snr_db": "Test SNR = 10 log10(E|x|^2 / E|y - x|^2) [dB].",
    "test_gmi": "Test GMI, mean of X and Y [bit/symbol per polarization].",
    "test_ngmi": "GMI / bits per symbol.",
    "test_ser": "Test symbol error rate.",
    "test_evm_rms_percent": "Test EVM [% rms].",
    "test_mse_ratio": "Test MSE / zero-compensation MSE after gain correction.",
    "n_frames": "Test frames.",
    "frame_ber_min": "Smallest per-frame test BER.",
    "frame_ber_max": "Largest per-frame test BER.",
    "frame_q_db_min": "Q of the worst frame [dB].",
    "frame_q_db_max": "Q of the best frame [dB] (empty if a frame has zero errors).",
    "test_q_db_raw": "Test Q before gain correction [dB].",
    "test_q_is_lower_bound_raw": "Raw Q is a lower bound (zero raw errors).",
    "gain_q_change_db": "test_q_db - test_q_db_raw [dB].",
    "gain_x_abs": "|a_X|, validation-fitted complex gain of X.",
    "gain_x_phase_deg": "arg(a_X) [deg].",
    "gain_y_abs": "|a_Y|.",
    "gain_y_phase_deg": "arg(a_Y) [deg].",
    "params": "Trainable parameters (0 for training-free methods).",
    "rmps_theoretical": "Theoretical real multiplications as recorded (unit in rmps_unit).",
    "rmps_executed": "Executed real multiplications as recorded (unit in rmps_unit).",
    "rmps_unit": "Unit of rmps_theoretical / rmps_executed (DP time slot, or per pol symbol).",
    "rmps_theoretical_per_pol_symbol": "Theoretical real multiplications per polarization "
    "symbol, incl. feature generation (DBP: Hamgini Eq. 9, NFFT 1024).",
    "rmps_executed_per_pol_symbol": "Executed real multiplications per polarization symbol.",
    "flops_per_symbol": "FLOPs per DP time slot (MAC = 2).",
    "lookahead_positions": "Future symbols needed (right context).",
    "bench_device": "Benchmark device type.",
    "bench_device_name": "Benchmark device name.",
    "bench_precision": "Benchmark precision.",
    "bench_batch_positions": "Recovered positions per benchmark batch.",
    "bench_latency_median_s": "Median latency per batch [s].",
    "bench_throughput_symbols_per_s": "Recovered polarization symbols per second.",
    "bench_peak_memory_bytes": "Peak device memory during the benchmark [bytes].",
    "bench_error": "Benchmark error message, if it failed.",
    "git_commit": "Commit the run was executed from.",
    "git_dirty": "The checkout had uncommitted changes.",
    "experiment_file": "Experiment file declaring the run.",
    "changes_from_paper": "Declared deviations from the paper condition.",
    "notes": "Run notes from the experiment file.",
}


def _finite(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


SPLITS = ("test", "test_raw", "val", "val_raw")


def q_value(record: RunRecord | None, split: str = "test") -> tuple[float | None, bool]:
    """(Q [dB], is a lower bound) of a complete run from ``metrics/<split>.json``.

    ``split``: ``test`` / ``val`` (gain-corrected, primary) or ``test_raw`` / ``val_raw``.
    """
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    metrics = getattr(record, split) if record is not None and record.complete else None
    if metrics is None:
        return None, False
    return _finite(metrics.get("q_db")), bool(metrics.get("q_is_lower_bound"))


def claim(value: float | None, kind: str | None) -> str | None:
    """gain / loss / below 0.1 dB / undetermined, at the protocol's 0.1 dB claim level."""
    if kind is None or kind == "no_reference":
        return None
    if value is None or kind not in ("exact", "lower_bound", "upper_bound"):
        return "undetermined"
    if value >= SIGNIFICANT_DELTA_Q_DB and kind != "upper_bound":
        return "gain"
    if value <= -SIGNIFICANT_DELTA_Q_DB and kind != "lower_bound":
        return "loss"
    return "below 0.1 dB" if kind == "exact" else "undetermined"


def sign_differs(a: float | None, b: float | None) -> bool | None:
    """Opposite strict signs (``None`` when either is missing)."""
    if a is None or b is None:
        return None
    return a * b < 0


def delta_q(
    run: tuple[float | None, bool], ref: tuple[float | None, bool]
) -> tuple[float | None, str]:
    """``(Q_run - Q_ref, kind)`` keeping the direction of any bound."""
    (q, q_bound), (r, r_bound) = run, ref
    if q is None or r is None:
        return None, "undefined"
    if q_bound and r_bound:
        return None, "undetermined (both Q are lower bounds)"
    if r_bound:
        return q - r, "upper_bound"
    return q - r, "lower_bound" if q_bound else "exact"


def metric(record: RunRecord | None, dotted: str, split: str = "test") -> float | None:
    if record is None or not record.complete:
        return None
    return _finite(lookup(getattr(record, split), dotted))


def complexity_value(record: RunRecord | None, key: str) -> float | None:
    if record is None or record.status == "invalid" or record.complexity is None:
        return None
    return _finite(record.complexity.get(key))


def rmps_per_pol(record: RunRecord | None, executed: bool = False) -> tuple[float | None, str]:
    """(real multiplications per polarization symbol, source field).

    ``complexity.json`` of learned and linear runs stores RMPS per DP time slot plus the
    ``*_per_pol_symbol`` half. DBP stores ``rmps_theoretical`` already per polarization
    symbol (Hamgini Eq. 9); runs made before ``rmps_theoretical_per_pol_symbol`` existed
    for DBP are read accordingly.
    """
    if record is None or record.complexity is None:
        return None, ""
    kind = "executed" if executed else "theoretical"
    key = f"rmps_{kind}_per_pol_symbol"
    value = complexity_value(record, key)
    if value is not None:
        return value, key
    base = complexity_value(record, f"rmps_{kind}")
    if base is None:
        return None, ""
    if record.method in ("dbp", "dsp_only"):
        return base, f"rmps_{kind} (already per polarization symbol for {record.method})"
    return base / 2, f"rmps_{kind} / 2"


class References:
    """Complete ``dsp_only`` runs by ``(dataset_id, power)``."""

    def __init__(self, records: Iterable[RunRecord]) -> None:
        self.by_key: dict[tuple[str, float], RunRecord] = {}
        self.warnings: list[str] = []
        for record in records:
            if record.method != REFERENCE_METHOD or not record.complete:
                continue
            key = (str(record.dataset_id), float(record.power_dbm or 0.0))
            first = self.by_key.setdefault(key, record)
            if first is not record and q_value(first) != q_value(record):
                self.warnings.append(
                    f"{first.key} and {record.key} disagree on test Q at the same data"
                )

    def get(self, record: RunRecord) -> RunRecord | None:
        if not record.complete or record.dataset_id is None or record.power_dbm is None:
            return None
        return self.by_key.get((str(record.dataset_id), float(record.power_dbm)))


def deltas(record: RunRecord, ref: RunRecord | None) -> dict[str, Any]:
    """ΔQ (test and validation, gain-corrected and raw), ΔSNR, ΔGMI vs the reference.

    Each ΔQ compares like with like: corrected with the reference's corrected Q, raw
    with the reference's raw Q.
    """
    if not record.complete:
        return {"reference_run": None, "delta_q_db": None, "delta_q_kind": None}
    if ref is None:
        return {
            "reference_run": None,
            **{k: None for k in ("delta_q_db", "delta_q_raw_db", "val_delta_q_db")},
            "delta_q_kind": "no_reference",
        }
    value, kind = delta_q(q_value(record), q_value(ref))
    raw, raw_kind = delta_q(q_value(record, "test_raw"), q_value(ref, "test_raw"))
    val, val_kind = delta_q(q_value(record, "val"), q_value(ref, "val"))
    val_raw, val_raw_kind = delta_q(q_value(record, "val_raw"), q_value(ref, "val_raw"))
    snr, ref_snr = metric(record, "snr_db.total"), metric(ref, "snr_db.total")
    gmi, ref_gmi = (
        metric(record, "gmi_bits_per_symbol.total"),
        metric(ref, "gmi_bits_per_symbol.total"),
    )
    return {
        "reference_run": ref.key,
        "delta_q_db": value,
        "delta_q_kind": kind,
        "delta_q_ge_0p1_db": None if value is None else abs(value) >= SIGNIFICANT_DELTA_Q_DB,
        "delta_q_raw_db": raw,
        "delta_q_kind_raw": raw_kind,
        "delta_q_sign_differs": sign_differs(value, raw),
        "delta_q_claim": claim(value, kind),
        "delta_q_claim_raw": claim(raw, raw_kind),
        "delta_q_claim_differs": claim(value, kind) != claim(raw, raw_kind),
        "val_delta_q_db": val,
        "val_delta_q_kind": val_kind,
        "val_delta_q_raw_db": val_raw,
        "val_delta_q_kind_raw": val_raw_kind,
        "delta_snr_db": None if snr is None or ref_snr is None else snr - ref_snr,
        "delta_gmi": None if gmi is None or ref_gmi is None else gmi - ref_gmi,
    }


def _gain(record: RunRecord, pol: str) -> dict[str, Any]:
    gain = lookup(record.test, f"gain_correction.{pol}")
    if not isinstance(gain, Mapping):
        return {}
    re, im = _finite(gain.get("re")), _finite(gain.get("im"))
    phase = None if re is None or im is None else math.degrees(math.atan2(im, re))
    p = pol.lower()
    return {f"gain_{p}_abs": _finite(gain.get("abs")), f"gain_{p}_phase_deg": phase}


def _frames(test: Mapping[str, Any]) -> dict[str, Any]:
    frame = test.get("per_frame") or {}
    values = lookup(frame, "ber.values") or []
    if not values:
        return {}
    low, high = min(values), max(values)
    return {
        "n_frames": len(values),
        "frame_ber_min": low,
        "frame_ber_max": high,
        "frame_q_db_min": q_from_ber(high),
        "frame_q_db_max": q_from_ber(low),
    }


def _lr_candidates(lr: Mapping[str, Any] | None) -> str | None:
    if not lr:
        return None
    parts = []
    for cand in lr.get("candidates", []):
        ratio = cand.get("best_val_ratio")
        parts.append(f"{cand.get('lr'):g}={'' if ratio is None else f'{ratio:.6g}'}")
    return "; ".join(parts)


def _benchmark(record: RunRecord) -> dict[str, Any]:
    bench = lookup(record.complexity, "benchmark")
    if not isinstance(bench, Mapping):
        return {}
    if "error" in bench:
        return {"bench_error": bench["error"]}
    return {
        "bench_device": bench.get("device"),
        "bench_device_name": bench.get("device_name"),
        "bench_precision": bench.get("precision"),
        "bench_batch_positions": bench.get("batch_positions"),
        "bench_latency_median_s": lookup(bench, "latency_s.median"),
        "bench_throughput_symbols_per_s": bench.get("throughput_symbols_per_s"),
        "bench_peak_memory_bytes": bench.get("peak_memory_bytes"),
    }


def flags(record: RunRecord, row: Mapping[str, Any]) -> str:
    """Caveats a reader must see next to the numbers."""
    out: list[str] = []
    if not record.expected:
        out.append("not declared in any experiment file")
    if record.status != "complete":
        out.append(record.status.replace("_", " "))
    if record.coverage_note:
        out.append(record.coverage_note)
    if record.learned_method and row.get("mse_below_zero_comp") is False:
        out.append("validation MSE not below zero compensation")
    if row.get("stop_reason") == "time_limit":
        out.append("time limit reached: possibly not converged")
    if row.get("stop_reason") == "diverged":
        out.append("training diverged")
    if row.get("reload_ok") is False:
        out.append("reload check failed")
    if row.get("test_zero_errors"):
        out.append("zero test errors: BER upper bound, Q lower bound")
    if row.get("delta_q_kind") == "upper_bound":
        out.append("reference has zero errors: delta Q is an upper bound")
    if row.get("delta_q_sign_differs"):
        out.append("sign of delta Q differs between gain-corrected and raw")
    if row.get("delta_q_claim_differs"):
        out.append(
            f"delta Q claim depends on the gain correction ({row.get('delta_q_claim')} "
            f"corrected, {row.get('delta_q_claim_raw')} raw)"
        )
    if row.get("delta_q_kind") == "no_reference":
        out.append("no dsp_only reference at this dataset and power")
    if row.get("bench_error"):
        out.append("benchmark failed")
    return "; ".join(out)


def run_row(record: RunRecord, ref: RunRecord | None) -> dict[str, Any]:
    summary = record.train_summary or {}
    reload = summary.get("reload_check") or record.config.get("reload_check") or {}
    row: dict[str, Any] = {
        "track": record.track,
        "run": record.name,
        "original_run": original_run(record.track, record.name),
        "entry": record.base_name,
        "expected": record.expected,
        "method": record.method,
        "model": record.model,
        "model_config": record.model_config_name,
        "papers": ",".join(str(p) for p in record.papers),
        "references": "; ".join(record.references),
        "dataset": record.dataset,
        "dataset_id": record.dataset_id,
        "power_dbm": record.power_dbm,
        "seed": record.seed,
        "status": record.status,
        "missing": ";".join(record.missing),
        "error": record.status_record.get("error"),
        "experiment_file": record.spec.experiment_file if record.spec else None,
        "changes_from_paper": "; ".join(record.changes_from_paper),
        "notes": record.notes,
        "git_commit": record.provenance.get("git_commit"),
        "git_dirty": (
            bool(record.provenance["git_dirty_paths"])
            if "git_dirty_paths" in record.provenance
            else None
        ),
        "run_wall_time_s": record.provenance.get("wall_time_s"),
    }
    if record.status == "invalid":
        row["flags"] = flags(record, row)
        return row
    if record.learned_method and summary:
        row.update(
            {
                "mse_below_zero_comp": summary.get("learned"),
                "mse_margin_vs_zero_comp": summary.get("learned_margin"),
                "best_val_mse_ratio": summary.get("best_val_ratio"),
                "epochs_completed": summary.get("epochs_completed"),
                "best_epoch": summary.get("best_epoch"),
                "stop_reason": summary.get("stop_reason"),
                "train_wall_time_s": summary.get("wall_time_s"),
            }
        )
    if record.learned_method:
        row["selected_lr"] = lookup(record.lr_selection, "selected_lr") or record.config.get(
            "selected_lr"
        )
        row["lr_candidates"] = _lr_candidates(record.lr_selection)
        row["reload_ok"] = reload.get("ok") if reload else None
    if record.val_raw is not None:
        row["val_mse_ratio_raw"] = record.val_raw.get("mse_ratio")
        row["val_q_db_raw"] = record.val_raw.get("q_db")
    if record.val is not None:
        row["val_q_db"] = record.val.get("q_db")
    test = record.test
    if test is not None:
        total = lookup(test, "ber.total") or {}
        row.update(
            {
                "test_bit_errors": total.get("errors"),
                "test_bits": total.get("bits"),
                "test_ber": total.get("ber"),
                "test_ber_ci_low": total.get("ber_ci_low"),
                "test_ber_ci_high": total.get("ber_ci_high"),
                "test_zero_errors": total.get("zero_errors"),
                "test_q_db": test.get("q_db"),
                "test_q_is_lower_bound": test.get("q_is_lower_bound"),
                "test_q_db_ci_low": total.get("q_db_ci_low"),
                "test_q_db_ci_high": total.get("q_db_ci_high"),
                "test_snr_db": lookup(test, "snr_db.total"),
                "test_gmi": lookup(test, "gmi_bits_per_symbol.total"),
                "test_ngmi": test.get("ngmi"),
                "test_ser": lookup(test, "ser.total"),
                "test_evm_rms_percent": test.get("evm_rms_percent"),
                "test_mse_ratio": test.get("mse_ratio"),
                **_frames(test),
                **_gain(record, "X"),
                **_gain(record, "Y"),
            }
        )
    if record.test_raw is not None:
        row["test_q_db_raw"] = record.test_raw.get("q_db")
        row["test_q_is_lower_bound_raw"] = record.test_raw.get("q_is_lower_bound")
        q, q_raw = _finite(row.get("test_q_db")), _finite(row["test_q_db_raw"])
        row["gain_q_change_db"] = None if q is None or q_raw is None else q - q_raw
    if record.complexity is not None:
        for key in (
            "params",
            "rmps_theoretical",
            "rmps_executed",
            "flops_per_symbol",
            "lookahead_positions",
        ):
            row[key] = record.complexity.get(key)
        row["rmps_unit"] = record.complexity.get("rmps_unit") or (
            "per polarization symbol" if record.method == "dbp" else "per DP time slot"
        )
        row["rmps_theoretical_per_pol_symbol"] = rmps_per_pol(record)[0]
        row["rmps_executed_per_pol_symbol"] = rmps_per_pol(record, executed=True)[0]
        row.update(_benchmark(record))
    row.update(deltas(record, ref))
    row["flags"] = flags(record, row)
    return row


def frame(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> pd.DataFrame:
    """DataFrame with exactly ``columns``; missing values are ``None`` (empty in CSV)."""
    table = pd.DataFrame([{c: row.get(c) for c in columns} for row in rows], columns=list(columns))
    return table.astype(object).where(table.notna(), None)


def runs_table(records: Sequence[RunRecord], refs: References | None = None) -> pd.DataFrame:
    refs = refs or References(records)
    return frame([run_row(r, refs.get(r)) for r in records], list(RUN_COLUMNS))


# --- common_comparison summary ---------------------------------------------------------

DELTA_KEYS = (
    "delta_q_db",
    "delta_q_kind",
    "delta_q_raw_db",
    "delta_q_kind_raw",
    "delta_q_sign_differs",
    "val_delta_q_db",
    "val_delta_q_raw_db",
)


def _signed(value: float | None, kind: str | None) -> str:
    if value is None:
        return "-"
    return {"lower_bound": ">=", "upper_bound": "<="}.get(str(kind), "") + f"{value:+.2f}"


def _cell(q: float | None, bound: bool, delta: Mapping[str, Any], status: str) -> str:
    """``Q (ΔQ corrected / ΔQ raw)``; ``!`` marks a sign change between the two."""
    if status != "complete":
        return status.replace("_", " ")
    if q is None:
        return "Q undefined"
    text = f"{'>=' if bound else ''}{q:.2f}"
    if delta.get("delta_q_db") is not None or delta.get("delta_q_raw_db") is not None:
        corrected = _signed(delta.get("delta_q_db"), delta.get("delta_q_kind"))
        raw = _signed(delta.get("delta_q_raw_db"), delta.get("delta_q_kind_raw"))
        text += f" ({corrected} / {raw}){' !' if delta.get('delta_q_sign_differs') else ''}"
    return text


def common_summary(
    records: Sequence[RunRecord], refs: References, track: str = "common_comparison"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rows = methods, columns = powers: (numeric CSV table, Markdown cell table).

    Numeric columns per power ``<tag>``: ``q_db@``, ``q_lower_bound@``, ``delta_q_db@``
    (gain-corrected), ``delta_q_kind@``, ``delta_q_raw_db@``, ``delta_q_sign_differs@``,
    ``val_delta_q_db@``, ``val_delta_q_raw_db@``, ``status@``, ``reason@``. A run not declared at
    a power is empty. A declared run that has not completed shows its status.
    """
    chosen = [r for r in records if r.track == track and r.expected]
    powers = sorted({float(r.power_dbm) for r in chosen if r.power_dbm is not None})
    entries: dict[str, list[RunRecord]] = {}
    for record in chosen:
        entries.setdefault(record.base_name, []).append(record)
    numeric, cells = [], []
    for entry, group in entries.items():
        by_power = {float(r.power_dbm or 0.0): r for r in group}
        first = next((r for r in group if r.complete), group[0])
        row: dict[str, Any] = {
            "entry": entry,
            "method": first.method,
            "model": first.model,
            "papers": ",".join(str(p) for p in first.papers),
            "params": complexity_value(first, "params"),
            "rmps_per_pol_symbol": rmps_per_pol(first)[0],
            "n_complete": sum(r.complete for r in group),
            "n_declared": len(group),
            "mse_not_below_zero_comp_at": ",".join(
                f"{r.power_dbm:+.1f}"
                for r in group
                if r.complete and r.learned_method and lookup(r.train_summary, "learned") is False
            ),
        }
        md: dict[str, Any] = {"method": entry, "kind": first.method}
        for power in powers:
            tag = power_tag(power)
            at = by_power.get(power)
            if at is None:
                md[f"{power:+.0f} dBm"] = ""
                continue
            q, bound = q_value(at)
            delta = deltas(at, refs.get(at))
            row.update(
                {
                    f"q_db@{tag}": q,
                    f"q_lower_bound@{tag}": bound if at.complete else None,
                    **{f"{key}@{tag}": delta.get(key) for key in DELTA_KEYS},
                    f"status@{tag}": at.status,
                    f"reason@{tag}": at.coverage_note,
                }
            )
            md[f"{power:+.0f} dBm"] = _cell(q, bound, delta, at.status)
            if at.coverage_note:
                md[f"{power:+.0f} dBm"] += f" ({at.coverage_note})"
        numeric.append(row)
        cells.append(md)
    head = [
        "entry",
        "method",
        "model",
        "papers",
        "params",
        "rmps_per_pol_symbol",
        "n_complete",
        "n_declared",
        "mse_not_below_zero_comp_at",
    ]
    per_power = [
        f"{name}@{power_tag(p)}"
        for p in powers
        for name in ("q_db", "q_lower_bound", *DELTA_KEYS, "status", "reason")
    ]
    md_columns = ["method", "kind", *(f"{p:+.0f} dBm" for p in powers)]
    return frame(numeric, head + per_power), frame(cells, md_columns)


# --- writing ----------------------------------------------------------------------------


def write_table(
    table: pd.DataFrame,
    tables_dir: Path,
    name: str,
    *,
    markdown: pd.DataFrame | None = None,
    title: str | None = None,
    notes: Sequence[str] = (),
) -> dict[str, str]:
    """``<name>.csv`` (exact values) and ``<name>.md`` (rounded copy, or ``markdown``)."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    csv_path = tables_dir / f"{name}.csv"
    table.to_csv(csv_path, index=False, lineterminator="\n")
    md_path = tables_dir / f"{name}.md"
    lines = [f"# {title or name}", ""]
    lines += [f"- {note}" for note in notes]
    if notes:
        lines.append("")
    lines += [markdown_table(markdown if markdown is not None else table), ""]
    md_path.write_text("\n".join(lines))
    return {"csv": str(csv_path), "md": str(md_path)}


def write_column_docs(tables_dir: Path, docs: Mapping[str, Mapping[str, str]]) -> str:
    """``columns.md``: one section per table with every column described."""
    lines = ["# Column definitions", ""]
    for table, columns in docs.items():
        lines += [f"## {table}", "", "| column | meaning |", "| --- | --- |"]
        lines += [f"| `{c}` | {text} |" for c, text in columns.items()]
        lines.append("")
    path = tables_dir / "columns.md"
    path.write_text("\n".join(lines))
    return str(path)
