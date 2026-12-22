"""Ablation pairs (changed component vs its partner) and seed spread.

The experiment files do not name partners, so the pairs are declared here, by
entry name; a pair is evaluated at every power its run is declared at, with the
partner at the same power. The ``changed`` column is computed from the resolved
configurations, so a pair whose runs differ in more than the named component shows
it. Ablation runs that are neither run nor partner of a pair still get a row
(``component = "unpaired"``).
"""

from __future__ import annotations

import json
import math
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pandas as pd

from optical_comm.experiments.spec import power_tag
from optical_comm.reporting.records import RunRecord, invalid_reasons, lookup
from optical_comm.reporting.tables import (
    SIGNIFICANT_DELTA_Q_DB,
    References,
    complexity_value,
    delta_q,
    deltas,
    frame,
    metric,
    q_value,
    rmps_per_pol,
    sign_differs,
)

CC, AB = "common_comparison", "ablation"
_DERIVED_TRANSFORMER = "transformer_swiglu_rope"
_REG400 = "transformer_swiglu_rope_reg400"
_REG400_RETRY = f"{_REG400}_retry"


@dataclass(frozen=True)
class Pair:
    family: str
    component: str
    run: tuple[str, str]  # (track, entry)
    partner: tuple[str, str] | None


def _p(family: str, component: str, run: str, partner: str | None) -> Pair:
    def where(entry: str) -> tuple[str, str]:
        track, _, name = entry.partition("/")
        return (track, name) if name else (AB, track)

    return Pair(family, component, where(run), None if partner is None else where(partner))


ABLATION_PAIRS: tuple[Pair, ...] = (
    _p("masked_transformer", "physics mask (b = 32)", "masked_b32", "nomask_b32"),
    _p("masked_transformer", "physics mask (b = 64)", "masked_b64", "nomask_b64"),
    _p(
        "masked_transformer",
        "physics mask (b = 128)",
        f"{CC}/masked_transformer",
        f"{CC}/transformer",
    ),
    _p("nleformer", "GQA (standard FFN)", "nleformer_gqa_only", "nleformer_standard"),
    _p("nleformer", "EfficientFFN (MHA)", "nleformer_effn_only", "nleformer_standard"),
    _p("nleformer", "GQA (with EfficientFFN)", f"{CC}/nleformer", "nleformer_effn_only"),
    _p("nleformer", "EfficientFFN (with GQA)", f"{CC}/nleformer", "nleformer_gqa_only"),
    _p("nleformer", "GQA + EfficientFFN", f"{CC}/nleformer", "nleformer_standard"),
    _p("performer", "FAVOR+ vs exact attention (L_in 128)", "performer_l128", "transformer_l128"),
    _p("performer", "FAVOR+ vs exact attention (L_in 256)", f"{CC}/performer", f"{CC}/transformer"),
    _p("performer", "FAVOR+ vs exact attention (L_in 512)", "performer_l512", "transformer_l512"),
    _p("performer", "window length 128 vs 256", "performer_l128", f"{CC}/performer"),
    _p("performer", "window length 512 vs 256", "performer_l512", f"{CC}/performer"),
    _p("performer", "random features 16 vs 64", "performer_m16", f"{CC}/performer"),
    _p("performer", "random features 256 vs 64", "performer_m256", f"{CC}/performer"),
    _p("transformer", "window length 128 vs 256", "transformer_l128", f"{CC}/transformer"),
    _p("transformer", "window length 512 vs 256", "transformer_l512", f"{CC}/transformer"),
    _p(
        "transformer",
        "SwiGLU + RoPE + width + depth (derived)",
        _DERIVED_TRANSFORMER,
        f"{CC}/transformer",
    ),
    _p("transformer", "400 epochs + dropout + AdamW", _REG400, _DERIVED_TRANSFORMER),
    _p(
        "transformer",
        "SwiGLU + RoPE + width + depth + 400 epochs + dropout + AdamW",
        _REG400,
        f"{CC}/transformer",
    ),
    _p(
        "transformer",
        "400 epochs + dropout + AdamW, retry at 1e-3",
        _REG400_RETRY,
        _DERIVED_TRANSFORMER,
    ),
    _p(
        "transformer",
        "SwiGLU + RoPE + width + depth + 400 epochs + dropout + AdamW, retry at 1e-3",
        _REG400_RETRY,
        f"{CC}/transformer",
    ),
    _p("transformer", "retry at 1e-3 vs diverged 3e-3", _REG400_RETRY, _REG400),
    _p("preformer", "segment length L0 = 1", "preformer_l0_1", f"{CC}/preformer"),
    _p("preformer", "segment length L0 = 16", "preformer_l0_16", f"{CC}/preformer"),
    _p("preformer", "predictive variant", "preformer_predictive", f"{CC}/preformer"),
    _p("bilstm", "lookahead 0", "bilstm_right0", f"{CC}/bilstm"),
    _p("bilstm", "lookahead 16", "bilstm_right16", f"{CC}/bilstm"),
    _p("bilstm", "lookahead 32", "bilstm_right32", f"{CC}/bilstm"),
    _p("seed", "seed 1 vs 0 (transformer)", "transformer_seed1", f"{CC}/transformer"),
    _p("seed", "seed 2 vs 0 (transformer)", "transformer_seed2", f"{CC}/transformer"),
    _p("seed", "seed 1 vs 0 (mlp)", "mlp_seed1", f"{CC}/mlp"),
    _p("seed", "seed 2 vs 0 (mlp)", "mlp_seed2", f"{CC}/mlp"),
)

ABLATION_COLUMNS = [
    "family",
    "component",
    "power_dbm",
    "run",
    "partner",
    "run_status",
    "partner_status",
    "reason",
    "changed",
    "run_q_db",
    "run_q_lower_bound",
    "partner_q_db",
    "partner_q_lower_bound",
    "delta_q_vs_partner_db",
    "delta_q_kind",
    "delta_q_ge_0p1_db",
    "delta_q_vs_partner_raw_db",
    "delta_q_kind_raw",
    "delta_q_sign_differs",
    "val_delta_q_vs_partner_db",
    "val_delta_q_vs_partner_raw_db",
    "delta_snr_vs_partner_db",
    "delta_gmi_vs_partner",
    "run_delta_q_vs_dsp_db",
    "run_delta_q_vs_dsp_raw_db",
    "partner_delta_q_vs_dsp_db",
    "partner_delta_q_vs_dsp_raw_db",
    "run_mse_below_zero_comp",
    "partner_mse_below_zero_comp",
    "run_params",
    "partner_params",
    "delta_params",
    "run_rmps_per_pol_symbol",
    "partner_rmps_per_pol_symbol",
    "delta_rmps_per_pol_symbol",
    "rmps_ratio",
    "run_lookahead",
    "partner_lookahead",
]

ABLATION_COLUMN_DOCS = {
    "family": "Model family of the comparison (one figure per family).",
    "component": "What the run changes relative to its partner.",
    "power_dbm": "Launch power of both runs [dBm].",
    "run": "Run with the changed component (track/run).",
    "partner": "Reference run (track/run).",
    "run_status": "Status of the run.",
    "partner_status": "Status of the partner.",
    "reason": "Why an invalid run or partner is excluded.",
    "changed": "Configuration differences, partner -> run, from the resolved configs.",
    "run_q_db": "Test Q of the run [dB].",
    "run_q_lower_bound": "Run Q is a lower bound (zero test errors).",
    "partner_q_db": "Test Q of the partner [dB].",
    "partner_q_lower_bound": "Partner Q is a lower bound.",
    "delta_q_vs_partner_db": "run_q_db - partner_q_db, gain-corrected (primary) [dB].",
    "delta_q_kind": "exact, lower_bound, upper_bound, undetermined or undefined.",
    "delta_q_ge_0p1_db": "|delta| >= 0.1 dB (smaller differences are not claimed).",
    "delta_q_vs_partner_raw_db": "Same with raw (uncorrected) test Q of both runs [dB].",
    "delta_q_kind_raw": "Bound kind of the raw difference.",
    "delta_q_sign_differs": "Corrected and raw differences have opposite signs.",
    "val_delta_q_vs_partner_db": "Validation Q run - partner, gain-corrected [dB].",
    "val_delta_q_vs_partner_raw_db": "Validation Q run - partner, raw [dB].",
    "delta_snr_vs_partner_db": "Run SNR - partner SNR [dB].",
    "delta_gmi_vs_partner": "Run GMI - partner GMI [bit/symbol per polarization].",
    "run_delta_q_vs_dsp_db": "Run delta Q vs dsp_only, gain-corrected [dB].",
    "run_delta_q_vs_dsp_raw_db": "Run delta Q vs dsp_only, raw [dB].",
    "partner_delta_q_vs_dsp_db": "Partner delta Q vs dsp_only, gain-corrected [dB].",
    "partner_delta_q_vs_dsp_raw_db": "Partner delta Q vs dsp_only, raw [dB].",
    "run_mse_below_zero_comp": "Run: MSE below zero compensation (training success only, not "
    "a compensation claim).",
    "partner_mse_below_zero_comp": "Partner: MSE below zero compensation.",
    "run_params": "Parameters of the run.",
    "partner_params": "Parameters of the partner.",
    "delta_params": "run_params - partner_params.",
    "run_rmps_per_pol_symbol": "Theoretical real multiplications per polarization symbol.",
    "partner_rmps_per_pol_symbol": "Same for the partner.",
    "delta_rmps_per_pol_symbol": "run - partner.",
    "rmps_ratio": "run / partner RMPS.",
    "run_lookahead": "Lookahead positions of the run.",
    "partner_lookahead": "Lookahead positions of the partner.",
}

SEED_COLUMNS = [
    "entries",
    "power_dbm",
    "model",
    "seeds",
    "statuses",
    "reason",
    "n_complete",
    "q_db_values",
    "q_db_mean",
    "q_db_std",
    "q_db_range",
    "any_lower_bound",
    "delta_q_db_values",
    "delta_q_raw_db_values",
    "val_delta_q_db_values",
]

SEED_COLUMN_DOCS = {
    "entries": "Runs identical except for the seed (track/run).",
    "power_dbm": "Launch power [dBm].",
    "model": "Registry model name.",
    "seeds": "Seeds of the runs.",
    "statuses": "Status per run.",
    "reason": "Why an invalid seed is excluded.",
    "n_complete": "Complete runs in the group.",
    "q_db_values": "Test Q per complete run [dB].",
    "q_db_mean": "Mean test Q over complete runs [dB].",
    "q_db_std": "Sample standard deviation (ddof = 1) [dB].",
    "q_db_range": "max - min test Q [dB].",
    "any_lower_bound": "Some Q is a lower bound (zero errors); spread then understated.",
    "delta_q_db_values": "Delta Q vs dsp_only per complete run, gain-corrected [dB].",
    "delta_q_raw_db_values": "Delta Q vs dsp_only per complete run, raw [dB].",
    "val_delta_q_db_values": "Validation delta Q vs dsp_only per complete run, corrected [dB].",
}


def _jsonish(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def _signature(record: RunRecord) -> dict[str, Any]:
    sig: dict[str, Any] = {"model": record.model, "seed": record.seed}
    for key, value in (record.model_config or {}).items():
        sig[key] = value
    for key, value in record.training_overrides.items():
        sig[f"training.{key}"] = value
    return sig


def config_diff(run: RunRecord, partner: RunRecord) -> str:
    """``key: partner -> run`` for every differing configuration entry."""
    a, b = _signature(partner), _signature(run)
    parts = []
    for key in sorted(set(a) | set(b)):
        if _jsonish(a.get(key)) != _jsonish(b.get(key)):
            parts.append(f"{key}: {_jsonish(a.get(key))} -> {_jsonish(b.get(key))}")
    return "; ".join(parts)


def _sub(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a - b


def ablation_pairs(
    records: Sequence[RunRecord], refs: References, pairs: Sequence[Pair] = ABLATION_PAIRS
) -> pd.DataFrame:
    by_entry: dict[tuple[str, str, float], RunRecord] = {}
    for record in records:
        if record.power_dbm is not None:
            by_entry[(record.track, record.base_name, float(record.power_dbm))] = record
    rows: list[dict[str, Any]] = []
    covered: set[str] = set()
    # common-track pairs only at the ablation powers (all powers if there is no ablation run)
    # The derived Transformer's power sweep does not extend unrelated comparisons.
    ablation_powers = {
        float(r.power_dbm)
        for r in records
        if r.track == AB
        and r.power_dbm is not None
        and r.base_name not in (_DERIVED_TRANSFORMER, _REG400, _REG400_RETRY)
    }
    for pair in pairs:
        runs = [
            r
            for (t, e, p), r in by_entry.items()
            if (t, e) == pair.run and (t == AB or not ablation_powers or p in ablation_powers)
        ]
        for run in sorted(runs, key=lambda r: float(r.power_dbm or 0.0)):
            power = float(run.power_dbm or 0.0)
            partner = None if pair.partner is None else by_entry.get((*pair.partner, power))
            covered.add(run.key)
            if partner is not None:
                covered.add(partner.key)
            rows.append(_pair_row(pair.family, pair.component, run, partner, pair, power, refs))
    for record in records:
        if record.track == AB and record.key not in covered:
            power = float(record.power_dbm or 0.0)
            rows.append(_pair_row("unpaired", "unpaired", record, None, None, power, refs))
    return frame(rows, ABLATION_COLUMNS)


def _pair_row(
    family: str,
    component: str,
    run: RunRecord,
    partner: RunRecord | None,
    pair: Pair | None,
    power: float,
    refs: References,
) -> dict[str, Any]:
    partner_key = None
    if partner is not None:
        partner_key = partner.key
    elif pair is not None and pair.partner is not None:
        partner_key = f"{pair.partner[0]}/{pair.partner[1]}__{power_tag(power)}"
    q, q_bound = q_value(run)
    pq, pq_bound = q_value(partner)
    complete = run.complete and partner is not None and partner.complete
    dq, kind = delta_q((q, q_bound), (pq, pq_bound)) if complete else (None, None)
    raw, raw_kind = (
        delta_q(q_value(run, "test_raw"), q_value(partner, "test_raw"))
        if complete
        else (None, None)
    )
    val = delta_q(q_value(run, "val"), q_value(partner, "val"))[0] if complete else None
    val_raw = delta_q(q_value(run, "val_raw"), q_value(partner, "val_raw"))[0] if complete else None
    run_dsp = deltas(run, refs.get(run))
    partner_dsp = deltas(partner, refs.get(partner)) if partner is not None else {}
    params, p_params = complexity_value(run, "params"), complexity_value(partner, "params")
    rmps, p_rmps = rmps_per_pol(run)[0], rmps_per_pol(partner)[0]

    def below_zero_comp(record: RunRecord | None) -> Any:
        if record is None or record.status == "invalid":
            return None
        return lookup(record.train_summary, "learned")

    return {
        "family": family,
        "component": component,
        "power_dbm": power,
        "run": run.key,
        "partner": partner_key,
        "run_status": run.status,
        "partner_status": None
        if partner_key is None
        else (partner.status if partner else "not_run"),
        "reason": invalid_reasons((run, partner)),
        "changed": config_diff(run, partner) if partner is not None else None,
        "run_q_db": q,
        "run_q_lower_bound": q_bound if run.complete else None,
        "partner_q_db": pq,
        "partner_q_lower_bound": pq_bound if partner is not None and partner.complete else None,
        "delta_q_vs_partner_db": dq,
        "delta_q_kind": kind,
        "delta_q_ge_0p1_db": None if dq is None else abs(dq) >= SIGNIFICANT_DELTA_Q_DB,
        "delta_q_vs_partner_raw_db": raw,
        "delta_q_kind_raw": raw_kind,
        "delta_q_sign_differs": sign_differs(dq, raw),
        "val_delta_q_vs_partner_db": val,
        "val_delta_q_vs_partner_raw_db": val_raw,
        "delta_snr_vs_partner_db": _sub(
            metric(run, "snr_db.total"), metric(partner, "snr_db.total")
        )
        if complete
        else None,
        "delta_gmi_vs_partner": _sub(
            metric(run, "gmi_bits_per_symbol.total"), metric(partner, "gmi_bits_per_symbol.total")
        )
        if complete
        else None,
        "run_delta_q_vs_dsp_db": run_dsp.get("delta_q_db"),
        "run_delta_q_vs_dsp_raw_db": run_dsp.get("delta_q_raw_db"),
        "partner_delta_q_vs_dsp_db": partner_dsp.get("delta_q_db"),
        "partner_delta_q_vs_dsp_raw_db": partner_dsp.get("delta_q_raw_db"),
        "run_mse_below_zero_comp": below_zero_comp(run),
        "partner_mse_below_zero_comp": below_zero_comp(partner),
        "run_params": params,
        "partner_params": p_params,
        "delta_params": _sub(params, p_params),
        "run_rmps_per_pol_symbol": rmps,
        "partner_rmps_per_pol_symbol": p_rmps,
        "delta_rmps_per_pol_symbol": _sub(rmps, p_rmps),
        "rmps_ratio": rmps / p_rmps if rmps is not None and p_rmps else None,
        "run_lookahead": complexity_value(run, "lookahead_positions"),
        "partner_lookahead": complexity_value(partner, "lookahead_positions"),
    }


def seed_spread(
    records: Sequence[RunRecord], refs: References, tracks: Sequence[str] = (CC, AB)
) -> pd.DataFrame:
    """Groups of learned runs identical except for the seed (same data and power)."""
    groups: dict[str, list[RunRecord]] = {}
    for record in records:
        if record.track not in tracks or not record.learned_method or not record.expected:
            continue
        sig = _signature(record)
        sig.pop("seed")
        key = _jsonish([record.dataset, record.power_dbm, record.method_options, sig])
        groups.setdefault(key, []).append(record)
    rows = []
    for group in groups.values():
        if len({r.seed for r in group}) < 2:
            continue
        group = sorted(group, key=lambda r: (r.seed or 0, r.key))
        done = [r for r in group if r.complete and q_value(r)[0] is not None]
        values = [float(q_value(r)[0] or 0.0) for r in done]
        rows.append(
            {
                "entries": "; ".join(r.key for r in group),
                "power_dbm": group[0].power_dbm,
                "model": group[0].model,
                "seeds": ",".join(str(r.seed) for r in group),
                "statuses": ",".join(r.status for r in group),
                "reason": invalid_reasons(group),
                "n_complete": len(done),
                "q_db_values": ",".join(f"{v:.4f}" for v in values),
                "q_db_mean": statistics.fmean(values) if values else None,
                "q_db_std": statistics.stdev(values) if len(values) > 1 else None,
                "q_db_range": max(values) - min(values) if values else None,
                "any_lower_bound": any(q_value(r)[1] for r in done),
                **{
                    f"{key}_values": ",".join(
                        "" if d is None or not math.isfinite(d) else f"{d:+.4f}"
                        for d in (deltas(r, refs.get(r)).get(key) for r in done)
                    )
                    for key in ("delta_q_db", "delta_q_raw_db", "val_delta_q_db")
                },
            }
        )
    return frame(rows, SEED_COLUMNS)


def pair_families(table: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Ablation rows grouped by family, in first-appearance order."""
    return {str(f): g for f, g in table.groupby("family", sort=False)}


def summary_markdown(table: pd.DataFrame) -> pd.DataFrame:
    """Compact Markdown view of the pair table."""

    def fmt(value: Any, bound: Any = None, digits: int = 2, sign: bool = False) -> str:
        if value is None:
            return ""
        text = f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"
        return f">={text}" if bound else text

    rows: list[Mapping[str, Any]] = []
    for row in table.to_dict("records"):
        kind = row["delta_q_kind"]
        prefix = {"lower_bound": ">=", "upper_bound": "<="}.get(str(kind), "")
        dq = row["delta_q_vs_partner_db"]
        rows.append(
            {
                "family": row["family"],
                "component": row["component"],
                "run": row["run"],
                "partner": row["partner"] or "",
                "Q run [dB]": fmt(row["run_q_db"], row["run_q_lower_bound"])
                or row["run_status"].replace("_", " "),
                "Q partner [dB]": fmt(row["partner_q_db"], row["partner_q_lower_bound"])
                or (row["partner_status"] or "").replace("_", " "),
                "dQ [dB]": "" if dq is None else prefix + fmt(dq, sign=True),
                "dQ raw [dB]": ""
                if row["delta_q_vs_partner_raw_db"] is None
                else {"lower_bound": ">=", "upper_bound": "<="}.get(
                    str(row["delta_q_kind_raw"]), ""
                )
                + fmt(row["delta_q_vs_partner_raw_db"], sign=True)
                + (" !" if row["delta_q_sign_differs"] else ""),
                "val dQ [dB]": fmt(row["val_delta_q_vs_partner_db"], sign=True),
                "d params": "" if row["delta_params"] is None else f"{row['delta_params']:+.0f}",
                "RMPS ratio": "" if row["rmps_ratio"] is None else f"{row['rmps_ratio']:.3g}",
                "changed": row["changed"] or "",
                "reason": row["reason"] or "",
            }
        )
    columns = [
        "family",
        "component",
        "run",
        "partner",
        "Q run [dB]",
        "Q partner [dB]",
        "dQ [dB]",
        "dQ raw [dB]",
        "val dQ [dB]",
        "d params",
        "RMPS ratio",
        "changed",
        "reason",
    ]
    return frame(rows, columns)
