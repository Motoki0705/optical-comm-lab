"""Common-track deliverables of the added requirements (experiment-protocol.md, "追加要件").

- :func:`scatter_points`: one row per (method, power) of the common RMPS-vs-ΔQ scatter.
- :func:`training_conditions`: what each learned common run actually used and did, with
  automatic flags for anything that differs from the declared common protocol.
- :func:`focus_table`: Performer / Preformer, their ablation variants and the
  Transformer references, with the hypothesis check stated per run.

Nothing is imputed: a missing run or value stays empty with its status.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from functools import cache
from pathlib import Path
from typing import Any

import pandas as pd

from optical_comm.experiments.spec import EXTENDED, load_model_file, original_run, power_tag
from optical_comm.reporting.records import RunRecord, lookup
from optical_comm.reporting.styles import label_for
from optical_comm.reporting.tables import (
    References,
    deltas,
    flags,
    frame,
    q_value,
    rmps_per_pol,
    run_row,
)

COMMON = "common_comparison"
ABLATION = "ablation"
SCATTER_POWERS = (0.0, 3.0, 6.0)
POWER_MARKERS = {0.0: "o", 3.0: "s", 6.0: "D"}
EXTRA_MARKERS = ("v", "P", "X", "h")
POWER_OFFSET_DECADES = 0.02  # x offset between the powers of one method (log10 units)
METHOD_OFFSET_DECADES = 0.06  # x offset between methods with (almost) equal RMPS
SAME_X_DECADES = 0.03

# --- the common RMPS-vs-ΔQ scatter ----------------------------------------------------------

SCATTER_COLUMNS = {
    "entry": "Experiment entry (method) name.",
    "label": "Label in the figure.",
    "method": "Runner method (learned, linear, dbp).",
    "model": "Registry model or method label.",
    "power_dbm": "Launch power [dBm].",
    "marker": "Marker of this power in the figure (same for every method).",
    "run": "Run (track/run).",
    "run_dir": "Run directory.",
    "status": "Run status; a missing point has status other than complete.",
    "plotted": "The point is drawn.",
    "x_rmps_per_pol_symbol": "Real multiplications per polarization symbol (theoretical, "
    "incl. feature generation).",
    "x_source": "complexity.json field the x value comes from.",
    "x_plotted": "x after the documented deterministic offsets (figure only).",
    "rmps_executed_per_pol_symbol": "Executed multiplications per polarization symbol.",
    "y_delta_q_db": "Gain-corrected test Q minus DSP-only gain-corrected test Q, same "
    "dataset_id and power [dB] (primary; y of common_scatter_rmps_dq.png).",
    "delta_q_kind": "exact, lower_bound (zero errors), upper_bound, undetermined, ...",
    "y_delta_q_raw_db": "Raw test Q minus DSP-only raw test Q (no gain correction) [dB] "
    "(y of common_scatter_rmps_dq_raw.png).",
    "delta_q_kind_raw": "Bound kind of y_delta_q_raw_db.",
    "delta_q_sign_differs": "y_delta_q_db and y_delta_q_raw_db have opposite signs: the "
    "conclusion (gain or loss vs DSP only) depends on the gain correction.",
    "delta_q_claim": "gain / loss / below 0.1 dB / undetermined from y_delta_q_db.",
    "delta_q_claim_raw": "The same from y_delta_q_raw_db.",
    "delta_q_claim_differs": "The two claims differ (conclusion depends on the gain correction).",
    "val_delta_q_db": "Validation Q minus DSP-only validation Q, gain-corrected [dB].",
    "val_delta_q_raw_db": "Validation Q minus DSP-only validation Q, raw [dB].",
    "plotted_raw": "The point is drawn in the raw figure.",
    "q_db": "Gain-corrected test Q of the run [dB].",
    "q_is_lower_bound": "Zero test errors: Q is a lower bound.",
    "q_db_raw": "Raw test Q of the run [dB].",
    "q_dsp_db": "Gain-corrected test Q of the DSP-only reference [dB].",
    "q_dsp_raw_db": "Raw test Q of the DSP-only reference [dB].",
    "dsp_run": "DSP-only reference run.",
    "dsp_q_is_lower_bound": "Reference Q is a lower bound.",
    "mse_below_zero_comp": "MSE below zero compensation (learned runs; training success "
    "only, not a compensation claim).",
    "flags": "Caveats of the run.",
}


def _scatter_entries(records: Sequence[RunRecord]) -> list[str]:
    seen: dict[str, None] = {}
    for r in records:
        if r.track == COMMON and r.expected and r.method != "dsp_only":
            seen.setdefault(r.base_name, None)
    return list(seen)


def _marker(power: float) -> str:
    if power in POWER_MARKERS:
        return POWER_MARKERS[power]
    return EXTRA_MARKERS[int(abs(power)) % len(EXTRA_MARKERS)]


def scatter_points(
    records: Sequence[RunRecord],
    refs: References,
    outputs_root: Path,
    powers: Sequence[float] = SCATTER_POWERS,
) -> pd.DataFrame:
    """One row per (common method except DSP only, power), drawn or not."""
    by_key = {(r.base_name, r.power_dbm): r for r in records if r.track == COMMON and r.expected}
    rows: list[dict[str, Any]] = []
    for entry in _scatter_entries(records):
        for power in powers:
            record = by_key.get((entry, float(power)))
            run = f"{COMMON}/{entry}__{power_tag(power)}"
            row: dict[str, Any] = {
                "entry": entry,
                "power_dbm": float(power),
                "marker": _marker(float(power)),
                "run": run,
                "run_dir": str(Path(outputs_root) / run),
            }
            if record is None:
                rows.append({**row, "status": "not declared", "plotted": False, "label": entry})
                continue
            ref = refs.get(record)
            x, source = rmps_per_pol(record)
            d = deltas(record, ref)
            q, bound = q_value(record)
            rq, rbound = q_value(ref)
            has_x = record.complete and x is not None and x > 0
            plotted = has_x and d["delta_q_db"] is not None
            row.update(
                {
                    "label": label_for(record),
                    "method": record.method,
                    "model": record.model,
                    "status": record.status,
                    "plotted": plotted,
                    "x_rmps_per_pol_symbol": x,
                    "x_source": source or None,
                    "rmps_executed_per_pol_symbol": rmps_per_pol(record, executed=True)[0],
                    "y_delta_q_db": d["delta_q_db"],
                    "delta_q_kind": d["delta_q_kind"],
                    "y_delta_q_raw_db": d.get("delta_q_raw_db"),
                    "delta_q_kind_raw": d.get("delta_q_kind_raw"),
                    "delta_q_sign_differs": d.get("delta_q_sign_differs"),
                    "delta_q_claim": d.get("delta_q_claim"),
                    "delta_q_claim_raw": d.get("delta_q_claim_raw"),
                    "delta_q_claim_differs": d.get("delta_q_claim_differs"),
                    "val_delta_q_db": d.get("val_delta_q_db"),
                    "val_delta_q_raw_db": d.get("val_delta_q_raw_db"),
                    "plotted_raw": has_x and d.get("delta_q_raw_db") is not None,
                    "q_db": q,
                    "q_is_lower_bound": bound if record.complete else None,
                    "q_db_raw": q_value(record, "test_raw")[0],
                    "q_dsp_db": rq,
                    "q_dsp_raw_db": q_value(ref, "test_raw")[0],
                    "dsp_run": d["reference_run"],
                    "dsp_q_is_lower_bound": rbound if ref is not None else None,
                    "mse_below_zero_comp": lookup(record.train_summary, "learned")
                    if record.learned_method and record.status != "invalid"
                    else None,
                    "flags": flags(record, run_row(record, ref)) or None,
                }
            )
            rows.append(row)
    _offsets(rows)
    return frame(rows, list(SCATTER_COLUMNS))


def _offsets(rows: list[dict[str, Any]]) -> None:
    """Deterministic x offsets: methods with (almost) equal RMPS, then powers within one."""
    xs: dict[str, float] = {}
    for row in rows:
        x = row.get("x_rmps_per_pol_symbol")
        if x is not None and x > 0:
            xs.setdefault(row["entry"], math.log10(float(x)))
    method_shift: dict[str, float] = {}
    ordered = sorted(xs.items(), key=lambda kv: (kv[1], kv[0]))
    group: list[str] = []
    for i, (entry, lx) in enumerate(ordered):
        group.append(entry)
        last = i == len(ordered) - 1
        if last or ordered[i + 1][1] - lx > SAME_X_DECADES:
            for j, member in enumerate(group):
                method_shift[member] = (j - (len(group) - 1) / 2) * METHOD_OFFSET_DECADES
            group = []
    powers = sorted({float(r["power_dbm"]) for r in rows})
    mid = (len(powers) - 1) / 2
    for row in rows:
        entry, x = row["entry"], row.get("x_rmps_per_pol_symbol")
        if x is None or not x > 0:
            row["x_plotted"] = None
            continue
        k = powers.index(float(row["power_dbm"])) - mid
        shift = method_shift.get(entry, 0.0) + k * POWER_OFFSET_DECADES
        row["x_plotted"] = float(x) * 10**shift


# --- training conditions --------------------------------------------------------------------

# Declared common protocol (docs/architecture/experiment-protocol.md), not read from a file,
# so a changed default config is caught as a deviation.
COMMON_PROTOCOL: dict[str, Any] = {
    "optimizer": "adam",
    "loss": "mse",
    "batch_positions": 4096,
    "lr_candidates": [3e-3, 1e-3, 3e-4],
    "lr_selection_epochs": 5,
    "max_epochs": 100,
    "patience": 15,
    "max_wall_time_s": 1800.0,
    "seed": 0,
    "grad_clip": 1.0,
    "micro_batch_positions": None,
}
MIN_CONTEXT = 64

KNOWN_EXCEPTIONS: dict[str, tuple[str, frozenset[str]]] = {
    "triplet_nn": (
        "window 76+1+76; polarization swap (triplet features are defined per polarization)",
        frozenset({"polarization"}),
    ),
    "bilstm": (
        "gradient accumulation 4 x 1024 positions (same 4096-position update)",
        frozenset({"micro_batch_positions"}),
    ),
    "cnn_bilstm": (
        "gradient accumulation 4 x 1024 positions (same 4096-position update)",
        frozenset({"micro_batch_positions"}),
    ),
    "ltne_sc_derived": (
        "context +-14 symbols (LTNE window 29); polarization swap (LTNE takes one "
        "polarization's I/Q); derived method, not the original LTNE",
        frozenset({"context", "polarization"}),
    ),
}

SWIGLU_ROPE_RUNS = {
    f"{ABLATION}/transformer_swiglu_rope__{power_tag(power)}" for power in (0.0, 3.0, 6.0)
}
SWIGLU_ROPE_SETTINGS = {"micro_batch_positions": 1024, "max_wall_time_s": None}
SWIGLU_ROPE_EXCEPTION = (
    "no wall-time cap (user request 2026-12-20), gradient accumulation 4 x 1024 positions"
)

SWIGLU_ROPE_REG400_RUNS = {
    f"{ABLATION}/transformer_swiglu_rope_reg400__{power_tag(power)}" for power in (0.0, 3.0, 6.0)
}
# Compare against the unregularized Transformer and the common training defaults.
REG400_PROTOCOL = {
    **COMMON_PROTOCOL,
    "weight_decay": 0.0,
    "dropout": 0.0,
    "betas": [0.9, 0.999],
    "warmup_epochs": 1.0,
    "min_lr_ratio": 0.0,
    "min_delta": 0.0,
    "eval_batch_positions": None,
    "pad_mode": "valid",
    "remainder": "error",
    "precision": "fp32",
    "confidence": 0.95,
    "reload_rtol": 1e-4,
    "learned_tolerance": 1e-3,
}
REG400_TRAINING = {
    **SWIGLU_ROPE_SETTINGS,
    "max_epochs": 400,
    "optimizer": "adamw",
    "weight_decay": 0.1,
}
SWIGLU_ROPE_REG400_SETTINGS = {**REG400_TRAINING, "dropout": 0.1}
SWIGLU_ROPE_REG400_EXCEPTION = (
    "400 epochs, no wall-time cap, AdamW weight decay 0.1, dropout 0.1, "
    "gradient accumulation 4 x 1024 positions (user request 2026-12-21)"
)

REG400_SOURCE = f"{ABLATION}/transformer_swiglu_rope_reg400__{power_tag(0.0)}"
REG400_RETRY = f"{ABLATION}/transformer_swiglu_rope_reg400_retry__{power_tag(0.0)}"
REG400_RETRY_LR = 1e-3
REG400_RETRY_EXCEPTION = (
    f"declared retry after divergence of {REG400_SOURCE} at lr 3e-3 "
    "(validation MSE ratio returned to ~1.0 by epoch 18), fixed lr 1e-3 from the "
    "next-best 5-epoch validation trial, otherwise as transformer_swiglu_rope_reg400 "
    "(user decision 2026-12-21)"
)

EXTENDED_BUDGET = {"max_epochs": 400, "max_wall_time_s": 28800.0}
EXTENDED_EXCEPTION = (
    "derived run: 400 epochs including warm-up and cosine decay, 8 h cap, "
    "fixed learning rate from the original common run"
)

CONDITION_COLUMNS = {
    "run": "Run (track/run).",
    "original_run": "Original common run (track/run) for a derived experiment.",
    "entry": "Experiment entry.",
    "model": "Registry model.",
    "power_dbm": "Launch power [dBm].",
    "status": "Run status.",
    "dataset_id": "Dataset id of the run.",
    "same_dataset_as_dsp": "dataset_id equals that of the DSP-only run at this power.",
    "frames_train": "Train frames in the dataset.",
    "frames_val": "Validation frames.",
    "frames_test": "Test frames.",
    "train_positions": "Recovered positions per training epoch.",
    "val_positions": "Validation evaluation positions.",
    "test_positions": "Test evaluation positions.",
    "test_bits": "Test bits.",
    "same_test_bits_as_dsp": "test_bits equals that of the DSP-only run at this power.",
    "context": "ContextSpec left/out/right.",
    "polarization": "Polarization handling (joint or swap).",
    "loss": "Training loss.",
    "optimizer": "Optimizer.",
    "batch_positions": "Recovered positions per optimizer update.",
    "micro_batch_positions": "Micro-batch for gradient accumulation (empty = none).",
    "lr_candidates": "Learning-rate candidates.",
    "lr_selection_epochs": "Epochs per candidate.",
    "selected_lr": "Selected learning rate.",
    "lr_selection_criterion": "How the candidate was chosen.",
    "max_epochs": "Epoch cap of the main run.",
    "patience": "Early-stopping patience [epochs].",
    "max_wall_time_s": "Wall-time cap of the main run [s].",
    "seed": "Seed.",
    "selection_criterion": "How the weights are selected.",
    "epochs_completed": "Epochs actually run.",
    "optimizer_steps": "Optimizer updates actually made.",
    "stop_reason": "Why training stopped.",
    "train_wall_time_s": "Wall time of the main run [s].",
    "run_wall_time_s": "Wall time of the whole run [s].",
    "mse_below_zero_comp": "MSE below zero compensation (training success only, not a "
    "compensation claim).",
    "declared_exception": "Exception declared in the protocol for this entry.",
    "deviations": "Automatically detected differences from the declared common protocol.",
    "protocol_check": "ok, declared exception only, or UNDECLARED deviation.",
}


@cache
def _built_facts(model: str, config_json: str) -> tuple[dict[str, int] | None, str | None]:
    """Context and polarization of a model built on CPU (for runs without outputs)."""
    from optical_comm.models.registry import build_model

    try:
        built = build_model(model, json.loads(config_json))
    except Exception:  # noqa: BLE001 - a config that does not build is reported as unknown
        return None, None
    polarization = getattr(built, "polarization", None) or getattr(
        getattr(built, "config", None), "polarization", None
    )
    return asdict(built.context_spec()), polarization


def _facts(record: RunRecord) -> tuple[dict[str, int] | None, str | None]:
    context = lookup(record.complexity, "context")
    config = record.model_config or {}
    polarization = config.get("polarization")
    if isinstance(context, Mapping) and polarization is not None:
        return dict(context), str(polarization)
    built = _built_facts(record.model, json.dumps(config, sort_keys=True, default=str))
    return (dict(context) if isinstance(context, Mapping) else built[0]), (polarization or built[1])


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, float | int) and isinstance(b, float | int):
        return math.isclose(float(a), float(b), rel_tol=1e-9)
    if isinstance(a, list | tuple) and isinstance(b, list | tuple):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    return bool(a == b)


def _retry_deviations(record: RunRecord, source: RunRecord | None) -> list[tuple[str, str]]:
    """Check both the declaration and saved run, even when resolved values mask overrides."""
    config = record.config
    expected = {
        "track": record.track,
        "name": record.name,
        "method": "learned",
        "method_options": {},
        "power_dbm": 0.0,
        "seed": 0,
        "dataset": "sc_dp16qam_32gbd_20x80km",
        "training": "default",
        "evaluation": "default",
        "model_config": "transformer_swiglu_rope",
        "model_overrides": {"dropout": 0.1},
        "training_overrides": {**REG400_TRAINING, "lr": REG400_RETRY_LR},
        "lr_selection": False,
    }
    errors = []
    spec = record.spec.to_dict() if record.spec else {}
    saved = config.get("run") or {}
    for key, value in expected.items():
        if spec.get(key) != value or saved.get(key, value) != value:
            errors.append(("retry", f"expected {key} = {value}"))
    if record.lr_selection is not None or config.get("lr_selection") is not None:
        errors.append(("retry", "unexpected lr_selection trials"))
    if any(
        values.get(key, REG400_RETRY_LR) != REG400_RETRY_LR
        for values, key in (
            (config, "selected_lr"),
            (config.get("training_config") or {}, "lr"),
            (record.train_summary or {}, "lr"),
            (config.get("train_result") or {}, "lr"),
        )
    ):
        errors.append(("retry", "expected fixed lr = 0.001"))
    model = load_model_file("transformer_swiglu_rope")
    if record.model != model["model"] or record.model_config != {**model["config"], "dropout": 0.1}:
        errors.append(("retry", "unexpected reg400 model configuration"))
    if source is not None:
        for key in ("dataset_id", "dataset_config", "evaluation_config", "model_config"):
            if key in source.config and key in config and config[key] != source.config[key]:
                errors.append(("retry", f"{key} differs from {REG400_SOURCE}"))
        prior = source.config.get("training_config") or {}
        for key, value in (config.get("training_config") or {}).items():
            if key != "lr" and key in prior and not _same(value, prior[key]):
                errors.append(("retry", f"training.{key} differs from {REG400_SOURCE}"))
    return errors


def training_conditions(records: Sequence[RunRecord], refs: References) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for record in records:
        swiglu_rope = record.key in SWIGLU_ROPE_RUNS
        retry = record.key == REG400_RETRY
        reg400 = record.key in SWIGLU_ROPE_REG400_RUNS or retry
        if not record.expected or (not record.learned_method and not retry):
            continue
        if record.track not in (COMMON, EXTENDED) and not (swiglu_rope or reg400):
            continue
        if record.status == "invalid":
            rows.append(
                {
                    "run": record.key,
                    "entry": record.base_name,
                    "model": record.model,
                    "power_dbm": record.power_dbm,
                    "status": record.status,
                    "protocol_check": record.coverage_note,
                }
            )
            continue
        tcfg = record.config.get("training_config") or {}
        overrides = record.training_overrides
        protocol = REG400_PROTOCOL if reg400 else COMMON_PROTOCOL
        settings = {**protocol, "seed": record.seed, **overrides, **tcfg}
        if reg400:
            settings["dropout"] = lookup(record.model_config, "dropout")
        context, polarization = _facts(record)
        summary = record.train_summary or {}
        log = record.train_log()
        ref = refs.get(record)
        deviations: list[tuple[str, str]] = []
        for key, declared in protocol.items():
            if not _same(settings.get(key), declared):
                deviations.append((key, f"{key} = {settings.get(key)} (protocol {declared})"))
        if context is not None and min(context["left"], context["right"]) < MIN_CONTEXT:
            deviations.append(
                (
                    "context",
                    f"context left {context['left']} / right {context['right']} < {MIN_CONTEXT}",
                )
            )
        if polarization == "swap":
            deviations.append(("polarization", "polarization swap"))
        fixed = lookup(record.config, "run.lr_selection") is False or (
            record.spec is not None and not record.spec.lr_selection
        )
        if fixed:
            deviations.append(("lr_selection", "no learning-rate selection"))
        same_data = None
        same_bits = None
        if record.complete and ref is not None:
            same_data = record.dataset_id == ref.dataset_id
            same_bits = lookup(record.test, "ber.total.bits") == lookup(ref.test, "ber.total.bits")
            if not same_bits:
                deviations.append(("evaluation", "test bits differ from the DSP-only run"))
        declared_text, allowed = KNOWN_EXCEPTIONS.get(record.base_name, ("", frozenset()))
        original = original_run(record.track, record.name)
        if swiglu_rope or reg400 or original:
            budget: Mapping[str, object]
            if retry:
                budget, exception = SWIGLU_ROPE_REG400_SETTINGS, REG400_RETRY_EXCEPTION
                allowed = allowed.union({"lr_selection"})
                source = next((r for r in records if r.key == REG400_SOURCE), None)
                deviations.extend(_retry_deviations(record, source))
            elif reg400:
                budget, exception = SWIGLU_ROPE_REG400_SETTINGS, SWIGLU_ROPE_REG400_EXCEPTION
            elif swiglu_rope:
                budget, exception = SWIGLU_ROPE_SETTINGS, SWIGLU_ROPE_EXCEPTION
            else:
                budget, exception = EXTENDED_BUDGET, EXTENDED_EXCEPTION
            declared_text = "; ".join(filter(None, (declared_text, exception)))
            allowed = allowed.union(budget)
            for key, value in budget.items():
                if settings[key] != value:
                    deviations.append(("budget", f"expected {key} = {value}"))
        lr = record.lr_selection or {}
        if reg400 or original:
            if settings.get("lr_schedule_epochs") not in (None, 400) or (
                reg400 and lr and lr.get("schedule_epochs") != 400
            ):
                deviations.append(("schedule", "expected a 400-epoch schedule"))
        if reg400 and not retry and lr:
            if lr.get("trial_epochs") != COMMON_PROTOCOL["lr_selection_epochs"]:
                deviations.append(("trial_epochs", "expected 5 epochs per learning rate"))
            candidates = [trial.get("lr") for trial in lr.get("candidates", [])]
            if not _same(candidates, COMMON_PROTOCOL["lr_candidates"]):
                deviations.append(("lr_candidates", "unexpected learning-rate trials"))
            if lr.get("selected_lr") not in candidates or (
                "lr" in tcfg and lr.get("selected_lr") != tcfg["lr"]
            ):
                deviations.append(("selected_lr", "expected the selected learning rate"))
        if original:
            allowed = allowed.union({"lr_selection"})
            if (
                not fixed
                or lookup(record.config, "run.lr_selection") is True
                or (tcfg and tcfg.get("lr") != overrides.get("lr"))
            ):
                deviations.append(("fixed_lr", "expected the original fixed learning rate"))
        undeclared = [text for key, text in deviations if key not in allowed]
        check = "ok"
        if deviations:
            check = (
                "declared exception only"
                if not undeclared
                else "UNDECLARED: " + "; ".join(undeclared)
            )
        frames_cfg = lookup(record.config, "dataset_config.frames") or {}
        rows.append(
            {
                "run": record.key,
                "original_run": original,
                "entry": record.base_name,
                "model": record.model,
                "power_dbm": record.power_dbm,
                "status": record.status,
                "dataset_id": record.dataset_id,
                "same_dataset_as_dsp": same_data,
                "frames_train": frames_cfg.get("train"),
                "frames_val": frames_cfg.get("val"),
                "frames_test": frames_cfg.get("test"),
                "train_positions": log[0].get("train_positions") if log else None,
                "val_positions": lookup(record.val, "n_positions"),
                "test_positions": lookup(record.test, "n_positions"),
                "test_bits": lookup(record.test, "ber.total.bits"),
                "same_test_bits_as_dsp": same_bits,
                "context": None
                if context is None
                else f"{context['left']}/{context['out']}/{context['right']}",
                "polarization": polarization,
                "loss": settings["loss"],
                "optimizer": settings["optimizer"],
                "batch_positions": settings["batch_positions"],
                "micro_batch_positions": settings["micro_batch_positions"],
                "lr_candidates": None
                if fixed
                else ",".join(f"{v:g}" for v in settings["lr_candidates"] or []),
                "lr_selection_epochs": 0
                if fixed
                else lr.get("trial_epochs", settings["lr_selection_epochs"]),
                "selected_lr": lr.get("selected_lr") or record.config.get("selected_lr"),
                "lr_selection_criterion": lr.get("selection"),
                "max_epochs": settings["max_epochs"],
                "patience": settings["patience"],
                "max_wall_time_s": settings["max_wall_time_s"],
                "seed": settings["seed"],
                "selection_criterion": "minimum validation MSE (best.pt); test never used"
                if record.status in ("complete", "capped")
                else None,
                "epochs_completed": summary.get("epochs_completed"),
                "optimizer_steps": summary.get("optimizer_steps"),
                "stop_reason": summary.get("stop_reason"),
                "train_wall_time_s": summary.get("wall_time_s"),
                "run_wall_time_s": record.provenance.get("wall_time_s"),
                "mse_below_zero_comp": summary.get("learned"),
                "declared_exception": declared_text or None,
                "deviations": "; ".join(text for _, text in deviations) or None,
                "protocol_check": check,
            }
        )
    return frame(rows, list(CONDITION_COLUMNS))


# --- Performer / Preformer focus ------------------------------------------------------------

FOCUS_RUNS: tuple[tuple[str, str, str], ...] = (
    (COMMON, "performer", "focus"),
    (COMMON, "preformer", "focus"),
    (ABLATION, "performer_l128", "focus variant"),
    (ABLATION, "performer_l512", "focus variant"),
    (ABLATION, "performer_m16", "focus variant"),
    (ABLATION, "performer_m256", "focus variant"),
    (ABLATION, "transformer_l128", "exact-attention partner"),
    (ABLATION, "transformer_l512", "exact-attention partner"),
    (ABLATION, "preformer_l0_1", "focus variant"),
    (ABLATION, "preformer_l0_16", "focus variant"),
    (ABLATION, "preformer_predictive", "focus variant"),
    (COMMON, "transformer", "reference"),
    (COMMON, "masked_transformer", "reference"),
    (COMMON, "nleformer", "reference"),
)
HYPOTHESIS_RMPS_BAND = (5e4, 2e5)  # "about 1e5" read as within a factor of 2
HYPOTHESIS_DELTA_Q_DB = 2.0  # "reaches +2-3 dB" read as delta Q >= 2 dB
PROFILE_FILE = Path("analysis") / "boundary_profile.json"

FOCUS_COLUMNS = {
    "run": "Run (track/run).",
    "entry": "Experiment entry.",
    "role": "focus, focus variant, exact-attention partner or reference.",
    "model": "Registry model.",
    "power_dbm": "Launch power [dBm].",
    "status": "Run status.",
    "q_db": "Test Q [dB].",
    "q_is_lower_bound": "Zero test errors: Q is a lower bound.",
    "delta_q_db": "Delta Q vs DSP only, gain-corrected test Q (primary) [dB].",
    "delta_q_kind": "exact, lower_bound, upper_bound, ...",
    "delta_q_raw_db": "Delta Q vs DSP only, raw test Q [dB].",
    "delta_q_kind_raw": "Bound kind of delta_q_raw_db.",
    "delta_q_sign_differs": "Corrected and raw delta Q have opposite signs.",
    "delta_q_claim": "gain / loss / below 0.1 dB / undetermined from delta_q_db.",
    "delta_q_claim_raw": "The same from delta_q_raw_db.",
    "delta_q_claim_differs": "The two claims differ (conclusion depends on the gain correction).",
    "val_delta_q_db": "Validation delta Q vs DSP only, gain-corrected [dB].",
    "val_delta_q_raw_db": "Validation delta Q vs DSP only, raw [dB].",
    "rmps_theoretical_per_pol_symbol": "Theoretical real multiplications per polarization symbol.",
    "rmps_executed_per_pol_symbol": "Executed real multiplications per polarization symbol.",
    "executed_over_theoretical": "Executed / theoretical multiplications.",
    "params": "Trainable parameters.",
    "lookahead_positions": "Future symbols needed.",
    "bench_device_name": "Benchmark device.",
    "bench_precision": "Benchmark precision.",
    "bench_batch_positions": "Positions per benchmark batch.",
    "bench_latency_median_s": "Median latency per batch [s].",
    "bench_throughput_symbols_per_s": "Polarization symbols per second.",
    "bench_peak_memory_bytes": "Peak device memory [bytes].",
    "mse_below_zero_comp": "MSE below zero compensation (training success only, not a "
    "compensation claim).",
    "mse_margin_vs_zero_comp": "1 - best validation MSE ratio.",
    "stop_reason": "Why training stopped.",
    "epochs_completed": "Epochs run.",
    "hyp_rmps_about_1e5": f"RMPS per pol symbol in [{HYPOTHESIS_RMPS_BAND[0]:g}, "
    f"{HYPOTHESIS_RMPS_BAND[1]:g}] (factor 2 around 1e5): yes / no / not measured.",
    "hyp_delta_q_ge_2db": f"Gain-corrected delta Q >= {HYPOTHESIS_DELTA_Q_DB:g} dB: yes / no / "
    "undetermined (bound) / not measured (primary).",
    "hyp_delta_q_ge_2db_raw": "Same decision on the raw delta Q (a different answer means the "
    "conclusion depends on the gain correction).",
    "hypothesis": "Both parts yes -> yes; any no -> no; else not measured / undetermined.",
    "boundary_profile": "Path of analysis/boundary_profile.json, or 'not measured'.",
    "block_edge_mse_ratio": "MSE at the first/last block positions / mean MSE.",
    "segment_boundary_mse_ratio": "MSE at segment boundaries (distance 0) / mean MSE.",
    "flags": "Caveats of the run.",
}


def _decide_rmps(value: float | None) -> str:
    if value is None:
        return "not measured"
    low, high = HYPOTHESIS_RMPS_BAND
    return "yes" if low <= value <= high else "no"


def _decide_dq(value: float | None, kind: str | None) -> str:
    if value is None:
        return "not measured"
    reached = value >= HYPOTHESIS_DELTA_Q_DB
    if kind == "lower_bound":
        return "yes" if reached else "undetermined (lower bound below threshold)"
    if kind == "upper_bound":
        return "no" if not reached else "undetermined (upper bound above threshold)"
    if kind != "exact":
        return "undetermined"
    return "yes" if reached else "no"


def load_profile(record: RunRecord) -> dict[str, Any] | None:
    if record.status == "invalid":
        return None
    path = record.run_dir / PROFILE_FILE
    if not path.is_file():
        return None
    value = json.loads(path.read_text())
    return value if isinstance(value, dict) else None


def _edge_ratio(profile: Mapping[str, Any] | None, part: str) -> float | None:
    """MSE at distance 0 from a boundary over the mean MSE of that profile."""
    section = (profile or {}).get(part)
    if not isinstance(section, Mapping):
        return None
    mse = lookup(section, "by_boundary_distance.mse")
    mean = section.get("mse")
    if not mse or mse[0] is None or not mean:
        return None
    return float(mse[0]) / float(mean)


def focus_records(records: Sequence[RunRecord]) -> list[tuple[RunRecord, str]]:
    wanted = {(t, e): role for t, e, role in FOCUS_RUNS}
    out = [(r, wanted[(r.track, r.base_name)]) for r in records if (r.track, r.base_name) in wanted]
    order = {(t, e): i for i, (t, e, _) in enumerate(FOCUS_RUNS)}
    return sorted(out, key=lambda t: (order[(t[0].track, t[0].base_name)], t[0].power_dbm or 0))


def focus_table(records: Sequence[RunRecord], refs: References) -> pd.DataFrame:
    rows = []
    for record, role in focus_records(records):
        ref = refs.get(record)
        row = run_row(record, ref)
        theory = rmps_per_pol(record)[0]
        executed = rmps_per_pol(record, executed=True)[0]
        profile = load_profile(record)
        rmps_ok = _decide_rmps(theory if record.complete else None)
        dq_ok = _decide_dq(row.get("delta_q_db"), row.get("delta_q_kind"))
        if rmps_ok == "yes" and dq_ok == "yes":
            hypothesis = "yes"
        elif "no" in (rmps_ok, dq_ok):
            hypothesis = "no"
        elif "not measured" in (rmps_ok, dq_ok):
            hypothesis = "not measured"
        else:
            hypothesis = "undetermined"
        rows.append(
            {
                **row,
                "run": record.key,
                "role": role,
                "q_db": row.get("test_q_db"),
                "q_is_lower_bound": row.get("test_q_is_lower_bound"),
                "rmps_theoretical_per_pol_symbol": theory,
                "rmps_executed_per_pol_symbol": executed,
                "executed_over_theoretical": executed / theory if executed and theory else None,
                "hyp_rmps_about_1e5": rmps_ok,
                "hyp_delta_q_ge_2db": dq_ok,
                "hyp_delta_q_ge_2db_raw": _decide_dq(
                    row.get("delta_q_raw_db"), row.get("delta_q_kind_raw")
                ),
                "hypothesis": hypothesis,
                "boundary_profile": str(record.run_dir / PROFILE_FILE)
                if profile
                else "not measured",
                "block_edge_mse_ratio": _edge_ratio(profile, "block"),
                "segment_boundary_mse_ratio": _edge_ratio(profile, "segment"),
            }
        )
    return frame(rows, list(FOCUS_COLUMNS))
