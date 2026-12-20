"""Collect run directories into one comparison table with ΔQ against ``dsp_only``.

Expected layout (``docs/architecture/README.md`` section 6)::

    <outputs_root>/<track>/<run>/{config.yaml, provenance.json, metrics/val.json,
                                  metrics/test.json, complexity.json}

``train_summary.json`` (written by the Trainer) is read when present. Runs with
missing files stay in the table with ``status="incomplete"`` and the missing
files listed; ``expected_runs`` that have no directory appear as ``"not_run"``.
ΔQ is the test Q minus the test Q of the ``dsp_only`` row with the same
``dataset_id`` and power.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from optical_comm.experiments.spec import TRACKS, original_run, result_status

REFERENCE_METHOD = "dsp_only"
RUN_FILES = (
    "config.yaml",
    "provenance.json",
    "metrics/val.json",
    "metrics/test.json",
    "complexity.json",
)
COLUMNS = [
    "track", "run", "status", "missing", "method", "dataset_id", "power_dbm", "seed",
    "learned", "learned_margin", "stop_reason", "best_epoch",
    "val_mse_ratio", "val_ber", "val_q_db",
    "test_bit_errors", "test_bits", "test_ber", "test_ber_ci_low", "test_ber_ci_high",
    "test_q_db", "test_q_db_ci_low", "test_q_db_ci_high", "test_q_is_lower_bound",
    "delta_q_db", "delta_q_kind", "test_ser", "test_evm_rms_percent", "test_snr_db",
    "test_gmi", "test_mse_ratio",
    "rmps_theoretical", "rmps_executed", "flops_per_symbol", "params", "lookahead_positions",
    "original_run",
]  # fmt: skip


def _load_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.is_file() else None


def _metric_columns(prefix: str, metrics: Mapping[str, Any]) -> dict[str, Any]:
    total = metrics["ber"]["total"]
    row = {
        f"{prefix}_mse_ratio": metrics.get("mse_ratio"),
        f"{prefix}_ber": total["ber"],
        f"{prefix}_q_db": metrics.get("q_db"),
    }
    if prefix == "test":
        row.update(
            {
                "test_bit_errors": total["errors"],
                "test_bits": total["bits"],
                "test_ber_ci_low": total["ber_ci_low"],
                "test_ber_ci_high": total["ber_ci_high"],
                "test_q_db_ci_low": total["q_db_ci_low"],
                "test_q_db_ci_high": total["q_db_ci_high"],
                "test_q_is_lower_bound": total["q_is_lower_bound"],
                "test_ser": metrics["ser"]["total"],
                "test_evm_rms_percent": metrics["evm_rms_percent"],
                "test_snr_db": metrics["snr_db"]["total"],
                "test_gmi": metrics["gmi_bits_per_symbol"]["total"],
            }
        )
    return row


def _read_run(track: str, run_dir: Path) -> dict[str, Any]:
    missing = [name for name in RUN_FILES if not (run_dir / name).is_file()]
    row: dict[str, Any] = {
        "track": track,
        "run": run_dir.name,
        "status": "incomplete" if missing else "complete",
        "missing": ";".join(missing),
    }
    for split in ("val", "test"):
        metrics = _load_json(run_dir / "metrics" / f"{split}.json")
        if metrics is None:
            continue
        for key in ("method", "dataset_id", "power_dbm"):
            row.setdefault(key, metrics[key])
        row.update(_metric_columns(split, metrics))
    complexity = _load_json(run_dir / "complexity.json")
    if complexity is not None:
        for key in ("rmps_theoretical", "rmps_executed", "flops_per_symbol", "params"):
            row[key] = complexity.get(key)
        row["lookahead_positions"] = complexity.get("lookahead_positions")
        row.setdefault("method", complexity.get("method"))
    provenance = _load_json(run_dir / "provenance.json") or {}
    row["seed"] = provenance.get("seed")
    summary = _load_json(run_dir / "train_summary.json")
    if summary is not None:
        for key in ("learned", "learned_margin", "stop_reason", "best_epoch"):
            row[key] = summary.get(key)
    if not missing:
        row["status"] = result_status(track, row.get("stop_reason"))
    return row


def _add_delta_q(table: pd.DataFrame) -> None:
    table["delta_q_db"] = np.nan
    table["delta_q_kind"] = None
    has_q = table["test_q_db"].notna() & table["dataset_id"].notna()
    for (dataset_id, power), group in table[has_q].groupby(["dataset_id", "power_dbm"]):
        refs = group[group["method"] == REFERENCE_METHOD]
        if refs.empty:
            table.loc[group.index, "delta_q_kind"] = "no_reference"
            continue
        if refs["test_q_db"].nunique() > 1 or refs["test_q_is_lower_bound"].nunique() > 1:
            raise ValueError(
                f"inconsistent {REFERENCE_METHOD} rows for {dataset_id} at {power} dBm"
            )
        ref_q = float(refs["test_q_db"].iloc[0])
        if bool(refs["test_q_is_lower_bound"].iloc[0]):
            table.loc[group.index, "delta_q_kind"] = "undetermined (reference Q is a bound)"
            continue
        table.loc[group.index, "delta_q_db"] = group["test_q_db"] - ref_q
        bound = group["test_q_is_lower_bound"].astype(bool)
        table.loc[group.index, "delta_q_kind"] = np.where(bound, "lower_bound", "exact")


def collect(
    outputs_root: Path | str,
    expected_runs: Iterable[str] | None = None,
    tracks: Iterable[str] = TRACKS,
) -> pd.DataFrame:
    """One row per run directory of ``tracks`` (plus ``not_run`` rows for missing expected runs).

    Other directories under ``outputs_root`` (e.g. physics qualification) are not runs.
    """
    root = Path(outputs_root)
    rows: list[dict[str, Any]] = []
    for track in tracks:
        track_dir = root / track
        if not track_dir.is_dir():
            continue
        for run_dir in sorted(p for p in track_dir.iterdir() if p.is_dir()):
            rows.append(_read_run(track, run_dir))
    found = {f"{r['track']}/{r['run']}" for r in rows}
    for name in expected_runs or ():
        if name not in found:
            track, _, run = name.partition("/")
            rows.append(
                {"track": track, "run": run, "status": "not_run", "missing": "run directory"}
            )
    for row in rows:
        row["original_run"] = original_run(row["track"], row["run"])
    table = pd.DataFrame(rows, columns=COLUMNS)
    _add_delta_q(table)
    return table


def export_csv(table: pd.DataFrame, path: Path | str) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)
    return path
