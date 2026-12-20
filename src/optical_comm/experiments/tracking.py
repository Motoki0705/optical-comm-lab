"""Progress table of every expected run (``outputs/progress.{csv,md}``).

Expected runs come from the experiment files; each row shows whether the run is
not yet run, running, failed, capped or complete and whether the model
learned (validation MSE below the zero-compensation MSE), the stop reason and
the test Q. Nothing is dropped: failures and non-learning runs stay visible.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pandas as pd

from optical_comm.data.storage import repo_root
from optical_comm.experiments.spec import RunSpec, load_experiment, original_run, outputs_root

COLUMNS = [
    "track", "run", "method", "model_config", "power_dbm", "papers", "status", "learned",
    "learned_margin", "stop_reason", "epochs", "selected_lr", "val_q_db", "test_q_db",
    "test_ber", "reload_ok", "error", "original_run",
]  # fmt: skip


def experiment_files(root: Path | None = None) -> list[Path]:
    base = (root or repo_root()) / "configs" / "experiment"
    return sorted(base.glob("*/*.yaml"))


def expected_runs(files: Iterable[Path] | None = None) -> list[RunSpec]:
    specs: list[RunSpec] = []
    for path in files if files is not None else experiment_files():
        specs.extend(load_experiment(path))
    return specs


def _read(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text()) if path.is_file() else None


def row_for(spec: RunSpec) -> dict[str, Any]:
    d = spec.run_dir
    status = _read(d / "run_status.json") or {}
    summary = _read(d / "train_summary.json") or {}
    val = _read(d / "metrics" / "val.json") or {}
    test = _read(d / "metrics" / "test.json") or {}
    lr = _read(d / "lr_selection.json") or {}
    return {
        "track": spec.track,
        "run": spec.name,
        "original_run": original_run(spec.track, spec.name),
        "method": spec.method,
        "model_config": spec.model_config or "",
        "power_dbm": spec.power_dbm,
        "papers": ",".join(str(p) for p in spec.papers),
        "status": status.get("status", "not_run"),
        "learned": summary.get("learned") if spec.method == "learned" else None,
        "learned_margin": summary.get("learned_margin"),
        "stop_reason": summary.get("stop_reason"),
        "epochs": summary.get("epochs_completed"),
        "selected_lr": lr.get("selected_lr"),
        "val_q_db": val.get("q_db"),
        "test_q_db": test.get("q_db"),
        "test_ber": (test.get("ber") or {}).get("total", {}).get("ber"),
        "reload_ok": (summary.get("reload_check") or {}).get("ok"),
        "error": status.get("error"),
    }


def progress_table(specs: Iterable[RunSpec] | None = None) -> pd.DataFrame:
    specs = list(specs) if specs is not None else expected_runs()
    return pd.DataFrame([row_for(s) for s in specs], columns=COLUMNS)


def write_progress(out_dir: Path | None = None) -> pd.DataFrame:
    table = progress_table()
    out_dir = out_dir or outputs_root()
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "progress.csv", index=False)
    counts = table.groupby(["track", "status"]).size().unstack(fill_value=0).reset_index()
    lines = ["# 実行の進捗", "", markdown_table(counts), "", markdown_table(table), ""]
    (out_dir / "progress.md").write_text("\n".join(lines))
    return table


def _cell(value: Any) -> str:
    if value is None or (isinstance(value, float) and value != value):
        return ""
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def markdown_table(table: pd.DataFrame) -> str:
    """GitHub-flavoured Markdown table without optional dependencies."""
    header = "| " + " | ".join(str(c) for c in table.columns) + " |"
    rule = "| " + " | ".join("---" for _ in table.columns) + " |"
    rows = [
        "| " + " | ".join(_cell(v) for v in row) + " |" for row in table.itertuples(index=False)
    ]
    return "\n".join([header, rule, *rows])
