"""Saved run outputs as records: one per expected run, plus unexpected run directories.

Expected runs come from the experiment files (``configs/experiment/<track>/*.yaml``);
a run with no directory is a ``not_run`` record, never dropped. The files read are
those written by :mod:`optical_comm.experiments.runner` and the Trainer::

    run_status.json  config.yaml  provenance.json  complexity.json
    metrics/{val,test}.json  metrics/{val,test}_raw.json  predictions_sample.npz
    train_summary.json  train_log.jsonl  lr_selection.json           (learned runs)

Status: ``not_run`` (no directory or an empty one), ``running`` / ``failed`` (from
``run_status.json``), ``incomplete`` (status missing, or ``complete`` with a core file
missing), ``capped`` (extended budget exhausted) and ``complete``. Reporting alone
marks a finished learned run ``invalid`` if an epoch covered less than 95% of
the manifest's training positions. Missing evidence is flagged without exclusion.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from optical_comm.data.storage import read_manifest, repo_root
from optical_comm.experiments.spec import (
    TRACKS,
    RunSpec,
    load_experiment,
    load_model_file,
    power_tag,
)

CORE_FILES = (
    "config.yaml",
    "provenance.json",
    "metrics/val.json",
    "metrics/test.json",
    "complexity.json",
)
LEARNED_FILES = ("train_summary.json", "train_log.jsonl")
OPTIONAL_FILES = ("metrics/val_raw.json", "metrics/test_raw.json", "predictions_sample.npz")
STATUSES = ("complete", "capped", "invalid", "incomplete", "running", "failed", "not_run")


def _json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    value = json.loads(path.read_text())
    return value if isinstance(value, dict) else None


def _yaml(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    value = yaml.safe_load(path.read_text())
    return value if isinstance(value, dict) else None


def lookup(data: Mapping[str, Any] | None, dotted: str, default: Any = None) -> Any:
    """``data["a"]["b"]`` for ``"a.b"``; ``default`` when any level is missing or ``None``."""
    value: Any = data
    for key in dotted.split("."):
        if not isinstance(value, Mapping) or value.get(key) is None:
            return default
        value = value[key]
    return value


def base_name(run_name: str) -> str:
    """Experiment-file entry name: ``mlp__p+3.0dBm`` -> ``mlp``."""
    return run_name.split("__")[0]


@dataclass
class RunRecord:
    """Everything saved for one run (``None`` where a file is absent)."""

    track: str
    name: str
    run_dir: Path
    spec: RunSpec | None
    expected: bool
    status: str = "not_run"
    missing: list[str] = field(default_factory=list)
    status_record: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    val: dict[str, Any] | None = None
    test: dict[str, Any] | None = None
    val_raw: dict[str, Any] | None = None
    test_raw: dict[str, Any] | None = None
    complexity: dict[str, Any] | None = None
    train_summary: dict[str, Any] | None = None
    lr_selection: dict[str, Any] | None = None
    coverage_note: str | None = None

    @property
    def key(self) -> str:
        return f"{self.track}/{self.name}"

    @property
    def base_name(self) -> str:
        return base_name(self.name)

    @property
    def complete(self) -> bool:
        return self.status == "complete"

    @cached_property
    def idle_benchmark(self) -> dict[str, Any] | None:
        """Optional post-training cross-check, separate from complexity.json."""
        data = _json(self.run_dir / "analysis" / "benchmark_idle.json")
        if not data or data.get("measured") is not True or data.get("run") != self.name:
            return None
        return data.get("benchmark")

    def _run(self, key: str, default: Any = None) -> Any:
        if self.spec is not None:
            return getattr(self.spec, key)
        return lookup(self.config, f"run.{key}", default)

    @property
    def method(self) -> str:
        return str(self._run("method", ""))

    @property
    def learned_method(self) -> bool:
        return self.method == "learned"

    @property
    def power_dbm(self) -> float | None:
        value = self._run("power_dbm")
        return None if value is None else float(value)

    @property
    def dataset(self) -> str:
        """Dataset config name (known for every expected run)."""
        return str(self._run("dataset", ""))

    @property
    def dataset_id(self) -> str | None:
        """Content-hashed dataset id (known once the run produced metrics or a config)."""
        return lookup(self.test, "dataset_id") or lookup(self.config, "dataset_id")

    @property
    def method_options(self) -> dict[str, Any]:
        return dict(self._run("method_options", {}) or {})

    @property
    def seed(self) -> int | None:
        value = self._run("seed")
        return None if value is None else int(value)

    @property
    def papers(self) -> tuple[int, ...]:
        return tuple(int(p) for p in (self._run("papers", ()) or ()))

    @property
    def references(self) -> tuple[str, ...]:
        return tuple(str(r) for r in (self._run("references", ()) or ()))

    @property
    def changes_from_paper(self) -> tuple[str, ...]:
        return tuple(str(c) for c in (self._run("changes_from_paper", ()) or ()))

    @property
    def notes(self) -> str:
        return str(self._run("notes", "") or "")

    @property
    def model_config_name(self) -> str | None:
        value = self._run("model_config")
        return None if value is None else str(value)

    @cached_property
    def _model_file(self) -> dict[str, Any] | None:
        name = self.model_config_name
        if not name:
            return None
        try:
            return load_model_file(name)
        except (OSError, ValueError, yaml.YAMLError):
            return None

    @property
    def model(self) -> str:
        """Registry name of a learned model, else the method label (e.g. ``dbp_1stps_filtered``)."""
        if self.learned_method:
            name = self.config.get("model") or lookup(self._model_file, "model")
            return str(name or self.model_config_name or "")
        label = lookup(self.complexity, "method") or self.method_options.get("label")
        return str(label or self.method)

    @property
    def model_config(self) -> dict[str, Any] | None:
        """Resolved model configuration (saved one, else model file + overrides)."""
        saved = self.config.get("model_config")
        if isinstance(saved, dict):
            return dict(saved)
        if self._model_file is None:
            return None
        overrides = self._run("model_overrides", {}) or {}
        return {**dict(self._model_file.get("config", {})), **dict(overrides)}

    @property
    def training_overrides(self) -> dict[str, Any]:
        return dict(self._run("training_overrides", {}) or {})

    def train_log(self) -> list[dict[str, Any]]:
        path = self.run_dir / "train_log.jsonl"
        if not path.is_file():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    def sample(self) -> dict[str, np.ndarray] | None:
        path = self.run_dir / "predictions_sample.npz"
        if not path.is_file():
            return None
        with np.load(path) as data:
            return {key: data[key] for key in data.files}


def invalid_reasons(records: Iterable[RunRecord | None]) -> str | None:
    return (
        " | ".join(
            f"{r.name}: {r.coverage_note}"
            for r in records
            if r is not None and r.status == "invalid"
        )
        or None
    )


def _check_training_coverage(record: RunRecord) -> None:
    """Check each main-training epoch against the tracked manifest at this power."""
    dataset_id = record.dataset_id
    power = lookup(record.test, "power_dbm", record.power_dbm)
    unknown = "training coverage not verifiable"
    if not dataset_id or dataset_id == ".." or Path(dataset_id).name != dataset_id or power is None:
        record.coverage_note = f"{unknown} (missing dataset_id or power)"
        return
    try:
        manifest = read_manifest(repo_root() / "datasets" / dataset_id)
    except FileNotFoundError:
        record.coverage_note = f"{unknown} (missing manifest for {dataset_id})"
        return
    key = f"{power_tag(power)}/train.h5"
    files = manifest.get("files") or {}
    total = lookup(files.get(key), "eval_positions")
    if type(total) is not int or total <= 0:
        record.coverage_note = f"{unknown} (missing or invalid eval_positions for {key})"
        return

    log = record.train_log()
    counts = [e["train_positions"] for e in log if type(e.get("train_positions")) is int]
    below = sum(n < 0.95 * total for n in counts)
    if below:
        low, high = min(counts), max(counts)
        record.status = "invalid"
        record.coverage_note = (
            f"training covered {low:,} to {high:,} of {total:,} positions per epoch "
            f"({low / total:.2%} to {high / total:.2%}), below 95% in {below} of "
            f"{len(log)} epochs (see experiment-protocol.md)"
        )
    elif not counts or len(counts) != len(log):
        record.coverage_note = f"{unknown} (missing train_positions in train_log.jsonl)"


def _required(record: RunRecord) -> tuple[str, ...]:
    return CORE_FILES + (LEARNED_FILES if record.learned_method else ())


def read_record(
    track: str, name: str, run_dir: Path, spec: RunSpec | None, expected: bool
) -> RunRecord:
    record = RunRecord(track=track, name=name, run_dir=run_dir, spec=spec, expected=expected)
    if not run_dir.is_dir() or not any(run_dir.iterdir()):
        record.missing = ["run directory"]
        return record
    record.status_record = _json(run_dir / "run_status.json") or {}
    record.config = _yaml(run_dir / "config.yaml") or {}
    record.provenance = _json(run_dir / "provenance.json") or {}
    record.val = _json(run_dir / "metrics" / "val.json")
    record.test = _json(run_dir / "metrics" / "test.json")
    record.val_raw = _json(run_dir / "metrics" / "val_raw.json")
    record.test_raw = _json(run_dir / "metrics" / "test_raw.json")
    record.complexity = _json(run_dir / "complexity.json")
    record.train_summary = _json(run_dir / "train_summary.json")
    record.lr_selection = _json(run_dir / "lr_selection.json")
    expected_files = _required(record) + OPTIONAL_FILES
    record.missing = [f for f in expected_files if not (run_dir / f).is_file()]
    status = record.status_record.get("status")
    if status in ("running", "failed"):
        record.status = str(status)
    elif status in ("complete", "capped") and not set(record.missing) & set(_required(record)):
        record.status = status
        if record.learned_method:
            _check_training_coverage(record)
    else:
        record.status = "incomplete"
    return record


def _spec_from_config(config: Mapping[str, Any]) -> RunSpec | None:
    run = config.get("run")
    if not isinstance(run, Mapping):
        return None
    try:
        return RunSpec(**dict(run))
    except (TypeError, ValueError):
        return None


def expected_specs(experiment_files: Iterable[Path]) -> list[RunSpec]:
    """Runs of the experiment files, in file order then entry order then power order."""
    specs: list[RunSpec] = []
    seen: dict[str, str] = {}
    for path in experiment_files:
        for spec in load_experiment(path):
            key = f"{spec.track}/{spec.name}"
            if key in seen:
                raise ValueError(
                    f"run {key} is defined in both {seen[key]} and {spec.experiment_file}"
                )
            seen[key] = spec.experiment_file
            specs.append(spec)
    return specs


def load_records(outputs_root: Path, experiment_files: Iterable[Path]) -> list[RunRecord]:
    """Expected runs (in experiment-file order), then run directories no file declares."""
    root = Path(outputs_root)
    records = [
        read_record(s.track, s.name, root / s.track / s.name, s, expected=True)
        for s in expected_specs(experiment_files)
    ]
    known = {r.key for r in records}
    for track in TRACKS:
        track_dir = root / track
        if not track_dir.is_dir():
            continue
        for run_dir in sorted(p for p in track_dir.iterdir() if p.is_dir()):
            if run_dir.name.startswith(".") or f"{track}/{run_dir.name}" in known:
                continue
            config = _yaml(run_dir / "config.yaml") or {}
            records.append(
                read_record(track, run_dir.name, run_dir, _spec_from_config(config), False)
            )
    return records
