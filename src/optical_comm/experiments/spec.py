"""Experiment files (``configs/experiment/<track>/*.yaml``) and their expansion into runs.

An experiment file lists methods; each method is expanded over its launch powers
into one :class:`RunSpec` per run directory ``outputs/<track>/<run_name>``::

    track: common_comparison
    description: ...
    defaults: {dataset: sc_dp16qam_32gbd_20x80km, training: default, evaluation: default, seed: 0}
    powers: [1.0, 3.0, 5.0]
    runs:
      - name: mlp
        method: learned            # learned | dsp_only | linear | dbp
        model_config: mlp          # configs/model/mlp.yaml
        model_overrides: {}
        training_overrides: {}
        lr_selection: true
        papers: [2]
        references: ["Fig. 2"]
        changes_from_paper: ["..."]
        powers: [3.0]              # optional, replaces the file-level list
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from optical_comm.data.storage import repo_root

EXTENDED = "common_extended"
TRACKS = ("paper_reproduction", "common_comparison", "ablation", EXTENDED)
METHODS = ("learned", "dsp_only", "linear", "dbp")
_RUN_KEYS = {
    "name", "method", "model_config", "model_overrides", "training", "training_overrides",
    "evaluation", "method_options", "lr_selection", "seed", "dataset", "papers", "references",
    "changes_from_paper", "notes", "powers",
}  # fmt: skip


OUTPUTS_ROOT_ENV = "NLC_OUTPUTS_ROOT"


def original_run(track: str, name: str) -> str | None:
    return f"common_comparison/{name}" if track == EXTENDED else None


def result_status(track: str, stop_reason: str | None) -> str:
    """Only early stopping completes the extended experiment."""
    if track != EXTENDED or stop_reason == "early_stopping":
        return "complete"
    return "capped" if stop_reason in ("max_epochs", "time_limit") else "failed"


def configs_root() -> Path:
    return repo_root() / "configs"


def outputs_root() -> Path:
    """``$NLC_OUTPUTS_ROOT`` if set, else ``<checkout>/outputs``."""
    value = os.environ.get(OUTPUTS_ROOT_ENV)
    return Path(value) if value else repo_root() / "outputs"


def model_file_path(name: str) -> Path:
    """``configs/model/<name>.yaml``, or ``name`` itself when it is a YAML path."""
    return (
        Path(name)
        if name.endswith((".yaml", ".yml"))
        else configs_root() / "model" / f"{name}.yaml"
    )


def power_tag(power_dbm: float) -> str:
    """Directory-safe launch-power tag, e.g. ``p+3.0dBm``."""
    return f"p{power_dbm:+.1f}dBm"


@dataclass(frozen=True)
class RunSpec:
    """Everything needed to execute and document one run."""

    track: str
    name: str
    method: str
    dataset: str
    power_dbm: float
    experiment_file: str
    model_config: str | None = None
    model_overrides: Mapping[str, Any] = field(default_factory=dict)
    training: str = "default"
    training_overrides: Mapping[str, Any] = field(default_factory=dict)
    evaluation: str = "default"
    method_options: Mapping[str, Any] = field(default_factory=dict)
    lr_selection: bool = True
    seed: int = 0
    papers: tuple[int, ...] = ()
    references: tuple[str, ...] = ()
    changes_from_paper: tuple[str, ...] = ()
    notes: str = ""

    def __post_init__(self) -> None:
        if self.track not in TRACKS:
            raise ValueError(f"track must be one of {TRACKS}, got {self.track!r}")
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {self.method!r}")
        if self.method == "learned" and not self.model_config:
            raise ValueError(f"run {self.name}: learned runs need model_config")

    @property
    def run_dir(self) -> Path:
        return outputs_root() / self.track / self.name

    def to_dict(self) -> dict[str, Any]:
        out = dataclasses.asdict(self)
        for key in ("model_overrides", "training_overrides", "method_options"):
            out[key] = dict(out[key])
        for key in ("papers", "references", "changes_from_paper"):
            out[key] = list(out[key])
        return out


def load_model_file(name: str) -> dict[str, Any]:
    """``configs/model/<name>.yaml``: ``model`` (registry name), ``config`` and metadata."""
    path = model_file_path(name)
    data = yaml.safe_load(path.read_text())
    if not isinstance(data, dict) or "model" not in data or "config" not in data:
        raise ValueError(f"{path} must define 'model' and 'config'")
    return data


def load_experiment(path: Path | str) -> list[RunSpec]:
    """Expand an experiment file into run specifications (one per method and power)."""
    path = Path(path)
    if not path.is_absolute():
        path = repo_root() / path
    data = yaml.safe_load(path.read_text())
    track = data["track"]
    defaults = dict(data.get("defaults", {}))
    file_powers = data.get("powers")
    try:
        relative = str(path.relative_to(repo_root()))
    except ValueError:  # experiment files outside the checkout (tests)
        relative = str(path)
    runs: list[RunSpec] = []
    names: set[str] = set()
    for entry in data["runs"]:
        unknown = set(entry) - _RUN_KEYS
        if unknown:
            raise ValueError(f"{relative}: run {entry.get('name')} has unknown keys {unknown}")
        powers = entry.get("powers", file_powers)
        if not powers:
            raise ValueError(f"{relative}: run {entry['name']} has no launch powers")
        for power in powers:
            spec = RunSpec(
                track=track,
                name=f"{entry['name']}__{power_tag(float(power))}",
                method=entry["method"],
                dataset=entry.get("dataset", defaults["dataset"]),
                power_dbm=float(power),
                experiment_file=relative,
                model_config=entry.get("model_config"),
                model_overrides=dict(entry.get("model_overrides", {})),
                training=entry.get("training", defaults.get("training", "default")),
                training_overrides={
                    **defaults.get("training_overrides", {}),
                    **entry.get("training_overrides", {}),
                },
                evaluation=entry.get("evaluation", defaults.get("evaluation", "default")),
                method_options=dict(entry.get("method_options", {})),
                lr_selection=bool(entry.get("lr_selection", defaults.get("lr_selection", True))),
                seed=int(entry.get("seed", defaults.get("seed", 0))),
                papers=tuple(entry.get("papers", ())),
                references=tuple(entry.get("references", ())),
                changes_from_paper=tuple(entry.get("changes_from_paper", ())),
                notes=str(entry.get("notes", "")),
            )
            if spec.name in names:
                raise ValueError(f"{relative}: duplicate run name {spec.name}")
            names.add(spec.name)
            runs.append(spec)
    return runs
