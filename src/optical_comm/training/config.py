"""Training settings declared in ``docs/architecture/experiment-protocol.md``."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from optical_comm.data.storage import load_config_mapping
from optical_comm.data.windowing import PadMode

_CHOICES = {
    "optimizer": ("adam", "adamw"),
    "precision": ("fp32", "bf16"),
    "pad_mode": ("valid", "zero"),
    "remainder": ("error", "tail"),
    "loss": ("mse", "gmi"),
}


@dataclass(frozen=True)
class TrainingConfig:
    """Every field is recorded in checkpoints; resume requires an identical config.

    ``micro_batch_positions`` enables gradient accumulation: each optimizer
    update still uses exactly ``batch_positions`` recovered positions (the
    protocol batch), computed in micro-batches of at most that many positions
    whose losses are weighted by their share of the batch, so the accumulated
    gradient equals the full-batch gradient (up to float rounding and dropout
    masks). Clipping, the optimizer step and the LR schedule run once per
    update. Prediction (validation) then also uses micro-batch-sized batches
    unless ``eval_batch_positions`` is set. With ``loss="gmi"`` the noise
    variance is estimated per micro-batch. Stateful layers that count forward
    calls (FAVOR+ ``redraw_interval``) see one call per micro-batch.
    """

    optimizer: str = "adam"
    lr: float = 1e-3
    weight_decay: float = 0.0
    betas: tuple[float, float] = (0.9, 0.999)
    warmup_epochs: float = 1.0
    min_lr_ratio: float = 0.0
    lr_schedule_epochs: int | None = None
    grad_clip: float | None = 1.0
    max_epochs: int = 100
    patience: int = 15
    min_delta: float = 0.0
    max_wall_time_s: float | None = 1800.0
    batch_positions: int = 4096
    eval_batch_positions: int | None = None
    pad_mode: PadMode = "valid"
    remainder: Literal["error", "tail"] = "error"
    seed: int = 0
    device: str = "auto"
    precision: str = "fp32"
    confidence: float = 0.95
    reload_rtol: float = 1e-4
    learned_tolerance: float = 1e-3
    lr_candidates: tuple[float, ...] = (3e-3, 1e-3, 3e-4)
    lr_selection_epochs: int = 5
    loss: str = "mse"
    micro_batch_positions: int | None = None

    def __post_init__(self) -> None:
        for name, choices in _CHOICES.items():
            if getattr(self, name) not in choices:
                raise ValueError(f"{name} must be one of {choices}, got {getattr(self, name)!r}")
        object.__setattr__(self, "betas", tuple(float(b) for b in self.betas))
        object.__setattr__(self, "lr_candidates", tuple(float(c) for c in self.lr_candidates))
        if self.lr <= 0 or self.max_epochs < 1 or self.patience < 1 or self.batch_positions < 1:
            raise ValueError("lr, max_epochs, patience and batch_positions must be positive")
        if len(set(self.lr_candidates)) != len(self.lr_candidates) or not self.lr_candidates:
            raise ValueError("lr_candidates must be distinct and non-empty")
        if not 0 <= self.learned_tolerance < 1:
            raise ValueError("learned_tolerance must be in [0, 1)")
        micro = self.micro_batch_positions
        if micro is not None and not 1 <= micro <= self.batch_positions:
            raise ValueError("micro_batch_positions must be in [1, batch_positions] (or None)")

    @property
    def schedule_epochs(self) -> int:
        """Epochs spanned by the cosine schedule (``lr_schedule_epochs`` or ``max_epochs``)."""
        return self.lr_schedule_epochs or self.max_epochs

    @property
    def prediction_batch_positions(self) -> int:
        """Positions per prediction batch: ``eval_batch_positions``, else the micro-batch."""
        return self.eval_batch_positions or self.micro_batch_positions or self.batch_positions

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> TrainingConfig:
        unknown = set(values) - {f.name for f in dataclasses.fields(cls)}
        if unknown:
            raise ValueError(f"unknown training config keys: {sorted(unknown)}")
        return cls(**dict(values))


def load_training_config(
    path_or_name: str | Path = "default", overrides: Mapping[str, Any] | None = None
) -> TrainingConfig:
    """Load ``configs/training/<name>.yaml`` (or a YAML path) and apply overrides."""
    values, _ = load_config_mapping(path_or_name, "training")
    return TrainingConfig.from_mapping({**values, **dict(overrides or {})})
