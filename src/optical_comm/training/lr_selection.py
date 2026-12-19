"""Pre-declared learning-rate selection: every candidate trains for a few epochs.

All models use the same candidates and epochs (``TrainingConfig.lr_candidates``,
``lr_selection_epochs``). Each trial starts from the same seed and the same
initialisation, follows the main run's warm-up/cosine schedule (horizon
``max_epochs``) truncated after the trial epochs, and is scored by its minimum
validation MSE. Only the train and validation splits are used.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from optical_comm.data.schema import SequenceSplit
from optical_comm.models.base import Equalizer
from optical_comm.training.config import TrainingConfig
from optical_comm.training.trainer import Trainer, seed_everything


@dataclass(frozen=True)
class LRSelection:
    selected_lr: float
    config: TrainingConfig
    candidates: list[dict[str, Any]]
    record_path: Path


def select_learning_rate(
    build: Callable[[], Equalizer],
    train_split: SequenceSplit,
    val_split: SequenceSplit,
    cfg: TrainingConfig,
    run_dir: Path | str,
) -> LRSelection:
    """Train each candidate learning rate and keep the one with minimum validation MSE.

    ``build`` must construct a fresh model; it is called after seeding with
    ``cfg.seed`` so every candidate starts from identical weights. The returned
    ``config`` is ``cfg`` with the selected learning rate.
    """
    if train_split.split != "train" or val_split.split != "val":
        raise ValueError("learning-rate selection uses the train and val splits only")
    run_dir = Path(run_dir)
    records: list[dict[str, Any]] = []
    for lr in cfg.lr_candidates:
        trial_cfg = dataclasses.replace(
            cfg,
            lr=lr,
            max_epochs=cfg.lr_selection_epochs,
            lr_schedule_epochs=cfg.schedule_epochs,
        )
        seed_everything(cfg.seed)
        trial_dir = run_dir / "lr_selection" / f"lr_{lr:g}"
        result = Trainer(build(), train_split, val_split, trial_cfg, trial_dir).fit()
        records.append(
            {
                "lr": lr,
                "best_val_mse": result.best_val_mse,
                "best_val_ratio": result.best_val_ratio,
                "best_epoch": result.best_epoch,
                "stop_reason": result.stop_reason,
                "wall_time_s": result.wall_time_s,
                "run_dir": str(trial_dir),
            }
        )
    usable = [
        r for r in records if r["best_val_mse"] is not None and math.isfinite(r["best_val_mse"])
    ]
    if not usable:
        raise RuntimeError("no learning-rate candidate produced a finite validation MSE")
    selected = min(usable, key=lambda r: r["best_val_mse"])["lr"]
    record_path = run_dir / "lr_selection.json"
    record_path.write_text(
        json.dumps(
            {
                "selection": "minimum validation MSE within the trial epochs",
                "trial_epochs": cfg.lr_selection_epochs,
                "schedule_epochs": cfg.schedule_epochs,
                "seed": cfg.seed,
                "selected_lr": selected,
                "candidates": records,
                "dataset_id": train_split.dataset_id,
                "power_dbm": train_split.power_dbm,
            },
            indent=2,
        )
        + "\n"
    )
    return LRSelection(
        selected_lr=selected,
        config=dataclasses.replace(cfg, lr=selected),
        candidates=records,
        record_path=record_path,
    )
