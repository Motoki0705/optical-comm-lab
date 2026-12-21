"""Common Trainer shared by every learned equalizer.

The Trainer receives only the train split (fitting) and the validation split
(selection, early stopping, diagnostics); it never sees test data. Per epoch it
logs the validation MSE next to the zero-compensation MSE (``rx`` used as the
output) so that a run that silently degenerates to "no compensation" is flagged
``learned=False`` (``best_val_ratio >= 1 - learned_tolerance``; the small
tolerance keeps float rounding of an identity output from counting as learning). See
``docs/architecture/experiment-protocol.md`` for the declared protocol.

Run directory layout::

    <run_dir>/train_log.jsonl          one JSON object per epoch
    <run_dir>/checkpoints/best.pt      weights of the minimum-validation-MSE epoch
    <run_dir>/checkpoints/last.pt      full resumable state (git-ignored)
    <run_dir>/train_summary.json       final status, learned flag, reload check
"""

from __future__ import annotations

import contextlib
import dataclasses
import json
import math
import random
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from optical_comm.data.schema import SequenceSplit
from optical_comm.data.windowing import (
    ScalarNormalization,
    TrainingBatches,
    check_window_bounds,
    predict_split,
    tile_blocks,
)
from optical_comm.evaluation.evaluator import evaluate, metric_summary
from optical_comm.evaluation.metrics import mse
from optical_comm.models.base import Equalizer
from optical_comm.models.registry import build_model
from optical_comm.training.checkpoint import (
    FORMAT_VERSION,
    load_best,
    load_checkpoint,
    model_identity,
    save_checkpoint,
    state_on_cpu,
    verify_reload,
)
from optical_comm.training.config import TrainingConfig
from optical_comm.training.early_stopping import EarlyStopping
from optical_comm.training.losses import GMILoss, complex_mse
from optical_comm.training.schedulers import WarmupCosine


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and torch (CPU and CUDA) global generators."""
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 -- the legacy global RNG is what third-party code uses
    torch.manual_seed(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def _rng_state() -> dict[str, Any]:
    numpy_state = np.random.get_state(legacy=False)  # noqa: NPY002 -- saved for exact resume
    return {
        "python": random.getstate(),
        "numpy": {
            "key": numpy_state["state"]["key"].tolist(),
            "pos": int(numpy_state["state"]["pos"]),
            "has_gauss": int(numpy_state["has_gauss"]),
            "gauss": float(numpy_state["gauss"]),
        },
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _set_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np_state = state["numpy"]
    np.random.set_state(  # noqa: NPY002 -- restored for exact resume
        {
            "bit_generator": "MT19937",
            "state": {"key": np.asarray(np_state["key"], dtype=np.uint32), "pos": np_state["pos"]},
            "has_gauss": np_state["has_gauss"],
            "gauss": np_state["gauss"],
        }
    )
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _zero_comp_mse(split: SequenceSplit) -> float:
    mask = split.eval_mask
    return mse(np.moveaxis(split.rx, 1, 2)[mask], np.moveaxis(split.tx, 1, 2)[mask])


@dataclass(frozen=True)
class TrainResult:
    """Final status of a training run (also written to ``train_summary.json``)."""

    stop_reason: str
    epochs_completed: int
    optimizer_steps: int
    best_epoch: int | None
    best_val_mse: float | None
    val_zero_comp_mse: float
    best_val_ratio: float | None
    learned: bool
    learned_margin: float | None
    learned_tolerance: float
    time_limit_reached: bool
    early_stopped: bool
    diverged: bool
    wall_time_s: float
    best_val_metrics: dict[str, Any] | None
    reload_check: dict[str, Any] | None
    model_name: str
    dataset_id: str
    power_dbm: float
    lr: float
    seed: int
    device: str
    run_dir: str

    def to_dict(self) -> dict[str, Any]:
        return {
            **_jsonable(dataclasses.asdict(self)),
            "learned_rule": "best_val_ratio < 1 - learned_tolerance "
            "(validation MSE below the zero-compensation MSE by more than numerical noise)",
        }


class Trainer:
    """Fit ``model`` on ``train_split``; select by minimum validation MSE on ``val_split``."""

    def __init__(
        self,
        model: Equalizer,
        train_split: SequenceSplit,
        val_split: SequenceSplit,
        cfg: TrainingConfig,
        run_dir: Path | str,
        *,
        resume: bool = False,
    ) -> None:
        if train_split.split != "train" or val_split.split != "val":
            raise ValueError("Trainer takes the train split for fitting and the val split only")
        if (train_split.dataset_id, train_split.power_dbm) != (
            val_split.dataset_id,
            val_split.power_dbm,
        ):
            raise ValueError("train and val splits must share dataset_id and power")
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.device = resolve_device(cfg.device)
        self.model_name, self.model_config = model_identity(model)
        rebuilt = build_model(self.model_name, self.model_config)
        if type(rebuilt) is not type(model):
            raise TypeError(
                f"{type(model).__name__} inherits the registry name {self.model_name!r} of "
                f"{type(rebuilt).__name__}; register it under its own name"
            )
        rebuilt.load_state_dict(model.state_dict())
        self.model = model.to(self.device)
        self.spec = model.context_spec()
        self.params = [p for p in model.parameters() if p.requires_grad]
        if not self.params:
            raise ValueError("model has no trainable parameters")
        optimizer_cls = torch.optim.AdamW if cfg.optimizer == "adamw" else torch.optim.Adam
        self.optimizer = optimizer_cls(
            self.params, lr=cfg.lr, betas=cfg.betas, weight_decay=cfg.weight_decay
        )
        self.train_split, self.val_split = train_split, val_split
        self.val_inputs = val_split.inputs()
        micro = cfg.micro_batch_positions
        if micro is not None and micro % self.spec.out:
            raise ValueError(
                f"micro_batch_positions={micro} is not a multiple of out={self.spec.out}"
            )
        if cfg.prediction_batch_positions % self.spec.out:
            raise ValueError(
                f"prediction batch of {cfg.prediction_batch_positions} positions is not a "
                f"multiple of out={self.spec.out}"
            )
        check_window_bounds(  # fail before training, not at the first validation
            tile_blocks(val_split.eval_mask, self.spec.out, remainder=cfg.remainder),
            self.spec,
            val_split.eval_mask.shape[1],
            cfg.pad_mode,
        )
        self.normalization = ScalarNormalization.estimate(train_split)
        self.generator = torch.Generator().manual_seed(cfg.seed)
        self.batches = TrainingBatches(
            train_split,
            self.spec,
            self.normalization,
            generator=self.generator,
            batch_positions=cfg.batch_positions,
            device=self.device,
            pad_mode=cfg.pad_mode,
        )
        self.steps_per_epoch = math.ceil(self.batches.n_positions / cfg.batch_positions)
        self.schedule = WarmupCosine(
            cfg.lr,
            round(cfg.warmup_epochs * self.steps_per_epoch),
            self.steps_per_epoch * cfg.schedule_epochs,
            cfg.min_lr_ratio,
        )
        self.gmi_loss = (
            GMILoss(train_split.modulation_order, self.device) if cfg.loss == "gmi" else None
        )
        self.train_zero_mse = _zero_comp_mse(train_split)
        self.val_zero_mse = _zero_comp_mse(val_split)
        self.log_path = self.run_dir / "train_log.jsonl"
        self.best_path = self.run_dir / "checkpoints" / "best.pt"
        self.last_path = self.run_dir / "checkpoints" / "last.pt"
        self.summary_path = self.run_dir / "train_summary.json"
        self.epoch = 0
        self.step = 0
        self.elapsed = 0.0
        self.early = EarlyStopping(cfg.patience, cfg.min_delta)
        self.best_val_metrics: dict[str, Any] | None = None
        self._best_state: dict[str, torch.Tensor] | None = None
        self.stop_reason: str | None = None
        if resume and self.last_path.is_file():
            self._restore()
        elif not resume and any(p.exists() for p in (self.log_path, self.last_path)):
            raise FileExistsError(f"{self.run_dir} already holds a run; pass resume=True")
        else:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self.log_path.write_text("")
            seed_everything(cfg.seed)

    # ------------------------------------------------------------------ state
    def _identity(self) -> dict[str, Any]:
        return {
            "format_version": FORMAT_VERSION,
            "model_name": self.model_name,
            "model_config": self.model_config,
            "context": dataclasses.asdict(self.spec),
            "dataset_id": self.train_split.dataset_id,
            "power_dbm": self.train_split.power_dbm,
            "normalization": self.normalization.to_dict(),
            "training_config": self.cfg.to_dict(),
            "prediction_batch_positions": self.cfg.prediction_batch_positions,
            "pad_mode": self.cfg.pad_mode,
            "remainder": self.cfg.remainder,
            "confidence": self.cfg.confidence,
            "torch_version": str(torch.__version__),
        }

    def _save_best(self) -> None:
        assert self._best_state is not None and self.best_val_metrics is not None
        payload = {
            "kind": "best",
            **self._identity(),
            "model_state": self._best_state,
            "epoch": self.early.best_epoch,
            "val_metrics": self.best_val_metrics,
            "saved_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        save_checkpoint(payload, self.best_path)

    def _save_last(self) -> None:
        payload = {
            "kind": "last",
            **self._identity(),
            "model_state": state_on_cpu(self.model),
            "optimizer_state": self.optimizer.state_dict(),
            "epoch": self.epoch,
            "step": self.step,
            "elapsed_s": self.elapsed,
            "stop_reason": self.stop_reason,
            "early_stopping": self.early.state_dict(),
            "best_val_metrics": self.best_val_metrics,
            "best_model_state": self._best_state,
            "generator_state": self.generator.get_state(),
            "rng_state": _rng_state(),
        }
        save_checkpoint(payload, self.last_path)

    def _restore(self) -> None:
        state = load_checkpoint(self.last_path)
        expected = self._identity()
        # fields added later default to their old behaviour in an older last.pt
        defaults = TrainingConfig().to_dict()
        stored_cfg = state["training_config"]
        state["training_config"] = {
            **{k: v for k, v in defaults.items() if k not in stored_cfg},
            **stored_cfg,
        }
        for key in ("model_name", "model_config", "dataset_id", "power_dbm", "training_config"):
            if state[key] != expected[key]:
                raise ValueError(f"cannot resume {self.run_dir}: {key} differs from last.pt")
        if state["step"] != state["epoch"] * self.steps_per_epoch:
            raise ValueError(
                f"cannot resume {self.run_dir}: last.pt has {state['step']} steps in "
                f"{state['epoch']} epochs, expected {self.steps_per_epoch} steps per epoch"
            )
        self.model.load_state_dict(state["model_state"])
        self.optimizer.load_state_dict(state["optimizer_state"])
        self.epoch, self.step = int(state["epoch"]), int(state["step"])
        self.elapsed = float(state["elapsed_s"])
        self.stop_reason = state["stop_reason"]
        self.early.load_state_dict(state["early_stopping"])
        self.best_val_metrics = state["best_val_metrics"]
        self._best_state = state["best_model_state"]
        self.generator.set_state(state["generator_state"])
        _set_rng_state(state["rng_state"])
        if self._best_state is not None:
            self._save_best()
        lines = self.log_path.read_text().splitlines() if self.log_path.is_file() else []
        kept = [line for line in lines if line and json.loads(line)["epoch"] <= self.epoch]
        self.log_path.write_text("".join(f"{line}\n" for line in kept))

    # --------------------------------------------------------------- epochs
    def _train_epoch(self) -> dict[str, Any]:
        self.model.train()
        autocast = (
            torch.autocast(self.device.type, dtype=torch.bfloat16)
            if self.cfg.precision == "bf16"
            else contextlib.nullcontext()
        )
        loss_sum = torch.zeros((), device=self.device, dtype=torch.float64)
        mse_sum = torch.zeros((), device=self.device, dtype=torch.float64)
        grad_sum = torch.zeros((), device=self.device, dtype=torch.float64)
        grad_max = torch.zeros((), device=self.device, dtype=torch.float64)
        positions = steps = 0
        clip = self.cfg.grad_clip if self.cfg.grad_clip is not None else math.inf
        lr = self.schedule.lr_at(self.step)
        for windows, targets in self.batches.epoch(expected_steps=self.steps_per_epoch):
            lr = self.schedule.lr_at(self.step)
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            self.optimizer.zero_grad(set_to_none=True)
            count = targets.shape[0] * targets.shape[1]
            for w, t in self._micro_batches(windows, targets):
                with autocast:
                    pred = self.model(w)
                symbols = pred.float() * self.normalization.scale
                part_mse = complex_mse(symbols, t)
                part_loss = part_mse if self.gmi_loss is None else self.gmi_loss(symbols, t)
                if not part_loss.requires_grad:
                    raise RuntimeError("model output does not depend on any trainable parameter")
                share = (t.shape[0] * t.shape[1]) / count
                (part_loss * share).backward()
                loss_sum += part_loss.detach().double() * (t.shape[0] * t.shape[1])
                mse_sum += part_mse.detach().double() * (t.shape[0] * t.shape[1])
            norm = torch.nn.utils.clip_grad_norm_(self.params, clip).double()
            self.optimizer.step()
            self.step += 1
            steps += 1
            positions += count
            grad_sum += norm
            grad_max = torch.maximum(grad_max, norm)
        train_mse = float(mse_sum / max(positions, 1))
        train_loss = float(loss_sum / max(positions, 1))
        return {
            "train_mse": train_mse,
            "train_loss": train_loss,
            "finite": math.isfinite(train_mse) and math.isfinite(train_loss),
            "grad_norm_mean": float(grad_sum / max(steps, 1)),
            "grad_norm_max": float(grad_max),
            "steps_in_epoch": steps,
            "train_positions": positions,
            "lr": lr,
        }

    def _micro_batches(self, windows: torch.Tensor, targets: torch.Tensor) -> list[Any]:
        """Split one update batch into micro-batches of whole windows (gradient accumulation)."""
        micro = self.cfg.micro_batch_positions
        if micro is None:
            return [(windows, targets)]
        size = max(micro // self.spec.out, 1)
        return list(zip(windows.split(size), targets.split(size), strict=True))

    def _validate(self) -> dict[str, Any] | None:
        """Validation metrics, or ``None`` when the model produced non-finite symbols."""
        recovered = predict_split(
            self.model,
            self.val_inputs,
            self.cfg.prediction_batch_positions,
            normalization=self.normalization,
            device=self.device,
            pad_mode=self.cfg.pad_mode,
            remainder=self.cfg.remainder,
        )
        if not np.all(np.isfinite(np.moveaxis(recovered.symbols, 1, 2)[recovered.coverage])):
            return None
        return metric_summary(evaluate(recovered, self.val_split, confidence=self.cfg.confidence))

    def fit(self) -> TrainResult:
        """Train until max epochs, early stopping, the time limit or divergence."""
        started = time.perf_counter()
        base_elapsed = self.elapsed
        limit = self.cfg.max_wall_time_s
        while self.stop_reason is None:
            if self.epoch >= self.cfg.max_epochs:
                self.stop_reason = "max_epochs"
                break
            t0 = time.perf_counter()
            train = self._train_epoch()
            val = self._validate() if train["finite"] else None
            epoch_time = time.perf_counter() - t0
            self.epoch += 1
            improved = val is not None and self.early.update(val["mse"], self.epoch)
            if improved:
                self.best_val_metrics = val
                self._best_state = state_on_cpu(self.model)
                self._save_best()
            self.elapsed = base_elapsed + (time.perf_counter() - started)
            if val is None:
                self.stop_reason = "diverged"
            elif self.early.should_stop:
                self.stop_reason = "early_stopping"
            elif self.epoch >= self.cfg.max_epochs:
                self.stop_reason = "max_epochs"
            elif limit is not None and self.elapsed + epoch_time > limit:
                self.stop_reason = "time_limit"
            self._log_epoch(train, val, epoch_time, improved)
            self._save_last()
        return self._finalize()

    def _log_epoch(
        self, train: dict[str, Any], val: dict[str, Any] | None, epoch_time: float, improved: bool
    ) -> None:
        val = val or {}
        record = {
            "epoch": self.epoch,
            "optimizer_steps": self.step,
            "steps_in_epoch": train["steps_in_epoch"],
            "train_positions": train["train_positions"],
            "lr": train["lr"],
            "loss": self.cfg.loss,
            "train_loss": train["train_loss"],
            "train_mse": train["train_mse"],
            "train_zero_comp_mse": self.train_zero_mse,
            "train_mse_ratio": train["train_mse"] / self.train_zero_mse,
            "val_mse": val.get("mse"),
            "val_zero_comp_mse": self.val_zero_mse,
            "val_mse_ratio": val.get("mse_ratio"),
            "val_ber": val.get("ber"),
            "val_bit_errors": val.get("bit_errors"),
            "val_q_db": val.get("q_db"),
            "val_q_is_lower_bound": val.get("q_is_lower_bound"),
            "val_gmi": val.get("gmi"),
            "grad_norm_mean": train["grad_norm_mean"],
            "grad_norm_max": train["grad_norm_max"],
            "epoch_time_s": epoch_time,
            "elapsed_s": self.elapsed,
            "is_best": improved,
            "best_epoch": self.early.best_epoch,
            "bad_epochs": self.early.bad_epochs,
            "stop_reason": self.stop_reason,
        }
        with self.log_path.open("a") as handle:
            handle.write(json.dumps(_jsonable(record)) + "\n")

    def _finalize(self) -> TrainResult:
        best = self.best_val_metrics
        ratio = best["mse"] / self.val_zero_mse if best is not None else None
        reload_check = None
        if best is not None:
            model, info = load_best(self.best_path, map_location=self.device)
            reload_check, _ = verify_reload(
                model, info, self.val_split, device=self.device, rtol=self.cfg.reload_rtol
            )
        result = TrainResult(
            stop_reason=str(self.stop_reason),
            epochs_completed=self.epoch,
            optimizer_steps=self.step,
            best_epoch=self.early.best_epoch,
            best_val_mse=best["mse"] if best is not None else None,
            val_zero_comp_mse=self.val_zero_mse,
            best_val_ratio=ratio,
            learned=ratio is not None and ratio < 1.0 - self.cfg.learned_tolerance,
            learned_margin=1.0 - ratio if ratio is not None else None,
            learned_tolerance=self.cfg.learned_tolerance,
            time_limit_reached=self.stop_reason == "time_limit",
            early_stopped=self.stop_reason == "early_stopping",
            diverged=self.stop_reason == "diverged",
            wall_time_s=self.elapsed,
            best_val_metrics=best,
            reload_check=reload_check,
            model_name=self.model_name,
            dataset_id=self.train_split.dataset_id,
            power_dbm=self.train_split.power_dbm,
            lr=self.cfg.lr,
            seed=self.cfg.seed,
            device=str(self.device),
            run_dir=str(self.run_dir),
        )
        self.summary_path.write_text(json.dumps(result.to_dict(), indent=2) + "\n")
        if reload_check is not None and not reload_check["ok"]:
            raise RuntimeError(
                f"reloaded best.pt does not reproduce the logged val MSE: {reload_check}"
            )
        return result
