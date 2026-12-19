"""Trainer protocol: split isolation, logging, checkpoints, exact resume, stop conditions,
learning-rate selection."""

import dataclasses
import json
import math
from dataclasses import dataclass

import numpy as np
import pytest
import torch
from torch import nn

from optical_comm.data.synthetic import SyntheticChannel, generate_synthetic_dataset
from optical_comm.evaluation.metrics import mse
from optical_comm.models.base import ContextSpec, Equalizer, OpCount
from optical_comm.models.registry import register_model
from optical_comm.training import (
    Trainer,
    TrainingConfig,
    load_best,
    load_training_config,
    select_learning_rate,
    verify_reload,
)
from optical_comm.training.checkpoint import load_checkpoint
from optical_comm.training.early_stopping import EarlyStopping
from optical_comm.training.losses import complex_mse
from optical_comm.training.schedulers import WarmupCosine
from optical_comm.training.trainer import Trainer as TrainerClass


@dataclass(frozen=True)
class _NetConfig:
    left: int = 2
    right: int = 2
    hidden: int = 16
    dropout: float = 0.1


@register_model("_test_trainer_net", _NetConfig)
class _Net(Equalizer):
    output_mode = "distortion"

    def __init__(self, config: _NetConfig) -> None:
        super().__init__()
        self.config = config
        length = config.left + 1 + config.right
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(4 * length, config.hidden), nn.Tanh(),
            nn.Dropout(config.dropout), nn.Linear(config.hidden, 4),
        )  # fmt: skip

    def context_spec(self) -> ContextSpec:
        return ContextSpec(self.config.left, 1, self.config.right)

    def forward_raw(self, x):
        return self.net(x)[:, None, :]

    def op_count(self) -> OpCount:
        return OpCount(1.0, 1.0, 2.0, sum(p.numel() for p in self.parameters()), 1)


@dataclass(frozen=True)
class _NanConfig:
    pass


@register_model("_test_trainer_nan", _NanConfig)
class _NanNet(Equalizer):
    def __init__(self, config: _NanConfig) -> None:
        super().__init__()
        self.config = config
        self.w = nn.Parameter(torch.tensor(float("nan")))

    def context_spec(self) -> ContextSpec:
        return ContextSpec(0, 1, 0)

    def forward_raw(self, x):
        return x * self.w

    def op_count(self) -> OpCount:
        return OpCount(0.0, 0.0, 0.0, 1, 1)


@pytest.fixture(scope="module")
def splits(tmp_path_factory):
    handle = generate_synthetic_dataset(
        tmp_path_factory.mktemp("train"),
        SyntheticChannel(kappa_rad_per_mw=0.3, snr_db=25.0),
        symbols_per_frame=1024,
        guard_symbols=16,
    )
    return {s: handle.load(0.0, s) for s in ("train", "val", "test")}


def _cfg(**overrides):
    base = dict(lr=3e-3, max_epochs=4, batch_positions=128, device="cpu", warmup_epochs=0.5)
    return TrainingConfig(**{**base, **overrides})


def cfg_tolerance():
    return _cfg().learned_tolerance


def _model(seed=0):
    torch.manual_seed(seed)
    return _Net(_NetConfig())


def test_schedule_early_stopping_and_loss():
    s = WarmupCosine(1.0, warmup_steps=4, total_steps=12, min_lr_ratio=0.1)
    assert [s.lr_at(i) for i in range(4)] == [0.25, 0.5, 0.75, 1.0]
    assert s.lr_at(8) == pytest.approx(0.1 + 0.9 * 0.5) and s.lr_at(12) == s.lr_at(50) == 0.1
    es = EarlyStopping(patience=2)
    assert es.update(1.0, 1) and not es.update(math.nan, 2) and not es.update(1.0, 3)
    assert es.should_stop and es.best_epoch == 1
    clone = EarlyStopping(2)
    clone.load_state_dict(es.state_dict())
    assert clone.state_dict() == es.state_dict()
    y = torch.randn(10, 3, 4)
    x = torch.randn(10, 3, 4)
    yc = (y[..., 0::2] + 1j * y[..., 1::2]).numpy()
    xc = (x[..., 0::2] + 1j * x[..., 1::2]).numpy()
    assert float(complex_mse(y, x)) == pytest.approx(mse(yc, xc), rel=1e-6)


def test_declared_training_config():
    cfg = load_training_config()
    assert cfg.optimizer == "adam" and cfg.grad_clip == 1.0 and cfg.batch_positions == 4096
    assert cfg.max_epochs == 100 and cfg.patience == 15 and cfg.max_wall_time_s == 1800
    assert cfg.lr_candidates == (3e-3, 1e-3, 3e-4) and cfg.lr_selection_epochs == 5
    with pytest.raises(ValueError, match="unknown training config keys"):
        load_training_config(overrides={"momentum": 0.9})
    with pytest.raises(ValueError, match="optimizer"):
        TrainingConfig(optimizer="sgd")


def test_split_roles_are_enforced(splits, tmp_path):
    with pytest.raises(ValueError, match="val split only"):
        Trainer(_model(), splits["train"], splits["test"], _cfg(), tmp_path / "a")
    with pytest.raises(ValueError, match="val split only"):
        Trainer(_model(), splits["val"], splits["val"], _cfg(), tmp_path / "b")
    other = dataclasses.replace(splits["val"], meta={**splits["val"].meta, "dataset_id": "x"})
    with pytest.raises(ValueError, match="share dataset_id"):
        Trainer(_model(), splits["train"], other, _cfg(), tmp_path / "c")


def test_prediction_settings_are_checked_before_training(splits, tmp_path):
    @dataclass(frozen=True)
    class _BlockCfg:
        out: int = 3

    @register_model("_test_trainer_block3", _BlockCfg)
    class _Block3(Equalizer):
        def __init__(self, config: _BlockCfg) -> None:
            super().__init__()
            self.config = config
            self.w = nn.Parameter(torch.ones(()))

        def context_spec(self) -> ContextSpec:
            return ContextSpec(0, self.config.out, 0)

        def forward_raw(self, x):
            return x * self.w

        def op_count(self) -> OpCount:
            return OpCount(0.0, 0.0, 0.0, 1, self.config.out)

    model = _Block3(_BlockCfg())
    with pytest.raises(ValueError, match="multiple of out"):  # 128 % 3 != 0
        Trainer(model, splits["train"], splits["val"], _cfg(), tmp_path / "a")
    with pytest.raises(ValueError, match="not a multiple"):  # 992 % 3 != 0, remainder=error
        Trainer(model, splits["train"], splits["val"], _cfg(batch_positions=129), tmp_path / "b")
    assert not (tmp_path / "b").exists()


def test_unregistered_models_are_refused(splits, tmp_path):
    class Loose(_Net):
        registry_name = "_never_registered"

    with pytest.raises(TypeError, match="not registered"):
        Trainer(Loose(_NetConfig()), splits["train"], splits["val"], _cfg(), tmp_path)

    class Inheriting(_Net):  # inherits registry_name from _Net without registering
        pass

    with pytest.raises(TypeError, match="register it under its own name"):
        Trainer(Inheriting(_NetConfig()), splits["train"], splits["val"], _cfg(), tmp_path)


def test_log_checkpoints_and_reload(splits, tmp_path):
    result = Trainer(_model(), splits["train"], splits["val"], _cfg(), tmp_path).fit()
    lines = [json.loads(x) for x in (tmp_path / "train_log.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in lines] == [1, 2, 3, 4]
    for key in ("train_mse", "val_mse", "val_zero_comp_mse", "val_mse_ratio", "val_ber", "val_q_db",
                "lr", "grad_norm_mean", "epoch_time_s", "optimizer_steps"):  # fmt: skip
        assert lines[-1][key] is not None
    assert lines[-1]["optimizer_steps"] == result.optimizer_steps == 4 * math.ceil(992 * 2 / 128)
    best_line = min(lines, key=lambda r: r["val_mse"])
    assert result.best_epoch == best_line["epoch"] and result.best_val_mse == best_line["val_mse"]
    assert result.stop_reason == "max_epochs" and result.reload_check["ok"]
    assert result.learned == (result.best_val_ratio < 1 - cfg_tolerance())
    assert result.learned_margin == pytest.approx(1 - result.best_val_ratio)
    summary = json.loads((tmp_path / "train_summary.json").read_text())
    assert summary["learned"] == result.learned and summary["stop_reason"] == "max_epochs"
    model, info = load_best(tmp_path / "checkpoints" / "best.pt")
    assert info["model_name"] == "_test_trainer_net" and info["epoch"] == result.best_epoch
    assert info["dataset_id"] == splits["train"].dataset_id
    assert info["normalization"]["estimated_on"] == "train" and not model.training
    check, metrics = verify_reload(model, info, splits["val"])
    assert check["ok"] and metrics["split"] == "val"
    with pytest.raises(ValueError, match="validation split only"):
        verify_reload(model, info, splits["test"])
    last = load_checkpoint(tmp_path / "checkpoints" / "last.pt")
    assert {"optimizer_state", "generator_state", "rng_state", "early_stopping"} <= set(last)
    with pytest.raises(FileExistsError):
        Trainer(_model(), splits["train"], splits["val"], _cfg(), tmp_path)


def test_resume_is_exact(splits, tmp_path, monkeypatch):
    cfg = _cfg(max_epochs=4)
    full = Trainer(_model(), splits["train"], splits["val"], cfg, tmp_path / "full")
    full.fit()

    original = TrainerClass._validate
    calls = {"n": 0}

    def crash_on_third(self):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        return original(self)

    monkeypatch.setattr(TrainerClass, "_validate", crash_on_third)
    with pytest.raises(KeyboardInterrupt):
        Trainer(_model(), splits["train"], splits["val"], cfg, tmp_path / "split").fit()
    monkeypatch.setattr(TrainerClass, "_validate", original)
    torch.manual_seed(123)  # global RNG noise must not matter after resume
    resumed = Trainer(_model(seed=99), splits["train"], splits["val"], cfg, tmp_path / "split",
                      resume=True)  # fmt: skip
    assert resumed.epoch == 2
    resumed.fit()
    for a, b in zip(
        full.model.state_dict().values(), resumed.model.state_dict().values(), strict=True
    ):
        assert torch.equal(a, b)

    def strip(path):
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        return [
            {k: v for k, v in r.items() if k not in ("epoch_time_s", "elapsed_s")} for r in rows
        ]

    assert strip(tmp_path / "full" / "train_log.jsonl") == strip(
        tmp_path / "split" / "train_log.jsonl"
    )
    with pytest.raises(ValueError, match="training_config differs"):
        Trainer(_model(), splits["train"], splits["val"], _cfg(max_epochs=5), tmp_path / "split",
                resume=True)  # fmt: skip


def test_time_limit_and_early_stopping(splits, tmp_path):
    result = Trainer(
        _model(), splits["train"], splits["val"], _cfg(max_wall_time_s=1e-6), tmp_path / "t"
    ).fit()
    assert result.stop_reason == "time_limit" and result.time_limit_reached
    assert result.epochs_completed == 1
    frozen = _cfg(lr=1e-12, warmup_epochs=0.0, patience=2, max_epochs=20)
    result = Trainer(_model(), splits["train"], splits["val"], frozen, tmp_path / "e").fit()
    assert result.stop_reason == "early_stopping" and result.early_stopped
    assert result.epochs_completed < 20


def test_divergence_is_reported(splits, tmp_path):
    result = Trainer(_NanNet(_NanConfig()), splits["train"], splits["val"], _cfg(), tmp_path).fit()
    assert result.stop_reason == "diverged" and result.diverged and not result.learned
    assert result.best_epoch is None and result.reload_check is None


def test_learning_rate_selection_uses_validation_only(splits, tmp_path):
    cfg = _cfg(lr_candidates=(3e-2, 3e-3, 3e-5), lr_selection_epochs=2, max_epochs=10)
    with pytest.raises(ValueError, match="train and val"):
        select_learning_rate(_model, splits["train"], splits["test"], cfg, tmp_path / "x")
    selection = select_learning_rate(_model, splits["train"], splits["val"], cfg, tmp_path)
    by_lr = {c["lr"]: c for c in selection.candidates}
    assert set(by_lr) == {3e-2, 3e-3, 3e-5}
    assert selection.selected_lr == min(by_lr, key=lambda lr: by_lr[lr]["best_val_mse"])
    assert selection.config.lr == selection.selected_lr and selection.config.max_epochs == 10
    record = json.loads(selection.record_path.read_text())
    assert record["trial_epochs"] == 2 and record["schedule_epochs"] == 10
    assert len(record["candidates"]) == 3
    for lr in by_lr:
        trial = load_checkpoint(
            tmp_path / "lr_selection" / f"lr_{lr:g}" / "checkpoints" / "last.pt"
        )
        assert trial["epoch"] == 2 and trial["training_config"]["lr_schedule_epochs"] == 10
    assert np.isfinite([c["best_val_mse"] for c in selection.candidates]).all()
