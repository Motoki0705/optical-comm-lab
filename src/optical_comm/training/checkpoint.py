"""Checkpoints: ``best.pt`` (selected weights) and ``last.pt`` (resumable state).

Both are written atomically and loaded with ``torch.load(weights_only=True)``;
they hold only tensors and plain Python containers. ``load_best`` rebuilds the
model through the registry (``build_model(name, config)``), so a checkpoint is
usable in a fresh process without the training code that produced it.
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import Any

import torch

from optical_comm.data.schema import SequenceSplit
from optical_comm.data.windowing import ScalarNormalization, predict_split
from optical_comm.evaluation.evaluator import evaluate
from optical_comm.models.base import Equalizer
from optical_comm.models.registry import build_model, model_config_class

FORMAT_VERSION = 1


def save_checkpoint(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        torch.save(payload, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_checkpoint(path: Path | str, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    return torch.load(Path(path), map_location=map_location, weights_only=True)


def model_identity(model: Equalizer) -> tuple[str, dict[str, Any]]:
    """Registry name and config dict of a registered model.

    The model must keep its config dataclass instance as an attribute (for
    example ``self.config``); exactly one such attribute is expected.
    """
    name = getattr(type(model), "registry_name", None)
    try:
        cfg_cls = model_config_class(str(name))
    except KeyError as exc:
        raise TypeError(f"{type(model).__name__} is not registered with @register_model") from exc
    configs = [v for v in vars(model).values() if isinstance(v, cfg_cls)]
    if len(configs) != 1:
        raise TypeError(
            f"{type(model).__name__} must hold exactly one {cfg_cls.__name__} attribute "
            f"(found {len(configs)}) so the checkpoint can rebuild it"
        )
    return str(name), dataclasses.asdict(configs[0])


def state_on_cpu(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().to("cpu", copy=True) for k, v in module.state_dict().items()}


def load_best(
    path: Path | str, map_location: str | torch.device = "cpu"
) -> tuple[Equalizer, dict[str, Any]]:
    """Rebuild the selected model from ``best.pt``; return it in eval mode with its info."""
    payload = load_checkpoint(path, map_location)
    if payload.get("kind") != "best" or payload.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"{path} is not a best checkpoint of format {FORMAT_VERSION}")
    model = build_model(payload["model_name"], payload["model_config"])
    model.load_state_dict(payload["model_state"], strict=True)
    if dataclasses.asdict(model.context_spec()) != payload["context"]:
        raise ValueError(f"{path}: rebuilt model has a different ContextSpec")
    info = {k: v for k, v in payload.items() if k != "model_state"}
    return model.to(map_location).eval(), info


def verify_reload(
    model: Equalizer,
    info: dict[str, Any],
    val_split: SequenceSplit,
    *,
    device: str | torch.device | None = None,
    rtol: float = 1e-4,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Re-evaluate validation with reloaded weights; return ``(check, val_metrics)``.

    ``check["ok"]`` is true when the validation MSE matches the value logged at
    the selected epoch within ``rtol``.
    """
    if val_split.split != "val":
        raise ValueError("the reload check uses the validation split only")
    if val_split.dataset_id != info["dataset_id"] or val_split.power_dbm != info["power_dbm"]:
        raise ValueError("validation split does not match the checkpoint's dataset_id/power")
    recovered = predict_split(
        model,
        val_split.inputs(),
        info["prediction_batch_positions"],
        normalization=ScalarNormalization.from_dict(info["normalization"]),
        device=device,
        pad_mode=info["pad_mode"],
        remainder=info["remainder"],
    )
    metrics = evaluate(recovered, val_split, confidence=info["confidence"])
    logged = float(info["val_metrics"]["mse"])
    difference = abs(metrics["mse"] - logged) / logged
    check = {
        "logged_val_mse": logged,
        "reloaded_val_mse": metrics["mse"],
        "relative_difference": difference,
        "rtol": rtol,
        "ok": difference <= rtol,
    }
    return check, metrics
