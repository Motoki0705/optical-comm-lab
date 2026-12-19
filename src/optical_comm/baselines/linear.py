"""Linear reference: a centred 2x2 complex MIMO FIR fitted by ridge least squares.

The filter maps the ``taps`` received positions of both polarizations around a
position to the two recovered symbols there. Coefficients have the closed form

    W = (Phi^H Phi / K + lambda I)^-1 Phi^H T / K

accumulated over the train eval positions (windows never leave their row). The
ridge ``lambda`` is chosen by minimum validation MSE only. Inference uses the
common :func:`~optical_comm.data.windowing.predict_split` on an ``InputView``.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import scipy.linalg
import torch
from torch import Tensor, nn

from optical_comm.data.schema import SequenceSplit
from optical_comm.data.windowing import (
    ScalarNormalization,
    WindowGatherer,
    check_window_bounds,
    complex_to_real,
    predict_split,
    tile_blocks,
)
from optical_comm.evaluation.metrics import mse
from optical_comm.models.base import ContextSpec, Equalizer, OpCount

METHOD = "linear_mimo_fir"


@dataclass(frozen=True)
class LinearFitConfig:
    taps: int = 31
    ridge_candidates: tuple[float, ...] = (0.0, 1e-6, 1e-4, 1e-2, 1.0)
    batch_positions: int = 65536

    def __post_init__(self) -> None:
        if self.taps < 1 or self.taps % 2 == 0:
            raise ValueError("taps must be a positive odd number (centred filter)")
        if not self.ridge_candidates or min(self.ridge_candidates) < 0:
            raise ValueError("ridge_candidates must be non-negative and non-empty")


class LinearMIMOFIR(Equalizer):
    """Fixed 2x2 complex FIR; ``weights`` is complex ``[2 * taps, 2]`` (X taps, then Y taps)."""

    output_mode = "symbol"
    registry_name = METHOD

    def __init__(self, weights: np.ndarray) -> None:
        super().__init__()
        weights = np.asarray(weights)
        if weights.ndim != 2 or weights.shape[1] != 2 or weights.shape[0] % 2:
            raise ValueError("weights must be complex [2 * taps, 2]")
        self.taps = weights.shape[0] // 2
        if self.taps % 2 == 0:
            raise ValueError("taps must be odd")
        real = torch.view_as_real(torch.from_numpy(weights.astype(np.complex64)))
        self.weight = nn.Parameter(real.clone())

    def context_spec(self) -> ContextSpec:
        half = self.taps // 2
        return ContextSpec(half, 1, half)

    def forward_raw(self, x: Tensor) -> Tensor:
        z = torch.complex(x[..., 0::2], x[..., 1::2])
        features = z.transpose(1, 2).reshape(x.shape[0], 2 * self.taps)
        y = features @ torch.view_as_complex(self.weight)
        return torch.stack([y[:, 0].real, y[:, 0].imag, y[:, 1].real, y[:, 1].imag], -1)[:, None]

    def op_count(self) -> OpCount:
        macs = 4 * self.taps  # complex multiply-accumulates per recovered position
        return OpCount(
            real_mults_theoretical=4.0 * macs,
            real_mults_executed=4.0 * macs,
            flops=8.0 * macs,
            params=8 * self.taps,
            out=1,
            notes="2 outputs x 2 inputs x taps complex MACs; complex mult = 4 real mults",
        )

    def complex_weights(self) -> np.ndarray:
        return torch.view_as_complex(self.weight.detach()).cpu().numpy().astype(np.complex128)


def _features(windows: Tensor, taps: int) -> np.ndarray:
    w = windows.numpy()
    z = w[..., 0::2] + 1j * w[..., 1::2]
    return np.ascontiguousarray(np.swapaxes(z, 1, 2).reshape(w.shape[0], 2 * taps))


def _normal_equations(
    split: SequenceSplit, spec: ContextSpec, norm: ScalarNormalization, batch: int
) -> tuple[np.ndarray, np.ndarray, int]:
    layout = tile_blocks(split.eval_mask, 1)
    check_window_bounds(layout, spec, split.eval_mask.shape[1], "valid")
    scale = norm.scale
    x = torch.from_numpy(complex_to_real(split.rx).astype(np.float64) / scale)
    gather = WindowGatherer(x, spec, "valid")
    targets = np.moveaxis(split.tx, 1, 2).astype(np.complex128) / scale
    taps = spec.length
    gram = np.zeros((2 * taps, 2 * taps), dtype=np.complex128)
    cross = np.zeros((2 * taps, 2), dtype=np.complex128)
    rows, starts = torch.from_numpy(layout.rows), torch.from_numpy(layout.starts)
    for i in range(0, layout.n_blocks, batch):
        r, s = rows[i : i + batch], starts[i : i + batch]
        phi = _features(gather(r, s), taps)
        gram += phi.conj().T @ phi
        cross += phi.conj().T @ targets[r.numpy(), s.numpy()]
    return gram, cross, layout.n_blocks


def _val_mse(
    model: LinearMIMOFIR, val: SequenceSplit, norm: ScalarNormalization, batch: int
) -> float:
    recovered = predict_split(model, val.inputs(), batch, normalization=norm, device="cpu")
    mask = val.eval_mask
    return mse(np.moveaxis(recovered.symbols, 1, 2)[mask], np.moveaxis(val.tx, 1, 2)[mask])


def fit_linear_equalizer(
    train: SequenceSplit, val: SequenceSplit, cfg: LinearFitConfig | None = None
) -> tuple[LinearMIMOFIR, ScalarNormalization, dict[str, Any]]:
    """Fit on train eval positions; choose ridge by validation MSE. Never sees test."""
    cfg = cfg or LinearFitConfig()
    if train.split != "train" or val.split != "val":
        raise ValueError("fit_linear_equalizer needs the train and val splits")
    if train.dataset_id != val.dataset_id or train.power_dbm != val.power_dbm:
        raise ValueError("train and val must come from the same dataset_id and power")
    norm = ScalarNormalization.estimate(train)
    half = cfg.taps // 2
    spec = ContextSpec(half, 1, half)
    gram, cross, count = _normal_equations(train, spec, norm, cfg.batch_positions)
    mask = val.eval_mask
    val_zero = mse(np.moveaxis(val.rx, 1, 2)[mask], np.moveaxis(val.tx, 1, 2)[mask])
    records: list[dict[str, Any]] = []
    best: tuple[float, LinearMIMOFIR] | None = None
    for ridge in cfg.ridge_candidates:
        system = gram / count + ridge * np.eye(gram.shape[0])
        try:
            weights = scipy.linalg.solve(system, cross / count, assume_a="her")
        except (scipy.linalg.LinAlgError, ValueError) as exc:
            records.append({"ridge": ridge, "status": f"failed: {exc}"})
            continue
        model = LinearMIMOFIR(weights)
        val_mse = _val_mse(model, val, norm, cfg.batch_positions)
        records.append(
            {
                "ridge": ridge,
                "status": "ok",
                "val_mse": val_mse,
                "val_mse_ratio": val_mse / val_zero,
            }
        )
        if np.isfinite(val_mse) and (best is None or val_mse < best[0]):
            best = (val_mse, model)
    if best is None:
        raise RuntimeError("no ridge candidate produced a usable filter")
    selected = next(r for r in records if r.get("val_mse") == best[0])
    report = {
        "method": METHOD,
        "config": asdict(cfg),
        "selected_ridge": selected["ridge"],
        "selection": "minimum validation MSE",
        "best_val_mse": best[0],
        "val_zero_comp_mse": val_zero,
        "train_positions": count,
        "dataset_id": train.dataset_id,
        "power_dbm": train.power_dbm,
        "candidates": records,
    }
    return best[1], norm, report


def save_linear(
    path: Path | str, model: LinearMIMOFIR, normalization: ScalarNormalization, report: dict
) -> None:
    metadata = {"normalization": normalization.to_dict(), "report": report}
    np.savez(Path(path), weights=model.complex_weights(), metadata=json.dumps(metadata))


def load_linear(path: Path | str) -> tuple[LinearMIMOFIR, ScalarNormalization, dict[str, Any]]:
    with np.load(Path(path), allow_pickle=False) as data:
        weights = data["weights"]
        metadata = json.loads(str(data["metadata"]))
    model = LinearMIMOFIR(weights).eval()
    return model, ScalarNormalization.from_dict(metadata["normalization"]), metadata["report"]
