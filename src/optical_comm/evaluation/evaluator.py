"""Common evaluator: identical positions, decisions and metrics for every method.

``evaluate(recovered, split)`` hard-decides the recovered symbols with the
shared Gray square-QAM helpers (minimum distance, no label-based scaling) and
reports BER/Q with exact intervals, SER, EVM, SNR, GMI, the per-frame BER spread
and the MSE against the zero-compensation MSE of ``rx``. Formulas are listed in
``docs/evaluation/README.md``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from optical_comm.data.schema import RecoveredSymbols, SequenceSplit
from optical_comm.data.storage import load_config_mapping
from optical_comm.evaluation.metrics import (
    ber_report,
    evm_rms_percent,
    gmi_bitwise,
    mse,
    snr_db,
)
from optical_comm.simulation.transmitter.modulation import (
    constellation,
    labels_to_bits,
    symbols_to_bits,
)

POLARIZATIONS = ("X", "Y")
CI_CAVEAT = (
    "Clopper-Pearson treats bits as independent; correlated errors (bits of one symbol, "
    "channel memory) make the true uncertainty larger. See per_frame for the spread."
)


@dataclass(frozen=True)
class EvaluationConfig:
    """Evaluation settings shared by every run (``configs/evaluation/*.yaml``)."""

    confidence: float = 0.95
    predict_batch_positions: int = 4096
    benchmark_device: str = "cuda"
    benchmark_precision: str = "fp32"
    benchmark_batch_positions: int = 4096
    benchmark_warmup: int = 20
    benchmark_iters: int = 100


def load_evaluation_config(path_or_name: str | Path = "default") -> EvaluationConfig:
    values, _ = load_config_mapping(path_or_name, "evaluation")
    unknown = set(values) - {f.name for f in dataclasses.fields(EvaluationConfig)}
    if unknown:
        raise ValueError(f"unknown evaluation config keys: {sorted(unknown)}")
    return EvaluationConfig(**values)


def check_alignment(recovered: RecoveredSymbols, split: SequenceSplit) -> None:
    """Raise ``ValueError`` unless ``recovered`` covers exactly this split's eval positions."""
    for key in ("dataset_id", "split"):
        if recovered.meta[key] != split.meta[key]:
            raise ValueError(
                f"{key} mismatch: recovered {recovered.meta[key]!r} vs split {split.meta[key]!r}"
            )
    if float(recovered.meta["power_dbm"]) != split.power_dbm:
        raise ValueError(f"power mismatch: {recovered.meta['power_dbm']} vs {split.power_dbm}")
    if recovered.symbols.shape != split.rx.shape:
        raise ValueError(f"shape mismatch: {recovered.symbols.shape} vs {split.rx.shape}")
    if not np.array_equal(recovered.coverage, split.eval_mask):
        missing = int(np.sum(split.eval_mask & ~recovered.coverage))
        extra = int(np.sum(recovered.coverage & ~split.eval_mask))
        raise ValueError(f"coverage differs from eval_mask: {missing} missing, {extra} extra")


def _at_eval(array: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """``[R, 2, N, ...]`` -> ``[K, 2, ...]`` at the eval positions (row-major order)."""
    return np.moveaxis(array, 1, 2)[mask]


def _spread(values: np.ndarray) -> dict[str, Any]:
    return {
        "values": [float(v) for v in values],
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if values.size > 1 else None,
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def evaluate(
    recovered: RecoveredSymbols, split: SequenceSplit, *, confidence: float = 0.95
) -> dict[str, Any]:
    """Metrics of ``recovered`` against the labels of ``split`` (JSON-ready dict)."""
    check_alignment(recovered, split)
    mask = split.eval_mask
    y = _at_eval(recovered.symbols, mask).astype(np.complex128)
    if not np.all(np.isfinite(y)):
        raise ValueError(f"{int(np.sum(~np.isfinite(y)))} recovered eval symbols are not finite")
    x = _at_eval(split.tx, mask).astype(np.complex128)
    rx = _at_eval(split.rx, mask)
    bits = _at_eval(split.tx_bits, mask)
    order = split.modulation_order
    decided = symbols_to_bits(y, order)
    bit_errors = decided != bits
    symbol_errors = bit_errors.any(axis=-1)
    m = bits.shape[-1]
    points = constellation(order)
    point_bits = labels_to_bits(np.arange(order), order)

    per_pol_ber: dict[str, Any] = {}
    snr: dict[str, Any] = {}
    gmi: dict[str, Any] = {}
    ser: dict[str, Any] = {}
    for p, name in enumerate(POLARIZATIONS):
        per_pol_ber[name] = ber_report(bit_errors[:, p].sum(), bit_errors[:, p].size, confidence)
        snr[name] = snr_db(y[:, p], x[:, p])
        sigma2 = mse(y[:, p], x[:, p])
        gmi[name] = gmi_bitwise(y[:, p], bits[:, p], points, point_bits, sigma2)
        ser[name] = float(symbol_errors[:, p].mean())

    row_of = np.nonzero(mask)[0]
    row_frame = np.asarray(split.meta.get("row_frame", np.arange(mask.shape[0])))
    frame_of = row_frame[row_of]
    frames = np.unique(frame_of)
    frame_errors = np.bincount(frame_of, weights=bit_errors.sum(axis=(1, 2)))[frames]
    frame_bits = np.bincount(frame_of)[frames] * 2 * m

    model_mse = mse(y, x)
    zero_mse = mse(rx, x)
    total = ber_report(bit_errors.sum(), bit_errors.size, confidence)
    return {
        "dataset_id": split.dataset_id,
        "split": split.split,
        "power_dbm": split.power_dbm,
        "method": recovered.meta["method"],
        "modulation_order": order,
        "bits_per_symbol": m,
        "n_positions": int(y.shape[0]),
        "n_symbols": int(y.size),
        "ber": {"total": total, **per_pol_ber},
        "q_db": total["q_db"],
        "q_is_lower_bound": total["q_is_lower_bound"],
        "ser": {"total": float(symbol_errors.mean()), **ser},
        "symbol_errors": int(symbol_errors.sum()),
        "evm_rms_percent": evm_rms_percent(y, x),
        "snr_db": {"total": snr_db(y, x), **snr},
        "gmi_bits_per_symbol": {"total": float(np.mean(list(gmi.values()))), **gmi},
        "ngmi": float(np.mean(list(gmi.values())) / m),
        "mse": model_mse,
        "zero_comp_mse": zero_mse,
        "mse_ratio": model_mse / zero_mse if zero_mse > 0 else None,
        "per_frame": {
            "frames": [int(f) for f in frames],
            "errors": [int(e) for e in frame_errors],
            "bits": [int(b) for b in frame_bits],
            "ber": _spread(frame_errors / frame_bits),
        },
        "confidence": confidence,
        "ci_method": "clopper_pearson",
        "ci_caveat": CI_CAVEAT,
    }


def metric_summary(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """Compact scalar subset used in training logs."""
    return {
        "mse": metrics["mse"],
        "zero_comp_mse": metrics["zero_comp_mse"],
        "mse_ratio": metrics["mse_ratio"],
        "ber": metrics["ber"]["total"]["ber"],
        "bit_errors": metrics["ber"]["total"]["errors"],
        "q_db": metrics["q_db"],
        "q_is_lower_bound": metrics["q_is_lower_bound"],
        "gmi": metrics["gmi_bits_per_symbol"]["total"],
    }
