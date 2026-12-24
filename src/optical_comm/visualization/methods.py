"""Validation symbols of finished runs, rebuilt from what each run saved.

Nothing is fitted here. Weights, DBP settings and the gain correction are read
from the run directory, and the result must reproduce the validation SNR that
the run reported.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from optical_comm.baselines import dsp_only
from optical_comm.baselines.dbp import DbpConfig
from optical_comm.baselines.linear import load_linear
from optical_comm.data.schema import InputView, RecoveredSymbols, SequenceSplit
from optical_comm.data.windowing import ScalarNormalization, predict_split
from optical_comm.evaluation.evaluator import evaluate
from optical_comm.experiments.runner import _dbp_recover, apply_gain, gains_from_record
from optical_comm.simulation.channels import load_channel
from optical_comm.training.checkpoint import load_best

BATCH_DIVISOR = 4  # smaller batches than for scoring, to fit beside other jobs on the GPU
SNR_TOLERANCE_DB = 0.01  # runs were scored on a GPU; other devices round differently


def recover_learned(run_dir: Path, inputs: InputView, device: str) -> RecoveredSymbols:
    """Raw output of a finished learned run. ``inputs`` may come from any launch power."""
    model, info = load_best(run_dir / "checkpoints" / "best.pt", map_location=device)
    out = model.context_spec().out
    blocks = info["prediction_batch_positions"] // out
    return predict_split(
        model,
        inputs,
        max(1, blocks // BATCH_DIVISOR) * out,
        normalization=ScalarNormalization.from_dict(info["normalization"]),
        device=device,
        pad_mode=info["pad_mode"],
        remainder=info["remainder"],
    )


def stored_gain(run_dir: Path) -> list[complex] | None:
    """The gain correction that the run fitted at its own launch power."""
    record = json.loads((run_dir / "metrics" / "val.json").read_text()).get("gain_correction")
    return gains_from_record(record) if record else None


def _recover(
    run_dir: Path, config: dict[str, Any], val: SequenceSplit, device: str
) -> RecoveredSymbols:
    method = config["run"]["method"]
    if method == "dsp_only":
        return dsp_only.recover(val.inputs())
    if method == "dbp":
        channel = load_channel(config["dataset_config"]["channel"])
        return _dbp_recover(val, channel, DbpConfig(**config["dbp_config"]), device)
    if method == "linear":
        linear, normalization, report = load_linear(run_dir / "linear_equalizer.npz")
        batch = report["config"]["batch_positions"]
        return predict_split(
            linear.to(device), val.inputs(), batch, normalization=normalization, device=device
        )
    return recover_learned(run_dir, val.inputs(), device)


def recover_validation(
    run_dir: Path, val: SequenceSplit, device: str
) -> tuple[np.ndarray, dict[str, Any]]:
    """Gain-corrected symbols ``[R, 2, N]`` of a finished run and their metrics.

    Raises unless ``val`` is the validation split of the run's dataset and power,
    and the SNR equals the one stored in ``metrics/val.json``.
    """
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    stored = json.loads((run_dir / "metrics" / "val.json").read_text())
    expected = ("val", config["dataset_id"], float(config["run"]["power_dbm"]))
    if (val.split, val.dataset_id, val.power_dbm) != expected:
        raise ValueError(f"{run_dir.name} was not evaluated on {val.dataset_id} {val.split}")
    recovered = _recover(run_dir, config, val, device)
    if gains := stored_gain(run_dir):
        recovered = apply_gain(recovered, gains)
    metrics = evaluate(recovered, val, confidence=stored["confidence"])
    snr, reported = metrics["snr_db"]["total"], stored["snr_db"]["total"]
    if abs(snr - reported) > SNR_TOLERANCE_DB:
        raise RuntimeError(f"{run_dir}: SNR {snr:.3f} dB, but the run reported {reported:.3f} dB")
    return recovered.symbols, metrics
