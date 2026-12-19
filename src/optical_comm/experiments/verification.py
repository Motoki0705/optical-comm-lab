"""Independent re-check of a saved run: reload fixed parameters, re-evaluate test."""

from __future__ import annotations

import json
from typing import Any

from optical_comm.data.generation import generate_dataset, load_dataset_config
from optical_comm.data.windowing import ScalarNormalization, predict_split
from optical_comm.evaluation.evaluator import evaluate
from optical_comm.experiments.runner import apply_gain, gains_from_record, resolve_device
from optical_comm.experiments.spec import RunSpec
from optical_comm.training.checkpoint import load_best


def recheck_run(spec: RunSpec, device: str = "auto") -> dict[str, Any]:
    """Compare a fresh test evaluation of ``best.pt`` with the saved ``metrics/test.json``."""
    saved_path = spec.run_dir / "metrics" / "test.json"
    if spec.method != "learned" or not saved_path.is_file():
        return {"run": spec.name, "checked": False, "reason": "not a completed learned run"}
    device = resolve_device(device)
    saved = json.loads(saved_path.read_text())
    model, info = load_best(spec.run_dir / "checkpoints" / "best.pt", map_location=device)
    handle = generate_dataset(load_dataset_config(spec.dataset), device=device)
    test = handle.load(spec.power_dbm, "test")
    recovered = predict_split(
        model,
        test.inputs(),
        info["prediction_batch_positions"],
        normalization=ScalarNormalization.from_dict(info["normalization"]),
        device=device,
        pad_mode=info["pad_mode"],
        remainder=info["remainder"],
    )
    gains = gains_from_record(saved["gain_correction"])  # fitted on val when the run was made
    fresh = evaluate(apply_gain(recovered, gains), test, confidence=saved["confidence"])
    same_errors = fresh["ber"]["total"]["errors"] == saved["ber"]["total"]["errors"]
    return {
        "run": spec.name,
        "checked": True,
        "saved_bit_errors": saved["ber"]["total"]["errors"],
        "fresh_bit_errors": fresh["ber"]["total"]["errors"],
        "bit_errors_identical": same_errors,
        "saved_q_db": saved["q_db"],
        "fresh_q_db": fresh["q_db"],
    }
