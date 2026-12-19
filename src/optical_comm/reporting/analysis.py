"""Block- and segment-position error profile of a finished block-model run (diagnostic).

``boundary_profile(run_dir, device)`` reloads the selected weights (``best.pt``),
recovers the run's **test** split exactly as the runner did, divides by the
validation-fitted gains stored in ``metrics/test.json`` and averages the squared
error and symbol errors (both polarizations pooled):

- ``block``: by offset within the output block and by the distance to the nearest
  block edge (``0`` = first or last recovered position of a block);
- ``segment`` (models with ``segment_base``, i.e. Preformer): by position within the
  smallest segment ``L0`` and by the distance to the nearest segment boundary
  (:func:`optical_comm.models.preformer.analysis.model_error_profile`).

The weights are fixed before this runs and nothing here feeds back into selection;
the overall MSE/SER are checked against ``metrics/test.json``. Save it with::

    python -m optical_comm.reporting.analysis outputs/common_comparison/preformer__p+3.0dBm

which writes ``<run_dir>/analysis/boundary_profile.json`` (read by ``build_report``).
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from optical_comm.data.schema import RecoveredSymbols, SequenceSplit
from optical_comm.data.windowing import ScalarNormalization, predict_split
from optical_comm.experiments.runner import apply_gain, gains_from_record
from optical_comm.models.base import Equalizer
from optical_comm.models.preformer.analysis import model_error_profile, segment_error_profile
from optical_comm.training.checkpoint import load_best

PROFILE_PATH = Path("analysis") / "boundary_profile.json"
CONSISTENCY_RTOL = 1e-4

SplitLoader = Callable[[Mapping[str, Any], str], SequenceSplit]


def jsonable(value: Any) -> Any:
    """numpy arrays and scalars to lists/floats; NaN and inf to ``None``."""
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, list | tuple):
        return [jsonable(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _load_test_split(config: Mapping[str, Any], device: str) -> SequenceSplit:
    from optical_comm.data.generation import generate_dataset, load_dataset_config

    run = config["run"]
    handle = generate_dataset(load_dataset_config(run["dataset"]), device=device)
    return handle.load(float(run["power_dbm"]), "test")


def profile_recovered(
    model: Equalizer, recovered: RecoveredSymbols, split: SequenceSplit
) -> dict[str, Any]:
    """``block`` and ``segment`` profiles of symbols recovered by ``model`` (JSON-ready)."""
    spec = model.context_spec()
    out: dict[str, Any] = {"context": asdict(spec), "block": None, "segment": None}
    if spec.out > 1:
        block = segment_error_profile(
            recovered, split, segment_length=spec.out, token_offset=spec.left
        )
        out["block"] = block
        out["mse"], out["ser"], out["positions"] = block["mse"], block["ser"], block["positions"]
    else:
        out["block_note"] = "out = 1: one position per window, no block structure"
    if getattr(getattr(model, "config", None), "segment_base", None):
        segment = model_error_profile(model, recovered, split)
        out["segment"] = segment
        out["mse"], out["ser"], out["positions"] = (
            segment["mse"],
            segment["ser"],
            segment["positions"],
        )
    return jsonable(out)


def boundary_profile(
    run_dir: Path | str, device: str = "cuda", *, split_loader: SplitLoader | None = None
) -> dict[str, Any]:
    """Error profile of a complete learned run (see the module docstring); JSON-ready."""
    run_dir = Path(run_dir)
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    test_metrics = json.loads((run_dir / "metrics" / "test.json").read_text())
    model, info = load_best(run_dir / "checkpoints" / "best.pt", map_location=device)
    split = (split_loader or _load_test_split)(config, device)
    if split.dataset_id != config["dataset_id"] or split.split != "test":
        raise ValueError(f"{run_dir}: loaded {split.dataset_id}/{split.split}, expected test")
    recovered = predict_split(
        model,
        split.inputs(),
        info["prediction_batch_positions"],
        normalization=ScalarNormalization.from_dict(info["normalization"]),
        device=device,
        pad_mode=info["pad_mode"],
        remainder=info["remainder"],
    )
    gains = gains_from_record(test_metrics["gain_correction"])
    profile = profile_recovered(model, apply_gain(recovered, gains), split)
    if profile.get("mse") is None:
        profile["positions"] = int(split.eval_mask.sum())
    # per polarization symbol: test.json mse is the mean |y - x|^2 over both polarizations
    reported = test_metrics.get("mse")
    measured = profile.get("mse")
    consistent = (
        None
        if measured is None or reported is None
        else math.isclose(float(measured), float(reported), rel_tol=CONSISTENCY_RTOL)
    )
    return {
        "run_dir": str(run_dir),
        "run": config["run"]["name"],
        "track": config["run"]["track"],
        "model": info.get("model_name"),
        "dataset_id": split.dataset_id,
        "power_dbm": split.power_dbm,
        "split": "test",
        "gain_corrected": True,
        "gains": test_metrics["gain_correction"],
        "device": device,
        "consistency": {
            "profile_mse": measured,
            "test_json_mse": reported,
            "rtol": CONSISTENCY_RTOL,
            "ok": consistent,
        },
        "note": "Diagnostic of the frozen best.pt on the test split; not used for any "
        "selection. Errors per polarization symbol, both polarizations pooled.",
        **profile,
    }


def save_boundary_profile(
    run_dir: Path | str, device: str = "cuda", *, split_loader: SplitLoader | None = None
) -> Path:
    """Write ``<run_dir>/analysis/boundary_profile.json`` and return its path."""
    profile = boundary_profile(run_dir, device, split_loader=split_loader)
    path = Path(run_dir) / PROFILE_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile, indent=2) + "\n")
    return path


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run_dirs", type=Path, nargs="+")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    for run_dir in args.run_dirs:
        print(save_boundary_profile(run_dir, args.device))


if __name__ == "__main__":
    main()
