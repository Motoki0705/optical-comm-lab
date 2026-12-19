"""Synthetic experiment files and outputs tree for the reporting tests (no training)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from optical_comm.evaluation.metrics import ber_report
from optical_comm.experiments.spec import load_model_file

BITS = 2_031_616
COMMON_DATA = "sc_dp16qam_32gbd_20x80km"
COMMON_ID = "sc_dp16qam_32gbd_20x80km-synthetic00"
PAPER_DATA = "hamgini_16qam_32gbd_40x80km_pre50"
PAPER_ID = "hamgini_16qam_32gbd_40x80km_pre50-synthetic11"

EXPERIMENTS: dict[str, dict[str, Any]] = {
    "common_comparison/baselines.yaml": {
        "track": "common_comparison",
        "defaults": {"dataset": COMMON_DATA},
        "powers": [0.0, 3.0, 6.0],
        "runs": [
            {"name": "dsp_only", "method": "dsp_only"},
            {"name": "linear", "method": "linear", "method_options": {"taps": 31}},
            {
                "name": "dbp_ideal",
                "method": "dbp",
                "method_options": {"steps_per_span": 32, "label": "dbp_32stps_ideal"},
            },
            {
                "name": "dbp_1step_filtered",
                "method": "dbp",
                "method_options": {
                    "steps_per_span": 1,
                    "label": "dbp_1stps_filtered",
                    "bandwidth_grid_ghz": [4.0, 8.0],
                    "xi_grid": [0.5, 1.0],
                },
            },
        ],
    },
    "common_comparison/learned.yaml": {
        "track": "common_comparison",
        "defaults": {"dataset": COMMON_DATA},
        "powers": [0.0, 3.0, 6.0],
        "runs": [
            {"name": "mlp", "method": "learned", "model_config": "mlp", "papers": [2]},
            {
                "name": "bilstm",
                "method": "learned",
                "model_config": "bilstm",
                "training_overrides": {"micro_batch_positions": 1024},
            },
            {"name": "transformer", "method": "learned", "model_config": "transformer"},
            {"name": "performer", "method": "learned", "model_config": "performer"},
            {"name": "preformer", "method": "learned", "model_config": "preformer"},
            {"name": "ltne_sc_derived", "method": "learned", "model_config": "ltne"},
        ],
    },
    "ablation/ablations.yaml": {
        "track": "ablation",
        "defaults": {"dataset": COMMON_DATA},
        "powers": [3.0],
        "runs": [
            {"name": "performer_l128", "method": "learned", "model_config": "performer_l128"},
            {"name": "transformer_l128", "method": "learned", "model_config": "transformer_l128"},
            {"name": "mlp_seed1", "method": "learned", "model_config": "mlp", "seed": 1},
        ],
    },
    "paper_reproduction/p5.yaml": {
        "track": "paper_reproduction",
        "defaults": {"dataset": PAPER_DATA},
        "powers": [2.0],
        "runs": [
            {"name": "p5_dsp_only", "method": "dsp_only", "papers": [5]},
            {
                "name": "p5_masked_transformer_t6",
                "method": "learned",
                "model_config": "masked_transformer_hamgini_t6",
                "papers": [5],
                "changes_from_paper": ["3 encoder layers"],
            },
            {
                "name": "p5_transformer_t6_nomask",
                "method": "learned",
                "model_config": "masked_transformer_hamgini_t6_nomask",
                "papers": [5],
            },
        ],
    },
}


def _metrics(
    errors: int, power: float, dataset_id: str, method: str, snr: float, gmi: float
) -> dict[str, Any]:
    total = ber_report(errors, BITS)
    half = errors // 2
    frames = [errors // 4 + (1 if i < errors % 4 else 0) for i in range(4)]
    values = [e / (BITS / 4) for e in frames]
    return {
        "dataset_id": dataset_id,
        "split": "test",
        "power_dbm": power,
        "method": method,
        "modulation_order": 16,
        "bits_per_symbol": 4,
        "n_positions": BITS // 8,
        "n_symbols": BITS // 4,
        "ber": {
            "total": total,
            "X": ber_report(half, BITS // 2),
            "Y": ber_report(errors - half, BITS // 2),
        },
        "q_db": total["q_db"],
        "q_is_lower_bound": total["q_is_lower_bound"],
        "ser": {"total": errors / BITS * 3.9},
        "symbol_errors": errors,
        "evm_rms_percent": 17.0,
        "snr_db": {"total": snr, "X": snr, "Y": snr},
        "gmi_bits_per_symbol": {"total": gmi, "X": gmi, "Y": gmi},
        "ngmi": gmi / 4,
        "mse": 10 ** (-snr / 10),
        "zero_comp_mse": 0.03,
        "mse_ratio": 10 ** (-snr / 10) / 0.03,
        "per_frame": {
            "frames": [0, 1, 2, 3],
            "errors": frames,
            "bits": [BITS // 4] * 4,
            "ber": {"values": values, "min": min(values), "max": max(values)},
        },
        "confidence": 0.95,
        "gain_correction": {
            "fitted_on": "val",
            "X": {"re": 0.98, "im": 0.01, "abs": 0.98005},
            "Y": {"re": 0.97, "im": -0.01, "abs": 0.97005},
        },
    }


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def write_run(
    root: Path,
    track: str,
    name: str,
    method: str,
    power: float,
    *,
    errors: int,
    snr: float = 15.0,
    gmi: float = 3.8,
    status: str = "complete",
    dataset_id: str = COMMON_ID,
    dataset: str = COMMON_DATA,
    model_config: str | None = None,
    complexity: dict[str, Any] | None = None,
    learned: bool = True,
    ratios: tuple[float, ...] = (0.99, 0.95, 0.93, 0.94),
    stop_reason: str = "early_stopping",
    seed: int = 0,
    micro_batch: int | None = None,
    raw_shift: float = -0.05,
    val_shift: float = 0.01,
) -> Path:
    """One synthetic run. Raw Q = corrected Q + ``raw_shift``; val Q = test Q + ``val_shift``."""
    run_dir = root / track / f"{name}__p{power:+.1f}dBm"
    run_dir.mkdir(parents=True, exist_ok=True)
    if status != "complete":
        record = {"status": status, "started": "2026-12-19T00:00:00+00:00"}
        if status == "failed":
            record["error"] = "RuntimeError: synthetic failure"
        _write_json(run_dir / "run_status.json", record)
        return run_dir
    config: dict[str, Any] = {
        "dataset_id": dataset_id,
        "dataset_config": {"name": dataset, "frames": {"train": 8, "val": 2, "test": 4}},
    }
    if method == "learned":
        model_file = load_model_file(str(model_config))
        config.update(
            {
                "model": model_file["model"],
                "model_config": model_file["config"],
                "training_config": {
                    "optimizer": "adam",
                    "loss": "mse",
                    "batch_positions": 4096,
                    "micro_batch_positions": micro_batch,
                    "lr_candidates": [3e-3, 1e-3, 3e-4],
                    "lr_selection_epochs": 5,
                    "max_epochs": 100,
                    "patience": 15,
                    "max_wall_time_s": 1800.0,
                    "seed": seed,
                    "grad_clip": 1.0,
                },
                "selected_lr": 1e-3,
                "reload_check": {"ok": True},
            }
        )
        best = int(np.argmin(ratios)) + 1
        summary = {
            "stop_reason": stop_reason,
            "epochs_completed": len(ratios),
            "optimizer_steps": 124 * len(ratios),
            "best_epoch": best,
            "best_val_ratio": min(ratios),
            "learned": learned,
            "learned_margin": 1 - min(ratios),
            "learned_tolerance": 1e-3,
            "wall_time_s": 42.0,
            "reload_check": {"ok": True},
        }
        _write_json(run_dir / "train_summary.json", summary)
        log = [
            {"epoch": i + 1, "val_mse_ratio": r, "train_positions": 507904}
            for i, r in enumerate(ratios)
        ]
        (run_dir / "train_log.jsonl").write_text("".join(json.dumps(e) + "\n" for e in log))
        _write_json(
            run_dir / "lr_selection.json",
            {
                "selection": "minimum validation MSE within the trial epochs",
                "trial_epochs": 5,
                "selected_lr": 1e-3,
                "candidates": [
                    {"lr": 3e-3, "best_val_ratio": 0.97},
                    {"lr": 1e-3, "best_val_ratio": 0.96},
                    {"lr": 3e-4, "best_val_ratio": 0.98},
                ],
            },
        )
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    test = _metrics(errors, power, dataset_id, method, snr, gmi)
    val = {**test, "split": "val", "q_db": (test["q_db"] or 0) + val_shift}
    raw = {**test, "q_db": (test["q_db"] or 0) + raw_shift, "gain_correction": None}
    val_raw = {**raw, "split": "val", "q_db": (val["q_db"] or 0) + raw_shift}
    _write_json(run_dir / "metrics" / "test.json", test)
    _write_json(run_dir / "metrics" / "val.json", val)
    _write_json(run_dir / "metrics" / "test_raw.json", raw)
    _write_json(run_dir / "metrics" / "val_raw.json", val_raw)
    _write_json(run_dir / "complexity.json", complexity or {"method": method, "params": 0})
    _write_json(
        run_dir / "provenance.json",
        {"seed": seed, "git_commit": "abc123", "git_dirty_paths": [], "wall_time_s": 60.0},
    )
    rng = np.random.default_rng(0)
    points = np.array([a + 1j * b for a in (-3, -1, 1, 3) for b in (-3, -1, 1, 3)]) / np.sqrt(10)
    tx = points[rng.integers(0, 16, size=(2, 256))]
    noise = 0.05 * (rng.standard_normal((2, 256)) + 1j * rng.standard_normal((2, 256)))
    np.savez_compressed(
        run_dir / "predictions_sample.npz",
        positions=np.arange(256),
        rx=(tx + 2 * noise).astype(np.complex64),
        recovered=(0.98 * tx + noise).astype(np.complex64),
        tx=tx.astype(np.complex64),
    )
    _write_json(
        run_dir / "run_status.json",
        {"status": "complete", "test_q_db": test["q_db"], "test_ber": test["ber"]["total"]["ber"]},
    )
    return run_dir


def learned_complexity(rmps_per_pol: float, params: int = 50_000, left: int = 64) -> dict:
    return {
        "method": "model",
        "context": {"left": left, "out": 128, "right": left},
        "rmps_theoretical": 2 * rmps_per_pol,
        "rmps_executed": 3 * rmps_per_pol,
        "rmps_theoretical_per_pol_symbol": rmps_per_pol,
        "rmps_executed_per_pol_symbol": 1.5 * rmps_per_pol,
        "flops_per_symbol": 4 * rmps_per_pol,
        "params": params,
        "lookahead_positions": left,
        "benchmark": {
            "device": "cuda",
            "device_name": "Synthetic GPU",
            "precision": "fp32",
            "batch_positions": 4096,
            "latency_s": {"median": 1e-3},
            "throughput_symbols_per_s": 8.0e6,
            "peak_memory_bytes": 5e7,
        },
    }


@pytest.fixture(scope="module")
def tree(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """Experiment files plus an outputs tree with every status and a zero-error run."""
    tmp_path = tmp_path_factory.mktemp("reporting")
    files = []
    for rel, content in EXPERIMENTS.items():
        path = tmp_path / "configs" / "experiment" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(content, sort_keys=False))
        files.append(path)
    root = tmp_path / "outputs"
    cc, ab, pr = "common_comparison", "ablation", "paper_reproduction"
    dsp_errors = {0.0: 2000, 3.0: 12000, 6.0: 80000}
    for p, e in dsp_errors.items():
        write_run(
            root,
            cc,
            "dsp_only",
            "dsp_only",
            p,
            errors=e,
            snr=17.0 - p,
            complexity={"method": "dsp_only", "rmps_theoretical": 0.0, "params": 0},
        )
        write_run(
            root,
            cc,
            "linear",
            "linear",
            p,
            errors=e - 10,
            snr=17.1 - p,
            complexity={
                "method": "linear_mimo_fir",
                "rmps_theoretical": 496.0,
                "rmps_theoretical_per_pol_symbol": 248.0,
                "params": 248,
            },
        )
    old_dbp = {"method": "dbp_32stps_ideal", "rmps_theoretical": 235520.0, "params": 0}
    write_run(root, cc, "dbp_ideal", "dbp", 0.0, errors=300, snr=20.0, complexity=old_dbp)
    write_run(root, cc, "dbp_ideal", "dbp", 3.0, errors=0, snr=22.0, complexity=old_dbp)
    write_run(root, cc, "dbp_ideal", "dbp", 6.0, errors=0, snr=24.0, complexity=old_dbp)
    new_dbp = {
        "method": "dbp_1stps_filtered",
        "rmps_theoretical": 3680.0,
        "rmps_theoretical_per_pol_symbol": 3680.0,
        "rmps_unit": "per polarization symbol",
        "params": 0,
    }
    write_run(root, cc, "dbp_1step_filtered", "dbp", 0.0, errors=500, snr=19.5, complexity=new_dbp)
    write_run(root, cc, "dbp_1step_filtered", "dbp", 3.0, errors=0, status="failed")
    # mlp +6 dBm: corrected Q below DSP only (more errors) but the gain correction costs
    # 0.15 dB less than for DSP only -> raw delta Q > 0 > corrected delta Q (sign flip), and
    # its validation Q is 0.3 dB above test (validation delta Q differs from test).
    for p, e in {0.0: 1900, 3.0: 11000, 6.0: 81000}.items():
        write_run(
            root,
            cc,
            "mlp",
            "learned",
            p,
            errors=e,
            snr=17.1 - p,
            model_config="mlp",
            complexity=learned_complexity(136156.0, 273091),
            learned=p != 6.0,
            ratios=(0.99, 0.95, 0.96) if p != 6.0 else (1.01, 1.0, 1.002),
            raw_shift=0.10 if p == 6.0 else -0.05,
            val_shift=0.31 if p == 6.0 else 0.01,
        )
    write_run(root, cc, "transformer", "learned", 0.0, errors=0, status="running")
    write_run(
        root,
        cc,
        "transformer",
        "learned",
        3.0,
        errors=0,
        snr=23.0,
        model_config="transformer",
        complexity=learned_complexity(2.0e5, 70000),
        stop_reason="time_limit",
    )
    write_run(
        root,
        cc,
        "performer",
        "learned",
        3.0,
        errors=1500,
        snr=19.0,
        model_config="performer",
        complexity=learned_complexity(1.0e5, 69000),
    )
    pre = write_run(
        root,
        cc,
        "preformer",
        "learned",
        3.0,
        errors=6000,
        snr=17.0,
        model_config="preformer",
        complexity=learned_complexity(9.0e4, 69000),
    )
    _write_json(
        pre / "analysis" / "boundary_profile.json",
        {
            "block": {
                "mse": 0.02,
                "by_block_offset": {"index": [0, 1, 2, 3], "mse": [0.03, 0.02, 0.02, 0.03]},
                "by_boundary_distance": {"index": [0, 1], "mse": [0.03, 0.02]},
            },
            "segment": {
                "mse": 0.02,
                "by_boundary_distance": {"index": [0, 1], "mse": [0.024, 0.016]},
            },
        },
    )
    write_run(
        root,
        cc,
        "ltne_sc_derived",
        "learned",
        3.0,
        errors=10000,
        snr=16.0,
        model_config="ltne",
        complexity=learned_complexity(3.0e4, 80000, left=14),
    )
    write_run(
        root,
        ab,
        "performer_l128",
        "learned",
        3.0,
        errors=2500,
        snr=18.5,
        model_config="performer_l128",
        complexity=learned_complexity(9.5e4, 68000),
    )
    write_run(
        root,
        ab,
        "mlp_seed1",
        "learned",
        3.0,
        errors=11300,
        snr=14.1,
        model_config="mlp",
        complexity=learned_complexity(136156.0, 273091),
        seed=1,
    )
    write_run(
        root,
        pr,
        "p5_dsp_only",
        "dsp_only",
        2.0,
        errors=40000,
        snr=13.0,
        dataset=PAPER_DATA,
        dataset_id=PAPER_ID,
    )
    write_run(
        root,
        pr,
        "p5_masked_transformer_t6",
        "learned",
        2.0,
        errors=9000,
        snr=15.0,
        dataset=PAPER_DATA,
        dataset_id=PAPER_ID,
        model_config="masked_transformer_hamgini_t6",
        complexity=learned_complexity(305300.0, 79990, left=96),
    )
    # a stray directory no experiment file declares (kept, flagged)
    stray = root / cc / "old_method__p+3.0dBm"
    _write_json(stray / "run_status.json", {"status": "complete"})
    return {"root": root, "files": files, "tmp": tmp_path}
