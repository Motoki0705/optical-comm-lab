"""Re-measure inference speed of finished runs on an otherwise idle GPU.

Runs measure their benchmark right after training, possibly while other GPU
work is active. This pass reloads the fixed parameters of every finished
learned/linear run and measures again under the GPU lock, one run at a time,
writing ``<run_dir>/analysis/benchmark_idle.json``. The run's own
``complexity.json`` is left untouched.
"""

from __future__ import annotations

import json
import subprocess
from typing import Any

import torch

from optical_comm.evaluation import benchmark
from optical_comm.evaluation.evaluator import load_evaluation_config
from optical_comm.experiments.runner import _now, _write_json, gpu_lock, resolve_device, status_of
from optical_comm.experiments.spec import RunSpec


def _gpu_snapshot() -> str | None:
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10, check=False,
        ).stdout.strip()  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return None


def rebenchmark_run(spec: RunSpec, device: str = "auto") -> dict[str, Any]:
    """Measure one finished run; return the record (also written to disk)."""
    if status_of(spec) != "complete" or spec.method not in ("learned", "linear"):
        return {"run": spec.name, "measured": False, "reason": "not a finished learned/linear run"}
    device = resolve_device(device)
    cfg = load_evaluation_config(spec.evaluation)
    if spec.method == "learned":
        from optical_comm.training.checkpoint import load_best

        model, _ = load_best(spec.run_dir / "checkpoints" / "best.pt", map_location=device)
    else:
        from optical_comm.baselines.linear import load_linear

        model, _, _ = load_linear(spec.run_dir / "linear_equalizer.npz")
    with gpu_lock():
        before = _gpu_snapshot()
        result = benchmark.measure(
            model,
            device,
            precision=cfg.benchmark_precision,
            batch_positions=cfg.benchmark_batch_positions,
            warmup=cfg.benchmark_warmup,
            iters=cfg.benchmark_iters,
        )
        after = _gpu_snapshot()
    record = {
        "run": spec.name,
        "measured": True,
        "measured_at": _now(),
        "protocol": "idle-GPU pass: one run at a time under the GPU lock, after all training",
        "gpu_before": before,
        "gpu_after": after,
        "torch": torch.__version__,
        "benchmark": result,
    }
    _write_json(spec.run_dir / "analysis" / "benchmark_idle.json", record)
    return json.loads(json.dumps(record, default=str))
