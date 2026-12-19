"""Exact vs FAVOR+ attention: memory and latency against the window length (no training).

For each ``L_in`` the common backbone is built twice with ``ContextSpec(L/4,
L/2, L/4)``: once with exact softmax attention (``transformer``) and once with
FAVOR+ (``performer``); untrained weights are enough for cost measurements.
:func:`optical_comm.evaluation.benchmark.measure` runs both with the same
number of windows per batch, so exact attention memory grows as ``L^2`` and
FAVOR+ as ``L``. Peak memory is reported on CUDA only (``None`` on CPU).

``python -m optical_comm.models.performer.analysis --device cuda --out scaling.json``
"""

from __future__ import annotations

import argparse
import gc
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from optical_comm.evaluation.benchmark import measure
from optical_comm.models.registry import build_model

DEFAULT_LENGTHS = (128, 256, 512, 1024, 2048, 4096)


def attention_scaling(
    lengths: Sequence[int] = DEFAULT_LENGTHS,
    *,
    n_features: int = 64,
    windows: int = 8,
    device: str = "cuda",
    precision: str = "fp32",
    warmup: int = 3,
    iters: int = 10,
    base: Mapping[str, Any] | None = None,
    seed: int = 0,
) -> list[dict[str, Any]]:
    """One row per (length, attention) with op counts and the benchmark record."""
    rows: list[dict[str, Any]] = []
    for length in lengths:
        if length % 4:
            raise ValueError(f"L_in={length} must be divisible by 4")
        context = {"left": length // 4, "out": length // 2, "right": length // 4}
        for attention, name, extra in (
            ("exact", "transformer", {}),
            ("favor", "performer", {"n_features": n_features}),
        ):
            torch.manual_seed(seed)
            model = build_model(name, {**dict(base or {}), **context, **extra})
            ops = model.op_count()
            bench = measure(
                model,
                device,
                precision,
                batch_positions=windows * context["out"],
                warmup=warmup,
                iters=iters,
                seed=seed,
            )
            rows.append(
                {
                    "input_length": length,
                    "attention": attention,
                    "n_features": n_features if attention == "favor" else None,
                    "windows_per_batch": windows,
                    "params": ops.params,
                    **ops.per_symbol(),
                    "peak_memory_bytes": bench["peak_memory_bytes"],
                    "latency_median_s": bench["latency_s"]["median"],
                    "benchmark": bench,
                }
            )
            del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    return rows


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--lengths", type=int, nargs="+", default=list(DEFAULT_LENGTHS))
    parser.add_argument("--n-features", type=int, default=64)
    parser.add_argument("--windows", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", default="fp32")
    parser.add_argument("--iters", type=int, default=10)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    rows = attention_scaling(
        args.lengths,
        n_features=args.n_features,
        windows=args.windows,
        device=args.device,
        precision=args.precision,
        iters=args.iters,
    )
    text = json.dumps(rows, indent=2)
    if args.out is None:
        print(text)
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
