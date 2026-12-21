"""Measured inference speed and memory of an equalizer.

Protocol: the model is in ``eval`` mode under ``torch.inference_mode``; one batch
holds ``batch_positions`` recovered positions (``batch_positions / out``
windows) of random inputs already resident on the device, so host transfers and
window gathering are excluded. After ``warmup`` untimed batches, ``iters``
batches are timed individually with ``time.perf_counter`` around a device
synchronisation. Peak memory is ``torch.cuda.max_memory_allocated`` after a reset
before the timed loop (CUDA only).
"""

from __future__ import annotations

import contextlib
import platform
import statistics
import time
from typing import Any

import torch

from optical_comm.data.windowing import method_name
from optical_comm.models.base import Equalizer

_DEFAULT_BATCH_POSITIONS = 4096
_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16}

PROTOCOL = (
    "eval mode, torch.inference_mode, random device-resident inputs, per-batch perf_counter "
    "around device synchronisation; host transfer and window gathering excluded"
)


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return platform.processor() or platform.machine()


def measure(
    model: Equalizer,
    device: torch.device | str,
    precision: str = "fp32",
    batch_positions: int = _DEFAULT_BATCH_POSITIONS,
    warmup: int = 20,
    iters: int = 100,
    seed: int = 0,
) -> dict[str, Any]:
    """Latency per batch, throughput and peak memory, with the measurement setting.

    A target of 4096 positions, whether default or explicitly supplied, rounds
    up to whole windows (e.g. 21 × 196 for OFDM). All other values must be
    exact multiples of the output length. The recorded batch size and
    throughput use the actual number of positions.
    """
    device = torch.device(device)
    if precision not in ("fp32", *_DTYPES):
        raise ValueError(f"precision must be fp32, bf16 or fp16, got {precision!r}")
    if precision == "fp16" and device.type != "cuda":
        raise ValueError("fp16 autocast is measured on CUDA only")
    if iters < 1 or warmup < 0:
        raise ValueError("need iters >= 1 and warmup >= 0")
    spec = model.context_spec()
    if remainder := batch_positions % spec.out:
        if batch_positions != _DEFAULT_BATCH_POSITIONS:
            raise ValueError(
                f"batch_positions={batch_positions} must be a multiple of out={spec.out}"
            )
        batch_positions += spec.out - remainder
    windows = batch_positions // spec.out
    generator = torch.Generator().manual_seed(seed)
    x = torch.randn(windows, spec.length, 4, generator=generator).to(device)
    was_training = model.training
    model.to(device).eval()
    autocast = (
        torch.autocast(device.type, dtype=_DTYPES[precision])
        if precision in _DTYPES
        else contextlib.nullcontext()
    )
    latencies: list[float] = []
    peak: int | None = None
    try:
        with torch.inference_mode(), autocast:
            for _ in range(warmup):
                model(x)
            _synchronize(device)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            for _ in range(iters):
                start = time.perf_counter()
                model(x)
                _synchronize(device)
                latencies.append(time.perf_counter() - start)
            if device.type == "cuda":
                peak = int(torch.cuda.max_memory_allocated(device))
    finally:
        model.train(was_training)
    median = statistics.median(latencies)
    return {
        "method": method_name(model),
        "device": str(device),
        "device_name": _device_name(device),
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if device.type == "cuda" else None,
        "cpu_threads": torch.get_num_threads(),
        "precision": precision,
        "batch_positions": batch_positions,
        "windows_per_batch": windows,
        "input_length": spec.length,
        "warmup": warmup,
        "iters": iters,
        "latency_s": {
            "median": median,
            "mean": statistics.fmean(latencies),
            "min": min(latencies),
            "max": max(latencies),
        },
        "throughput_positions_per_s": batch_positions / median,
        "throughput_symbols_per_s": 2 * batch_positions / median,
        "peak_memory_bytes": peak,
        "protocol": PROTOCOL,
    }
