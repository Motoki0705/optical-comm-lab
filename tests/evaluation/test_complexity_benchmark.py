"""Complexity summary conventions and the speed-measurement record."""

import numpy as np
import pytest
import torch

from optical_comm.baselines.linear import LinearMIMOFIR
from optical_comm.evaluation.benchmark import measure
from optical_comm.evaluation.complexity import summarize
from optical_comm.experiments.spec import load_model_file
from optical_comm.models.base import ContextSpec, Equalizer, OpCount
from optical_comm.models.registry import build_model


def _fir(taps=7):
    rng = np.random.default_rng(0)
    return LinearMIMOFIR(
        rng.standard_normal((2 * taps, 2)) + 1j * rng.standard_normal((2 * taps, 2))
    )


class _Block(Equalizer):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(3))

    def context_spec(self):
        return ContextSpec(2, 8, 6)

    def forward_raw(self, x):
        return x[:, 2:10] * self.w[0]

    def op_count(self):
        return OpCount(80.0, 160.0, 320.0, 3, 8, notes="toy")


def test_summary_of_linear_fir_follows_rmps_convention():
    taps = 7
    s = summarize(_fir(taps))
    assert s["method"] == "linear_mimo_fir"
    assert s["rmps_theoretical"] == 4 * 4 * taps  # 4*taps complex MACs, 4 real mults each
    assert s["rmps_theoretical_per_pol_symbol"] == 8 * taps
    assert s["flops_per_symbol"] == 32 * taps
    assert s["lookahead_positions"] == taps // 2 and s["input_length"] == taps
    assert s["params"] == s["params_counted"] == 8 * taps and s["params_consistent"]


def test_summary_divides_by_block_length_and_flags_param_mismatch():
    s = summarize(_Block())
    assert s["rmps_theoretical"] == 10.0 and s["rmps_executed"] == 20.0
    assert s["lookahead_positions"] == 6 and s["context"] == {"left": 2, "out": 8, "right": 6}
    assert s["params_consistent"]


def test_benchmark_record_on_cpu():
    r = measure(_Block(), "cpu", batch_positions=64, warmup=1, iters=3)
    assert r["windows_per_batch"] == 8 and r["input_length"] == 16
    assert r["throughput_positions_per_s"] > 0
    assert r["throughput_symbols_per_s"] == pytest.approx(2 * r["throughput_positions_per_s"])
    assert r["peak_memory_bytes"] is None and r["precision"] == "fp32"
    for key in ("device_name", "torch_version", "protocol", "latency_s", "iters", "warmup"):
        assert key in r
    with pytest.raises(ValueError, match="multiple of out"):
        measure(_Block(), "cpu", batch_positions=60, warmup=0, iters=1)
    with pytest.raises(ValueError, match="CUDA only"):
        measure(_Block(), "cpu", precision="fp16")


@pytest.mark.parametrize("name", ["transformer_ofdm", "performer"])
def test_benchmark_whole_ofdm_symbols(name):
    cfg = load_model_file(name)
    params = dict(cfg["config"], left=0, out=196, right=0, output_mode="symbol")
    model = build_model(cfg["model"], params)
    result = measure(model, "cpu", batch_positions=4096, warmup=0, iters=1)
    assert result["windows_per_batch"] == 21 and result["batch_positions"] == 4116
    elapsed = result["latency_s"]["median"]
    assert result["throughput_positions_per_s"] == pytest.approx(4116 / elapsed)
    assert result["throughput_symbols_per_s"] == pytest.approx(2 * 4116 / elapsed)


def test_benchmark_keeps_divisible_default_batch():
    result = measure(_Block(), "cpu", warmup=0, iters=1)
    assert result["batch_positions"] == 4096 and result["windows_per_batch"] == 512


@pytest.mark.gpu
def test_benchmark_records_cuda_peak_memory():
    r = measure(_fir(31), "cuda", precision="bf16", batch_positions=4096, warmup=2, iters=5)
    assert r["peak_memory_bytes"] > 0 and r["cuda_version"] and r["device"] == "cuda"
