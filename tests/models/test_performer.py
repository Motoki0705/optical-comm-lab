"""Performer (FAVOR+, paper 8): fixed evaluation features, redraw, linear cost, scaling helper."""

from pathlib import Path

import pytest
import torch
import yaml

from optical_comm.models.performer.analysis import attention_scaling
from optical_comm.models.registry import build_model

CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "model"
SMALL = dict(left=8, out=16, right=8, d_model=16, n_heads=2, head_dim=8, n_layers=2, d_ff=32)


def _load(name):
    doc = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())
    return build_model(doc["model"], doc["config"])


def test_features_are_saved_and_fixed_in_eval():
    torch.manual_seed(0)
    model = build_model("performer", dict(SMALL, n_features=8)).eval()
    state = model.state_dict()
    assert {"layers.0.attention.projection", "layers.1.attention.calls"} <= set(state)
    x = torch.randn(2, 32, 4)
    assert torch.equal(model(x), model(x))
    torch.manual_seed(1)
    other = build_model("performer", dict(SMALL, n_features=8)).eval()
    assert not torch.equal(other(x), model(x))
    other.load_state_dict(state)
    assert torch.equal(other(x), model(x))


def test_redraw_counts_one_call_per_step_in_swap_mode():
    torch.manual_seed(0)
    model = build_model(
        "performer", dict(SMALL, n_features=8, redraw_interval=2, polarization="swap")
    ).train()
    att = model.layers[0].attention
    first = att.projection.clone()
    x = torch.randn(2, 32, 4)
    model(x)
    model(x)
    assert int(att.calls) == 2 and torch.equal(att.projection, first)
    model(x)
    assert not torch.equal(att.projection, first)


def test_attention_cost_per_position_is_constant_in_the_window_length():
    favor = [
        _load(n).tally().breakdown["attention_core"][0]
        for n in ("performer_l128", "performer", "performer_l512")
    ]
    exact = [
        _load(n).tally().breakdown["attention_core"][0]
        for n in ("transformer_l128", "transformer", "transformer_l512")
    ]
    lengths = (128, 256, 512)
    per_token = [c / n for c, n in zip(favor, lengths, strict=True)]
    assert per_token[0] == per_token[1] == per_token[2]
    assert exact[2] / exact[1] == pytest.approx(4) and exact[1] / exact[0] == pytest.approx(4)
    assert favor[1] < exact[1]  # m = 64 is cheaper than exact attention at L = 256


def test_m256_is_costlier_than_exact_attention_at_256():
    assert (
        _load("performer_m256").tally().breakdown["attention_core"][0]
        > _load("transformer").tally().breakdown["attention_core"][0]
    )


def test_scaling_helper_runs_without_training_on_cpu():
    rows = attention_scaling(
        (32, 64),
        n_features=8,
        windows=2,
        device="cpu",
        warmup=0,
        iters=1,
        base=dict(d_model=16, n_heads=2, head_dim=8, n_layers=1, d_ff=32),
    )
    assert [(r["input_length"], r["attention"]) for r in rows] == [
        (32, "exact"),
        (32, "favor"),
        (64, "exact"),
        (64, "favor"),
    ]
    assert all(r["peak_memory_bytes"] is None and r["latency_median_s"] > 0 for r in rows)
    assert rows[0]["benchmark"]["windows_per_batch"] == 2


@pytest.mark.gpu
def test_scaling_helper_reports_peak_memory_on_cuda():
    rows = attention_scaling(
        (256, 1024), n_features=64, windows=4, device="cuda", warmup=1, iters=2
    )
    peak = {(r["input_length"], r["attention"]): r["peak_memory_bytes"] for r in rows}
    assert all(v is not None and v > 0 for v in peak.values())
    exact_growth = peak[1024, "exact"] / peak[256, "exact"]
    favor_growth = peak[1024, "favor"] / peak[256, "favor"]
    assert exact_growth > favor_growth
