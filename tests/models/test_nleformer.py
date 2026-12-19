"""NLEformer (Shi et al., paper 7): the four ablation conditions and Table 3."""

from pathlib import Path

import pytest
import torch
import yaml

from optical_comm.models.components.attention import GroupedQueryAttention, SoftmaxAttention
from optical_comm.models.components.feedforward import GatedFeedForward
from optical_comm.models.registry import build_model

CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "model"
TABLE3_PARAMS = {"transformer": 537374, "nleformer": 290590}
TABLE3_MFLOPS = {"transformer": 12.873, "nleformer": 6.975}


def _load(name):
    doc = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())
    torch.manual_seed(0)
    return build_model(doc["model"], doc["config"])


def test_four_conditions_differ_only_in_the_two_switches():
    models = {
        n: _load(n) for n in ("nleformer_standard", "nleformer_gqa", "nleformer_effn", "nleformer")
    }
    configs = {n: m.config for n, m in models.items()}
    base = {
        k: v
        for k, v in vars(configs["nleformer"]).items()
        if k not in ("use_gqa", "use_efficient_ffn")
    }
    for cfg in configs.values():
        assert {
            k: v for k, v in vars(cfg).items() if k not in ("use_gqa", "use_efficient_ffn")
        } == base
    kinds = {n: (m.attention_kind(), m.config.ffn_hidden) for n, m in models.items()}
    assert kinds == {
        "nleformer_standard": ("softmax", 256),
        "nleformer_gqa": ("gqa", 256),
        "nleformer_effn": ("softmax", 128),
        "nleformer": ("gqa", 128),
    }
    for m in models.values():
        assert all(isinstance(layer.ffn, GatedFeedForward) for layer in m.layers)


def test_gqa_and_efficient_ffn_each_reduce_parameters_and_flops():
    ops = {
        n: _load(n).op_count()
        for n in ("nleformer_standard", "nleformer_gqa", "nleformer_effn", "nleformer")
    }
    for reduced in ("nleformer_gqa", "nleformer_effn"):
        assert ops[reduced].params < ops["nleformer_standard"].params
        assert ops[reduced].flops < ops["nleformer_standard"].flops
    assert ops["nleformer"].params < min(ops["nleformer_gqa"].params, ops["nleformer_effn"].params)
    # GQA: 2 x (64 x 64 -> 64 x 32) K/V weights and biases per layer, 2 layers
    assert ops["nleformer_standard"].params - ops["nleformer_gqa"].params == 2 * 2 * (64 * 32 + 32)


def test_paper_configuration_matches_table3_structure():
    nle, tr = _load("nleformer_shi"), _load("nleformer_shi_transformer")
    assert nle.n_tokens == 24 and nle.context_spec().length == 23
    assert isinstance(nle.layers[0].attention, GroupedQueryAttention)
    assert type(tr.layers[0].attention) is SoftmaxAttention
    p_nle, p_tr = nle.num_parameters(), tr.num_parameters()
    # the parameter difference of Table 3 is reproduced exactly (gated FFN in both, no K/V bias)
    assert p_tr - p_nle == TABLE3_PARAMS["transformer"] - TABLE3_PARAMS["nleformer"] == 246784
    # absolute counts differ by the unstated stem / B_rel / bias parameters (6,700 each)
    assert TABLE3_PARAMS["nleformer"] - p_nle == TABLE3_PARAMS["transformer"] - p_tr == 6700
    for name, model in (("nleformer", nle), ("transformer", tr)):
        macs_per_pol_symbol = model.op_count().flops / 2 / 2  # FLOPs = 2 MAC; 2 passes (swap)
        assert macs_per_pol_symbol / 1e6 == pytest.approx(TABLE3_MFLOPS[name], rel=0.03)


def test_paper_configuration_runs_with_cls_output():
    model = _load("nleformer_shi").eval()
    assert model.output_mode == "symbol" and model.config.norm_first
    y = model(torch.randn(3, 23, 4))
    assert y.shape == (3, 1, 4)
    assert model.layers[0].attention.rel_table.shape == (8, 47)


@pytest.mark.parametrize(
    ("override", "match"),
    [
        (dict(ffn_activation="relu"), "GELU"),
        (dict(effn_hidden=256), "smaller"),
        (dict(n_kv_groups=4), "n_kv_groups"),
        (dict(n_kv_groups=3), "n_kv_groups"),
    ],
)
def test_config_validation(override, match):
    with pytest.raises(ValueError, match=match):
        build_model("nleformer", override)
