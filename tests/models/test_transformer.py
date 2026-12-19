"""Standard Transformer: the Gautam et al. (paper 4) configuration and the OFDM baseline."""

from pathlib import Path

import pytest
import torch
import yaml

from optical_comm.models.registry import build_model

CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "model"


def _load(name):
    doc = yaml.safe_load((CONFIGS / f"{name}.yaml").read_text())
    torch.manual_seed(0)
    return build_model(doc["model"], doc["config"])


def test_gautam_configuration_shapes_and_parameters():
    model = _load("transformer_gautam").eval()
    assert model.context_spec().length == 5 and model.output_mode == "symbol"
    assert model.n_tokens == 10 and model.embedding is None
    # one layer: attention 4 (32*32 + 32), FFN 32*1024 + 1024 + 1024*32 + 32, 2 LayerNorms,
    # flatten head 320 -> 2
    assert model.num_parameters() == 4 * (32 * 32 + 32) + (2 * 32 * 1024 + 1024 + 32) + 128 + 642
    x = torch.randn(4, 5, 4)
    assert model(x).shape == (4, 1, 4)


def test_gautam_tokens_are_bits_of_one_polarization():
    model = _load("transformer_gautam").eval()
    x = torch.randn(2, 5, 4)
    tokens = model.tokens(x) - model.pos_encoding.table
    assert torch.allclose(tokens, tokens.round(), atol=1e-6)
    assert set(torch.unique(tokens.round()).tolist()) <= {0.0, 1.0}
    y = x.clone()
    y[..., 2:] += 1.0  # the X output must not see Y
    torch.testing.assert_close(model(x)[..., :2], model(y)[..., :2])


def test_gautam_op_count_counts_two_polarization_passes_and_no_bit_mults():
    model = _load("transformer_gautam")
    ops = model.op_count()
    assert "bit expansion" in ops.notes and "0 multiplications" in ops.notes
    one = model.tally()
    assert ops.real_mults_theoretical == 2 * one.theoretical
    n, d, h, dh = 10, 32, 8, 4
    expected = 4 * n * d * d + h * n * n * (2 * dh + 3) + 2 * n * d * 1024 + 2 * 3 * n * d + 320 * 2
    assert one.theoretical == expected
    assert ops.real_mults_theoretical == ops.real_mults_executed


@pytest.mark.parametrize("name", ["transformer", "transformer_l128", "transformer_l512"])
def test_dense_attention_cost_grows_with_the_window(name):
    model = _load(name)
    ops = model.op_count()
    n = model.n_tokens
    assert ops.notes.count("network pass") == 1
    core = model.tally().breakdown["attention_core"][0]
    assert core == 2 * 4 * n * n * (2 * 16 + 3)


def test_ofdm_baseline_attends_over_the_whole_block():
    model = _load("transformer_ofdm").eval()
    spec = model.context_spec()
    assert (spec.left, spec.out, spec.right) == (0, 196, 0)  # one OFDM symbol, K = 196
    assert model.config.tokenizer == "own_pol" and model.output_mode == "symbol"
    ltne = _load("ltne")
    assert (model.config.d_model, model.config.n_heads, model.config.d_ff) == (
        ltne.config.d_model,
        ltne.config.n_heads,
        ltne.config.d_ff,
    )
    assert model(torch.randn(2, 196, 4)).shape == (2, 196, 4)
