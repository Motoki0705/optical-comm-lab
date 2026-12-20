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


def test_rope_rotates_only_q_and_k_by_the_relative_token_offset():
    torch.manual_seed(0)
    model = build_model(
        "transformer",
        dict(left=2, out=4, right=2, d_model=8, n_heads=2, head_dim=4, pos_encoding="rope"),
    )
    assert model.pos_encoding is None
    tokens = torch.randn(1, 1, 8).expand(-1, 8, -1)
    for layer in model.layers:
        attn = layer.attention
        q, k, v = attn.project(tokens)
        # Check the half-split convention at frequencies 1 and 10000^(-2/4).
        angles = torch.arange(8)[:, None] * torch.tensor([1.0, 0.01])
        phase = torch.polar(torch.ones_like(angles), angles)
        for projection, actual in ((attn.q_proj, q), (attn.k_proj, k)):
            original = projection(tokens).view(1, 8, 2, 4).transpose(1, 2)
            rotated = torch.complex(*original.chunk(2, dim=-1)) * phase
            torch.testing.assert_close(actual, torch.cat([rotated.real, rotated.imag], dim=-1))
        torch.testing.assert_close(v, attn.v_proj(tokens).view(1, 8, 2, 4).transpose(1, 2))
        scores = q @ k.transpose(-2, -1)
        torch.testing.assert_close(scores[..., 1:, 1:], scores[..., :-1, :-1])
        assert not torch.allclose(scores[..., 0, 0], scores[..., 0, 1])
        assert {"cos", "sin"} <= set(dict(attn.named_buffers()))
        assert not {"cos", "sin"} & set(attn.state_dict())


def test_rope_rejects_odd_head_dim():
    with pytest.raises(ValueError, match="even head_dim"):
        build_model("transformer", dict(pos_encoding="rope", head_dim=3))


@pytest.mark.parametrize(
    "name", ["masked_transformer", "nleformer", "performer", "preformer", "ltne"]
)
@pytest.mark.parametrize("option", [dict(pos_encoding="rope"), dict(ffn_activation="swiglu")])
def test_transformer_options_are_rejected_by_other_families(name, option):
    with pytest.raises(ValueError, match=next(iter(option))):
        build_model(name, option)


def test_swiglu_formula_and_counts():
    torch.manual_seed(0)
    d, f, n = 8, 13, 6
    model = build_model(
        "transformer",
        dict(
            left=2,
            out=2,
            right=2,
            d_model=d,
            n_heads=2,
            head_dim=4,
            n_layers=1,
            d_ff=f,
            ffn_activation="swiglu",
            pos_encoding="rope",
            embedding="linear",
        ),
    )
    ffn = model.layers[0].ffn
    x = torch.randn(2, n, d)
    gate = ffn.lin1(x)
    torch.testing.assert_close(ffn(x), ffn.lin2(gate * torch.sigmoid(gate) * ffn.lin3(x)))
    assert sum(p.numel() for p in ffn.parameters()) == 3 * d * f + 2 * f + d
    for linear in (ffn.lin1, ffn.lin3, ffn.lin2):
        assert torch.count_nonzero(linear.bias) == 0
    tally = model.tally()
    assert tally.breakdown["ffn"][:2] == [3 * n * d * f] * 2
    assert tally.breakdown["ffn_activation"] == [0, 0, n * f]
    assert tally.breakdown["ffn_gate"] == [n * f] * 3
    assert tally.breakdown["rope"] == [4 * n * d, 4 * n * d, 6 * n * d]
    assert "positional_encoding" not in tally.breakdown
    attention = 4 * n * d * d + 2 * n * n * (2 * 4 + 3) + 4 * n * d
    total = n * 4 * d + attention + 3 * n * d * f + n * f + 6 * n * d + 2 * d * 4
    assert tally.theoretical == tally.executed == total


def test_swiglu_rope_config_and_training_on_one_synthetic_window():
    model = _load("transformer_swiglu_rope")
    cfg = model.config
    assert (cfg.d_model, cfg.n_heads, cfg.head_dim, cfg.n_layers, cfg.d_ff) == (512, 8, 64, 6, 2048)
    assert (cfg.pos_encoding, cfg.ffn_activation) == ("rope", "swiglu")
    d, f = 512, 2048
    layer = 4 * (d + 1) * d + 3 * d * f + 2 * f + d + 4 * d
    assert model.num_parameters() == (4 * 9 + 1) * d + 6 * layer + (d + 1) * 4
    torch.manual_seed(3)
    x = torch.randn(1, 256, 4)
    target = 0.9 * x[:, 64:-64]
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
    initial = torch.nn.functional.mse_loss(model(x), target).item()
    for _ in range(3):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.mse_loss(model(x), target)
        loss.backward()
        optimizer.step()
    assert torch.nn.functional.mse_loss(model(x), target).item() < initial
