"""Shared backbone: tokens, embedding geometry, heads, polarization handling, output mode."""

import struct

import pytest
import torch

from optical_comm.models.components.config import EncoderConfig
from optical_comm.models.components.embedding import TokenEmbedding, float32_bit_tokens
from optical_comm.models.components.feedforward import GatedFeedForward
from optical_comm.models.components.heads import PositionHead, WindowHead
from optical_comm.models.registry import build_model

SMALL = dict(left=4, out=8, right=4, d_model=16, n_heads=2, head_dim=8, n_layers=1, d_ff=32)


def _bits(value):
    word = struct.unpack(">I", struct.pack(">f", value))[0]
    return [(word >> s) & 1 for s in range(31, -1, -1)]


def test_float32_bit_tokens_are_ieee754_sign_first():
    values = torch.tensor([[[1.0, -2.0], [0.15625, -0.0]]])
    tokens = float32_bit_tokens(values)
    assert tokens.shape == (1, 4, 32)
    for i, v in enumerate([1.0, -2.0, 0.15625, -0.0]):
        assert tokens[0, i].tolist() == _bits(v)


@pytest.mark.parametrize(("padding", "n", "offset"), [("same", 20, 0), ("valid", 12, 4)])
def test_conv_embedding_geometry(padding, n, offset):
    emb = TokenEmbedding("conv1d", 4, 8, kernel=9, padding=padding)
    assert emb.n_tokens(20) == n and emb.offset == offset
    x = torch.zeros(1, 20, 4)
    x[0, 10, 0] = 1.0
    with torch.no_grad():
        emb.proj.bias.zero_()
        y = emb(x)
    hit = torch.nonzero(y.abs().sum(-1)[0]).flatten()
    # the impulse at input 10 reaches tokens centred within +-4 of it
    assert hit.min() + offset >= 6 and hit.max() + offset <= 14


def test_window_head_concatenates_the_tokens_around_each_target():
    torch.manual_seed(0)
    head = WindowHead(3, 2, window=5, hidden1=2, hidden2=10, center0=4, out=3, n_tokens=10)
    tokens = torch.randn(2, 10, 3)
    manual = torch.stack([tokens[:, c - 2 : c + 3].reshape(2, -1) for c in (4, 5, 6)], 1)
    torch.testing.assert_close(head(tokens), head.mlp(manual))
    with pytest.raises(ValueError, match="enlarge"):
        WindowHead(3, 2, window=5, hidden1=2, hidden2=10, center0=1, out=3, n_tokens=10)


def test_position_head_reads_the_output_tokens():
    head = PositionHead(3, 4, center0=2, out=3, n_tokens=8)
    tokens = torch.zeros(1, 8, 3)
    tokens[0, 3] = 1.0
    with torch.no_grad():
        head.proj.bias.zero_()
    y = head(tokens)
    assert y[0, 0].abs().sum() == 0 and y[0, 1].abs().sum() > 0 and y[0, 2].abs().sum() == 0


def test_gated_ffn_is_a_times_gelu_g():
    torch.manual_seed(0)
    ffn = GatedFeedForward(4, 6, 0.0)
    x = torch.randn(2, 3, 4)
    u = ffn.up(x)
    expected = ffn.down(u[..., :6] * torch.nn.functional.gelu(u[..., 6:]))
    torch.testing.assert_close(ffn(x), expected)
    assert sum(p.numel() for p in ffn.parameters()) == 4 * 12 + 12 + 6 * 4 + 4


@pytest.mark.parametrize("tokenizer", ["symbols", "own_pol"])
def test_swap_polarization_is_equivariant_to_xy_exchange(tokenizer):
    torch.manual_seed(0)
    model = build_model("transformer", dict(SMALL, polarization="swap", tokenizer=tokenizer)).eval()
    x = torch.randn(3, 16, 4)
    swap = [2, 3, 0, 1]
    torch.testing.assert_close(model(x[..., swap]), model(x)[..., swap], rtol=1e-5, atol=1e-6)


def test_own_pol_tokens_ignore_the_other_polarization():
    torch.manual_seed(0)
    model = build_model(
        "ltne", dict(left=3, out=1, right=3, d_model=16, n_heads=2, head_dim=8, n_layers=1, d_ff=32)
    ).eval()
    x = torch.randn(2, 7, 4)
    y = x.clone()
    y[..., 2:] = torch.randn(2, 7, 2)
    a, b = model(x), model(y)
    torch.testing.assert_close(a[..., :2], b[..., :2])
    assert not torch.allclose(a[..., 2:], b[..., 2:])


def test_distortion_mode_subtracts_the_raw_output():
    torch.manual_seed(0)
    model = build_model("transformer", SMALL).eval()
    assert model.output_mode == "distortion"
    x = torch.randn(2, 16, 4)
    torch.testing.assert_close(model(x), x[:, 4:12] - model.forward_raw(x))
    symbol = build_model("transformer", dict(SMALL, output_mode="symbol")).eval()
    assert symbol.output_mode == "symbol"
    torch.testing.assert_close(symbol(x), symbol.forward_raw(x))
    assert type(model).output_mode == "symbol"  # class default untouched


def test_pre_ln_cls_and_learned_pe_options():
    torch.manual_seed(0)
    cfg = dict(
        SMALL,
        out=1,
        left=4,
        right=4,
        norm_first=True,
        cls_token=True,
        head="cls",
        pos_encoding="learned",
        rel_pos_bias=True,
        attn_bias=False,
    )
    model = build_model("transformer", cfg).eval()
    assert model.n_tokens == 10 and model.final_norm is not None
    assert model.layers[0].attention.q_proj.bias is None
    names = {n for n, _ in model.named_parameters()}
    assert {"cls", "pos_encoding.table", "layers.0.attention.rel_table"} <= names
    x = torch.randn(2, 9, 4)
    assert model(x).shape == (2, 1, 4)
    ops = model.op_count()
    assert ops.real_mults_theoretical < ops.real_mults_executed  # final LN on CLS only


@pytest.mark.parametrize(
    ("override", "match"),
    [
        (dict(embed_kernel=8), "odd"),
        (dict(head_window=4, head="window"), "odd"),
        (dict(tokenizer="own_pol"), "swap"),
        (dict(cls_token=True), "CLS"),
        (dict(head="cls", cls_token=True), "out must be 1"),
        (dict(tokenizer="float32_bits", polarization="swap"), "embedding=none"),
        (dict(output_mode="raw"), "output_mode"),
        (dict(embedding="none"), "d_model must be 4"),
    ],
)
def test_config_validation(override, match):
    with pytest.raises(ValueError, match=match):
        EncoderConfig(**{**SMALL, **override})


def test_window_too_short_for_the_head_is_rejected():
    with pytest.raises(ValueError, match="enlarge"):
        build_model("transformer", dict(SMALL, head="window", head_window=15))
