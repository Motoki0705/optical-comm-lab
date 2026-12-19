"""Attention variants against direct reference computations."""

import math

import pytest
import torch

from optical_comm.models.components.attention import (
    FavorAttention,
    GroupedQueryAttention,
    MaskedSoftmaxAttention,
    SegmentCorrelationAttention,
    SoftmaxAttention,
    hamgini_block_mask,
    hamgini_individual_mask,
    segment_scales,
)
from optical_comm.models.components.attention.favor import (
    gaussian_orthogonal_random_matrix,
    positive_random_features,
)
from optical_comm.models.components.ops import OpTally


def _heads(t, h):
    b, n, _ = t.shape
    return t.view(b, n, h, -1).transpose(1, 2)


def _reference_softmax(att, x, mask=None):
    q, k, v = (
        _heads(p(x), n)
        for p, n in (
            (att.q_proj, att.n_heads),
            (att.k_proj, att.n_heads),
            (att.v_proj, att.n_heads),
        )
    )
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return att.out_proj(ref.transpose(1, 2).reshape(x.shape[0], x.shape[1], -1))


def test_softmax_attention_matches_sdpa():
    torch.manual_seed(0)
    att = SoftmaxAttention(16, 4, 4).eval()
    x = torch.randn(3, 10, 16)
    torch.testing.assert_close(att(x), _reference_softmax(att, x), rtol=1e-5, atol=1e-6)


def test_gqa_equals_softmax_with_repeated_key_value_groups():
    torch.manual_seed(0)
    gqa = GroupedQueryAttention(16, 4, 4, n_kv_heads=2).eval()
    full = SoftmaxAttention(16, 4, 4).eval()
    full.q_proj.load_state_dict(gqa.q_proj.state_dict())
    full.out_proj.load_state_dict(gqa.out_proj.state_dict())
    for name in ("k_proj", "v_proj"):
        src, dst = getattr(gqa, name), getattr(full, name)
        # group g serves query heads 2g, 2g+1 (NLEformer Eq. 7: g(i) = ceil(i h_kv / h_q))
        dst.weight.data = src.weight.data.view(2, 4, 16).repeat_interleave(2, dim=0).reshape(16, 16)
        dst.bias.data = src.bias.data.view(2, 4).repeat_interleave(2, dim=0).reshape(16)
    x = torch.randn(2, 9, 16)
    torch.testing.assert_close(gqa(x), full(x), rtol=1e-5, atol=1e-6)
    n_gqa = sum(p.numel() for p in gqa.parameters())
    n_full = sum(p.numel() for p in full.parameters())
    assert n_full - n_gqa == 2 * (16 * 8 + 8)


def test_gqa_rejects_bad_groupings():
    with pytest.raises(ValueError):
        GroupedQueryAttention(16, 4, 4, n_kv_heads=4)
    with pytest.raises(ValueError):
        GroupedQueryAttention(16, 4, 4, n_kv_heads=3)


@pytest.mark.parametrize(
    ("t", "b", "rho", "density"),
    [(32, 1, 2.6, 0.308095), (64, 128, 2.6, 0.342709), (64, 128, 0.4, 0.314061)],
)
def test_hamgini_mask_densities_match_figures(t, b, rho, density):
    # Fig. 4a 0.31, Fig. 5 0.34 / 0.31 (k = 9 valid conv: ell = 2t - k + 1)
    ell = 2 * t - 9 + 1
    mask = hamgini_block_mask(b + ell, b, center0=ell // 2, half_width=ell // 2, rho=rho)
    assert float(mask.float().mean()) == pytest.approx(density, abs=5e-7)


def test_individual_mask_follows_eq8_with_full_centre_row():
    q, rho = 10, 2.6
    mask = hamgini_individual_mask(q, rho)
    m = torch.arange(-q, q + 1)
    for i, mi in enumerate(m.tolist()):
        for j, nj in enumerate(m.tolist()):
            expected = True if mi == 0 else abs(nj) <= min(rho * q / abs(mi), q)
            assert bool(mask[i, j]) == expected
    assert torch.equal(mask, mask.T)
    assert bool(mask[q].all()) and bool(mask[:, q].all())


def test_block_mask_is_the_union_of_shifted_individual_masks():
    mask = hamgini_block_mask(12, 4, center0=4, half_width=4, rho=1.0)
    ind = hamgini_individual_mask(4, 1.0)
    union = torch.zeros(12, 12, dtype=torch.bool)
    for i in range(4):
        union[i : i + 9, i : i + 9] |= ind
    assert torch.equal(mask, union)
    with pytest.raises(ValueError, match="symmetric"):
        hamgini_block_mask(12, 4, center0=3, half_width=4, rho=1.0)


def test_masked_attention_equals_additive_minus_inf_reference_and_counts():
    torch.manual_seed(0)
    mask = hamgini_block_mask(12, 4, center0=4, half_width=4, rho=1.0)
    att = MaskedSoftmaxAttention(16, 2, 8, mask=mask).eval()
    x = torch.randn(2, 12, 16)
    torch.testing.assert_close(att(x), _reference_softmax(att, x, mask), rtol=1e-5, atol=1e-6)
    tally = OpTally()
    att.count(tally, 12)
    assert tally.theoretical < tally.executed
    core = tally.breakdown["attention_core"]
    assert core[0] == 2 * int(mask.sum()) * (2 * 8 + 3)
    assert core[1] == 2 * 144 * (2 * 8 + 3)
    with pytest.raises(ValueError, match="no allowed key"):
        SoftmaxAttention(16, 2, 8, mask=torch.zeros(3, 3, dtype=torch.bool))


def test_relative_position_bias_is_toeplitz_and_starts_neutral():
    torch.manual_seed(0)
    att = SoftmaxAttention(16, 2, 8, rel_positions=6).eval()
    plain = SoftmaxAttention(16, 2, 8).eval()
    plain.load_state_dict(att.state_dict(), strict=False)
    x = torch.randn(2, 6, 16)
    torch.testing.assert_close(att(x), plain(x))
    assert att.rel_table is not None
    with torch.no_grad():
        att.rel_table.normal_()
    bias = att.rel_table[:, att.rel_index]
    assert bias.shape == (2, 6, 6)
    for d in range(-5, 6):
        diag = torch.diagonal(bias, offset=d, dim1=1, dim2=2)
        assert torch.allclose(diag, diag[:, :1].expand_as(diag))
    assert not torch.allclose(att(x), plain(x))


def test_orthogonal_random_matrix_blocks_are_orthogonal():
    torch.manual_seed(0)
    w = gaussian_orthogonal_random_matrix(20, 8)
    assert w.shape == (20, 8)
    for start in (0, 8):
        block = w[start : start + 8]
        unit = block / block.norm(dim=1, keepdim=True)
        torch.testing.assert_close(unit @ unit.T, torch.eye(8), atol=1e-5, rtol=0)


def test_favor_features_approximate_the_softmax_kernel():
    torch.manual_seed(0)
    q, k = 0.5 * torch.randn(1, 1, 12, 8), 0.5 * torch.randn(1, 1, 12, 8)
    exact = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(8), dim=-1)
    errors = []
    for m in (8, 4096):
        proj = gaussian_orthogonal_random_matrix(m, 8)
        qp = positive_random_features(q, proj, is_query=True)
        kp = positive_random_features(k, proj, is_query=False)
        approx = qp @ kp.transpose(-2, -1)
        approx = approx / approx.sum(-1, keepdim=True)
        errors.append(float((approx - exact).abs().max()))
    assert errors[1] < 0.02 < errors[0]
    assert torch.all(qp > 0) and torch.all(kp > 0)


def test_favor_attention_is_fixed_in_eval_and_redraws_in_training():
    torch.manual_seed(0)
    att = FavorAttention(16, 2, 8, n_features=16, redraw_interval=2)
    x = torch.randn(2, 10, 16)
    start = att.projection.clone()
    att.eval()
    y1, y2 = att(x), att(x)
    assert torch.equal(y1, y2) and torch.equal(att.projection, start)
    assert int(att.calls) == 0
    att.train()
    att(x)
    att(x)
    assert torch.equal(att.projection, start) and int(att.calls) == 2
    att(x)  # third training call: redraw before computing
    assert not torch.equal(att.projection, start) and int(att.calls) == 3
    state = {k: v.clone() for k, v in att.state_dict().items()}
    assert {"projection", "calls"} <= set(state)
    other = FavorAttention(16, 2, 8, n_features=16, redraw_interval=2)
    other.load_state_dict(state)
    assert torch.equal(other.projection, att.projection) and int(other.calls) == 3
    other.eval()
    att.eval()
    assert torch.equal(other(x), att(x))
    other.train()
    other(x)  # call 4 continues the schedule: no redraw
    assert torch.equal(other.projection, state["projection"])


def test_favor_op_count_is_linear_in_tokens():
    att = FavorAttention(16, 2, 8, n_features=32)
    cores = []
    for n in (64, 128, 256):
        tally = OpTally()
        att.count(tally, n)
        cores.append(tally.breakdown["attention_core"][0])
        m, d = 32, 8
        assert cores[-1] == 2 * (4 * n * m * d + 3 * n * m + 3 * n * d)
    assert cores[1] == 2 * cores[0] and cores[2] == 2 * cores[1]


def _reference_mssc(att, x):
    q, k, v = (_heads(p(x), att.n_heads) for p in (att.q_proj, att.k_proj, att.v_proj))
    b, h, n, dh = q.shape
    y = torch.zeros_like(q)
    for seg, w in zip(att.segment_lengths, att.scale_weights, strict=True):
        count = n // seg
        for i in range(count):
            qi = q[:, :, i * seg : (i + 1) * seg]
            scores = torch.stack(
                [(qi * k[:, :, j * seg : (j + 1) * seg]).sum((-2, -1)) for j in range(count)], -1
            ) / math.sqrt(seg * dh)
            a = scores.softmax(-1)
            vs = torch.stack([v[:, :, j * seg : (j + 1) * seg] for j in range(count)], 2)
            y[:, :, i * seg : (i + 1) * seg] += w * (a[..., None, None] * vs).sum(2)
    return att.out_proj(y.transpose(1, 2).reshape(b, n, h * dh))


def test_segment_correlation_matches_a_loop_reference():
    torch.manual_seed(0)
    att = SegmentCorrelationAttention(16, 2, 8, n_tokens=16, base_segment=2).eval()
    assert att.segment_lengths == [2, 4, 8, 16]
    weights = [2.0**-level for level in range(4)]
    assert att.scale_weights == pytest.approx([w / sum(weights) for w in weights])
    x = torch.randn(2, 16, 16)
    torch.testing.assert_close(att(x), _reference_mssc(att, x), rtol=1e-5, atol=1e-6)


def test_segment_scales_validation_and_cap():
    assert segment_scales(256, 4) == [4, 8, 16, 32, 64, 128, 256]
    assert segment_scales(256, 4, max_scales=2) == [4, 8]
    with pytest.raises(ValueError, match="L0"):
        segment_scales(200, 4)
    with pytest.raises(ValueError):
        segment_scales(24, 4)


def test_predictive_segment_variant_uses_previous_queries_and_next_values():
    torch.manual_seed(0)
    att = SegmentCorrelationAttention(
        8, 1, 8, n_tokens=8, base_segment=4, max_scales=1, predictive=True
    )
    att.eval()
    x = torch.randn(1, 8, 8)
    q, k, v = (p(x) for p in (att.q_proj, att.k_proj, att.v_proj))
    # two segments of 4: segment 0 ordinary over both; segment 1 = softmax(<Q0,K0>) V1 = V1
    seg0 = torch.softmax(
        torch.stack([(q[0, :4] * k[0, j * 4 : j * 4 + 4]).sum() for j in range(2)]) / math.sqrt(32),
        0,
    )
    y0 = seg0[0] * v[0, :4] + seg0[1] * v[0, 4:]
    expected = att.out_proj(torch.cat([y0, v[0, 4:]])[None])
    torch.testing.assert_close(att(x), expected, rtol=1e-5, atol=1e-6)
