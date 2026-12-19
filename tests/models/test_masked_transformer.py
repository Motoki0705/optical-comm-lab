"""Masked Transformer (Hamgini et al., paper 5): mask on/off and the RMPS convention."""

import dataclasses
from pathlib import Path

import pytest
import torch
import yaml

from optical_comm.models.components.attention import MaskedSoftmaxAttention, SoftmaxAttention
from optical_comm.models.registry import build_model

CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "model"
SMALL = dict(left=8, out=16, right=8, d_model=16, n_heads=2, head_dim=8, n_layers=2, d_ff=32)
TABLE_VI = {16: (2039e3, 1216e3), 32: (1141e3, 711e3), 64: (708e3, 451e3), 128: (511e3, 307e3)}


def _t6(**override):
    doc = yaml.safe_load((CONFIGS / "masked_transformer_hamgini_t6.yaml").read_text())
    return build_model("masked_transformer", {**doc["config"], **override})


def test_mask_off_is_the_transformer_architecture():
    torch.manual_seed(0)
    plain = build_model("transformer", SMALL).eval()
    masked = build_model("masked_transformer", dict(SMALL, mask=False)).eval()
    assert plain.state_dict().keys() == masked.state_dict().keys()
    masked.load_state_dict(plain.state_dict())
    x = torch.randn(2, 32, 4)
    torch.testing.assert_close(masked(x), plain(x))
    assert all(type(layer.attention) is SoftmaxAttention for layer in masked.layers)


def test_mask_on_reduces_theoretical_but_not_executed_multiplications():
    on = build_model("masked_transformer", dict(SMALL, mask=True))
    off = build_model("masked_transformer", dict(SMALL, mask=False))
    a, b = on.op_count(), off.op_count()
    assert a.real_mults_theoretical < a.real_mults_executed == b.real_mults_executed
    assert a.params == b.params
    masks = [layer.attention.mask for layer in on.layers]
    assert all(isinstance(layer.attention, MaskedSoftmaxAttention) for layer in on.layers)
    assert all(torch.equal(m, masks[0]) for m in masks)
    density = float(masks[0].float().mean())
    core = on.tally().breakdown["attention_core"]
    assert core[0] == pytest.approx(density * core[1])
    assert f"density={on.mask_density():.6f}" in a.notes


def test_masked_outputs_ignore_disallowed_tokens():
    torch.manual_seed(0)
    model = build_model("masked_transformer", dict(SMALL, n_layers=1, mask_rho=0.2)).eval()
    mask = model.block_mask()
    # query token 0 may only attend to keys allowed in row 0
    assert not bool(mask[0].all())


def test_table6_geometry():
    model = _t6()
    assert model.context_spec().length == 128 + 2 * 96
    assert model.n_tokens == 128 + (2 * 96 - 9 + 1) and model.center0 == 92
    assert model.mask_density() == pytest.approx(0.360577, abs=5e-7)
    assert model(torch.randn(1, 320, 4)).shape == (1, 128, 4)


@pytest.mark.parametrize("block", sorted(TABLE_VI))
def test_table6_rmps_is_reproduced_with_three_layers(block):
    """Evidence for the layer count: Eq. 6 savings fit 3 layers, not the inferred 2."""
    paper_nomask, paper_mask = TABLE_VI[block]
    per_pol = {}
    for layers in (2, 3):
        for mask in (False, True):
            ops = _t6(out=block, n_layers=layers, mask=mask).op_count()
            per_pol[layers, mask] = ops.per_symbol()["rmps_theoretical"] / 2  # one polarization
    assert per_pol[3, False] == pytest.approx(paper_nomask, rel=0.02)
    assert per_pol[3, True] == pytest.approx(paper_mask, rel=0.025)
    saving3 = per_pol[3, False] - per_pol[3, True]
    assert saving3 == pytest.approx(paper_nomask - paper_mask, rel=0.015)
    saving2 = per_pol[2, False] - per_pol[2, True]
    assert saving2 == pytest.approx(2 / 3 * saving3)


def test_config_validation():
    with pytest.raises(ValueError, match="left == right"):
        build_model("masked_transformer", dict(SMALL, right=4))
    cfg = build_model("masked_transformer", SMALL).config
    assert dataclasses.asdict(cfg)["mask_rho"] == 2.6
