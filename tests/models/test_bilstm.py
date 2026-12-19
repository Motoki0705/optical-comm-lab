"""Recurrent window equalizer: heads, parameter counts (PyTorch vs Keras) and Eq. 10."""

import pytest
import torch

from optical_comm.models.bilstm.model import recurrent_parameters
from optical_comm.models.registry import build_model

SHI = {"left": 11, "right": 11, "hidden": 100, "head": "last", "polarization": "swap"}


def _pytorch_params(cell, i, h, directions, head_in, n_out):
    gates = 4 if cell == "lstm" else 3
    return directions * gates * (h * (i + h) + 2 * h) + head_in * n_out + n_out


@pytest.mark.parametrize("cell", ["lstm", "gru"])
@pytest.mark.parametrize("bidirectional", [True, False])
@pytest.mark.parametrize("head", ["flatten", "centre", "last"])
def test_parameter_count_formula(cell, bidirectional, head):
    cfg = {"left": 4, "right": 2, "hidden": 6, "cell": cell, "bidirectional": bidirectional}
    model = build_model("bilstm", {**cfg, "head": head})
    dirs = 2 if bidirectional else 1
    steps = 7 if head == "flatten" else 1
    assert model.num_parameters() == _pytorch_params(cell, 4, 6, dirs, steps * dirs * 6, 4)


def test_shi_baselines_against_table_3():
    bilstm = build_model("bilstm", SHI)
    gru = build_model("bilstm", {**SHI, "cell": "gru", "bidirectional": False})
    head_bi, head_gru = 200 * 2 + 2, 100 * 2 + 2
    keras_bi = recurrent_parameters("lstm", 4, 100, 2)["keras"] + head_bi
    keras_gru = recurrent_parameters("gru", 4, 100, 1)["keras"] + head_gru
    assert keras_bi == 84402 and keras_gru == 32002  # Table 3
    assert bilstm.num_parameters() == 85202 == keras_bi + 2 * 4 * 100  # duplicate b_hh
    assert gru.num_parameters() == 32002  # PyTorch GRU = Keras reset_after
    centre = build_model("bilstm", {**SHI, "head": "centre"})
    assert centre.num_parameters() == bilstm.num_parameters()


def test_freire_bilstm_counts_match_eq_10():
    model = build_model(
        "bilstm", {"left": 25, "right": 25, "polarization": "swap", "output_mode": "symbol"}
    )
    n_s, n_h, n_i, n_o = 51, 226, 4, 2
    per_pass = 2 * n_s * n_h * (4 * n_i + 4 * n_h + 3 + n_o)
    assert per_pass == 21323100  # ledger: about 2.13e7
    assert model.op_count().real_mults_theoretical == 2 * per_pass


def test_gru_multiplications_per_step():
    model = build_model("bilstm", {**SHI, "cell": "gru", "bidirectional": False})
    h, i, steps = 100, 4, 23
    expected = steps * (3 * h * (i + h) + 3 * h) + h * 2
    assert model.op_count().real_mults_theoretical == 2 * expected


def test_heads_read_the_documented_time_steps():
    torch.manual_seed(0)
    left, right, h = 4, 2, 5
    x = torch.randn(3, left + 1 + right, 4)
    for head in ("flatten", "centre", "last"):
        model = build_model("bilstm", {"left": left, "right": right, "hidden": h, "head": head})
        out = model.recurrent.rnn(x)[0]
        features = {
            "flatten": out.flatten(1),
            "centre": out[:, left],
            "last": torch.cat([out[:, -1, :h], out[:, 0, h:]], dim=-1),
        }[head]
        assert torch.allclose(model.network(x), model.dense(features), atol=1e-6)


def test_unidirectional_last_head_reads_the_whole_window():
    torch.manual_seed(1)
    model = build_model("bilstm", {**SHI, "cell": "gru", "bidirectional": False}).eval()
    x = torch.randn(2, 23, 4)
    changed = x.clone()
    changed[:, -1] += 1.0  # the last future symbol
    assert not torch.allclose(model(x), model(changed))


def test_asymmetric_context_for_the_lookahead_ablation():
    model = build_model("bilstm", {"left": 20, "right": 3, "hidden": 4, "head": "centre"})
    spec = model.context_spec()
    assert (spec.left, spec.out, spec.right, spec.lookahead) == (20, 1, 3, 3)
    assert model(torch.randn(2, 24, 4)).shape == (2, 1, 4)


def test_invalid_configs_raise():
    with pytest.raises(ValueError):
        build_model("bilstm", {"cell": "rnn"})
    with pytest.raises(ValueError):
        build_model("bilstm", {"head": "mean"})
    with pytest.raises(TypeError):
        build_model("bilstm", {"bidirectional": 1})
    with pytest.raises(ValueError):
        build_model("bilstm", {"left": -1})
