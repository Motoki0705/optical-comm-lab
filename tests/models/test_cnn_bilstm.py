"""CNN+biLSTM: counts against the ref. [11] formula and the layer order."""

import torch

from optical_comm.models.registry import build_model

FREIRE = {"left": 25, "right": 25, "polarization": "swap", "output_mode": "symbol"}


def _ref11(n_i, n_f, n_k, n_s, n_h, n_o):
    positions = n_s - n_k + 1
    return n_i * n_f * n_k * positions + positions * 2 * n_h * (4 * n_f + 4 * n_h + 3 + n_o)


def test_paper_counts_match_ref_11_formula():
    model = build_model("cnn_bilstm", FREIRE)
    per_pass = _ref11(4, 224, 10, 51, 226, 2)
    assert per_pass == 34642440
    assert model.op_count().real_mults_theoretical == 2 * per_pass
    conv = 4 * 224 * 10 + 224
    lstm = 2 * 4 * (226 * (224 + 226) + 2 * 226)  # PyTorch: b_ih and b_hh
    dense = 42 * 452 * 2 + 2
    assert model.num_parameters() == conv + lstm + dense == 864370


def test_common_counts_match_ref_11_formula():
    count = build_model("cnn_bilstm", {}).op_count()
    assert count.real_mults_theoretical == _ref11(4, 224, 10, 129, 226, 4)


def test_layer_order():
    torch.manual_seed(0)
    model = build_model(
        "cnn_bilstm", {"left": 4, "right": 3, "filters": 5, "kernel": 3, "hidden": 4}
    )
    x = torch.randn(2, 8, 4)
    features = model.stem(x)
    assert features.shape == (2, 6, 5)
    sequence = model.recurrent.rnn(features)[0]
    assert sequence.shape == (2, 6, 8)
    assert torch.allclose(model.network(x), model.dense(sequence.flatten(1)), atol=1e-6)
