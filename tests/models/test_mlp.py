"""Direct-window MLP: parameter and multiplication counts against Freire et al. Eq. 10."""

import torch

from optical_comm.models.registry import build_model

FREIRE = {"left": 25, "right": 25, "polarization": "swap", "output_mode": "symbol"}


def _c_mlp(n_s, n_i, n1, n2, n3, n_o):
    return n_s * n_i * n1 + n1 * n2 + n2 * n3 + n3 * n_o


def test_paper_counts_match_eq_10():
    model = build_model("mlp", FREIRE)
    count = model.op_count()
    per_pass = _c_mlp(51, 4, 481, 31, 263, 2)
    assert per_pass == 121714  # ledger: about 1.22e5
    assert count.real_mults_theoretical == 2 * per_pass  # two passes per DP position (swap)
    assert count.real_mults_executed == count.real_mults_theoretical
    widths = (204, 481, 31, 263, 2)
    params = sum(a * b + b for a, b in zip(widths[:-1], widths[1:], strict=True))
    assert count.params == params == 122491
    # FLOPs: 2 per MAC, bias adds and tanh per hidden unit
    assert count.flops == 2 * (2 * per_pass + sum(widths[1:]) + sum(widths[1:4]))


def test_joint_common_counts():
    count = build_model("mlp", {}).op_count()
    assert count.real_mults_theoretical == _c_mlp(129, 4, 481, 31, 263, 4)


def test_network_is_three_tanh_layers_on_the_flattened_window():
    torch.manual_seed(0)
    model = build_model("mlp", {"left": 2, "right": 1, "hidden1": 5, "hidden2": 3, "hidden3": 4})
    x = torch.randn(3, 4, 4)
    linears = [m for m in model.mlp if isinstance(m, torch.nn.Linear)]
    h = x.reshape(3, 16)
    for layer in linears[:-1]:
        h = torch.tanh(layer(h))
    assert torch.allclose(model.network(x), linears[-1](h), atol=1e-6)
    assert all(torch.count_nonzero(layer.bias) == 0 for layer in linears)
