"""CNN alone: valid convolution, LeakyReLU and counts."""

import pytest
import torch
import torch.nn.functional as F

from optical_comm.models.registry import build_model

FREIRE = {"left": 25, "right": 25, "polarization": "swap", "output_mode": "symbol"}


def test_paper_counts():
    model = build_model("cnn", FREIRE)
    n_i, n_f, n_k, n_s, n_o = 4, 224, 10, 51, 2
    positions = n_s - n_k + 1
    per_pass = n_i * n_f * n_k * positions + positions * n_f * n_o
    assert per_pass == 395136
    assert model.op_count().real_mults_theoretical == 2 * per_pass
    assert model.num_parameters() == n_i * n_f * n_k + n_f + positions * n_f * n_o + n_o


def test_network_is_valid_convolution_then_dense():
    torch.manual_seed(0)
    model = build_model("cnn", {"left": 4, "right": 3, "filters": 5, "kernel": 3})
    x = torch.randn(2, 8, 4)
    conv = model.stem.conv
    features = F.leaky_relu(F.conv1d(x.transpose(1, 2), conv.weight, conv.bias), 0.2)
    assert features.shape == (2, 5, 6)  # valid: 8 - 3 + 1 positions
    expected = model.dense(features.transpose(1, 2).flatten(1))
    assert torch.allclose(model.network(x), expected, atol=1e-6)


def test_window_shorter_than_kernel_raises():
    with pytest.raises(ValueError):
        build_model("cnn", {"left": 2, "right": 2, "kernel": 10})
