"""Triplet-feature NN: Eq. 2 features against a direct loop, Eq. 4 selection, counts."""

import math

import numpy as np
import pytest
import torch

from optical_comm.models.mlp.window import swap_polarizations
from optical_comm.models.registry import build_model
from optical_comm.models.triplet_nn.model import triplet_indices


def _direct_features(window, pairs, centre):
    """Loop form of Eq. 2 for one window ``[L_in, 4]`` (numpy complex128)."""
    h = window[:, 0] + 1j * window[:, 1]
    v = window[:, 2] + 1j * window[:, 3]
    k = centre
    t = np.array(
        [
            h[n + k] * np.conj(h[m + n + k]) * h[m + k]
            + v[n + k] * np.conj(v[m + n + k]) * h[m + k]
            for m, n in pairs
        ]
    )
    return np.concatenate([t.real, t.imag])


def test_features_match_direct_loop_for_both_polarizations():
    torch.manual_seed(0)
    model = build_model("triplet_nn", {"triplet_length": 6, "rho": 1.0})
    pairs = triplet_indices(6, 1.0)
    spec = model.context_spec()
    x = torch.randn(3, spec.length, 4, dtype=torch.float64).float()
    features = model.features(x).double().numpy()
    swapped = model.features(swap_polarizations(x)).double().numpy()
    for b in range(3):
        window = x[b].double().numpy()
        np.testing.assert_allclose(
            features[b], _direct_features(window, pairs, spec.left), atol=1e-5
        )
        window_y = window[:, [2, 3, 0, 1]]  # Y triplets = Eq. 2 with H and V exchanged
        np.testing.assert_allclose(
            swapped[b], _direct_features(window_y, pairs, spec.left), atol=1e-5
        )


def test_selection_rule_of_eq_4():
    pairs = triplet_indices(150, 1.27)
    m, n = pairs[:, 0], pairs[:, 1]
    assert len(pairs) == 1929  # paper's Nt before pruning (Fig. 6)
    assert len({(a, b) for a, b in pairs}) == len(pairs)
    assert {(b, a) for a, b in pairs} == {(a, b) for a, b in pairs}  # symmetric in m, n
    assert np.sum(m == 0) == 151 and np.sum(n == 0) == 151 and ((m == 0) & (n == 0)).any()
    nonzero = m != 0
    bound = 1.27 * math.ceil(150 / 2)
    assert np.all(np.abs(m[nonzero] * n[nonzero]) <= bound)
    assert np.all(np.abs(pairs) <= 75)
    # every pair allowed by the rule is present
    for mm in range(-75, 76):
        limit = 75 if mm == 0 else min(math.floor(bound / abs(mm)), 75)
        assert np.sum(m == mm) == 2 * limit + 1


def test_paper_config_window_and_counts():
    model = build_model("triplet_nn", {})
    nt = model.n_triplets
    assert nt == 1929
    spec = model.context_spec()
    assert (spec.left, spec.right) == (76, 76)  # max |m + n|
    assert model.polarization == "swap" and model.output_mode == "distortion"
    count = model.op_count()
    dense = 2 * nt * 2 + 2 * 10 + 10 * 2
    assert dense == 4 * nt + 40  # paper Eq. 6 = 4 Nt + 42
    assert count.real_mults_theoretical == 2 * (12 * nt + dense)  # generation included
    assert str(4 * nt + 42) in count.notes
    assert model.num_parameters() == (2 * nt * 2 + 2) + (2 * 10 + 10) + (10 * 2 + 2)


def test_dropout_only_in_training():
    torch.manual_seed(0)
    model = build_model("triplet_nn", {"triplet_length": 6, "rho": 1.0})
    x = torch.randn(64, model.context_spec().length, 4)
    model.eval()
    assert torch.equal(model(x), model(x))
    model.train()
    torch.manual_seed(1)
    a = model(x)
    torch.manual_seed(2)
    assert not torch.equal(a, model(x))


def test_invalid_configs_raise():
    with pytest.raises(ValueError):
        build_model("triplet_nn", {"rho": 0.0})
    with pytest.raises(ValueError):
        build_model("triplet_nn", {"dropout": 1.0})
    with pytest.raises(TypeError):
        build_model("triplet_nn", {"triplet_length": 150.0})
