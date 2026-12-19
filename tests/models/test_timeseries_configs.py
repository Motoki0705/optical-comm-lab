"""Time-series window equalizers: config files and the shared window contract (CPU)."""

import json

import pytest
import torch
import yaml

from optical_comm.experiments.spec import model_file_path
from optical_comm.models.mlp.window import swap_polarizations
from optical_comm.models.registry import build_model

PAPER_CONFIGS = (
    "mlp_freire",
    "bilstm_freire",
    "bilstm_shi",
    "gru_shi",
    "cnn_freire",
    "cnn_bilstm_freire",
    "triplet_nn_zhang",
)
COMMON_CONFIGS = ("mlp", "bilstm", "cnn", "cnn_bilstm", "triplet_nn")

# small instances of every registry name for the contract tests
SMALL = {
    "mlp": {"left": 3, "right": 2, "hidden1": 8, "hidden2": 4, "hidden3": 6},
    "bilstm": {"left": 3, "right": 2, "hidden": 5},
    "cnn": {"left": 4, "right": 3, "filters": 6, "kernel": 3},
    "cnn_bilstm": {"left": 4, "right": 3, "filters": 6, "kernel": 3, "hidden": 5},
    "triplet_nn": {"triplet_length": 6, "rho": 1.0},
}
WITH_MODES = ("mlp", "bilstm", "cnn", "cnn_bilstm")  # triplet_nn: distortion and swap by definition


def _load(name):
    data = yaml.safe_load(model_file_path(name).read_text())
    assert set(data) == {"model", "papers", "references", "assumptions", "config"}
    assert data["papers"] and data["references"] and data["assumptions"]
    return data


def _build(name, overrides=None, seed=0):
    torch.manual_seed(seed)
    return build_model(name, overrides)


def _window(model, batch=5, seed=1):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(batch, model.context_spec().length, 4, generator=generator)


@pytest.mark.parametrize("name", PAPER_CONFIGS + COMMON_CONFIGS)
def test_config_file_builds_and_runs(name):
    data = _load(name)
    model = _build(data["model"], data["config"])
    assert type(model).registry_name == data["model"]
    x = _window(model, batch=2)
    with torch.no_grad():
        y = model.eval()(x)
    assert y.shape == (2, 1, 4) and torch.isfinite(y).all()
    count = model.op_count()
    assert count.params == model.num_parameters() and count.out == 1
    assert count.real_mults_executed >= count.real_mults_theoretical > 0
    json.dumps(model.describe())


@pytest.mark.parametrize("name", COMMON_CONFIGS)
def test_common_configs_see_64_symbols_each_side(name):
    data = _load(name)
    model = _build(data["model"], data["config"])
    spec = model.context_spec()
    assert spec.left >= 64 and spec.right >= 64 and spec.out == 1
    assert model.output_mode == "distortion"
    assert model.polarization == ("swap" if name == "triplet_nn" else "joint")


@pytest.mark.parametrize("name", PAPER_CONFIGS)
def test_paper_configs_recover_one_polarization(name):
    data = _load(name)
    model = _build(data["model"], data["config"])
    assert model.polarization == "swap"


@pytest.mark.parametrize("name", list(SMALL))
def test_shape_contract_and_wrong_length(name):
    model = _build(name, SMALL[name])
    x = _window(model)
    assert model(x).shape == (5, 1, 4)
    with pytest.raises(ValueError):
        model(torch.randn(5, model.context_spec().length + 1, 4))


@pytest.mark.parametrize("name", list(SMALL))
def test_same_seed_same_weights_and_outputs(name):
    a, b = _build(name, SMALL[name], seed=3), _build(name, SMALL[name], seed=3)
    for (key, va), (_, vb) in zip(a.state_dict().items(), b.state_dict().items(), strict=True):
        assert torch.equal(va, vb), key
    x = _window(a)
    a.eval()
    assert torch.equal(a(x), b.eval()(x))
    assert torch.equal(a(x), a(x))
    c = _build(name, SMALL[name], seed=4)
    assert not torch.equal(a(x), c.eval()(x))


@pytest.mark.parametrize("name", list(SMALL))
def test_swap_mode_applies_the_same_network_to_the_swapped_window(name):
    overrides = dict(SMALL[name])
    if name in WITH_MODES:
        overrides["polarization"] = "swap"
    model = _build(name, overrides).eval()
    x = _window(model)
    raw = model.forward_raw(x)
    assert raw.shape == (5, 1, 4)
    assert torch.allclose(raw[:, 0, :2], model.network(x), atol=1e-6)
    assert torch.allclose(raw[:, 0, 2:], model.network(swap_polarizations(x)), atol=1e-6)
    assert model.network(x).shape == (5, 2)


@pytest.mark.parametrize("name", WITH_MODES)
def test_joint_mode_outputs_both_polarizations_from_one_pass(name):
    model = _build(name, {**SMALL[name], "polarization": "joint"}).eval()
    x = _window(model)
    assert torch.equal(model.forward_raw(x), model.network(x).unsqueeze(1))
    assert model.network(x).shape == (5, 4)


@pytest.mark.parametrize("name", WITH_MODES)
@pytest.mark.parametrize("polarization", ["joint", "swap"])
def test_distortion_mode_subtracts_the_same_network_output(name, polarization):
    symbol = _build(name, {**SMALL[name], "output_mode": "symbol", "polarization": polarization})
    distortion = _build(
        name, {**SMALL[name], "output_mode": "distortion", "polarization": polarization}
    )
    distortion.load_state_dict(symbol.state_dict())
    symbol.eval(), distortion.eval()
    x = _window(symbol)
    left = symbol.context_spec().left
    assert torch.allclose(distortion(x), x[:, left : left + 1] - symbol(x), atol=1e-6)
    assert torch.equal(symbol(x), symbol.forward_raw(x))


@pytest.mark.parametrize("name", list(SMALL))
def test_gradients_reach_every_parameter(name):
    model = _build(name, {**SMALL[name], **({"dropout": 0.0} if name == "triplet_nn" else {})})
    loss = model(_window(model)).square().sum()
    loss.backward()
    for key, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), key


@pytest.mark.parametrize("name", WITH_MODES)
def test_swap_doubles_the_per_pass_operation_count(name):
    joint = _build(name, {**SMALL[name], "polarization": "joint"}).op_count()
    swap = _build(name, {**SMALL[name], "polarization": "swap"}).op_count()
    # the dense output layer shrinks from 4 to 2 outputs; everything else runs twice
    assert swap.real_mults_theoretical < 2 * joint.real_mults_theoretical
    assert swap.real_mults_theoretical > joint.real_mults_theoretical
