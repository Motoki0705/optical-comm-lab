"""Contract tests shared by the six Transformer-family registry names.

Small CPU configurations of every family: registry discovery, deterministic
init, exact-once prediction, Trainer -> best.pt -> load_best round trip, a
short learnability check on the synthetic channel, and a build test for every
``configs/model/*.yaml``.
"""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from optical_comm.data.synthetic import SyntheticChannel, generate_synthetic_dataset
from optical_comm.data.windowing import ScalarNormalization, predict_split
from optical_comm.models.registry import available_models, build_model, model_config_class
from optical_comm.training import Trainer, TrainingConfig, load_best

REPO = Path(__file__).resolve().parents[2]
FAMILY = ("transformer", "masked_transformer", "nleformer", "performer", "preformer", "ltne")
SMALL = dict(left=8, out=16, right=8, d_model=16, n_heads=2, head_dim=8, n_layers=1, d_ff=32)
SMALL_CONFIGS = {
    "transformer": SMALL,
    "masked_transformer": {**SMALL, "mask": True, "mask_rho": 2.6},
    "nleformer": {**SMALL, "n_kv_groups": 1, "effn_hidden": 16},
    "performer": {**SMALL, "n_features": 16},
    "preformer": {**SMALL, "segment_base": 4},
    "ltne": dict(left=4, out=1, right=4, d_model=16, n_heads=2, head_dim=8, n_layers=1, d_ff=32),
}
YAML_KEYS = {"model", "papers", "references", "assumptions", "config"}


def small(name):
    torch.manual_seed(0)
    return build_model(name, SMALL_CONFIGS[name])


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    channel = SyntheticChannel(kappa_rad_per_mw=0.5, isi_taps=(0.05, 1.0, 0.05), snr_db=28.0)
    return generate_synthetic_dataset(
        tmp_path_factory.mktemp("family"), channel, symbols_per_frame=4096, guard_symbols=64
    )


def test_registry_discovers_every_family():
    assert set(FAMILY) <= set(available_models())


@pytest.mark.parametrize("name", FAMILY)
def test_default_config_builds_and_has_the_contract(name):
    model = build_model(name)
    spec = model.context_spec()
    y = model(torch.randn(2, spec.length, 4))
    assert y.shape == (2, spec.out, 4)
    ops = model.op_count()
    assert ops.params == model.num_parameters() > 0
    assert 0 < ops.real_mults_theoretical <= ops.real_mults_executed < ops.flops
    info = model.describe()
    assert info["registry_name"] == name
    assert info["config"] == dataclasses.asdict(model.config)
    json.dumps(info)  # JSON-ready


@pytest.mark.parametrize("name", FAMILY)
def test_init_is_deterministic_given_the_seed(name):
    a, b = small(name).state_dict(), small(name).state_dict()
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a)
    torch.manual_seed(1)
    c = build_model(name, SMALL_CONFIGS[name]).state_dict()
    assert any(not torch.equal(a[k], c[k]) for k in a if a[k].is_floating_point())


@pytest.mark.parametrize("name", FAMILY)
def test_predict_split_recovers_each_eval_position_once(name, dataset):
    test = dataset.load(0.0, "test")
    norm = ScalarNormalization.estimate(dataset.load(0.0, "train"))
    rec = predict_split(small(name), test.inputs(), 1024, normalization=norm)
    assert np.array_equal(rec.coverage, test.eval_mask)
    assert np.all(np.isfinite(rec.symbols[:, 0][rec.coverage]))


@pytest.mark.parametrize("name", FAMILY)
def test_training_reduces_the_loss_and_best_checkpoint_reloads(name, dataset, tmp_path):
    train, val = dataset.load(0.0, "train"), dataset.load(0.0, "val")
    model = small(name)
    cfg = TrainingConfig(
        lr=3e-3, max_epochs=3, batch_positions=512, device="cpu", warmup_epochs=0.2, seed=0
    )
    result = Trainer(model, train, val, cfg, tmp_path / "run").fit()
    log = [
        json.loads(line) for line in (tmp_path / "run" / "train_log.jsonl").read_text().splitlines()
    ]
    assert log[-1]["train_mse"] < log[0]["train_mse"]
    assert result.learned  # best val MSE below zero compensation on the synthetic channel
    assert result.reload_check is not None and result.reload_check["ok"]
    rebuilt, info = load_best(tmp_path / "run" / "checkpoints" / "best.pt")
    assert type(rebuilt) is type(model)
    assert rebuilt.config == model.config
    x = torch.randn(3, model.context_spec().length, 4)
    model.load_state_dict(rebuilt.state_dict())
    assert torch.equal(model.eval()(x), rebuilt(x))


def _yaml_files():
    return sorted((REPO / "configs" / "model").glob("*.yaml"))


@pytest.mark.parametrize("path", _yaml_files(), ids=lambda p: p.name)
def test_every_model_config_file_builds(path):
    doc = yaml.safe_load(path.read_text())
    assert isinstance(doc, dict) and {"model", "config"} <= set(doc) <= YAML_KEYS
    for key in ("papers", "references", "assumptions"):
        assert isinstance(doc.get(key, []), list)
    assert all(isinstance(p, int) for p in doc.get("papers", []))
    cfg_cls = model_config_class(doc["model"])
    assert set(doc["config"]) <= {f.name for f in dataclasses.fields(cfg_cls)}
    model = build_model(doc["model"], doc["config"])
    spec = model.context_spec()
    with torch.no_grad():
        assert model.eval()(torch.randn(2, spec.length, 4)).shape == (2, spec.out, 4)
