"""End-to-end pipeline: fixed data -> Trainer -> best.pt -> label-free prediction -> evaluator.

The synthetic channel has a known Kerr-like distortion, so these tests can check
that learning actually happens (and is detected when it does not).
"""

import json
from dataclasses import dataclass

import numpy as np
import pytest
import torch
from torch import nn

from optical_comm.baselines import dsp_only
from optical_comm.baselines.linear import LinearFitConfig, fit_linear_equalizer
from optical_comm.data.generation import generate_dataset, load_dataset_config
from optical_comm.data.generation import main as generation_main
from optical_comm.data.synthetic import SyntheticChannel, generate_synthetic_dataset
from optical_comm.data.windowing import ScalarNormalization, predict_split
from optical_comm.evaluation.evaluator import evaluate
from optical_comm.models.base import ContextSpec, Equalizer, OpCount
from optical_comm.models.registry import register_model
from optical_comm.training import Trainer, TrainingConfig, load_best


@dataclass(frozen=True)
class PhasePolyConfig:
    left: int = 2
    right: int = 2
    orders: int = 3


@register_model("_test_phase_poly", PhasePolyConfig)
class PhasePoly(Equalizer):
    """2x2 FIR plus centre-tap terms ``x |x|^(2k)`` (a tiny Volterra-like model)."""

    def __init__(self, config: PhasePolyConfig) -> None:
        super().__init__()
        self.config = config
        taps = config.left + 1 + config.right
        weights = torch.zeros(2 * taps + 2 * config.orders, 2, 2)
        weights[config.left, 0, 0] = 1.0  # start as the identity (zero compensation)
        weights[taps + config.left, 1, 0] = 1.0
        self.weights = nn.Parameter(weights)

    def context_spec(self) -> ContextSpec:
        return ContextSpec(self.config.left, 1, self.config.right)

    def forward_raw(self, x):
        z = torch.complex(x[..., 0::2], x[..., 1::2])
        centre = z[:, self.config.left]
        power = centre.abs() ** 2
        terms = [centre * power**k for k in range(1, self.config.orders + 1)]
        features = torch.cat([z[..., 0], z[..., 1], *terms], dim=1)
        y = features @ torch.view_as_complex(self.weights)
        return torch.stack([y[:, 0].real, y[:, 0].imag, y[:, 1].real, y[:, 1].imag], -1)[:, None]

    def op_count(self) -> OpCount:
        n = self.weights.shape[0]
        return OpCount(8.0 * n, 8.0 * n, 16.0 * n, self.weights.numel(), 1)


@dataclass(frozen=True)
class BlockConfig:
    left: int = 3
    out: int = 4
    right: int = 3
    hidden: int = 64


@register_model("_test_block_mlp", BlockConfig)
class BlockMLP(Equalizer):
    output_mode = "distortion"

    def __init__(self, config: BlockConfig) -> None:
        super().__init__()
        self.config = config
        length = config.left + config.out + config.right
        hidden = config.hidden
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(4 * length, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 4 * config.out),
        )  # fmt: skip
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def context_spec(self) -> ContextSpec:
        return ContextSpec(self.config.left, self.config.out, self.config.right)

    def forward_raw(self, x):
        return self.net(x).reshape(x.shape[0], self.config.out, 4)

    def op_count(self) -> OpCount:
        p = sum(q.numel() for q in self.parameters())
        return OpCount(float(p), float(p), 2.0 * p, p, self.config.out)


@dataclass(frozen=True)
class FixedConfig:
    mode: str = "identity"


@register_model("_test_cannot_learn", FixedConfig)
class CannotLearn(Equalizer):
    """Identity or all-zero output; the parameter has no effect on the output."""

    def __init__(self, config: FixedConfig) -> None:
        super().__init__()
        self.config = config
        self.unused = nn.Parameter(torch.zeros(()))

    def context_spec(self) -> ContextSpec:
        return ContextSpec(1, 1, 1)

    def forward_raw(self, x):
        centre = x[:, 1:2]
        return centre * (self.config.mode == "identity") + 0.0 * self.unused

    def op_count(self) -> OpCount:
        return OpCount(0.0, 0.0, 0.0, 1, 1)


CHANNEL = SyntheticChannel(kappa_rad_per_mw=0.5, isi_taps=(0.05, 1.0, 0.05), snr_db=28.0)


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    return generate_synthetic_dataset(
        tmp_path_factory.mktemp("pipeline"), CHANNEL, symbols_per_frame=4096, guard_symbols=64
    )


def _cfg(**overrides):
    base = dict(lr=1e-2, max_epochs=10, batch_positions=256, device="cpu", warmup_epochs=0.5)
    return TrainingConfig(**{**base, **overrides})


def test_learns_known_nonlinear_distortion(dataset, tmp_path):
    train, val, test = (dataset.load(0.0, s) for s in ("train", "val", "test"))
    torch.manual_seed(0)
    result = Trainer(PhasePoly(PhasePolyConfig()), train, val, _cfg(), tmp_path).fit()
    assert result.learned and result.best_val_ratio < 0.5
    _, _, linear = fit_linear_equalizer(train, val, LinearFitConfig(taps=5))
    assert result.best_val_mse < 0.5 * linear["best_val_mse"], "only linear gain was learned"
    model, info = load_best(tmp_path / "checkpoints" / "best.pt")
    norm = ScalarNormalization.from_dict(info["normalization"])
    test_metrics = evaluate(predict_split(model, test.inputs(), normalization=norm), test)
    ref = evaluate(dsp_only.recover(test.inputs()), test)
    assert test_metrics["mse_ratio"] < 0.5 and test_metrics["q_db"] > ref["q_db"]


def test_overfits_a_small_noise_free_subset(tmp_path):
    handle = generate_synthetic_dataset(
        tmp_path / "data", SyntheticChannel(kappa_rad_per_mw=0.5, snr_db=60.0),
        frames={"train": 1, "val": 1, "test": 1}, symbols_per_frame=320, guard_symbols=32,
    )  # fmt: skip
    train, val = handle.load(0.0, "train"), handle.load(0.0, "val")
    torch.manual_seed(0)
    model = BlockMLP(BlockConfig(left=2, out=1, right=2, hidden=128))
    cfg = _cfg(lr=3e-3, max_epochs=150, batch_positions=32, patience=150)
    Trainer(model, train, val, cfg, tmp_path / "run").fit()
    lines = [json.loads(x) for x in (tmp_path / "run" / "train_log.jsonl").read_text().splitlines()]
    assert lines[0]["train_mse_ratio"] > 0.5 and lines[-1]["train_mse_ratio"] < 0.05


@pytest.mark.parametrize("out", [1, 4])
def test_end_to_end_with_exact_coverage(dataset, tmp_path, out):
    train, val, test = (dataset.load(0.0, s) for s in ("train", "val", "test"))
    torch.manual_seed(0)
    model = BlockMLP(BlockConfig(left=3, out=out, right=3))
    result = Trainer(model, train, val, _cfg(lr=3e-3, max_epochs=6), tmp_path).fit()
    assert result.reload_check["ok"] and result.learned
    fresh, info = load_best(tmp_path / "checkpoints" / "best.pt")
    assert info["dataset_id"] == test.dataset_id
    recovered = predict_split(
        fresh, test.inputs(), normalization=ScalarNormalization.from_dict(info["normalization"])
    )
    assert np.array_equal(recovered.coverage, test.eval_mask)
    metrics = evaluate(recovered, test)
    assert metrics["ber"]["total"]["bits"] == int(test.eval_mask.sum()) * 2 * 4
    assert metrics["split"] == "test" and metrics["method"] == "_test_block_mlp"
    json.dumps(metrics, allow_nan=False)


@pytest.mark.parametrize("mode", ["identity", "zeros"])
def test_models_that_cannot_learn_are_flagged(dataset, tmp_path, mode):
    train, val = dataset.load(0.0, "train"), dataset.load(0.0, "val")
    result = Trainer(CannotLearn(FixedConfig(mode)), train, val, _cfg(max_epochs=2), tmp_path).fit()
    assert result.learned is False
    summary = json.loads((tmp_path / "train_summary.json").read_text())
    assert summary["learned"] is False and "learned_tolerance" in summary["learned_rule"]
    if mode == "identity":  # float rounding alone may put the ratio a hair below 1
        assert abs(result.learned_margin) < 1e-6 < result.learned_tolerance
    else:
        assert result.learned_margin < 0


def test_real_simulator_tiny_dataset(tmp_path):
    """The fixed-data path with the physical simulator (3-span test channel, CPU)."""
    cfg = load_dataset_config("tiny")
    generation_main(["--config", "tiny", "--root", str(tmp_path), "--device", "cpu"])
    handle = generate_dataset(cfg, root=tmp_path, device="cpu", log=lambda _m: None)
    assert len(handle.manifest["generations"]) == 1, "the second call must only verify"
    assert handle.manifest["regeneration_command"].endswith("configs/dataset/tiny.yaml")
    for power in cfg.launch_powers_dbm:
        val = handle.load(power, "val", load_rx_predsp=True)
        metrics = evaluate(dsp_only.recover(val.inputs()), val)
        assert metrics["mse_ratio"] == pytest.approx(1.0) and metrics["ber"]["total"]["bits"] > 0
        assert val.rx_predsp is not None and val.rx_predsp.shape[0] == 1
        assert val.meta["simulator"] == "optical_comm.simulation.pipeline.simulate_frame"
        assert val.meta["frames"][0]["launch_power_dbm"] == power
