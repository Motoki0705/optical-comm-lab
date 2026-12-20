"""End-to-end runner checks on the tiny physical test dataset (CPU)."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pytest
import torch
import yaml

from optical_comm.experiments.runner import run
from optical_comm.experiments.spec import load_experiment
from optical_comm.experiments.tracking import write_progress
from optical_comm.experiments.verification import recheck_run
from optical_comm.models.base import ContextSpec, Equalizer, OpCount
from optical_comm.models.registry import register_model


@dataclass(frozen=True)
class _RunnerToyConfig:
    half: int = 3
    hidden: int = 8


@register_model("_runner_toy", _RunnerToyConfig)
class _RunnerToy(Equalizer):
    output_mode = "distortion"

    def __init__(self, config: _RunnerToyConfig) -> None:
        super().__init__()
        self.config = config
        width = (2 * config.half + 1) * 4
        self.net = torch.nn.Sequential(
            torch.nn.Flatten(), torch.nn.Linear(width, config.hidden), torch.nn.Tanh(),
            torch.nn.Linear(config.hidden, 4),
        )  # fmt: skip

    def context_spec(self) -> ContextSpec:
        return ContextSpec(self.config.half, 1, self.config.half)

    def forward_raw(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).unsqueeze(1)

    def op_count(self) -> OpCount:
        width = (2 * self.config.half + 1) * 4
        mults = width * self.config.hidden + self.config.hidden * 4
        return OpCount(mults, mults, 2 * mults, self.num_parameters(), 1)


@pytest.fixture()
def roots(tmp_path, monkeypatch):
    monkeypatch.setenv("NLC_DATASET_ROOT", str(tmp_path / "datasets"))
    monkeypatch.setenv("NLC_OUTPUTS_ROOT", str(tmp_path / "outputs"))
    return tmp_path


def _experiment(tmp_path) -> list:
    model_file = tmp_path / "toy.yaml"
    model_file.write_text(yaml.safe_dump({"model": "_runner_toy", "config": {"half": 3}}))
    exp = {
        "track": "common_comparison",
        "defaults": {
            "dataset": "tiny",
            "training_overrides": {
                "max_epochs": 2,
                "lr_selection_epochs": 1,
                "lr_candidates": [3e-3, 1e-3],
                "batch_positions": 512,
                "max_wall_time_s": 120,
            },
        },  # fmt: skip
        "powers": [3.0],
        "runs": [
            {"name": "dsp_only", "method": "dsp_only"},
            {"name": "linear", "method": "linear", "method_options": {"taps": 5}},
            {
                "name": "dbp",
                "method": "dbp",
                "method_options": {"steps_per_span": 2, "xi_grid": [0.5, 1.0]},
            },
            {"name": "toy", "method": "learned", "model_config": str(model_file), "papers": [2]},
        ],
    }
    path = tmp_path / "exp.yaml"
    path.write_text(yaml.safe_dump(exp))
    return load_experiment(path)


@pytest.mark.slow
def test_runner_executes_all_methods_and_rechecks(roots):
    specs = _experiment(roots)
    assert [s.name for s in specs] == [
        "dsp_only__p+3.0dBm", "linear__p+3.0dBm", "dbp__p+3.0dBm", "toy__p+3.0dBm",
    ]  # fmt: skip
    for spec in specs:
        record = run(spec, device="cpu")
        assert record["status"] == "complete"
        d = spec.run_dir
        for name in ("config.yaml", "provenance.json", "metrics/val.json", "metrics/test.json",
                     "metrics/val_raw.json", "metrics/test_raw.json",
                     "complexity.json", "predictions_sample.npz"):  # fmt: skip
            assert (d / name).is_file(), name
        test = json.loads((d / "metrics" / "test.json").read_text())
        assert test["split"] == "test" and test["ber"]["total"]["bits"] > 0
    toy = specs[-1]
    summary = json.loads((toy.run_dir / "train_summary.json").read_text())
    assert summary["reload_check"]["ok"]
    assert (toy.run_dir / "lr_selection.json").is_file()
    check = recheck_run(toy, device="cpu")
    assert check["bit_errors_identical"]
    # A completed run is not re-executed.
    assert run(toy, device="cpu")["status"] == "complete"
    table = write_progress()
    assert set(table["status"]) <= {"complete", "not_run"}
    sample = np.load(toy.run_dir / "predictions_sample.npz")
    assert sample["recovered"].shape == sample["tx"].shape


def test_unfinished_run_directory_is_not_overwritten(roots):
    spec = _experiment(roots)[0]
    spec.run_dir.mkdir(parents=True)
    (spec.run_dir / "partial.txt").write_text("x")
    with pytest.raises(FileExistsError):
        run(spec, device="cpu")


def test_gain_correction_unbiases_shrunk_outputs():
    from optical_comm.data.schema import RecoveredSymbols
    from optical_comm.experiments.runner import apply_gain, fit_gain

    rng = np.random.default_rng(0)
    rows, n = 2, 4096
    x = rng.choice([-3, -1, 1, 3], (rows, 2, n)) + 1j * rng.choice([-3, -1, 1, 3], (rows, 2, n))
    x = (x / np.sqrt(10)).astype(np.complex64)
    a = np.array([0.8 + 0.1j, 0.9 - 0.05j])
    noise = 0.05 * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape))
    y = (a[None, :, None] * x + noise).astype(np.complex64)
    mask = np.zeros((rows, n), dtype=bool)
    mask[:, 100:-100] = True
    y[:, :, ~mask[0]] = np.nan

    class _Split:
        eval_mask = mask
        tx = x

    meta = {"dataset_id": "d", "split": "val", "power_dbm": 0.0, "method": "m"}
    rec = RecoveredSymbols(symbols=y, coverage=mask.copy(), meta=meta)
    gains = fit_gain(rec, _Split())
    np.testing.assert_allclose(gains, a, atol=5e-3)
    fixed = apply_gain(rec, gains).symbols
    assert np.isnan(fixed[:, :, ~mask[0]]).all()
    expected = y / np.asarray(gains)[None, :, None]
    np.testing.assert_allclose(fixed[:, :, mask[0]], expected[:, :, mask[0]], rtol=1e-5)


@pytest.mark.slow
def test_runner_on_ofdm_rows(roots):
    """OFDM rows (guard 0): DSP-only, DBP through the OFDM receiver, a zero-padded learned model."""
    model_file = roots / "toy.yaml"
    model_file.write_text(yaml.safe_dump({"model": "_runner_toy", "config": {"half": 3}}))
    exp = {
        "track": "paper_reproduction",
        "defaults": {
            "dataset": "ofdm_tiny",
            "training_overrides": {
                "max_epochs": 2, "lr_selection_epochs": 1, "lr_candidates": [1e-3],
                "batch_positions": 392, "max_wall_time_s": 120, "pad_mode": "zero",
            },
        },  # fmt: skip
        "powers": [4.0],
        "runs": [
            {"name": "dsp_only", "method": "dsp_only"},
            {
                "name": "dbp",
                "method": "dbp",
                "method_options": {"steps_per_span": 1, "xi_grid": [0.5, 1.0]},
            },
            {"name": "toy", "method": "learned", "model_config": str(model_file)},
        ],
    }  # fmt: skip
    path = roots / "exp_ofdm.yaml"
    path.write_text(yaml.safe_dump(exp))
    for spec in load_experiment(path):
        record = run(spec, device="cpu")
        assert record["status"] == "complete", spec.name
        test = json.loads((spec.run_dir / "metrics" / "test.json").read_text())
        assert test["n_positions"] == 16 * 196  # every data subcarrier of the test frame
    dbp = json.loads(
        (roots / "outputs/paper_reproduction/dbp__p+4.0dBm/complexity.json").read_text()
    )
    # Eq. 9 counts per DAC sample; per data symbol it grows by the frame overheads
    assert dbp["rmps_theoretical_per_pol_symbol"] > dbp_rmps_per_sample(roots)


def dbp_rmps_per_sample(roots) -> float:
    from optical_comm.experiments.runner import dbp_rmps
    from optical_comm.simulation.channels import load_channel

    return dbp_rmps(load_channel("ofdm_test_16qam_20gsps_2x100km"), 1, 2)


def test_extended_plan_and_protocol(roots):
    from dataclasses import replace

    from optical_comm.experiments.spec import result_status
    from optical_comm.reporting.focus import training_conditions
    from optical_comm.reporting.records import read_record
    from optical_comm.reporting.tables import References
    from optical_comm.training.config import load_training_config

    originals = {
        s.name: s for s in load_experiment("configs/experiment/common_comparison/learned.yaml")
    }
    extended = load_experiment("configs/experiment/common_extended/learned.yaml")
    assert len(extended) == 20
    records = []
    for spec in extended:
        base = originals[spec.name]
        cfg = load_training_config(spec.training, spec.training_overrides)
        assert cfg.schedule_epochs == 400 and cfg.lr in (0.001, 0.003)
        assert spec == replace(
            base,
            track="common_extended",
            experiment_file=spec.experiment_file,
            lr_selection=False,
            training_overrides={
                **base.training_overrides,
                "lr": cfg.lr,
                "max_epochs": 400,
                "max_wall_time_s": 28800,
            },
        )
        records.append(read_record(spec.track, spec.name, spec.run_dir, spec, True))
    table = training_conditions(records, References(records))
    assert set(table.protocol_check) == {"declared exception only"}
    assert set(table.lr_selection_epochs) == {0}
    assert list(table.original_run) == [f"common_comparison/{s.name}" for s in extended]
    records[0].config["training_config"] = {"patience": 16, "max_epochs": 300}
    check = training_conditions(records[:1], References([])).protocol_check.iloc[0]
    assert check.startswith("UNDECLARED") and "patience" in check and "max_epochs" in check
    assert result_status("common_extended", "early_stopping") == "complete"
    assert result_status("common_extended", "time_limit") == "capped"
    assert result_status("common_comparison", "time_limit") == "complete"


def test_extended_fixed_lr_and_capped_result(roots, monkeypatch):
    from contextlib import nullcontext
    from dataclasses import replace

    from optical_comm.data.generation import dataset_id_for, load_dataset_config
    from optical_comm.evaluation.comparison import collect
    from optical_comm.experiments import runner
    from optical_comm.experiments.tracking import row_for
    from optical_comm.reporting.records import read_record
    from optical_comm.reporting.tables import runs_table
    from optical_comm.simulation.channels import load_channel

    monkeypatch.setattr(runner, "gpu_lock", nullcontext)
    monkeypatch.setattr(runner, "select_learning_rate", lambda *args: pytest.fail("LR trial"))
    base = _experiment(roots)[-1]
    data = load_dataset_config(base.dataset)
    parent = base.run_dir / "lr_selection.json"
    parent.parent.mkdir(parents=True)
    source = {
        "dataset_id": dataset_id_for(data, load_channel(data.channel)),
        "power_dbm": base.power_dbm,
        "seed": base.seed,
        "selected_lr": 0.003,
    }
    parent.write_text(json.dumps(source))
    spec = replace(
        base,
        track="common_extended",
        lr_selection=False,
        training_overrides={**base.training_overrides, "lr": 0.003},
    )
    wrong = replace(spec, training_overrides={**spec.training_overrides, "lr": 0.001})
    with pytest.raises(ValueError, match="fixed LR"):
        runner._run_learned(runner.RunContext(wrong, "cpu"))
    assert run(spec, device="cpu")["status"] == "capped"
    assert run(spec, device="cpu")["status"] == "capped"
    assert json.loads(parent.read_text()) == source
    record = read_record(spec.track, spec.name, spec.run_dir, spec, True)
    assert not record.complete and record.status == "capped"
    assert record.config["training_config"]["lr"] == 0.003
    assert record.config["reload_check"]["ok"] and record.test and record.complexity
    assert record.lr_selection["trial_epochs"] == 0
    assert f"common_comparison/{spec.name}/lr_selection.json" in record.lr_selection["selection"]
    assert not (spec.run_dir / "lr_selection").exists()
    rows = collect(spec.run_dir.parents[1])
    for row in (
        row_for(spec),
        runs_table([record]).iloc[0],
        rows[rows.track == spec.track].iloc[0],
    ):
        assert row["original_run"] == f"common_comparison/{spec.name}"
        assert row["status"] == "capped"
        assert row["stop_reason"] == "max_epochs"
