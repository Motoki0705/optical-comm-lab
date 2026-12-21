"""Resolve the original plans and exercise only tiny CPU variants in temporary directories."""

import json
import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import yaml

from optical_comm.data.storage import load_config_mapping
from optical_comm.forward import paper, train
from optical_comm.forward.complexity import linear_operator_mults
from optical_comm.forward.data import ForwardDatasetConfig, power_dir
from optical_comm.forward.link import reference_steps
from optical_comm.forward.models import MODELS
from optical_comm.forward.train import ModelSpec, load_training_config
from optical_comm.simulation.config import load_channel_config

PAPER = Path(__file__).resolve().parents[2] / "configs" / "forward" / "paper"
PLANS = sorted(PAPER.glob("*.yaml"))


def test_paper_inventory() -> None:
    assert {"co_lstm", "kno", "fdd_bilstm"} <= {file.stem for file in PLANS}
    plans = [load_config_mapping(file, "forward/paper")[0] for file in PLANS]
    assert len({plan["study"] for plan in plans}) == len(plans)
    assert len({plan["dataset"]["root_seed"] for plan in plans}) == len(plans)


@pytest.mark.parametrize("path", PLANS, ids=[file.stem for file in PLANS])
def test_paper_plan(path: Path) -> None:
    plan, _ = load_config_mapping(path, "forward/paper")
    assert set(plan) == {
        "study",
        "track",
        "channel",
        "dataset",
        "model",
        "training",
        "training_spans",
    }
    assert plan["track"] == "paper" and 1 <= plan["study"] <= 15
    name = f"paper_{path.stem}"
    channel = plan["channel"]
    training = plan["training"]
    assert set(channel) == set(training) == {"base", "overrides"}
    link = load_channel_config(channel["base"]).with_overrides(channel["overrides"], name)
    cfg = replace(load_training_config(training["base"]), **training["overrides"])
    data = ForwardDatasetConfig.from_mapping(plan["dataset"])
    resolved = paper.load_plan(path.stem)
    assert resolved.channel == replace(link, description="")
    assert resolved.channel.config_hash() == link.config_hash()
    assert (resolved.dataset, resolved.training) == (data, cfg)
    assert resolved.dataset_id == paper.load_plan(path).dataset_id
    assert resolved.dataset_id.startswith(f"{data.name}-")
    assert data.channel == link.name and data.name == f"fwd_{name}"
    assert set(data.splits) == {"train", "val", "test"}
    assert len({power_dir(p) for p in cfg.powers_dbm}) == len(cfg.powers_dbm)
    for split in data.splits.values():
        assert split.powers_dbm == tuple(cfg.powers_dbm)
        if link.signal.n_channels > 1:
            bins = split.symbols * link.signal.channel_spacing_ghz / link.signal.symbol_rate_gbaud
            assert math.isclose(bins, round(bins), abs_tol=1e-9)

    spans = plan["training_spans"]
    if spans != "all":
        assert spans and all(0 <= i < link.fiber.n_spans for i in spans)
    spec = ModelSpec(**plan["model"])
    assert spec.name == path.stem
    for candidate in spec.candidates():
        MODELS[spec.model][1](**candidate)
    # A step cap alone need not give a uniform reference grid.
    step = link.ssfm.max_step_km
    assert step is not None
    for power in cfg.powers_dbm:
        steps = reference_steps(link, power)
        assert len(steps) == round(link.fiber.span_length_km / step)
        assert steps == pytest.approx(step * 1000)


@pytest.mark.parametrize(
    ("name", "study", "model", "powers_dbm", "scales_mw"),
    [
        ("co_lstm", 9, "co_lstm", [0.0], [1.0]),
        # Nominal normalization levels, not exact conversions from dBm.
        ("kno", 13, "kno", [-3.0, 0.0, 3.0, 6.0], [0.5, 1.0, 2.0, 4.0]),
        (
            "fdd_bilstm",
            3,
            "bilstm",
            [10 * math.log10(p) for p in (0.1, 0.25, 0.5, 1.0, 2.0)],
            [0.5, 1.25, 2.5, 5.0, 10.0],  # Sum over five WDM channels.
        ),
    ],
)
def test_paper_study_contract(
    name: str, study: int, model: str, powers_dbm: list[float], scales_mw: list[float]
) -> None:
    plan, _ = load_config_mapping(PAPER / f"{name}.yaml", "forward/paper")
    spec = ModelSpec(**plan["model"])
    assert (plan["study"], spec.name, spec.model) == (study, name, model)
    training = plan["training"]
    cfg = replace(load_training_config(training["base"]), **training["overrides"])
    assert cfg.powers_dbm == pytest.approx(powers_dbm, abs=1e-12)
    assert list(cfg.scale_powers_mw) == scales_mw
    assert cfg.scale == pytest.approx(math.sqrt(1e-3 * sum(scales_mw) / (2 * len(scales_mw))))
    assert plan["training_spans"] == ([0] if study == 3 else "all")


def test_paper_fdd_fft_counting_constraint() -> None:
    """Keep the current radix-2 limitation visible until the paper evaluation PR."""
    plan, _ = load_config_mapping(PAPER / "fdd_bilstm.yaml", "forward/paper")
    channel = plan["channel"]
    link = load_channel_config(channel["base"]).with_overrides(channel["overrides"])
    assert link.amplifier.ase is False
    assert plan["model"]["config"]["fdd"] is True
    assert link.signal.n_channels == link.fiber.n_spans == 5
    data = ForwardDatasetConfig.from_mapping(plan["dataset"])
    length = data.splits["test"].symbols * link.signal.sps_sim
    assert length == 81920
    with pytest.raises(ValueError, match="power-of-two FFT length"):
        linear_operator_mults(length)


@pytest.fixture
def tiny_plan(tmp_path, monkeypatch):
    monkeypatch.setenv("NLC_OUTPUTS_ROOT", str(tmp_path / "outputs"))
    monkeypatch.setenv("NLC_DATASET_ROOT", str(tmp_path / "datasets"))

    def make(name, test_symbols=1024, *, test_frames=1, omit_fdd=False):
        values, _ = load_config_mapping(name, "forward/paper")
        channel = values["channel"]["overrides"]
        channel.setdefault("fiber", {}).update(n_spans=2, span_length_km=1.0)
        channel["ssfm"].update(max_step_km=1.0, max_nonlinear_phase_deg=5.0)
        model = values["model"]["config"]
        if omit_fdd:
            del model["fdd"]
        if name == "kno":
            model.update(width=4, layers=1, block=64, pad=8)
        else:
            model.update(hidden=4, layers=1)
        if name == "fdd_bilstm":
            # Keep all five carriers and a non-radix-2 FFT on the shorter frame.
            channel["signal"]["channel_spacing_ghz"] = 1707 * 30 / 1024
        for split, spec in values["dataset"]["splits"].items():
            spec.update(
                frames=2 if split == "train" else 1,
                symbols=test_symbols if split == "test" else 1024,
            )
        values["dataset"]["splits"]["test"]["frames"] = test_frames
        values["training"]["overrides"].update(
            batch_positions=128,
            learning_rates=[0.001, 0.003],
            max_updates=2,
            candidate_updates=1,
            validation_interval=1,
        )
        path = tmp_path / f"{name}.yaml"
        path.write_text(yaml.safe_dump(values))
        paper.main(["--plan", str(path), "generate", "--device", "cpu"])
        return path, tmp_path / "outputs/forward/paper" / name

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield make
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("symbols", [1024, 4096])
def test_kno_paper_run(tiny_plan, tmp_path, symbols):
    path, out = tiny_plan("kno", symbols, omit_fdd=symbols == 1024)
    plan = paper.load_plan(path)
    manifest = json.loads((tmp_path / "datasets" / plan.dataset_id / "manifest.json").read_text())
    assert manifest["channel"] == plan.channel.to_dict()
    assert "optical_comm.forward.paper --plan" in manifest["regenerate"]
    assert paper.generate(plan, "cpu") == plan.dataset_id
    argv = ["--plan", str(path), "train", "--device", "cpu"]
    paper.main(argv)
    status = json.loads((out / "run_status.json").read_text())
    summary = json.loads((out / "train_summary.json").read_text())
    config = json.loads((out / "config.json").read_text())
    assert status["status"] == "complete"
    assert status["track"] == config["track"] == summary["track"] == "paper"
    assert summary["dataset_id"] == config["dataset_id"] == plan.dataset_id
    assert config["channel"] == manifest["channel"]
    assert config["training"]["seed"] == 0 and config["training"]["max_updates"] == 2
    assert config["dataset"] == manifest["config"]
    assert config["candidates"] == [summary["best"]["config"]]
    assert summary["best"]["config"]["fdd"] is False
    assert summary["updates"] == len(summary["candidates"]) == 2
    assert summary["reload_check"]["matched"]
    assert summary["train_positions"] == 4 * 2 * 2 * 1024
    for power in (-3.0, 0.0, 3.0, 6.0):
        rec = json.loads((out / power_dir(power) / "metrics.json").read_text())
        assert rec["track"] == "paper" and rec["dataset_id"] == plan.dataset_id
        assert rec["split"] == "test" and rec["power_dbm"] == power
        assert rec["provenance"]["validation"] == summary["reload_check"]["validation"]
        assert rec["complexity"]["total"] > 0
        for key in ("one_step", "chained", "chained_without_ase"):
            assert [row["span"] for row in rec[key]] == [1, 2]
            assert all(math.isfinite(row["nmse"]) for row in rec[key])
        if symbols == 1024:
            assert not rec["transmission"] and "guard" in rec["transmission_skipped"]
        else:
            for receiver in ("dbp", "cdc"):
                paired = rec["transmission"][receiver]["paired"]
                assert "delta_q_status" in paired and math.isfinite(paired["delta_snr_db"])
    assert not (tmp_path / "outputs/forward/common").exists()
    with pytest.raises(FileExistsError):
        paper.main(argv)


def test_kno_rejects_swapped_test_seeds_on_reuse_and_evaluation(tiny_plan, tmp_path):
    path, out = tiny_plan("kno", test_frames=2)
    plan = paper.load_plan(path)
    file = tmp_path / "datasets" / plan.dataset_id / "manifest.json"
    manifest = json.loads(file.read_text())
    frames = manifest["files"]["p-3.0dBm/test.h5"]["frames"]
    frames[0]["seed"], frames[1]["seed"] = frames[1]["seed"], frames[0]["seed"]
    file.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="seed"):
        paper.generate(plan, "cpu")
    with pytest.raises(ValueError, match="seed"):
        paper.main(["--plan", str(path), "train", "--device", "cpu"])
    assert json.loads((out / "train_summary.json").read_text())["reload_check"]["matched"]
    assert json.loads((out / "run_status.json").read_text())["status"] == "failed"
    assert not list(out.rglob("metrics.json"))


@pytest.mark.parametrize("name", ["co_lstm", "fdd_bilstm"])
def test_pending_paper_evaluation(tiny_plan, tmp_path, name):
    path, out = tiny_plan(name, omit_fdd=name == "fdd_bilstm")
    plan = paper.load_plan(path)
    # Even missing test data must not interfere with candidate selection or best reload.
    for file in (tmp_path / "datasets" / plan.dataset_id).glob("*/test.h5"):
        file.unlink()
    with pytest.raises(NotImplementedError, match="研究固有評価は未実装"):
        paper.main(["--plan", str(path), "train", "--device", "cpu"])
    status = json.loads((out / "run_status.json").read_text())
    summary = json.loads((out / "train_summary.json").read_text())
    assert status["status"] == "failed" and "研究固有評価は未実装" in status["error"]
    assert summary["best"]["config"]["fdd"] is True
    assert summary["evaluation_status"] == "not_implemented"
    assert summary["reload_check"]["matched"] and (out / "best.pt").is_file()
    assert not list(out.rglob("metrics.json"))
    rows = 2 * len(plan.training.powers_dbm) * (1 if name == "fdd_bilstm" else 2)
    assert summary["train_positions"] == rows * 1024
    assert summary["epochs"] == 2 * 128 / (rows * 1024)
    if name == "fdd_bilstm":
        args = (plan.training, plan.channel)
        full = train.load_examples(plan.dataset_id, "train", *args, fdd=True, device="cpu")
        first = train.load_examples(
            plan.dataset_id, "train", *args, fdd=True, device="cpu", training_spans=[0]
        )
        assert torch.equal(first.inputs, full.inputs[::2])
        assert torch.equal(first.targets, full.targets[::2])
        val = train.load_examples(plan.dataset_id, "val", *args, fdd=True, device="cpu")
        model, _ = train.load_best(out / "best.pt")
        assert train.validate(model, val, 128) == summary["reload_check"]["validation"]


@pytest.mark.parametrize("spans", [[], [0, 0], [-1], [20], [False], "first"])
def test_reject_invalid_training_spans(tmp_path, spans):
    values, _ = load_config_mapping("kno", "forward/paper")
    values["training_spans"] = spans
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="training_spans"):
        paper.load_plan(path)
