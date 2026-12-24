"""Resolve the original plans and exercise only tiny CPU variants in temporary directories."""

import csv
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from optical_comm.data.storage import load_config_mapping
from optical_comm.dsp import chain as dsp
from optical_comm.forward import evaluate, paper, physics, runner, single_polarization, train
from optical_comm.forward.complexity import linear_operator_mults
from optical_comm.forward.data import ForwardDatasetConfig, power_dir
from optical_comm.forward.link import ForwardLink, reference_steps
from optical_comm.forward.models import MODELS
from optical_comm.forward.paper_studies import IMDD_PLANS, TRANSFORMER_PLANS
from optical_comm.forward.single_polarization import SECTION
from optical_comm.forward.train import ModelSpec, load_training_config
from optical_comm.simulation.channels import load_channel
from optical_comm.simulation.config import load_channel_config

PAPER = Path(__file__).resolve().parents[2] / "configs" / "forward" / "paper"
PLANS = sorted(PAPER.glob("*.yaml"))
CGAN = {"cgan", "cgan_1000km"}
LINK = {*CGAN, *IMDD_PLANS}  # whole-link maps, whose teachers keep no span fields
UNPAIRED = {"pino"}  # trained on launch signals, without a training teacher
SCALAR = {"fno", "ofdm_transformer", *LINK, *UNPAIRED}  # single-polarization studies
# The one stored power of a test sweep.
OWN_TEST = {"param_seq2seq": 3.5} | dict.fromkeys(SCALAR - set(IMDD_PLANS), 0.0)
OWN_TEST |= {"ofdm_transformer": 4.0}


def test_paper_inventory() -> None:
    assert {"co_lstm", "kno", "fdd_bilstm"} <= {file.stem for file in PLANS}
    plans = [paper.read_plan(file)[0] for file in PLANS]
    several = {
        1: set(IMDD_PLANS),
        2: CGAN,
        8: set(TRANSFORMER_PLANS),
        15: {"seno", "seno_p10", "seno_d120"},
    }
    other = [plan["study"] for plan in plans if plan["study"] not in several]
    assert len(set(other)) == len(other)
    assert {plan["study"] for plan in plans} == set(paper.STUDIES) == set(range(1, 16))
    for study, names in several.items():
        assert {plan["model"]["name"] for plan in plans if plan["study"] == study} == names
    # Only a plan with a base shares its seeds, and in study 8 also the teachers.
    shared = {plan["model"]["name"]: plan["base"] for plan in plans if "base" in plan}
    assert shared == {
        **dict.fromkeys(set(TRANSFORMER_PLANS) - {"fdd_transformer"}, "fdd_transformer"),
        **dict.fromkeys(set(IMDD_PLANS) - {"direct_bilstm"}, "direct_bilstm"),
    }
    teachers = {name: paper.load_plan(name).dataset_id for name in shared}
    assert len({teachers[name] for name in TRANSFORMER_PLANS if name in shared}) == 1
    assert len({teachers[name] for name in IMDD_PLANS if name in shared}) == 5
    assert len({plan["dataset"]["root_seed"] for plan in plans}) == len(plans) - len(shared)


@pytest.mark.parametrize("path", PLANS, ids=[file.stem for file in PLANS])
def test_paper_plan(path: Path) -> None:
    plan, _ = paper.read_plan(path)
    assert set(plan) - {"base"} == {
        "study",
        "track",
        "channel",
        "dataset",
        "model",
        "training",
        "training_spans",
    }
    assert plan["track"] == "paper" and 1 <= plan["study"] <= 15
    name = f"paper_{plan.get('base', path.stem)}"
    channel = plan["channel"]
    training = plan["training"]
    scalar = path.stem in SCALAR
    assert set(training) == {"base", "overrides"}
    assert set(channel) == {"base", "overrides"} | ({SECTION} if scalar else set())
    link = load_channel(channel["base"]).with_overrides(channel["overrides"], name)
    cfg = replace(load_training_config(training["base"]), **training["overrides"])
    data = ForwardDatasetConfig.from_mapping(plan["dataset"])
    resolved = paper.load_plan(path.stem)
    if scalar:
        link = single_polarization.SCALAR[type(link)].wrap(link, channel[SECTION])
        cfg = train.ScalarTrainingConfig(**vars(cfg))
    assert resolved.channel == replace(link, description="")
    assert resolved.channel.config_hash() == link.config_hash()
    assert (resolved.dataset, resolved.training) == (data, cfg)
    assert resolved.dataset_id == paper.load_plan(path).dataset_id
    assert resolved.dataset_id.startswith(f"{data.name}-")
    assert data.channel == link.name and data.name == f"fwd_{name}"
    assert set(data.splits) == {"val", "test"} | (set() if path.stem in UNPAIRED else {"train"})
    assert len({power_dir(p) for p in cfg.powers_dbm}) == len(cfg.powers_dbm)
    for role, split in data.splits.items():
        # A test sweep stores no span fields, and one power key for all its powers.
        own_test = role == "test" and path.stem in OWN_TEST
        expected = (OWN_TEST[path.stem],) if own_test else tuple(cfg.powers_dbm)
        assert split.powers_dbm == expected
        assert split.store_spans is not (own_test or path.stem in LINK)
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
        if path.stem == "seno_p10":
            assert len(steps) == 810 and 0 < steps.min() < steps.max() <= 100
            assert steps.sum() == pytest.approx(80000)
            continue
        if scalar:
            # The common rule of 0.05 degrees and 1 km. The step check covers these studies.
            assert steps.max() <= 1000 + 1e-9 and link.ssfm.max_nonlinear_phase_deg == 0.05
            assert steps.sum() == pytest.approx(1000 * link.fiber.span_length_km)
            assert paper.STUDIES[plan["study"]].step_rule is not None
            continue
        if path.stem == "param_seq2seq" and power > 1.5:
            # Above 1.5 dBm the phase limit also shortens the first steps of the span.
            assert 800 < len(steps) < 950 and steps.max() <= 100 + 1e-9
            assert steps.sum() == pytest.approx(80000)
            continue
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


def test_a_plan_without_a_model_belongs_to_no_study(tmp_path: Path) -> None:
    """Also where the study has no baseline, whose name is then None as well."""
    path = tmp_path / "plan.yaml"
    for name, study in (("kno", 13), ("fdd_transformer", 8)):
        plan = paper.load_plan(name)
        with pytest.raises(ValueError, match=f"study {study} requires"):
            paper.STUDIES[study].check(replace(plan, model=replace(plan.model, model=None)))
        plan.source["model"]["model"] = None
        path.write_text(yaml.safe_dump(plan.source))
        with pytest.raises(ValueError, match="unsupported paper track, study or model"):
            paper.load_plan(path)


def test_paper_fdd_fft_counting_constraint() -> None:
    """Study 3 must bypass the unchanged radix-2 counting rule."""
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


def test_counted_studies_need_power_of_two_frames(tmp_path: Path) -> None:
    """Other lengths are valid frames, but the radix-2 rule cannot count them."""
    path = tmp_path / "plan.yaml"
    for name, study in (("kno", 13), ("fdd_bilstm", None)):
        values, _ = load_config_mapping(name, "forward/paper")
        for split in values["dataset"]["splits"].values():
            split["symbols"] = 15360  # 25600 bins between the carriers of study 3
        values["channel"]["overrides"].get("signal", {}).pop("channel_spacing_ghz", None)
        path.write_text(yaml.safe_dump(values))
        if study:
            with pytest.raises(ValueError, match="study 13 counts multiplications"):
                paper.load_plan(path)
        else:
            assert paper.load_plan(path).dataset.splits["test"].symbols == 15360


@pytest.mark.parametrize(("name", "study"), [("direct_bilstm", 1), ("co_lstm", 9), ("kno", 13)])
def test_counted_studies_need_power_of_two_samples(name, study, tmp_path):
    """Otherwise the count would fail in the evaluation, after the training."""
    path = tmp_path / "plan.yaml"
    values = paper.load_plan(name).source
    signal = values["channel"]["overrides"].setdefault("signal", {})
    for sps, accepted in ((10, False), (16, True)):
        signal["sps_sim"] = sps
        path.write_text(yaml.safe_dump(values))
        if accepted:
            assert paper.load_plan(path).channel.signal.sps_sim == sps
        else:
            with pytest.raises(ValueError, match=f"study {study} counts multiplications"):
                paper.load_plan(path)


@pytest.fixture
def tiny_plan(tmp_path, monkeypatch):
    monkeypatch.setenv("NLC_OUTPUTS_ROOT", str(tmp_path / "outputs"))
    monkeypatch.setenv("NLC_DATASET_ROOT", str(tmp_path / "datasets"))

    def make(name, test_symbols=1024, *, test_frames=1, omit_fdd=False):
        values, _ = load_config_mapping(name, "forward/paper")
        channel = values["channel"]["overrides"]
        if name == "fdd_bilstm":
            # Retain 5 × 80 km and all carriers, with a short frame and coarse SSFM grid.
            channel["signal"]["channel_spacing_ghz"] = 1707 * 30 / 1024
            channel["ssfm"].update(max_step_km=80.0, max_nonlinear_phase_deg=5.0)
        elif name == "co_lstm":
            # Keep both CDC lengths and all amplifier indices in the CPU tests.
            channel["ssfm"].update(max_step_km=80.0, max_nonlinear_phase_deg=5.0)
        else:
            channel.setdefault("fiber", {}).update(n_spans=2, span_length_km=1.0)
            channel["ssfm"].update(max_step_km=1.0, max_nonlinear_phase_deg=5.0)
        model = values["model"]["config"]
        if omit_fdd:
            del model["fdd"]
        if name == "kno":
            model.update(width=4, layers=1, block=64, pad=8)
        else:
            model.update(hidden=4, layers=1)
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
def test_kno_paper_run(tiny_plan, tmp_path, monkeypatch, symbols):
    path, out = tiny_plan("kno", symbols, omit_fdd=symbols == 1024)
    plan = paper.load_plan(path)
    manifest = json.loads((tmp_path / "datasets" / plan.dataset_id / "manifest.json").read_text())
    assert manifest["channel"] == plan.channel.to_dict()
    assert "optical_comm.forward.paper --plan" in manifest["regenerate"]
    # A study without a step rule needs no check and stores none.
    monkeypatch.setattr(paper, "compare_steps", lambda *a: pytest.fail("unexpected step check"))
    assert paper.generate(plan, "cpu") == plan.dataset_id
    assert set(manifest) == {
        *("dataset_id", "schema_version", "kind", "config", "channel", "channel_hash"),
        *("seed_rule", "teacher", "regenerate", "files"),
    }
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


def test_only_unknown_studies_are_rejected(tmp_path):
    path = tmp_path / "plan.yaml"
    values = paper.load_plan("kno").source
    for study in (0, 16):
        path.write_text(yaml.safe_dump({**values, "study": study}))
        with pytest.raises(ValueError, match="unsupported paper track, study or model"):
            paper.load_plan(path)


def test_unsupported_study_stops_after_reload(tiny_plan, tmp_path, monkeypatch):
    path, out = tiny_plan("kno")
    plan = replace(paper.load_plan(path), study=16)
    for power in plan.training.powers_dbm:
        (tmp_path / "datasets" / plan.dataset_id / power_dir(power) / "test.h5").unlink()

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected common evaluation")

    monkeypatch.setattr(runner, "evaluate_method", forbidden)
    with pytest.raises(NotImplementedError, match="研究16"):
        train.run_training(
            plan.model,
            plan.training,
            plan.dataset_id,
            track="paper",
            device="cpu",
            evaluate=True,
            paper=plan,
        )
    summary = json.loads((out / "train_summary.json").read_text())
    assert summary["reload_check"]["matched"] and (out / "best.pt").is_file()
    assert summary["evaluation_status"] == "not_implemented"
    assert json.loads((out / "run_status.json").read_text())["status"] == "failed"
    assert not list(out.rglob("metrics.json"))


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


@pytest.mark.parametrize(
    "overrides",
    [
        {"fiber": {"n_spans": 19}},
        {"fiber": {"span_length_km": 81}},
        {"amplifier": {"ase": False}},
        {"signal": {"precompensation_fraction": 0.5}},
    ],
)
def test_distance_cdc_rejects_other_conditions(overrides, monkeypatch):
    channel = paper.load_plan("co_lstm").channel.with_overrides(overrides)

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected test data access")

    monkeypatch.setattr(runner, "load_span_split", forbidden)
    with pytest.raises(ValueError, match="study 9 requires"):
        runner.evaluate_distance_cdc(
            "wrong", physics.precise, "unused", 0, channel=channel, count={}, device="cpu"
        )


def test_co_lstm_paper_run(tiny_plan, monkeypatch):
    path, out = tiny_plan("co_lstm", 4096)

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected DBP or common evaluation")

    monkeypatch.setattr(runner, "evaluate_method", forbidden)
    monkeypatch.setattr(evaluate, "fixed_dbp", forbidden)
    paper.main(["--plan", str(path), "train", "--device", "cpu"])
    assert json.loads((out / "run_status.json").read_text())["status"] == "complete"
    summary = json.loads((out / "train_summary.json").read_text())
    assert summary["best"]["config"]["fdd"] is True
    assert summary["evaluation_status"] == "distance_cdc_snr"
    assert summary["reload_check"]["matched"] and (out / "best.pt").is_file()
    assert summary["train_positions"] == 2 * 20 * 1024
    assert summary["epochs"] == 2 * 128 / (2 * 20 * 1024)
    rec = json.loads((out / power_dir(0.0) / "metrics.json").read_text())
    assert rec["study_id"] == 9 and rec["split"] == "test" and rec["ase"]
    assert rec["provenance"]["validation"] == summary["reload_check"]["validation"]
    assert rec["complexity"]["total"] > 0 and rec["timing"]["n_spans"] == 20
    assert "DBP" in rec["dbp_skipped"] and "dbp" not in rec["transmission"]
    with (PAPER.parents[2] / "docs/forward/reported_values.csv").open() as stream:
        (reported,) = [
            row
            for row in csv.DictReader(stream)
            if row["study_id"] == "9" and row["metric"] == "SNR差"
        ]
    snr = rec["reported_values"]["delta_snr_db"]
    assert snr["value"] == float(reported["value"])
    for key in ("figure_table", "source", "metric", "unit", "relation"):
        assert snr[key] == reported[key]
    assert rec["reported_values"]["chained_without_ase"]["figure_table"] == "図4"
    for k, quiet, cdc in zip(
        (10, 20), rec["chained_without_ase"], rec["transmission"]["cdc"], strict=True
    ):
        assert quiet["span"] == cdc["span"] == k and math.isfinite(quiet["nmse"])
        assert cdc["distance_km"] == 80 * k and cdc["guard_symbols"] == 1024
        assert set(cdc["polarizations"]) == {"X", "Y"}
        for row in cdc["polarizations"].values():
            assert row["delta_snr_db"] == row["model"]["snr_db"] - row["reference"]["snr_db"]


def test_co_lstm_missing_test_fails_only_after_reload(tiny_plan, tmp_path):
    path, out = tiny_plan("co_lstm", 4096)
    plan = paper.load_plan(path)
    (tmp_path / "datasets" / plan.dataset_id / power_dir(0.0) / "test.h5").unlink()
    with pytest.raises(FileNotFoundError):
        paper.main(["--plan", str(path), "train", "--device", "cpu"])
    assert json.loads((out / "train_summary.json").read_text())["reload_check"]["matched"]
    assert json.loads((out / "run_status.json").read_text())["status"] == "failed"
    assert not list(out.rglob("metrics.json"))


def invert_first(link):
    def span(field, index):
        y = link.reference_span(field, index)
        return -y if index == 0 else y

    return span


@pytest.mark.parametrize("factory", [physics.precise, invert_first])
def test_distance_fields_and_ase(tiny_plan, monkeypatch, factory):
    path, _ = tiny_plan("co_lstm", 4096)
    plan = paper.load_plan(path)
    split = runner.load_span_split(plan.dataset_id, 0.0, "test")
    link = ForwardLink.build(plan.channel, 0.0, split.n_symbols, "cpu")
    (seed,) = split.frame_seeds()
    x = link.propagator.to_tensor(split.x[0, 0].astype(np.complex128))
    spans = (10, 20)
    expected = []
    for k in spans:
        channel = plan.channel.with_overrides({"fiber": {"n_spans": k}})
        independent = ForwardLink.build(channel, 0.0, split.n_symbols, "cpu")
        expected.append(independent.propagate(x, seed))
        expected.append(independent.propagate(x, seed, factory(independent)))
    noise = [link.ase(seed, k) for k in range(20)]
    draws: list[int] = []
    fields: list[int] = []
    ase, receive = ForwardLink.ase, ForwardLink.receive

    def check_ase(self, frame_seed, amplifier):
        draw = ase(self, frame_seed, amplifier)
        draws.append(amplifier)
        assert torch.equal(draw, noise[amplifier])
        return draw

    def check_field(self, field):
        np.testing.assert_array_equal(field, expected[len(fields)].numpy())
        fields.append(self.n_spans)
        return receive(self, field)

    monkeypatch.setattr(ForwardLink, "ase", check_ase)
    monkeypatch.setattr(ForwardLink, "receive", check_field)
    rows = evaluate.cdc_by_distance(factory, split, link, spans)
    assert draws == list(range(10)) * 2 + list(range(10, 20)) * 2
    assert fields == [10, 10, 20, 20]
    for row in rows:
        for pol in row["polarizations"].values():
            if factory is physics.precise:
                assert pol["reference"] == pol["model"]
                assert pol["delta_snr_db"] == 0
            else:
                assert pol["reference"] != pol["model"]


def test_linear_cdc_recovers_both_distances(tiny_plan, monkeypatch):
    path, _ = tiny_plan("co_lstm", 4096)
    plan = paper.load_plan(path)
    split = runner.load_span_split(plan.dataset_id, 0.0, "test")
    channel = plan.channel.with_overrides(
        {"fiber": {"gamma_per_w_km": 0.0}, "amplifier": {"ase": False}}
    )
    link = ForwardLink.build(channel, 0.0, split.n_symbols, "cpu")
    lengths = []
    compensate = dsp.compensate_dispersion

    def observe(field, rate, length, *args):
        lengths.append(length)
        return compensate(field, rate, length, *args)

    monkeypatch.setattr(dsp, "compensate_dispersion", observe)
    rows = evaluate.cdc_by_distance(physics.precise, split, link, (10, 20))
    assert lengths == [800_000, 800_000, 1_600_000, 1_600_000]
    for row in rows:
        for pol in row["polarizations"].values():
            for system in ("reference", "model"):
                assert pol[system]["sum_sq_error"] < 1e-12 * pol[system]["sum_sq_signal"]


def test_polarization_snr_pools_energies_after_guard_removal():
    tx = np.full((2, 2, 2050), 100.0, dtype=np.complex128)
    tx[0, :, 1024:-1024] = 1
    tx[1, :, 1024:-1024] = 3j
    ref = tx + 1
    model = ref.copy()
    model[1, 0, 1024:-1024] += 2j
    model[:, :, :1024] = model[:, :, -1024:] = -100
    rows = evaluate.polarization_snr(tx, ref, model)
    # Two retained positions per frame. Signal = 2(1+9), error = 2(1+5) for X.
    assert rows["X"]["model"]["sum_sq_signal"] == 20
    assert rows["X"]["model"]["sum_sq_error"] == pytest.approx(12)
    assert rows["X"]["model"]["snr_db"] == pytest.approx(10 * math.log10(20 / 12))
    assert rows["X"]["delta_snr_db"] == pytest.approx(10 * math.log10(4 / 12))
    assert rows["Y"]["reference"] == rows["Y"]["model"] == rows["X"]["reference"]
    assert rows["Y"]["delta_snr_db"] == 0
    for a, b in ((tx, tx), (tx, ref), (ref, tx)):
        for pol in evaluate.polarization_snr(tx, a, b).values():
            assert pol["delta_snr_db"] is None


@pytest.mark.parametrize("overrides", [{"n_spans": 4}, {"span_length_km": 81}])
def test_full_band_rejects_other_distances(overrides):
    channel = paper.load_plan("fdd_bilstm").channel.with_overrides({"fiber": overrides})
    with pytest.raises(ValueError, match="5 spans of 80 km"):
        runner.evaluate_full_band(
            "wrong", physics.precise, "unused", 0, channel=channel, device="cpu"
        )


def test_fdd_full_band_run(tiny_plan, monkeypatch):
    path, out = tiny_plan("fdd_bilstm", omit_fdd=True)
    plan = paper.load_plan(path)

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected count or receiver evaluation")

    monkeypatch.setattr(train, "chain_count", forbidden)
    monkeypatch.setattr(runner, "fixed_dbp", forbidden)
    monkeypatch.setattr(ForwardLink, "receive", forbidden)
    paper.main(["--plan", str(path), "train", "--device", "cpu"])
    assert json.loads((out / "run_status.json").read_text())["status"] == "complete"
    summary = json.loads((out / "train_summary.json").read_text())
    assert summary["evaluation_status"] == "full_band_nmse"
    assert summary["reload_check"]["matched"] and summary["best"]["config"]["fdd"]
    assert summary["train_positions"] == 2 * 5 * 1024
    assert summary["epochs"] == 2 * 128 / (2 * 5 * 1024)
    args = (plan.training, plan.channel)
    full = train.load_examples(plan.dataset_id, "train", *args, fdd=True, device="cpu")
    first = train.load_examples(
        plan.dataset_id, "train", *args, fdd=True, device="cpu", training_spans=[0]
    )
    assert torch.equal(first.inputs, full.inputs[::5])
    assert torch.equal(first.targets, full.targets[::5])
    val = train.load_examples(plan.dataset_id, "val", *args, fdd=True, device="cpu")
    model, _ = train.load_best(out / "best.pt")
    assert train.validate(model, val, 128) == summary["reload_check"]["validation"]

    with (PAPER.parents[2] / "docs/forward/reported_values.csv").open() as stream:
        powers = [
            float(row["condition"].split()[-2])
            for row in csv.DictReader(stream)
            if row["study_id"] == "3" and row["figure_table"] == "図3(b)"
        ]
    assert len(powers) == len(list(out.glob("*/metrics.json"))) == 5
    for dbm, mw in zip(plan.training.powers_dbm, powers, strict=True):
        rec = json.loads((out / power_dir(dbm) / "metrics.json").read_text())
        assert rec["study_id"] == 3 and rec["figure_table"] == "図3(b)"
        assert rec["power_dbm"] == dbm and rec["power_mw_per_channel"] == pytest.approx(mw)
        assert rec["dataset_id"] == plan.dataset_id and rec["split"] == "test"
        assert rec["provenance"]["validation"] == summary["reload_check"]["validation"]
        assert rec["n_channels"] == 5 and not rec["ase"] and rec["distance_km"] == 400
        assert rec["fft_length"] == 10240 and rec["complexity"] is None
        assert "power-of-two" in rec["complexity_skipped"]
        assert not rec["transmission"] and "DBP/CDC" in rec["transmission_skipped"]
        assert rec["timing"]["n_spans"] == 5 and rec["timing"]["chain_s"]["median"] > 0
        (end,) = rec["chained_without_ase"]
        assert rec["nmse_definition"] and end["span"] == 5 and math.isfinite(end["nmse"])


def test_full_band_reference_and_outer_carrier_error(tiny_plan, monkeypatch):
    path, _ = tiny_plan("fdd_bilstm", test_frames=2)
    plan = paper.load_plan(path)
    split = runner.load_span_split(plan.dataset_id, 0.0, "test")
    # Unequal frame energies distinguish pooled sums from the mean of two NMSEs.
    x = split.x.copy()
    x[1, 0] *= 2
    monkeypatch.setattr(runner, "load_span_split", lambda *a, **kw: replace(split, x=x))

    def evaluate(name, factory):
        record = runner.evaluate_full_band(
            name,
            factory,
            plan.dataset_id,
            0.0,
            channel=plan.channel,
            device="cpu",
            measure_time=False,
        )
        assert record["timing_skipped"]
        (end,) = record["chained_without_ase"]
        return end

    assert evaluate("precise", physics.precise)["nmse"] == 0.0

    # Both polarizations keep the initial sign reversal throughout noiseless Manakov propagation.
    assert evaluate("invert_first", invert_first)["nmse"] == pytest.approx(4.0, rel=1e-12)
    calls = []
    amplitude = 0.001

    def perturbed(link):
        # +1707 bins is the first adjacent carrier (~50 GHz) on this grid.
        phase = 2 * math.pi * 1707 * torch.arange(link.n_samples, dtype=torch.double)
        tone = amplitude * torch.exp(1j * phase / link.n_samples)

        def span(field, index):
            calls.append(index)
            y = link.reference_span(field, index)
            if index == 4:
                y[1] += tone
            return y

        return span

    end = evaluate("perturbed", perturbed)
    assert calls == list(range(5)) * 2
    # Dispersion and Kerr preserve energy. Only the last span loss is uncompensated.
    signal = float((abs(x[:, 0].astype("complex128")) ** 2).sum()) / plan.channel.span_gain
    error = 2 * x.shape[-1] * amplitude**2
    assert end["sum_sq_error"] == pytest.approx(error, rel=1e-10)
    assert end["sum_sq_signal"] == pytest.approx(signal, rel=1e-10)
    assert end["nmse"] == pytest.approx(error / signal, rel=1e-10)


@pytest.mark.parametrize("spans", [[], [0, 0], [-1], [20], [False], "first"])
def test_reject_invalid_training_spans(tmp_path, spans):
    values, _ = load_config_mapping("kno", "forward/paper")
    values["training_spans"] = spans
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="training_spans"):
        paper.load_plan(path)
