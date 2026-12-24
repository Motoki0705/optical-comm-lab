"""Studies 2, 4 and 6: single-polarization plans on tiny CPU links, no real teacher."""

import json
import math
from dataclasses import replace
from functools import partial

import numpy as np
import pytest
import torch
import yaml

from optical_comm.forward import evaluate, link, paper, paper_metrics, physics, runner, train
from optical_comm.forward.data import power_dir
from optical_comm.forward.models import build_model
from optical_comm.forward.models.operators import _modes
from optical_comm.forward.single_polarization import Y_SKIPPED, SinglePolarizationChannel

FNO = "fno"


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def rejected(name, study, section, change, tmp_path, monkeypatch):
    """Both the direct evaluation and the command line stop before any test access."""

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected test access")

    monkeypatch.setattr(runner, "load_span_split", forbidden)
    plan = paper.load_plan(name)
    values = plan.source
    if section in ("config", "model"):
        changed = {"config": {**plan.model.config, **change}} if section == "config" else change
        invalid = replace(plan, model=replace(plan.model, **changed))
        values["model"].update(changed)
    elif section == "training":
        invalid = replace(plan, training=replace(plan.training, **change))
        values["training"]["overrides"].update(change)
    elif section == "dataset":
        invalid = replace(plan, dataset=replace(plan.dataset, **change))
        values["dataset"].update(change)
    elif section in ("train", "val", "test"):
        splits = dict(plan.dataset.splits)
        splits[section] = replace(splits[section], **change)
        invalid = replace(plan, dataset=replace(plan.dataset, splits=splits))
        values["dataset"]["splits"][section].update(change)
    elif section == "single_polarization":
        values["channel"][section].update(change)
        channel = SinglePolarizationChannel.wrap(plan.channel, values["channel"][section])
        invalid = replace(plan, channel=channel)
    else:
        invalid = replace(plan, channel=plan.channel.with_overrides({section: change}))
        values["channel"]["overrides"].setdefault(section, {}).update(change)
    (power,) = plan.dataset.splits["test"].powers_dbm
    with pytest.raises(ValueError, match=f"study {study}"):
        paper.STUDIES[study].evaluate(invalid, "wrong", physics.precise, power, device="cpu")
    path = tmp_path / "wrong.yaml"
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match=f"study {study}"):
        paper.main(["--plan", str(path), "train", "--device", "cpu"])


# ------------------------------------------------------------------ tiny runs
@pytest.fixture(scope="module")
def teachers(tmp_path_factory):
    return tmp_path_factory.mktemp("teachers")


@pytest.fixture
def tiny(tmp_path, teachers, monkeypatch):
    monkeypatch.setenv("NLC_OUTPUTS_ROOT", str(tmp_path / "outputs"))
    monkeypatch.setenv("NLC_DATASET_ROOT", str(teachers))

    # One step per teacher span. The step check's reference keeps its ratio to the cap.
    def grid(span, power_w, max_phase_rad, max_step):
        return np.full(round(1000 / max_step), span.length * max_step / 1000)

    monkeypatch.setattr(link, "nonlinear_phase_steps", grid)
    quick = partial(paper_metrics.timing.measure, warmup=0, repeats=1)
    monkeypatch.setattr(paper_metrics.timing, "measure", quick)

    def make(name, symbols=4096, *, config=None, training=None):
        real = paper.load_plan(name)
        study = paper.STUDIES[real.study]
        # Uncorrelated fields of equal power have NMSE 2. These teachers only exercise the code.
        rule = replace(study.step_rule, max_nmse=2.1)
        monkeypatch.setitem(paper.STUDIES, real.study, replace(study, step_rule=rule))
        values = real.source
        for spec in values["dataset"]["splits"].values():
            spec.update(frames=1, symbols=symbols)
        values["model"]["config"].update(config or {})
        values["training"]["overrides"].update(
            learning_rates=[0.001],
            candidate_updates=1,
            max_updates=2,
            validation_interval=1,
            **(training or {}),
        )
        path = tmp_path / "plan.yaml"
        path.write_text(yaml.safe_dump(values))
        plan = paper.load_plan(path)
        if not (teachers / plan.dataset_id).exists():
            paper.generate(plan, "cpu")
        return plan

    return make


def run_once(plan, name, monkeypatch):
    """Train, reload and evaluate. The test split opens once, after the reload check."""
    out = runner.outputs_root() / "paper" / name
    read, opened = runner.load_span_split, []

    def after_reload(dataset, power, split, **kwargs):
        assert split == "test"
        assert json.loads((out / "train_summary.json").read_text())["reload_check"]["matched"]
        opened.append(power)
        return read(dataset, power, split, **kwargs)

    monkeypatch.setattr(runner, "load_span_split", after_reload)
    summary = train.run_training(
        plan.model,
        plan.training,
        plan.dataset_id,
        track="paper",
        device="cpu",
        paper=plan,
        evaluate=True,
    )
    assert opened == [0]
    assert json.loads((out / "run_status.json").read_text())["status"] == "complete"
    record = json.loads(
        (out / power_dir(0) / "metrics.json").read_text(), parse_constant=pytest.fail
    )
    assert record["provenance"]["validation"] == summary["reload_check"]["validation"]
    assert record["y_skipped"] == Y_SKIPPED and "both polarizations" not in json.dumps(record)
    return summary, record


def measure(plan, label, factory):
    paper.STUDIES[plan.study].evaluate(plan, label, factory, 0, device="cpu", measure_time=False)
    path = runner.outputs_root() / "paper" / label / power_dir(0) / "metrics.json"
    return json.loads(path.read_text(), parse_constant=pytest.fail)


def by_power(record):
    return {p["power_dbm"]: p for p in record["points"]}


# ------------------------------------------------------------------ study 6
def test_fno_plan():
    p = paper.load_plan(FNO)
    ch, fit = p.channel, p.training
    assert p.study == 6 and p.model.assumptions and p.model.changes_from_paper
    assert ch.link_length == 1_200_000 and ch.amplifier.ase and ch.signal.symbol_rate_gbaud == 28
    resolved = p.resolved()["channel"]
    assert resolved["single_polarization"]["gamma_sp_per_w_km"] == 1.3
    assert resolved["fiber"]["gamma_per_w_km"] == pytest.approx(1.4625)
    powers = [-3.0, 0.0, 3.0]
    assert fit == train.ScalarTrainingConfig(
        **{
            **vars(train.load_training_config()),
            "powers_dbm": powers,
            "scale_powers_mw": fit.scale_powers_mw,
        }
    )
    # The whole power is in X: no division by two polarizations.
    assert fit.scale**2 == pytest.approx(1e-3 * sum(10 ** (x / 10) for x in powers) / 3)
    test = p.dataset.splits["test"]
    assert not test.store_spans and p.dataset.seed_root("test") == 780306
    assert [p.dataset.splits[s].frames for s in ("train", "val", "test")] == [4, 1, 2]
    assert ch.cd_memory_symbols() + 2 * evaluate.GUARD_SYMBOLS < 16384
    # The training margin covers the dispersion of one span on each side.
    assert ch.cd_memory_symbols() / 15 / 2 < p.model.config["pad"]

    (config,) = p.resolved()["candidates"]
    model = build_model(p.model.model, config, 4)
    assert model.features == 8 and model.lift.in_features == model.project.out_features == 2
    spectral = 2 * _modes(640) * 16**2
    assert model.n_params() == 4 * (spectral + 16 * 16 + 16) + (2 * 16 + 16) + (16 * 2 + 2)

    powers = paper_metrics.FNO_TEST_DBM
    assert powers == tuple(range(-5, 6))
    roles = [paper_metrics.power_role(x, paper_metrics.FNO_TRAINING_DBM) for x in powers]
    e, t, i = "extrapolation", "trained", "interpolation"
    assert roles == [e, e, t, i, i, t, i, i, t, e, e]


WRONG_FNO = [
    ("fiber", {"n_spans": 14}),
    ("fiber", {"span_length_km": 50}),
    ("amplifier", {"ase": False}),
    ("ssfm", {"max_step_km": 2.0}),
    ("ssfm", {"max_nonlinear_phase_deg": 0.5}),
    ("signal", {"symbol_rate_gbaud": 32.0}),
    ("signal", {"modulation_order": 64}),
    ("single_polarization", {"gamma_sp_per_w_km": 1.4625}),
    ("training", {"scale_powers_mw": [0.5, 1.0, 2.0]}),
    ("test", {"store_spans": True}),
    ("test", {"powers_dbm": [5.0]}),
    ("dataset", {"root_seed": 780306}),
]


@pytest.mark.parametrize(("section", "change"), WRONG_FNO)
def test_wrong_fno_plan_before_test(section, change, tmp_path, monkeypatch):
    rejected(FNO, 6, section, change, tmp_path, monkeypatch)


def test_scalar_plan_keeps_its_own_gamma(tmp_path):
    values = paper.load_plan(FNO).source
    path = tmp_path / "plan.yaml"
    values["channel"]["overrides"]["fiber"]["gamma_per_w_km"] = 1.3
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="derives the fibre gamma"):
        paper.load_plan(path)
    # The dual-polarization channel of the same numbers is not accepted for the study.
    del values["channel"]["single_polarization"]
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="study 6 requires single-polarization"):
        paper.load_plan(path)


def test_scalar_step_rules_are_negligible():
    """1/100 of each reported error, at the largest test power, against the declared grid."""
    rule = paper.STUDIES[6].step_rule
    assert rule.power_dbm == max(paper_metrics.FNO_TEST_DBM) and rule.max_nmse == 0.002 / 100
    plan = paper.load_plan(FNO)
    splits = {k: replace(s, symbols=1024) for k, s in plan.dataset.splits.items()}
    short = replace(
        plan,
        channel=plan.channel.with_overrides({"fiber": {"n_spans": 2}}),
        dataset=replace(plan.dataset, splits=splits),
    )
    record = paper.compare_steps(short, rule, "cpu")
    assert record["passed"] and record["fine_steps_per_span"] == 800
    assert record["teacher_steps_per_span"] < 150 and record["nmse_link"] < 1e-8


def tiny_fno(tiny, monkeypatch, powers=(-5.0, 0.0, 1.0)):
    monkeypatch.setattr(paper_metrics, "FNO_TEST_DBM", powers)
    config = dict(width=4, layers=1, block=64, pad=8)
    return tiny(FNO, config=config, training={"batch_positions": 128})


def test_fno_run_reload_and_evaluate_once(tiny, monkeypatch):
    p = tiny_fno(tiny, monkeypatch)
    summary, r = run_once(p, FNO, monkeypatch)
    assert summary["evaluation_status"] == "power_sweep_nmse_and_snr"
    assert summary["scale"] == p.training.scale and summary["best"]["model"] == "fno_sp"
    assert r["study_id"] == 6 and r["ase"] and "status" not in r
    assert r["reported_values"]["MSE"]["value"] == 0.002
    assert r["reported_values"]["実効SNR差"]["value"] == 1
    assert r["complexity"]["n_spans"] == 15 and r["complexity"]["total"] > 0
    assert r["timing"]["n_spans"] == 15 and "X polarization only" in r["nmse_definition"]
    assert [p["role"] for p in r["points"]] == ["extrapolation", "trained", "interpolation"]
    for point in r["points"]:
        assert [row["span"] for row in point["chained"]] == list(range(1, 16))
        assert point["distance_km"] == 1200 and point["nmse"] > 0
        assert set(point["receivers"]) == {"cdc", "dbp10"}
        # One polarization: four bits for each symbol between the guards.
        ref = point["receivers"]["cdc"]["reference"]
        assert ref["ber"]["bits"] == 4 * (4096 - 2 * evaluate.GUARD_SYMBOLS)
    worst = r["largest"]["all"]["nmse"]
    assert worst["value"] == max(p["nmse"] for p in r["points"]) and worst["n_points"] == 3


def last_span(change):
    """The precise link with one change to the output of span 15."""

    def factory(test):
        def span(x, k):
            y = test.reference_span(x, k)
            return change(test, y) if k == 14 else y

        return span

    return factory


def test_fno_errors_from_known_changes(tiny, monkeypatch):
    p = tiny_fno(tiny, monkeypatch)
    ref = measure(p, "precise", physics.precise)
    for point in ref["points"]:
        assert all(row["nmse"] == 0 for row in point["chained"])
        assert [r["error_db"]["snr"] for r in point["receivers"].values()] == [0, 0]
    assert ref["largest"]["all"]["abs_delta_snr_db_cdc"]["value"] == 0

    # 1% more amplitude: a field error of 1e-4 that the receiver's normalization removes.
    r = measure(p, "gain", last_span(lambda test, y: 1.01 * y))
    for point in r["points"]:
        assert point["nmse"] == pytest.approx(1e-4, rel=1e-6)
        assert [row["nmse"] for row in point["chained"][:-1]] == [0] * 14
        assert abs(point["receivers"]["cdc"]["error_db"]["snr"]) < 0.01

    def tone(test, y):
        # In the flat part of the matched filter, with 10% of the field energy.
        n = torch.arange(test.n_samples, dtype=torch.float64)
        wave = torch.polar(torch.ones_like(n), 2 * math.pi * 1000 * n / test.n_samples)
        return y + math.sqrt(0.1) * y[0].abs().square().mean().sqrt() * torch.stack(
            (wave, 0 * wave)
        )

    r = measure(p, "tone", last_span(tone))
    for power, point in by_power(r).items():
        assert point["nmse"] == pytest.approx(0.1, rel=0.03)
        before = by_power(ref)[power]["receivers"]["cdc"]["reference"]["snr_db"]
        expected = -10 * math.log10(10 ** (-before / 10) + 0.1) - before
        assert point["receivers"]["cdc"]["error_db"]["snr"] == pytest.approx(expected, abs=0.5)
    worst = r["largest"]["all"]["abs_delta_snr_db_cdc"]
    errors = {q["power_dbm"]: abs(q["receivers"]["cdc"]["error_db"]["snr"]) for q in r["points"]}
    assert worst["value"] == max(errors.values()) == errors[worst["power_dbm"]]


def test_fno_divergence_at_one_power(tiny, monkeypatch):
    p = tiny_fno(tiny, monkeypatch)

    def factory(test):
        def span(x, k):
            y = test.reference_span(x, k)
            return y * math.inf if (test.launch_power_dbm, k) == (1.0, 3) else y

        return span

    r = measure(p, "diverged", factory)
    assert r["status"] == "diverged" and r["first_diverged_span"] == 4
    assert r["first_diverged_point"] == {"power_dbm": 1.0}
    points = by_power(r)
    assert points[0.0]["nmse"] == 0 and "status" not in points[0.0]
    assert points[1.0]["nmse"] is None and points[1.0]["status"] == "diverged"
    assert r["largest"]["trained"]["nmse"]["value"] == 0
    for role in ("all", "interpolation"):
        lost = r["largest"][role]["nmse"]
        assert lost["value"] is None and lost["status"] == "diverged" and lost["reason"]
