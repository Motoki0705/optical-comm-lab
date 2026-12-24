"""Studies 2, 4 and 6: single-polarization plans on tiny CPU links, no real teacher."""

import json
import math
from dataclasses import replace
from functools import partial

import numpy as np
import pytest
import torch
import yaml

from optical_comm.data.storage import default_dataset_root, repo_root
from optical_comm.forward import evaluate, link, paper, paper_metrics, physics, runner, train
from optical_comm.forward.data import load_span_split, power_dir
from optical_comm.forward.link import ForwardLink
from optical_comm.forward.models import build_model
from optical_comm.forward.models.operators import _modes
from optical_comm.forward.models.pino import manakov_residual
from optical_comm.forward.models.ssfm import span_parameters
from optical_comm.forward.paper_studies import IMDD_PLANS, TRANSFORMER_PLANS
from optical_comm.forward.pino_training import Launches
from optical_comm.forward.single_polarization import Y_SKIPPED, SinglePolarizationChannel
from optical_comm.forward.surrogate import LinkMap
from optical_comm.forward.teacher_steps import record_holds

FNO = "fno"
CGAN = {"cgan": 4, "cgan_1000km": 20}  # spans
PINO = "pino"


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
    # The step check of the teachers covers every power that the evaluation propagates.
    manifest = json.loads((default_dataset_root() / plan.dataset_id / "manifest.json").read_text())
    used = {p["power_dbm"] for p in record["points"]} | set(plan.training.powers_dbm)
    assert manifest["step_check"]["powers_dbm"] == sorted({min(used), max(used)})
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


# ------------------------------------------------------------------ teacher step check
CHECKED = {
    "cgan_1000km": (0.0,),
    "cgan": (-2.0, 4.5),
    FNO: (-5.0, 5.0),
    PINO: (-3.0, 3.0),
    "ofdm_transformer": (4.0,),
    "param_seq2seq": (-2.0, 7.0),
    "seq2seq_fdd": (8.5,),
    **dict.fromkeys(TRANSFORMER_PLANS, (2.5,)),
    **dict.fromkeys(IMDD_PLANS, (0.0, 15.0)),
}


def test_step_check_powers_follow_the_plan():
    """The ends of all powers in teachers and evaluation, with the limits of each study."""
    plans = {name: paper.load_plan(name) for name in CHECKED}
    assert {name: p.step_check_powers for name, p in plans.items()} == CHECKED
    files = sorted((repo_root() / "configs/forward/paper").glob("*.yaml"))
    ruled = {q.stem for q in files if paper.STUDIES[paper.load_plan(q).study].step_rule}
    assert ruled == set(CHECKED)
    rules = {study: paper.STUDIES[study].step_rule for study in (2, 4, 6)}
    limits = {2: 0.0009 / 100, 4: 5e-4 / 100, 6: 0.002 / 100}
    assert {study: rule.max_nmse for study, rule in rules.items()} == limits
    assert rules[2].fine_step_km == 0.01  # the paper's own step


def short_link(name, spans, **ssfm):
    """The plan's own step rule on fewer spans and symbols."""
    plan = paper.load_plan(name)
    splits = {k: replace(s, symbols=1024) for k, s in plan.dataset.splits.items()}
    channel = plan.channel.with_overrides({"fiber": {"n_spans": spans}, "ssfm": ssfm})
    return replace(plan, channel=channel, dataset=replace(plan.dataset, splits=splits))


@pytest.mark.parametrize(("name", "spans", "fine"), [("cgan_1000km", 1, 5000), (FNO, 2, 800)])
def test_step_check_uses_the_grid_of_each_power(name, spans, fine):
    plan = short_link(name, spans)
    rule = paper.STUDIES[plan.study].step_rule
    record = json.loads(json.dumps(paper.compare_steps(plan, rule, "cpu")))
    points = record["points"]
    assert record["passed"] and record_holds(plan, rule, record)
    assert [p["power_dbm"] for p in points] == record["powers_dbm"] == list(CHECKED[name])
    for point in points:
        teacher = link.reference_steps(plan.channel, point["power_dbm"])
        assert point["teacher_steps_per_span"] == len(teacher) < 150
        assert point["fine_steps_per_span"] == fine and point["nmse_link"] < 1e-8


def test_failure_at_the_low_end_alone_stops_the_generation(tmp_path, monkeypatch, capsys):
    """At 0.05 degrees the steps grow as the power falls. Only the cap keeps them short."""
    monkeypatch.setenv("NLC_DATASET_ROOT", str(tmp_path / "fresh"))
    monkeypatch.setattr(paper.data, "generate", lambda *a, **k: pytest.fail("teacher generation"))
    plan = short_link(FNO, 2, max_step_km=20.0)
    study = paper.STUDIES[6]
    rule = replace(study.step_rule, max_nmse=5e-8)
    monkeypatch.setitem(paper.STUDIES, 6, replace(study, step_rule=rule))
    with pytest.raises(RuntimeError, match=r"study 6: the teacher step error .* at \[-5.0\] dBm"):
        paper.generate(plan, "cpu")
    assert not (tmp_path / "fresh").exists()
    record = json.loads(capsys.readouterr().out)
    low, high = record["points"]
    assert not record["passed"] and not low["passed"] and high["passed"]
    assert low["nmse_link"] > 3 * rule.max_nmse and high["nmse_link"] < rule.max_nmse / 3

    # A record of the high end alone, or with a bad low end, does not answer for the plan.
    good = dict(low, nmse_by_span=high["nmse_by_span"])
    passed = record | {"passed": True}
    assert record_holds(plan, rule, passed | {"points": [good, high]})
    for points in ([low, high], [high], [good], [high, good], [good, dict(high, power_dbm=3.0)]):
        assert not record_holds(plan, rule, passed | {"points": points})
    assert not record_holds(plan, rule, passed | {"powers_dbm": [5.0], "points": [high]})


# ------------------------------------------------------------------ study 6, tiny runs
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
    assert r["reference"].endswith("at each power, same ASE.")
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


# ------------------------------------------------------------------ study 2
@pytest.mark.parametrize("name", CGAN)
def test_cgan_plan(name):
    p = paper.load_plan(name)
    ch, fit, spans = p.channel, p.training, CGAN[name]
    conditions = paper_metrics.CGAN_LINKS[name]
    assert p.study == 2 and ch.link_length == spans * 50_000 and ch.amplifier.ase
    # Table I: 2 pi n2 / (lambda Aeff), D 16.75 ps/(nm km) and slope 0.075 ps/(nm2 km).
    wavelength, c = 1550e-9, 299792458.0
    gamma = 2 * math.pi * 2.6e-20 / (wavelength * 80e-12) * 1e3
    assert ch.gamma_sp_per_w_km == pytest.approx(gamma, rel=1e-9)
    slope = 75.0 + 2 * 16.75e-6 / wavelength  # s/m^3
    beta3 = (wavelength**2 / (2 * math.pi * c)) ** 2 * slope * 1e39
    assert ch.fiber.beta3_ps3_per_km == pytest.approx(beta3, rel=1e-6)
    updates = {4: 40000, 20: 160000}[spans]
    assert (fit.batch_positions, fit.max_updates, fit.learning_rates) == (500, updates, [0.0005])
    assert fit.scale**2 == pytest.approx(1e-3 * np.mean([10 ** (x / 10) for x in fit.powers_dbm]))
    splits = p.dataset.splits
    assert not any(s.store_spans for s in splits.values())
    examples = splits["train"].symbols * splits["train"].frames * len(fit.powers_dbm)
    assert examples == {4: 2**20, 20: 2**22}[spans]
    assert conditions.tested[0] == min(conditions.trained)
    for power in conditions.tested:
        assert 0.0009 <= conditions.reported_error(power) <= 0.00925

    (config,) = p.resolved()["candidates"]
    model = build_model(p.model.model, config, 4)
    # 80 reals per span, the current symbol, the power and the latent.
    inputs = 80 * spans + 8 + 1
    assert model.condition_size == inputs and model.context().length == 10 * spans + 1
    # Fig. 6: 288, 256, 64 and 8. The window covers the dispersion of the whole link.
    dense = (inputs + 10) * 288 + 288 * 256 + 256 * 64 + 64 * 8
    assert model.n_params() == dense + 3 * (288 + 256 + 64) + 8
    assert model.op_count().real_mults == dense + 2 * (288 + 256 + 64)
    d = sum(q.numel() for q in model.discriminator().parameters())
    assert d == (inputs + 8) * 256 + 256 * 256 + 256 * 64 + 64 + 3 * (256 + 256 + 64) + 1
    assert ch.cd_memory_symbols() / 2 < model.context().left


WRONG_CGAN = [
    ("cgan", "fiber", {"n_spans": 20}),
    ("cgan", "fiber", {"dispersion_ps_per_nm_km": 17.0}),
    ("cgan", "fiber", {"beta3_ps3_per_km": 0.0}),
    ("cgan", "single_polarization", {"gamma_sp_per_w_km": 1.3}),
    ("cgan", "config", {"widths": [288, 288, 288]}),
    ("cgan", "config", {"latent": 8}),
    ("cgan", "model", {"windows": [81]}),
    ("cgan", "test", {"powers_dbm": [4.5]}),
    ("cgan_1000km", "fiber", {"n_spans": 4}),
    ("cgan_1000km", "model", {"windows": [41]}),
]


@pytest.mark.parametrize(("name", "section", "change"), WRONG_CGAN)
def test_wrong_cgan_plan_before_test(name, section, change, tmp_path, monkeypatch):
    rejected(name, 2, section, change, tmp_path, monkeypatch)


def test_link_studies_store_no_span_fields(tmp_path):
    for name, stored in ((FNO, False), ("cgan", True)):
        values = paper.load_plan(name).source
        values["dataset"]["splits"]["train"]["store_spans"] = stored
        path = tmp_path / "plan.yaml"
        path.write_text(yaml.safe_dump(values))
        with pytest.raises(ValueError, match="span teachers"):
            paper.load_plan(path)


def test_cgan_count_formulas():
    """Eqs. (8) and (10) with the layers of Fig. 6 return the four reported counts."""
    for name, conditions in paper_metrics.CGAN_LINKS.items():
        p = paper.load_plan(name)
        (config,) = p.model.candidates()
        factory = LinkMap(build_model(p.model.model, config, 4), 1.0, 500)
        test = ForwardLink.build(p.channel, 0.0, 1024, "cpu")
        count = paper_metrics._published_count(conditions.count_samples, factory, test)
        reported = {k: row["value"] for k, row in count["reported_values"].items()}
        assert count["gan"] == pytest.approx(reported["GANの実乗算"], rel=2e-3)
        assert count["ssfm_paper_step"] == pytest.approx(reported["SSFMの実乗算"], rel=2e-3)
        assert count["ssfm_this_teacher"] < count["ssfm_paper_step"] / 40


def tiny_cgan(tiny, monkeypatch, powers=(-1.0, 0.0, 4.5)):
    conditions = replace(paper_metrics.CGAN_LINKS["cgan"], tested=powers)
    monkeypatch.setitem(paper_metrics.CGAN_LINKS, "cgan", conditions)
    return tiny("cgan")


# Test power, role and reported value of each point.
CGAN_POINTS = {
    "cgan": [
        (-1.0, "interpolation", 0.00091),
        (0.0, "trained", 0.000925),
        (4.5, "extrapolation", 0.0021),
    ],
    "cgan_1000km": [(0.0, "trained", 0.00925)],
}


@pytest.mark.parametrize("name", CGAN)
def test_cgan_run_reload_and_evaluate_once(name, tiny, monkeypatch):
    rates = []
    step = torch.optim.Adam.step

    def watch(self, *args, **kwargs):
        rates.append(self.param_groups[0]["lr"])
        return step(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.Adam, "step", watch)
    p = tiny_cgan(tiny, monkeypatch) if name == "cgan" else tiny(name)
    summary, r = run_once(p, name, monkeypatch)
    # Both networks keep their own constant rate. tiny() trains the generator at 0.001.
    assert rates == [0.0005, 0.001] * 3
    assert summary["evaluation_status"] == "power_nmse_and_snr"
    best = summary["best"]
    assert best["model"] == "cgan_sp" and best["config"]["widths"] == [288, 256, 64]
    assert set(best["validation"]) == {"score", "received_power_nmse"}
    values = best["validation"]["received_power_nmse"]
    assert set(values) == set(map(str, p.training.powers_dbm))
    # Five symbols per span on each side: windows of 41 and 201 symbols.
    side = 5 * CGAN[name]
    assert best["context"] == dict(left=side, out=1, right=side)
    assert best["validation"]["score"] == pytest.approx(np.mean(np.log10(list(values.values()))))
    assert r["study_id"] == 2 and r["ase"] and "after the last EDFA" in r["nmse_definition"]
    assert r["plan"] == name and "not paired in their noise" in r["reference"]
    keys = ("power_dbm", "role", "reported_nmse")
    assert [tuple(q[k] for k in keys) for q in r["points"]] == CGAN_POINTS[name]
    for point in r["points"]:
        assert point["distance_km"] == 50 * CGAN[name] and "chained" not in point
        assert min(point[k] for k in ("nmse", "amplitude_nmse", "power_nmse")) > 0
        assert set(point["receivers"]) == {"cdc", "dbp"}
    assert r["complexity"]["windows_per_link"] == 4096
    assert r["timing"]["n_spans"] == CGAN[name]
    assert r["reference_complexity"]["total"] > 0


class Physics(LinkMap):
    """The precise link behind the interface of a whole-link map, with one change."""

    def __init__(self, change=lambda y: y, own_ase=True):
        super().__init__(build_model("cgan_sp", {}, 4), 1.0, 500)
        object.__setattr__(self, "change", change)
        object.__setattr__(self, "own_ase", own_ase)

    def draw(self, link, seed):
        return seed

    def predict(self, link, field, draws):
        if not self.own_ase:
            channel = link.channel.with_overrides({"amplifier": {"ase": False}})
            link = replace(link, channel=channel)
        return self.change(link.propagate(field, draws))


def test_cgan_errors_from_known_changes(tiny, monkeypatch):
    p = tiny_cgan(tiny, monkeypatch, (0.0, 4.5))
    errors = ("nmse", "amplitude_nmse", "power_nmse")
    ref = measure(p, "precise", Physics())
    for point in ref["points"]:
        assert [point[k] for k in errors] == [0, 0, 0]
        assert [q["error_db"]["snr"] for q in point["receivers"].values()] == [0, 0]
        # Two independent ASE draws differ by twice the energy that one draw adds.
        noise = point["ase_only"]
        assert noise["another_draw"]["nmse"] == pytest.approx(2 * noise["no_ase"]["nmse"], rel=0.05)
        assert noise["no_ase"]["power_nmse"] > 0
    # The transmitted power grows, the ASE does not.
    quiet = [point["ase_only"]["no_ase"]["nmse"] for point in ref["points"]]
    assert quiet[0] / quiet[1] == pytest.approx(10**0.45, rel=0.05)

    # 1% more amplitude: 1e-4 for field and amplitude, (1.01² - 1)² for the power.
    r = measure(p, "gain", Physics(lambda y: 1.01 * y))
    for point in r["points"]:
        assert point["nmse"] == pytest.approx(1e-4) == point["amplitude_nmse"]
        assert point["power_nmse"] == pytest.approx(0.0201**2)
    # A constant phase moves the field only. Eq. (7) cannot see it.
    r = measure(p, "phase", Physics(lambda y: y * complex(math.cos(0.1), math.sin(0.1))))
    for point in r["points"]:
        assert point["nmse"] == pytest.approx(2 - 2 * math.cos(0.1))
        assert max(point["amplitude_nmse"], point["power_nmse"]) < 1e-20
    # A model without any ASE has the recorded errors.
    r = measure(p, "silent", Physics(own_ase=False))
    for point in r["points"]:
        assert {k: point[k] for k in errors} == pytest.approx(point["ase_only"]["no_ase"])


def test_cgan_divergence_and_bad_reference(tiny, monkeypatch):
    p = tiny_cgan(tiny, monkeypatch, (0.0, 4.5))
    limit = 1e-3 * 10**0.3

    def lost(y):
        return y * math.inf if float(y.abs().square().sum(0).mean()) > limit else y

    r = measure(p, "diverged", Physics(lost))
    assert r["status"] == "diverged" and r["first_diverged_point"] == {"power_dbm": 4.5}
    good, bad = r["points"]
    assert good["power_nmse"] == 0 and "status" not in good
    assert bad["power_nmse"] is None and bad["reason"] and bad["ase_only"]["no_ase"]["nmse"] > 0
    assert bad["receivers"]["dbp"]["error_status"]["snr"] == "diverged"

    monkeypatch.setattr(ForwardLink, "propagate", lambda self, x, *a, **k: x * math.nan)
    with pytest.raises(ValueError, match="non-finite received reference"):
        measure(p, "bad", Physics())
    with pytest.raises(ValueError, match="one map of the whole link"):
        measure(p, "span", physics.precise)


# ------------------------------------------------------------------ study 4
def test_pino_plan():
    p = paper.load_plan(PINO)
    ch, fit = p.channel, p.training
    assert p.study == 4 and ch.link_length == 320_000 and ch.launch_osnr_db == 30
    assert ch.signal.symbol_rate_gbaud == 14 and ch.amplifier.noise_figure_db == 5
    assert set(p.dataset.splits) == {"val", "test"}  # no training teacher
    assert p.dataset.splits["test"].symbols == 2**13
    # One update sees as many symbols as the launch signals have, once per epoch of the paper.
    assert fit.batch_positions == 3 * 808 and fit.max_updates == 60_000
    assert fit.transfer_updates(fit.max_updates) == 15_000

    (config,) = p.resolved()["candidates"]
    assert config["physics"]["gamma"] == pytest.approx(9 / 8 * 1.3e-3)
    model = build_model(p.model.model, config, 4)
    ctx = model.context()
    assert (ctx.left, ctx.out, ctx.right) == (4, 8, 4) and 808 % ctx.out == 0
    assert ch.cd_memory_symbols() / 4 < 4
    # Two branches of 16 x 8 inputs, one trunk of (z, t), three hidden layers each.
    hidden = 2 * (128**2 + 128) + 128 * 64 + 64
    span = 2 * (128 * 128 + 128 + hidden) + (2 * 128 + 128 + hidden)
    assert model.n_params() == 4 * span
    dense = 2 * (3 * 128 * 128 + 128 * 64)
    assert model.op_count().real_mults == dense + 2 * 64 * 32
    with pytest.raises(ValueError, match="trained for 4 spans"):
        model.span_rules(64, 5)


WRONG_PINO = [
    ("fiber", {"n_spans": 5}),
    ("fiber", {"beta3_ps3_per_km": 0.1}),
    ("amplifier", {"noise_figure_db": 4.0}),
    ("signal", {"symbol_rate_gbaud": 28.0}),
    ("single_polarization", {"launch_osnr_db": None}),
    ("config", {"launch_symbols": 1024}),
    ("config", {"n_spans": 1}),
    ("model", {"pads": [6]}),
    ("test", {"powers_dbm": [3.0]}),
]


@pytest.mark.parametrize(("section", "change"), WRONG_PINO)
def test_wrong_pino_plan_before_test(section, change, tmp_path, monkeypatch):
    rejected(PINO, 4, section, change, tmp_path, monkeypatch)


def test_pino_plan_has_no_training_teacher(tmp_path):
    path = tmp_path / "plan.yaml"
    values = paper.load_plan(PINO).source
    splits = values["dataset"]["splits"]
    splits["train"] = dict(splits["val"])
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="no other split"):
        paper.load_plan(path)


def test_scalar_residual_of_the_exact_carrier():
    """|u|² turns the phase by gamma_SP, without the 8/9 of the shared equation."""
    p = paper.load_plan(PINO)
    physics = span_parameters(p.channel, p.training.scale)
    z = torch.linspace(0, 1, 9, dtype=torch.double)
    a, alpha = 1.3 - 0.4j, physics["alpha"]

    def carrier(gamma):
        def field(z, t):
            km = z[:, None] * 80
            length = -torch.expm1(-alpha * 1e3 * km) / (alpha * 1e3)
            phase = gamma * abs(a) ** 2 * p.training.scale**2 * length + 0 * t[:, None]
            return a * torch.exp(-alpha * 1e3 * km / 2 + 1j * phase)

        return manakov_residual(field, z, z - 0.5, physics)

    assert carrier(1.3).shape == (9, 1) and carrier(1.3).abs().max() < 1e-12
    assert carrier(8 / 9 * 1.3).abs().max() > 1e-3


def tiny_pino(tiny):
    config = dict(width=8, layers=1, basis=4, points=4)
    return tiny(PINO, config=config, training=dict(batch_positions=64, transfer_fraction=1.0))


def test_pino_trains_each_span_from_the_previous_one(tiny, monkeypatch):
    p = tiny_pino(tiny)
    advanced, started = [], []
    advance, stage = Launches.advance, train._Trainer.stage

    def watch_advance(self, model, batch, amplifier):
        after = advance(self, model, batch, amplifier)
        advanced.append((self, model, amplifier, after))
        return after

    def watch_stage(self, model, name, *args, **kwargs):
        if name == "transfer":
            state = {k: v.clone() for k, v in model.state_dict().items()}
            started.append((state, self.train, args[0], args[1]))
        return stage(self, model, name, *args, **kwargs)

    monkeypatch.setattr(Launches, "advance", watch_advance)
    monkeypatch.setattr(train._Trainer, "stage", watch_stage)
    summary, r = run_once(p, PINO, monkeypatch)

    assert [a[2] for a in advanced] == [0, 1, 2] and len(started) == 3
    for (before, model, _, after), (state, inputs, rate, budget) in zip(
        advanced, started, strict=True
    ):
        assert all(torch.equal(v, state[name]) for name, v in model.state_dict().items())
        assert inputs is after and after.inputs.shape == (3, 808, 8)
        assert rate == pytest.approx(0.001 * 0.3) and budget == 2
        # sqrt(G) times the network output, plus the ASE of EDFA k in X.
        test = before.links[2]
        with torch.no_grad():
            windows = torch.cat([before.inputs[2]] * 3)[808 - 4 : 2 * 808 + 4]
            blocks = windows.unfold(0, 16, 8).transpose(1, 2)
            clean = model(blocks).reshape(808, 8)
        noise = after.inputs[2] - clean
        variance = float(noise.square().mean()) * p.training.scale**2
        assert variance == pytest.approx(test.ase_psd * test.sample_rate / 2, rel=0.1)
        assert not after.fields[:, 1].any()

    parts = summary["spans"]
    assert [q["span"] for q in parts] == [1, 2, 3, 4]
    assert [len(q["candidates"]) for q in parts] == [1, 0, 0, 0]
    assert [q["updates"] for q in parts] == [2] * 4 and summary["updates"] == 8
    for q in parts:
        assert q["reload_check"]["matched"] and q["wall_time_s"] > 0
        assert q["stages"][0]["physics_training_s"] > 0
    best = summary["best"]
    assert best["model"] == "pino_link" and best["config"]["pad"] == 4
    for k, q in enumerate(parts, 1):
        assert best["validation"][f"nmse_span{k}"] == q["best"]["validation"]["nmse"]
    scores = [q["best"]["validation"]["score"] for q in parts]
    assert best["validation"]["score"] == pytest.approx(np.mean(scores))

    out = runner.outputs_root() / "paper" / PINO
    model, _ = train.load_best(out / "best.pt")
    for k, own in enumerate(model.spans, 1):
        single, _ = train.load_best(out / f"span{k}" / "best.pt")
        assert all(torch.equal(v, own.state_dict()[n]) for n, v in single.state_dict().items())

    assert summary["evaluation_status"] == "symbol_mse_and_snr" and r["study_id"] == 4
    assert r["reported_values"]["シンボルMSEが0.0005未満の割合"]["value"] == 95
    assert [q["role"] for q in r["points"]] == ["trained"] * 3
    for point in r["points"]:
        assert len(point["chained"]) == 4 and set(point["receivers"]) == {"cdc", "dbp10"}
        assert 0 <= point["symbol_mse_80_km"]["after_gain"]["share_below"] <= 1
    assert r["complexity"]["window"]["params"] == model.n_params() and r["timing"]["n_spans"] == 4


def test_pino_span_validation_rows(tiny):
    """Validation of span k uses the teacher's input and output of that span only."""
    from optical_comm.forward.transfer_training import LinkTrainer

    p = tiny_pino(tiny)
    val = train.load_examples(p.dataset_id, "val", p.training, p.channel, fdd=False, device="cpu")
    trainer = LinkTrainer(p.model, p.training, val, val, None, {"sps": 4})
    for k in (0, 2):
        rows = trainer._validation(k)
        for i, power in enumerate(p.training.powers_dbm):
            split = load_span_split(p.dataset_id, power, "val")
            x = split.x[0, k, 0].reshape(-1, 4) / p.training.scale
            assert np.allclose(rows.inputs[i, :, ::2].numpy(), x.real, atol=1e-6)


def test_pino_errors_from_known_changes(tiny, monkeypatch):
    p = tiny_pino(tiny)
    ref = measure(p, "precise", physics.precise)
    for point in ref["points"]:
        assert [row["nmse"] for row in point["chained"]] == [0] * 4
        assert point["symbol_mse_80_km"]["after_gain"] == dict(share_below=1, median=0, p95=0)
        assert [q["error_db"]["snr"] for q in point["receivers"].values()] == [0, 0]
        # The launch noise of 30 dB in 0.1 nm and the ASE limit the received SNR.
        assert point["receivers"]["dbp10"]["reference"]["snr_db"] < 35

    def offset(size):
        """A constant error in X of one known size after span 1, in units of the launch power."""

        def factory(test):
            power = 1e-3 * 10 ** (test.launch_power_dbm / 10)
            shift = torch.zeros(2, 1, dtype=torch.complex128)
            shift[0] = math.sqrt(size * power / test.gain)
            return lambda x, k: test.reference_span(x, k) + (shift if k == 0 else 0)

        return factory

    for size, share in ((4e-4, 1.0), (6e-4, 0.0)):
        r = measure(p, f"offset{size}", offset(size))
        for point in r["points"]:
            after, before = (point["symbol_mse_80_km"][k] for k in ("after_gain", "before_gain"))
            assert after["share_below"] == share and before["share_below"] == 1
            assert after["median"] == pytest.approx(size) == after["p95"]
            assert after["median"] / before["median"] == pytest.approx(10**1.6)
            assert point["chained"][0]["nmse"] == pytest.approx(size, rel=0.05)

    r = measure(p, "diverged", lambda test: lambda x, k: x * math.nan)
    assert r["status"] == "diverged" and r["first_diverged_span"] == 1
    for point in r["points"]:
        assert point["symbol_mse_80_km"] is None and point["nmse"] is None and point["reason"]
