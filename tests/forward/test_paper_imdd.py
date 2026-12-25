"""Study 1: one BiLSTM for a whole OOK or PAM4 link with direct detection, on tiny CPU links."""

import json
import math
from dataclasses import replace
from functools import partial

import numpy as np
import pytest
import torch
import yaml

from optical_comm.data.generation import frame_seed
from optical_comm.data.storage import read_manifest
from optical_comm.forward import (
    intensity,
    link,
    paper,
    paper_metrics,
    paper_studies,
    physics,
    runner,
    train,
)
from optical_comm.forward.data import load_span_split, power_dir
from optical_comm.forward.models import build_model
from optical_comm.forward.paper_studies import IMDD_PLANS
from optical_comm.forward.single_polarization import Y_SKIPPED, SinglePolarizationChannel
from optical_comm.forward.surrogate import LinkMap, chain_count
from optical_comm.forward.teacher_steps import record_holds

POWERS = (0.0, 5.0, 10.0, 15.0)
OOK, PAM4 = "direct_bilstm_ook_20km", "direct_bilstm_pam4_20km"
TINY_TEST_SEED = 901  # no test launches the frames of the plans' own test seed
# Amplitude nMSE and field NMSE after the span at 15 dBm with 4 and with 8 samples per symbol,
# against 32. The table of docs/forward/paper.md (F25). One frame of SAMPLING_SYMBOLS.
SAMPLING_SYMBOLS, SAMPLING_ROOT_SEED = 512, 125001
SAMPLING = {
    "direct_bilstm": ((3.79e-3, 7.66e-3), (3.60e-6, 7.07e-6)),
    "direct_bilstm_ook_20km": ((1.43e-3, 1.99e-3), (1.62e-6, 3.41e-6)),
    "direct_bilstm_ook_d32": ((1.84e-3, 5.01e-3), (2.90e-7, 5.94e-7)),
    "direct_bilstm_pam4": ((9.46e-4, 2.04e-3), (6.56e-7, 1.30e-6)),
    "direct_bilstm_pam4_20km": ((3.55e-4, 5.35e-4), (3.51e-7, 6.89e-7)),
    "direct_bilstm_pam4_d32": ((4.95e-4, 1.11e-3), (4.81e-8, 1.01e-7)),
}


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


# ------------------------------------------------------------------ plans
def test_plans():
    plans = {name: paper.load_plan(name) for name in IMDD_PLANS}
    assert len({p.dataset_id for p in plans.values()}) == 6  # teachers of their own
    first = plans["direct_bilstm"]
    for name, p in plans.items():
        levels, km, dispersion = IMDD_PLANS[name]
        ch = p.channel
        assert p.study == 1 and ch.intensity_levels == levels and not ch.amplifier.ase
        assert (ch.link_length, ch.fiber.dispersion_ps_per_nm_km) == (km * 1000, dispersion)
        assert (ch.signal.symbol_rate_gbaud, ch.signal.sps_sim) == (10, 8)
        assert p.model.assumptions and p.model.changes_from_paper
        assert (p.dataset, p.training) == (first.dataset, first.training)
        assert (p.model.config, p.model.windows) == (first.model.config, first.model.windows)

    # The spread of the 99.99 % band of the received field, 21.9 GHz on each side, at D 32.
    worst = plans["direct_bilstm_ook_d32"].channel
    memory = worst.cd_memory_symbols(2 * 21.9e9)
    assert 8 < memory < 10 and list(first.model.windows) == [11, 17]
    # Half of it on each side, and the output reaches 7/8 of a symbol past its centre.
    assert all(w // 2 >= memory / 2 for w in first.model.windows)

    fit, splits = first.training, first.dataset.splits
    common = train.load_training_config()
    changed = ("powers_dbm", "scale_powers_mw", "batch_positions")
    kept = {k: v for k, v in vars(common).items() if k not in changed}
    assert kept.items() <= vars(fit).items() and fit.batch_positions == 1024
    assert fit.scale**2 == pytest.approx(1e-3 * np.mean([10 ** (p / 10) for p in POWERS]))
    assert [splits[s].frames for s in ("train", "val", "test")] == [4, 1, 2]
    positions = 4 * splits["train"].symbols * len(POWERS)
    assert round(fit.max_updates * fit.batch_positions / positions) == 156  # epochs
    seeds = {first.dataset.seed_root(s) for s in ("train", "test")}
    assert seeds == {780001, paper_studies.IMDD_TEST_SEED}

    (config, _) = first.resolved()["candidates"]
    model = build_model(first.model.model, config, 8)
    assert model.features == 16 and model.context().length == 11
    assert model.head.in_features == 11 * 160 and model.windows_per_pass >= 1024
    # One span and no ASE: the network and two scalings.
    count = chain_count(model, 16384, 8, 1)["per_link"]
    assert count == {"network": model.op_count().real_mults, "scaling": 32, "linear_ase": 0}


WRONG = [
    ("fiber", {"n_spans": 2}),
    ("fiber", {"span_length_km": 50.0}),
    ("fiber", {"dispersion_ps_per_nm_km": 16.0}),
    ("fiber", {"alpha_db_per_km": 0.25}),
    ("fiber", {"beta3_ps3_per_km": 0.1}),
    ("amplifier", {"ase": True}),
    ("ssfm", {"max_step_km": 2.0}),
    ("ssfm", {"max_nonlinear_phase_deg": 0.5}),
    ("signal", {"symbol_rate_gbaud": 20.0}),
    ("signal", {"sps_sim": 4}),
    ("single_polarization", {"gamma_sp_per_w_km": 1.4625}),
    ("single_polarization", {"intensity_levels": 4}),
    ("single_polarization", {"intensity_levels": None}),
    ("config", {"fdd": True}),
    ("model", {"windows": [11]}),
    ("model", {"name": "direct_bilstm_50km"}),
    ("training", {"scale_powers_mw": [1.0, 3.0, 10.0, 30.0]}),
    ("dataset", {"test_root_seed": 780602}),
    ("dataset", {"root_seed": 780601}),
]


@pytest.mark.parametrize(("section", "change"), WRONG)
def test_wrong_plan_before_test(section, change, tmp_path, monkeypatch):
    """Both the direct evaluation and the command line stop before any test access."""
    for module in (runner, train.data):  # the evaluation and the training read by either
        monkeypatch.setattr(module, "load_span_split", lambda *a, **k: pytest.fail("data access"))
    plan = paper.load_plan("direct_bilstm")
    values = plan.source
    if section in ("config", "model"):
        changed = {"config": {**plan.model.config, **change}} if section == "config" else change
        invalid = replace(plan, model=replace(plan.model, **changed))
        values["model"].update(changed)
        values["base"] = "direct_bilstm"  # another name keeps the channel of its base
    elif section == "training":
        invalid = replace(plan, training=replace(plan.training, **change))
        values["training"]["overrides"].update(change)
    elif section == "dataset":
        invalid = replace(plan, dataset=replace(plan.dataset, **change))
        values["dataset"].update(change)
    elif section == "single_polarization":
        values["channel"][section].update(change)
        channel = SinglePolarizationChannel.wrap(plan.channel, values["channel"][section])
        invalid = replace(plan, channel=channel)
    else:
        invalid = replace(plan, channel=plan.channel.with_overrides({section: change}))
        values["channel"]["overrides"].setdefault(section, {}).update(change)
    with pytest.raises(ValueError, match="study 1 requires"):
        paper.STUDIES[1].evaluate(invalid, "wrong", physics.precise, 0, device="cpu")
    path = tmp_path / "wrong.yaml"
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="study 1 requires"):
        paper.main(["--plan", str(path), "train", "--device", "cpu"])


@pytest.mark.parametrize("levels", [2, 4])
@pytest.mark.parametrize(("name", "study"), [("cgan", 2), ("pino", 4), ("fno", 6)])
def test_coherent_studies_refuse_intensity_modulation(name, study, levels, tmp_path, monkeypatch):
    """Their evaluation applies coherent receivers and QAM decisions."""
    monkeypatch.setattr(runner, "load_span_split", lambda *a, **k: pytest.fail("test access"))
    plan = paper.load_plan(name)
    values = plan.source
    section = values["channel"]["single_polarization"]
    section.update(intensity_levels=levels)
    section.pop("launch_osnr_db", None)  # refused by the channel itself
    path = tmp_path / "plan.yaml"
    path.write_text(yaml.safe_dump(values))
    wanted = f"study {study} requires no intensity_levels"
    with pytest.raises(ValueError, match=wanted):
        paper.load_plan(path)
    channel = SinglePolarizationChannel.wrap(plan.channel, section)
    power = plan.dataset.splits["test"].powers_dbm[0]
    with pytest.raises(ValueError, match=wanted):
        paper.STUDIES[study].evaluate(
            replace(plan, channel=channel), "wrong", physics.precise, power, device="cpu"
        )


def test_intensity_modulation_belongs_to_study_1_alone(tmp_path):
    assert [n for n, study in paper.STUDIES.items() if study.intensity] == [1]
    values = paper.load_plan("direct_bilstm").source
    del values["channel"]["single_polarization"]["intensity_levels"]
    path = tmp_path / "plan.yaml"
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="study 1 requires 2 or 4 intensity_levels"):
        paper.load_plan(path)


def test_other_powers_and_stored_spans_are_rejected(tmp_path):
    path = tmp_path / "plan.yaml"
    for split, change in (("test", {"powers_dbm": [0.0]}), ("train", {"store_spans": True})):
        values = paper.load_plan("direct_bilstm").source
        values["dataset"]["splits"][split].update(change)
        path.write_text(yaml.safe_dump(values))
        with pytest.raises(ValueError, match="received fields without span teachers"):
            paper.load_plan(path)


def test_step_check_at_both_end_powers():
    plan = paper.load_plan(OOK)
    rule = replace(paper.STUDIES[1].step_rule, n_symbols=1024)
    assert rule.max_nmse == pytest.approx(0.005 / 100)
    record = json.loads(json.dumps(paper.compare_steps(plan, rule, "cpu")))
    assert record["passed"] and record_holds(plan, rule, record)
    # The phase rule sets the steps at 15 dBm, and the fine grid must still have twice as many.
    steps = [(p["teacher_steps_per_span"], p["fine_steps_per_span"]) for p in record["points"]]
    assert record["powers_dbm"] == [0, 15] and steps == [(22, 2000), (616, 2000)]
    assert max(p["nmse_link"] for p in record["points"]) < rule.max_nmse / 1000


@pytest.mark.parametrize("name", IMDD_PLANS)
def test_eight_samples_per_symbol_are_enough_and_four_are_not(name):
    """The same bits through the plan's own fibre and step rule, at the highest power."""
    plan = paper.load_plan(name)
    limit = paper.STUDIES[1].step_rule.max_nmse  # 5e-5, 1/100 of the smallest reported nMSE
    seed = frame_seed(SAMPLING_ROOT_SEED, "train", 15.0, 0)
    bits, steps, fields = {}, {}, {}
    for sps in (4, 8, 32):
        channel = plan.channel.with_overrides({"signal": {"sps_sim": sps}})
        test = link.ForwardLink.build(channel, 15.0, SAMPLING_SYMBOLS, "cpu")
        bits[sps], _, x = test.launch(seed)
        steps[sps] = test.steps
        fields[sps] = test.propagate(x, seed)[0].numpy()
    assert plan.channel.signal.sps_sim == 8
    for sps, expected in zip((4, 8), SAMPLING[name], strict=True):
        # The step rule sees the mean power and the fibre only, so the steps are the same.
        assert np.array_equal(bits[sps], bits[32]) and np.array_equal(steps[sps], steps[32])
        reference = fields[32][:: 32 // sps]  # the common sample instants
        errors = (np.abs(fields[sps]) - np.abs(reference), np.abs(fields[sps] - reference))
        found = [np.sum(e**2) / np.sum(np.abs(reference) ** 2) for e in errors]
        assert found == pytest.approx(expected, rel=0.01)
        assert max(found) < limit / 5 if sps == 8 else min(found) > 5 * limit


# ------------------------------------------------------------------ tiny runs
@pytest.fixture(scope="module")
def teachers(tmp_path_factory):
    return tmp_path_factory.mktemp("teachers")


@pytest.fixture
def tiny(tmp_path, teachers, monkeypatch):
    monkeypatch.setenv("NLC_OUTPUTS_ROOT", str(tmp_path / "outputs"))
    monkeypatch.setenv("NLC_DATASET_ROOT", str(teachers))

    # One teacher step per kilometre at every power.
    def grid(span, power_w, max_phase_rad, max_step):
        return np.full(round(span.length / max_step), max_step)

    monkeypatch.setattr(link, "nonlinear_phase_steps", grid)
    quick = partial(paper_metrics.timing.measure, warmup=0, repeats=1)
    monkeypatch.setattr(paper_metrics.timing, "measure", quick)
    monkeypatch.setattr(paper_studies, "IMDD_TEST_SEED", TINY_TEST_SEED)

    def make(name):
        values, _ = paper.read_plan(name)
        values["dataset"]["test_root_seed"] = TINY_TEST_SEED
        for spec in values["dataset"]["splits"].values():
            spec.update(frames=1, symbols=1024)
        values["model"]["config"].update(hidden=4, layers=1)
        values["training"]["overrides"].update(
            batch_positions=64,
            learning_rates=[0.001],
            candidate_updates=1,
            max_updates=2,
            validation_interval=1,
        )
        path = tmp_path / "plan.yaml"
        path.write_text(yaml.safe_dump(values))
        plan = paper.load_plan(path)
        if not (teachers / plan.dataset_id).exists():
            paper.generate(plan, "cpu")
        return plan

    return make


@pytest.mark.parametrize("name", [OOK, PAM4])
def test_run_reload_and_evaluate_once(name, tiny, teachers, monkeypatch):
    plan = tiny(name)
    out = runner.outputs_root() / "paper" / name
    read, opened = runner.load_span_split, []

    def after_reload(dataset, power, split, **kwargs):
        assert json.loads((out / "train_summary.json").read_text())["reload_check"]["matched"]
        opened.append((split, power))
        return read(dataset, power, split, **kwargs)

    # The training reads through another name, and must never read the test split.
    trained = set()

    def training_only(dataset, power, split, **kwargs):
        trained.add(split)
        assert split in ("train", "val"), "the training opened the test split"
        return read(dataset, power, split, **kwargs)

    monkeypatch.setattr(runner, "load_span_split", after_reload)
    monkeypatch.setattr(train.data, "load_span_split", training_only)
    summary = train.run_training(
        plan.model,
        plan.training,
        plan.dataset_id,
        track="paper",
        device="cpu",
        paper=plan,
        evaluate=True,
    )
    assert trained == {"train", "val"}
    # The training frames give the thresholds of the detector.
    assert opened == [(split, power) for power in POWERS for split in ("train", "test")]
    assert summary["evaluation_status"] == "amplitude_and_direct_detection"
    assert json.loads((out / "run_status.json").read_text())["status"] == "complete"
    assert [c["config"]["half_window"] for c in summary["candidates"]] == [5, 8]
    best = summary["best"]
    assert best["model"] == "direct_bilstm_sp" and summary["train_positions"] == 4 * 1024
    assert set(best["validation"]["received_nmse"]) == set(map(str, POWERS))
    manifest = read_manifest(teachers / plan.dataset_id)
    assert manifest["step_check"]["powers_dbm"] == [0, 15] and manifest["step_check"]["passed"]

    # The stored checkpoint gives the recorded errors on the test fields.
    model, _ = train.load_best(out / "best.pt")
    levels = IMDD_PLANS[name][0]
    for power in POWERS:
        text = (out / power_dir(power) / "metrics.json").read_text()
        r = json.loads(text, parse_constant=pytest.fail)
        assert r["study_id"] == 1 and r["power_dbm"] == power and not r["ase"]
        assert r["modulation"] == {2: "OOK", 4: "PAM4"}[levels] and "status" not in r
        assert (r["distance_km"], r["dispersion_ps_per_nm_km"]) == (20, 17)
        assert r["provenance"]["validation"] == summary["reload_check"]["validation"]
        assert r["y_skipped"] == Y_SKIPPED and "both polarizations" not in text
        limits = {k: (v["relation"], v["value"]) for k, v in r["reported_values"].items()}
        assert limits == {
            "distance": ("<", {2: 0.008, 4: 0.005}[levels]),
            "power": ("<", 0.02),
            "dispersion": ("<", 0.02),
            "spectrum": ("<", {2: 0.011, 4: 0.019}[levels]),
        }
        split = read(plan.dataset_id, power, "test", arrays=("x_rx", "tx_symbols"))
        test = link.ForwardLink.build(plan.channel, power, 1024, "cpu")
        x = test.launch(split.frame_seeds()[0])[2]
        predicted = LinkMap(model, summary["scale"], 64).predict(test, x, [torch.zeros_like(x)])
        reference = split.x_rx[0, 0].astype(complex)
        difference = np.abs(predicted[0].numpy()) - np.abs(reference)
        expected = np.sum(difference**2) / np.sum(np.abs(reference) ** 2)
        assert r["amplitude_nmse"] == pytest.approx(expected, rel=1e-5)
        assert_sums(r, reference)
        assert min(r["nmse"], r["power_nmse"], r["spectrum"]["nmse"]) > 0
        assert 0 < r["spectrum"]["error_share_outside"] < 1
        detection = r["direct_detection"]
        assert detection["symbols"] == 1024 and len(detection["thresholds_w"]) == levels - 1
        assert detection["model"]["symbol_errors"] > detection["reference"]["symbol_errors"]
        assert r["complexity"]["windows_per_link"] == 1024 and r["complexity"]["total"] > 0
        assert r["reference_complexity"]["steps_per_span"] == 20
        assert r["timing"]["n_spans"] == 1 and r["speed_ratio_skipped"]


def measure(plan, label, change, power=0.0):
    """The precise link with one change to the received field."""

    def factory(test):
        return lambda x, k: change(test.reference_span(x, k))

    paper.STUDIES[1].evaluate(plan, label, factory, power, device="cpu", measure_time=False)
    path = runner.outputs_root() / "paper" / label / power_dir(power) / "metrics.json"
    return json.loads(path.read_text(), parse_constant=pytest.fail)


ERRORS = ("nmse", "amplitude_nmse", "power_nmse")


def assert_sums(record, reference, diverged=False):
    """Every ratio is its own quotient, over sums of the stored field ``reference``."""
    lines = np.abs(np.fft.fft(reference)) ** 2
    energy, squares = np.sum(np.abs(reference) ** 2), np.sum(np.abs(reference) ** 4)
    expected = [
        *zip(ERRORS, (energy, energy, squares), strict=True),
        ("nmse", np.sum(lines**2)),
        ("nmse_without_carrier", np.sum(lines[1:] ** 2)),
    ]
    rows = [record] * 3 + [record["spectrum"]] * 2
    for row, (key, signal) in zip(rows, expected, strict=True):
        sums = row["sums"][key]
        assert sums["sum_sq_signal"] == pytest.approx(signal, rel=1e-12)
        if diverged:
            assert row[key] is None and sums["sum_sq_error"] is None
        else:
            assert row[key] == sums["sum_sq_error"] / sums["sum_sq_signal"]
    assert [len(row["sums"]) for row in (record, record["spectrum"])] == [3, 2]


@pytest.mark.parametrize("name", [OOK, PAM4])
def test_errors_from_known_changes(name, tiny):
    plan, levels = tiny(name), IMDD_PLANS[name][0]
    r = measure(plan, "precise", lambda y: y)
    assert [r[k] for k in ERRORS] == [0, 0, 0]
    spectrum, detection = r["spectrum"], r["direct_detection"]
    assert spectrum["nmse"] == spectrum["nmse_without_carrier"] == 0
    assert spectrum["error_share_outside"] is None
    ref = detection["reference"]
    assert detection["model"] == ref and ref["symbol_errors"] == 0
    # 20 km at 0 dBm leaves every eye open, by less than the transmitted spacing.
    assert len(ref["eye_opening"]) == levels - 1
    assert all(0.3 < opening < 1 for opening in ref["eye_opening"])

    # The band, thresholds and spectrum again, from the stored fields.
    arrays = ("x_rx", "tx_symbols")
    split, known = (
        load_span_split(plan.dataset_id, 0, s, arrays=arrays) for s in ("test", "train")
    )
    reference = split.x_rx[0, 0].astype(complex)
    assert_sums(r, reference)
    lines = np.abs(np.fft.fft(reference)) ** 2
    frequency = np.abs(np.fft.fftfreq(8192, 1 / 80))
    inside, below = (
        lines[f(frequency)].sum() / lines.sum()
        for f in (lambda f: f <= spectrum["band_ghz"], lambda f: f < spectrum["band_ghz"])
    )
    assert below < 0.99 <= inside
    current = intensity.detect(known.x_rx[0, 0], 8)
    means = [
        current[np.isclose(known.tx_symbols[0, 0], k / (levels - 1))].mean() for k in range(levels)
    ]
    middle = [(a + b) / 2 for a, b in zip(means, means[1:], strict=False)]
    assert detection["thresholds_w"] == pytest.approx(middle)
    # The openings, over the nominal spacing of equal levels with a mean of 1 mW.
    current = intensity.detect(split.x_rx[0, 0], 8)
    sent = np.rint(split.tx_symbols[0, 0].real * (levels - 1))
    gaps = [current[sent == k + 1].min() - current[sent == k].max() for k in range(levels - 1)]
    assert ref["eye_opening"] == pytest.approx(np.array(gaps) * (levels - 1) / 2e-3)
    assert "nominal level spacing 2 P / (M - 1)" in detection["definition"]

    # 1 % more amplitude: 1e-4 for field and amplitude, (1.01² - 1)² for power and spectrum.
    r = measure(plan, "gain", lambda y: 1.01 * y)
    assert r["nmse"] == pytest.approx(1e-4, rel=1e-4) == r["amplitude_nmse"]
    squared = [r["power_nmse"], *(r["spectrum"][k] for k in ("nmse", "nmse_without_carrier"))]
    assert squared == pytest.approx([0.0201**2] * 3, rel=1e-4)
    assert_sums(r, reference)
    assert r["spectrum"]["error_share_outside"] == pytest.approx(1 - inside, rel=1e-3)
    # A constant phase moves the field only. The detector and the spectrum cannot see it.
    r = measure(plan, "phase", lambda y: y * complex(math.cos(0.1), math.sin(0.1)))
    assert r["nmse"] == pytest.approx(2 - 2 * math.cos(0.1), rel=1e-4)
    assert max(r["amplitude_nmse"], r["power_nmse"], r["spectrum"]["nmse"]) < 1e-12
    assert r["direct_detection"]["model"]["symbol_errors"] == 0

    # A tone with 1 % of the energy, next to the signal and inside its band.
    def tone(bin_, y):
        n = torch.arange(y.shape[1], dtype=torch.float64)
        wave = torch.polar(torch.ones_like(n), 2 * math.pi * bin_ * n / n.numel())
        return y + 0.1 * y[0].abs().square().mean().sqrt() * torch.stack((wave, 0 * wave))

    for bin_, outside in ((3500, 1), (200, 0)):
        r = measure(plan, f"tone{bin_}", partial(tone, bin_))
        assert r["nmse"] == pytest.approx(0.01, rel=1e-4)
        assert r["spectrum"]["error_share_outside"] == pytest.approx(outside, abs=1e-6)
    # Outside the band the tone is one new line with 1 % of the energy.
    r = measure(plan, "tone", partial(tone, 3500))
    expected = (0.01 * lines.sum()) ** 2 / (lines**2).sum()
    assert r["spectrum"]["nmse"] == pytest.approx(expected, rel=0.01)


def test_symbol_errors_are_counted_where_the_model_is_wrong(tiny):
    plan = tiny(OOK)
    sent = load_span_split(plan.dataset_id, 0, "test", arrays=("tx_symbols",)).tx_symbols[0, 0].real
    ones = np.flatnonzero(sent == 1)[5:-5:7]

    def dark(y):
        y = y.clone()
        for k in ones:  # the whole slot of this symbol
            y[:, 8 * k - 4 : 8 * k + 5] = 0
        return y

    r = measure(plan, "dark", dark)
    found = r["direct_detection"]
    assert found["model"]["symbol_errors"] == len(ones) > 50
    assert found["reference"]["symbol_errors"] == 0
    assert found["model"]["eye_opening"][0] < 0 < found["reference"]["eye_opening"][0]


def test_divergence_at_one_power(tiny):
    plan = tiny(PAM4)
    r = measure(plan, "diverged", lambda y: y * math.inf, 5.0)
    assert r["status"] == "diverged" and r["first_diverged_span"] == 1 and r["reason"]
    # The precise SSFM keeps its sums and its band.
    split = load_span_split(plan.dataset_id, 5, "test", arrays=("x_rx",))
    assert_sums(r, split.x_rx[0, 0].astype(complex), diverged=True)
    assert r["spectrum"]["band_ghz"] > 0 and r["spectrum"]["error_share_outside"] is None
    detection = r["direct_detection"]
    assert detection["model"] is None and detection["reference"]["symbol_errors"] == 0
    assert r["timing_skipped"]
    # The other powers keep their own records.
    assert "status" not in measure(plan, "diverged", lambda y: y, 0.0)
