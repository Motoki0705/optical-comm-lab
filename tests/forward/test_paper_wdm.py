"""Study 10: five-carrier plan on tiny CPU links only, no real teacher or checkpoint."""

import json
import math
from dataclasses import replace
from functools import partial

import numpy as np
import pytest
import torch
import yaml

from optical_comm.data.generation import frame_seed
from optical_comm.forward import evaluate, link, paper, paper_metrics, physics, runner, train
from optical_comm.forward.data import power_dir
from optical_comm.forward.link import ForwardLink
from optical_comm.forward.models import build_model
from optical_comm.forward.models.base import SpanContext
from optical_comm.forward.surrogate import predict_steps
from optical_comm.forward.teacher_steps import StepRule, compare_steps, longest_step_km
from optical_comm.simulation import pipeline

SEQ = "seq2seq_fdd"


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def lstm_params(inputs, hidden, layers, outputs):
    """Two bias vectors per gate as in PyTorch, both directions, one linear head."""
    sizes = [inputs] + [2 * hidden] * (layers - 1)
    recurrent = sum(2 * 4 * hidden * (size + hidden + 2) for size in sizes)
    return recurrent + (2 * hidden + 1) * outputs


def test_seq2seq_plan():
    p = paper.load_plan(SEQ)
    ch, fit = p.channel, p.training
    assert p.study == 10 and p.model.assumptions and p.model.changes_from_paper
    assert ch.link_length == 1_200_000 and ch.amplifier.ase
    assert [p.dataset.splits[s].frames for s in ("train", "val", "test")] == [4, 1, 2]
    (symbols,) = {s.symbols for s in p.dataset.splits.values()}
    assert symbols * 150 / 140 == 18000 and symbols / 600 == 28
    assert ch.cd_memory_symbols() + 2 * evaluate.GUARD_SYMBOLS < symbols
    common = train.load_training_config()
    assert fit == replace(
        common,
        powers_dbm=[8.5],
        scale_powers_mw=fit.scale_powers_mw,
        batch_positions=4200,
        initial_block=20,
        transfer_min_updates=1,
    )
    assert fit.scale_powers_mw == [pytest.approx(5 * 10**0.85)]  # all five carriers
    # Stage 2 runs for 4.5% of stage 1 inside the common cap of 40000 updates.
    first = fit.first_stage_budget()
    assert (first, fit.transfer_updates(first)) == (38277, 1722)

    (config,) = p.resolved()["candidates"]
    model = build_model(p.model.model, config, ch.signal.sps_sim)
    assert model.features == 80 and model.n_params() == lstm_params(80, 240, 3, 80) == 3429200
    model.train()
    windows = []
    for transfer in (False, True):
        model.start_stage(transfer, fit.initial_block)
        windows.append(model.context())
    assert windows == [SpanContext(20, 20, 20), SpanContext(20, 600, 20)]
    assert model.eval().context() == SpanContext(200, 600, 200)
    # The nonlinear memory of comparison paper eqs. (9)-(10) fits the inference margins only.
    leff = (1 - 1 / ch.span_gain) / ch.alpha
    memory = leff * abs(ch.beta2) * 2 * math.pi * (4 * 150e9 + 1.05 * 140e9) * 140e9
    assert 2 * 20 < memory < 2 * 200


def test_staged_windows_return_the_central_block():
    config = dict(hidden=4, layers=1, pad=5, block=8, initial_pad=2, transfer_block=6)
    model = build_model("staged_seq2seq", {**config, "transfer_pad": 3}, 2)
    x = torch.randn(3, 40, 8)
    model.train()
    for transfer, pad, block in ((False, 2, 4), (True, 3, 6)):
        model.start_stage(transfer, 4)
        hidden, _ = model.lstm(x[:, : 2 * pad + block])
        expected = model.head(hidden[:, pad:-pad])
        assert expected.shape[1] == block
        assert torch.equal(model(x[:, : 2 * pad + block]), expected)
    # Inference tiles a periodic frame with its own margins, whatever stage came last.
    model.eval()
    first = model(torch.cat((x[:1, -5:], x[:1, :13]), dim=1))
    assert torch.equal(predict_steps(model, x, 16)[:1, :8], first) or torch.allclose(
        predict_steps(model, x, 16)[:1, :8], first, atol=1e-6
    )


WRONG_SEQ = [
    ("fiber", {"n_spans": 10}),
    ("fiber", {"span_length_km": 40}),
    ("amplifier", {"ase": False}),
    ("amplifier", {"noise_figure_db": 4.5}),
    ("ssfm", {"max_step_km": 0.0132}),  # the first spurious resonance is at 13.15 m
    ("ssfm", {"max_nonlinear_phase_deg": 0.5}),
    ("signal", {"rolloff": 0.1, "symbol_rate_gbaud": 100.0}),
    ("signal", {"n_channels": 3}),
    ("signal", {"channel_spacing_ghz": 160.0}),
    ("signal", {"sps_sim": 10}),
    ("config", {"block": 1200}),
    ("config", {"initial_pad": 40}),
    ("config", {"transfer_block": 300}),
    ("config", {"transfer_pad": 200}),
    ("config", {"fdd": False}),
    ("model", {"pads": [20]}),
    ("training", {"initial_block": 16}),
    ("training", {"transfer_min_updates": 500}),
    ("training", {"batch_positions": 4000}),
    ("training", {"scale_powers_mw": [7.08]}),
    ("training_spans", [0]),
    ("symbols", 14336),
]


def rejected(name, study, section, change, tmp_path, monkeypatch):
    """Both the direct evaluation and the command line stop before any test access."""

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected test access")

    monkeypatch.setattr(runner, "load_span_split", forbidden)
    plan = paper.load_plan(name)
    values = plan.source
    if section == "config":
        invalid = replace(plan, model=replace(plan.model, config={**plan.model.config, **change}))
        values["model"]["config"].update(change)
    elif section == "model":
        invalid = replace(plan, model=replace(plan.model, **change))
        values["model"].update(change)
    elif section == "training":
        invalid = replace(plan, training=replace(plan.training, **change))
        values["training"]["overrides"].update(change)
    elif section == "training_spans":
        invalid = replace(plan, training_spans=change)
        values["training_spans"] = change
    elif section == "symbols":
        splits = {k: replace(s, symbols=change) for k, s in plan.dataset.splits.items()}
        invalid = replace(plan, dataset=replace(plan.dataset, splits=splits))
        for spec in values["dataset"]["splits"].values():
            spec["symbols"] = change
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


@pytest.mark.parametrize(("section", "change"), WRONG_SEQ)
def test_wrong_seq2seq_plan_before_test(section, change, tmp_path, monkeypatch):
    rejected(SEQ, 10, section, change, tmp_path, monkeypatch)


# ------------------------------------------------------------------ teacher step check
def test_longest_step_is_the_first_spurious_resonance():
    channel = paper.load_plan(SEQ).channel
    step = 1000 * longest_step_km(channel)
    assert step == pytest.approx(13.15, abs=0.05)
    # Phase mismatch of the widest mixing product over one step.
    assert abs(channel.beta2) * (2 * math.pi * 747e9) ** 2 * step == pytest.approx(2 * math.pi)
    assert 1000 * channel.ssfm.max_step_km < step


def short_plan(max_step_km):
    """Two spans and steps of kilometres. The step check itself never validates the plan."""
    plan = paper.load_plan(SEQ)
    channel = plan.channel.with_overrides(
        {
            "fiber": {"n_spans": 2},
            "ssfm": {"max_step_km": max_step_km, "max_nonlinear_phase_deg": 100.0},
        }
    )
    splits = {k: replace(s, symbols=1344) for k, s in plan.dataset.splits.items()}
    return replace(plan, channel=channel, dataset=replace(plan.dataset, splits=splits))


def test_step_check_compares_the_same_launch_and_ase():
    plan = short_plan(8.0)
    rule = StepRule(power_dbm=8.5, fine_step_km=2.0, max_nmse=1.0, basis="test")
    record = compare_steps(plan, rule, "cpu")
    assert (record["teacher_steps_per_span"], record["fine_steps_per_span"]) == (10, 40)
    # Independent propagation of training frame 0 through the shared frame loop.
    seed = frame_seed(plan.dataset.root_seed, "train", 8.5, 0)
    outputs = []
    for km in (8.0, 2.0):
        channel = plan.channel.with_overrides({"ssfm": {"max_step_km": km}})
        test = ForwardLink.build(channel, 8.5, 1344, "cpu")
        spans = []
        test.propagate(test.launch(seed)[2], seed, on_span=lambda k, x, y, s=spans: s.append(y))
        outputs.append(spans)
    expected = [
        float((a - b).abs().square().sum() / b.abs().square().sum())
        for a, b in zip(*outputs, strict=True)
    ]
    assert record["nmse_by_span"] == pytest.approx(expected, rel=1e-9)
    assert 0 < record["nmse_one_span"] < record["nmse_link"] and record["passed"]
    with pytest.raises(ValueError, match="twice the teacher"):
        compare_steps(plan, replace(rule, fine_step_km=7.0), "cpu")


def test_step_check_command_fails_loudly(monkeypatch, capsys):
    rule = paper.STUDIES[10].step_rule
    # The paper's fixed step at 1/100 of its reported NMSE.
    assert (rule.power_dbm, rule.fine_step_km, rule.max_nmse) == (8.5, 0.005, 0.0037 / 100)
    loose, plan = replace(rule, fine_step_km=4.0, max_nmse=1e-12), short_plan(8.0)
    monkeypatch.setitem(paper.STUDIES, 10, replace(paper.STUDIES[10], step_rule=loose))
    monkeypatch.setattr(paper, "load_plan", lambda name: plan)
    with pytest.raises(RuntimeError, match="study 10: the teacher step error"):
        paper.main(["--plan", SEQ, "check-steps", "--device", "cpu"])
    record = json.loads(capsys.readouterr().out)
    assert not record["passed"] and record["nmse_link"] > record["max_nmse"]
    monkeypatch.undo()
    with pytest.raises(ValueError, match="study 13 has no teacher step check"):
        paper.main(["--plan", "kno", "check-steps", "--device", "cpu"])


# ------------------------------------------------------------------ tiny runs
@pytest.fixture(scope="module")
def teachers(tmp_path_factory):
    return tmp_path_factory.mktemp("teachers")


@pytest.fixture
def tiny(tmp_path, teachers, monkeypatch):
    monkeypatch.setenv("NLC_OUTPUTS_ROOT", str(tmp_path / "outputs"))
    monkeypatch.setenv("NLC_DATASET_ROOT", str(teachers))

    def grid(span, *args):
        return np.array([span.length])

    # One teacher step per span in both independent propagation paths.
    monkeypatch.setattr(link, "nonlinear_phase_steps", grid)
    monkeypatch.setattr(pipeline, "nonlinear_phase_steps", grid)
    quick = partial(paper_metrics.timing.measure, warmup=0, repeats=1)
    monkeypatch.setattr(paper_metrics.timing, "measure", quick)

    def make(name, symbols, batch):
        values = paper.load_plan(name).source
        for spec in values["dataset"]["splits"].values():
            spec.update(frames=1, symbols=symbols)
        values["model"]["config"].update(hidden=4, layers=1)
        values["training"]["overrides"].update(
            learning_rates=[0.001],
            batch_positions=batch,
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
    assert opened == list(plan.dataset.splits["test"].powers_dbm) and len(opened) == 1
    assert json.loads((out / "run_status.json").read_text())["status"] == "complete"
    text = (out / power_dir(opened[0]) / "metrics.json").read_text()
    record = json.loads(text, parse_constant=pytest.fail)
    assert record["provenance"]["validation"] == summary["reload_check"]["validation"]
    return summary, record


def measure(plan, label, factory):
    (power,) = plan.dataset.splits["test"].powers_dbm
    paper.STUDIES[plan.study].evaluate(
        plan, label, factory, power, device="cpu", measure_time=False
    )
    path = runner.outputs_root() / "paper" / label / power_dir(power) / "metrics.json"
    return json.loads(path.read_text(), parse_constant=pytest.fail)


def tiny_seq(tiny):
    return tiny(SEQ, 4200, 600)


def test_seq2seq_run_reload_and_evaluate_once(tiny, monkeypatch):
    p = tiny_seq(tiny)
    summary, r = run_once(p, SEQ, monkeypatch)
    assert [(s["stage"], s["block"], s["updates"]) for s in summary["stages"]] == [
        ("main", 20, 1),
        ("transfer", 600, 1),
    ]
    assert summary["best"]["context"] == dict(left=200, out=600, right=200)
    assert summary["evaluation_status"] == "full_band_nmse_and_cdc"
    assert r["study_id"] == 10 and r["ase"] and "status" not in r
    assert r["reported_values"]["NMSE"]["value"] == 0.0037
    for rows in (r["chained"], r["one_step"]):
        assert [row["span"] for row in rows] == list(range(1, 16))
    assert r["full_band_nmse"] == dict(distance_km=1200, nmse=r["chained"][-1]["nmse"])
    assert r["full_band_nmse"]["nmse"] > 0 and r["timing"]["n_spans"] == 15
    assert r["complexity"] is None and "84000" in r["complexity_skipped"]
    (point,) = r["transmission"]["cdc"]
    assert point["distance_km"] == 1200 and point["abs_delta_snr_db"] >= 0


def test_full_band_error_sees_every_carrier(tiny):
    p = tiny_seq(tiny)
    ref = measure(p, "precise", physics.precise)
    assert all(row["nmse"] == 0 for row in ref["chained"] + ref["one_step"])
    assert ref["full_band_nmse"]["nmse"] == ref["transmission"]["cdc"][0]["abs_delta_snr_db"] == 0

    def neighbour(test):
        # A tone on the next carrier with 1% of the field energy, only at the end of the link.
        n = torch.arange(test.n_samples, dtype=torch.float64)
        tone = torch.polar(torch.ones_like(n), 2 * math.pi * 4500 * n / test.n_samples)

        def span(x, k):
            y = test.reference_span(x, k)
            if k < 14:
                return y
            rms = y.abs().square().mean().sqrt()
            return y + 0.1 * rms * tone

        return span

    # Bin 4500 of 4200 symbols at 140 GBd is exactly 150 GHz.
    bad = measure(p, "neighbour", neighbour)
    assert [row["nmse"] for row in bad["chained"][:-1]] == [0] * 14
    assert bad["full_band_nmse"]["nmse"] == pytest.approx(0.01)
    # The centre-channel receiver cannot see it, which is why the full band is compared.
    assert bad["transmission"]["cdc"][0]["abs_delta_snr_db"] < 1e-6

    def broken(test):
        return lambda x, k: test.reference_span(x, k) * (math.nan if k == 7 else 1)

    lost = measure(p, "broken", broken)
    assert lost["full_band_nmse"]["nmse"] is None
    assert lost["full_band_nmse"]["status"] == lost["status"] == "diverged"
    assert lost["full_band_nmse"]["first_diverged_span"] == 8 and lost["timing_skipped"]
