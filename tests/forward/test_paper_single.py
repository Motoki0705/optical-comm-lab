"""Paper comparisons on tiny frames. No use of real teachers or checkpoints."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest
import torch
import yaml

from optical_comm.forward import (
    evaluate,
    link,
    paper,
    paper_metrics,
    paper_summary,
    physics,
    runner,
    train,
)
from optical_comm.forward.data import power_dir
from optical_comm.forward.models import build_model
from optical_comm.forward.models.operators import _modes
from optical_comm.forward.surrogate import surrogate_factory
from optical_comm.simulation import pipeline


@pytest.mark.parametrize(
    ("name", "suffix", "channel_hash"),
    [
        (
            "co_lstm",
            "040fb041c83b",
            "ca2a614c3e9074c5c29effe203db2dd25f1684996a7d0ba6d25d82e8690f713b",
        ),
        ("kno", "abbdfb38c5c5", "e02c358126b5b0bf5b467f926a103052fd70bfac586a8cf4c19ed8cdea82c649"),
        (
            "fdd_bilstm",
            "f5313c1a316c",
            "49ea4bf3cd1b6c8a21d55e767550508f62881eb3f23ae09e2247e9c55eac4fd2",
        ),
    ],
)
def test_published_plans(name, suffix, channel_hash):
    plan = paper.load_plan(name)
    assert plan.dataset_id == f"fwd_paper_{name}-{suffix}"
    assert plan.channel.config_hash() == channel_hash
    assert set(paper_summary.PLANS) == {3, 9, 13}


@pytest.mark.parametrize(
    ("name", "study", "powers", "spans", "rate", "candidates"),
    [
        ("ssfm_fno", 12, [0], 30, 64, 1),
        ("deeponet", 7, [-3, 0, 3], 10, 28, 2),
        ("seno", 15, [5], 1, 32, 4),
    ],
)
def test_single_plans(name, study, powers, spans, rate, candidates):
    p = paper.load_plan(name)
    assert p.study == study and p.model.model == name and p.model.assumptions
    assert p.channel.signal.symbol_rate_gbaud == rate
    assert p.channel.fiber.n_spans == spans and p.channel.amplifier.ase == (study != 15)
    assert p.training.powers_dbm == powers
    assert replace(p.training, powers_dbm=[0], scale_powers_mw=[1]) == replace(
        train.load_training_config(), powers_dbm=[0], scale_powers_mw=[1]
    )
    assert len(p.model.candidates()) == candidates
    assert [p.dataset.splits[s].frames for s in ("train", "val", "test")] == [4, 1, 2]
    assert all(s.symbols == 16384 for s in p.dataset.splits.values())
    assert evaluate.GUARD_SYMBOLS == 1024
    assert p.channel.cd_memory_symbols() + 2 * evaluate.GUARD_SYMBOLS < 16384
    if study == 15:
        assert p.model.steps == [4, 8]
    if study == 12:
        assert p.channel.cd_memory_symbols() == pytest.approx(1473.18, abs=0.01)
        (candidate,) = p.resolved()["candidates"]
        assert candidate["physics"]["symbol_rate"] == 64e9
        for n in (candidate["block"] + 2 * candidate["pad"], 16384):
            df = p.channel.symbol_rate / n
            assert (_modes(n) - 1) * df <= 35.2e9 < _modes(n) * df


@pytest.mark.parametrize(
    ("name", "section", "change"),
    [
        ("ssfm_fno", "fiber", {"n_spans": 29}),
        ("ssfm_fno", "ssfm", {"max_step_km": 1}),
        ("deeponet", "signal", {"symbol_rate_gbaud": 100}),
        ("deeponet", "amplifier", {"ase": False}),
        ("seno", "amplifier", {"ase": True}),
        ("seno", "fiber", {"span_length_km": 20}),
        ("seno", "model", {"steps": [1, 4]}),
    ],
)
def test_wrong_plan_before_test(name, section, change, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected test access")

    monkeypatch.setattr(runner, "load_span_split", forbidden)
    plan = paper.load_plan(name)
    values = plan.source
    if section == "model":
        invalid = replace(plan, model=replace(plan.model, **change))
        values["model"].update(change)
    else:
        invalid = replace(plan, channel=plan.channel.with_overrides({section: change}))
        values["channel"]["overrides"][section].update(change)
    with pytest.raises(ValueError, match="study"):
        paper.STUDIES[plan.study].evaluate(
            invalid, "wrong", physics.precise, plan.training.powers_dbm[0], device="cpu"
        )
    path = tmp_path / "wrong.yaml"
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="study"):
        paper.main(["--plan", str(path), "train", "--device", "cpu"])


@pytest.fixture(scope="module")
def teachers(tmp_path_factory):
    return tmp_path_factory.mktemp("teachers")


@pytest.fixture
def tiny(tmp_path, teachers, monkeypatch):
    monkeypatch.setenv("NLC_OUTPUTS_ROOT", str(tmp_path / "outputs"))
    monkeypatch.setenv("NLC_DATASET_ROOT", str(teachers))

    def make(name):
        def grid(span, *args):
            step = {"seno": 20000, "ssfm_fno": 40000, "deeponet": 80000}[name]
            return np.full(round(span.length / step), float(step))

        # Same coarse test grid in both independent propagation paths.
        monkeypatch.setattr(link, "nonlinear_phase_steps", grid)
        monkeypatch.setattr(pipeline, "nonlinear_phase_steps", grid)
        values = paper.load_plan(name).source
        # Exercise CDC and both guard edges on a short periodic frame. The
        # production guard and dispersion budget are checked in test_single_plans.
        monkeypatch.setattr(evaluate, "GUARD_SYMBOLS", 128)
        for spec in values["dataset"]["splits"].values():
            spec.update(frames=1, symbols=1024)
        values["training"]["overrides"].update(
            learning_rates=[0.001],
            batch_positions=512,
            candidate_updates=1,
            max_updates=1,
            validation_interval=1,
        )
        model = values["model"]
        if name == "ssfm_fno":
            model["config"].update(width=4, layers=1, block=64, pad=8)
        elif name == "seno":
            model.update(windows=[9], steps=[4])
            model["config"].update(width=4, layers=1, heads=1, ffn=8, head_width=4)
        else:
            model.update(windows=[3])
            model["config"].update(trunk_width=4, layers=1)
        path = tmp_path / "plan.yaml"
        path.write_text(yaml.safe_dump(values))
        plan = paper.load_plan(path)
        if not (teachers / plan.dataset_id).exists():
            paper.generate(plan, "cpu")
        return plan

    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield make
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("name", ["ssfm_fno", "deeponet", "seno"])
def test_single_reload_and_evaluate_once(tiny, name, monkeypatch):
    p = tiny(name)
    out = runner.outputs_root() / "paper" / name
    read = runner.load_span_split
    powers = []

    def after_reload(dataset, power, split, **kwargs):
        assert split == "test"
        assert json.loads((out / "train_summary.json").read_text())["reload_check"]["matched"]
        powers.append(power)
        return read(dataset, power, split, **kwargs)

    monkeypatch.setattr(runner, "load_span_split", after_reload)
    summary = train.run_training(
        p.model,
        p.training,
        p.dataset_id,
        track="paper",
        device="cpu",
        paper=p,
        evaluate=True,
        measure_time=False,
    )
    assert powers == p.training.powers_dbm
    assert summary["evaluation_status"] == paper.STUDIES[p.study].status
    for power in powers:
        r = json.loads((out / power_dir(power) / "metrics.json").read_text())
        assert (
            r["study_id"] == p.study
            and r["provenance"]["validation"] == summary["reload_check"]["validation"]
        )
        for ref in r["reported_values"].values():
            assert {"source", "figure_table", "metric", "relation", "value", "unit"} <= ref.keys()
        cost = r["power"] if name == "seno" else r
        assert cost["complexity"]["total"] > 0 and cost["timing_skipped"]
        if name == "seno":
            assert [row["local_steps"] for row in r["distance"]["points"]] == list(range(1, 7))
            assert r["power"]["complexity"]["n_spans"] == 5
            for sweep in ("power", "distance"):
                base = r[sweep]["base"]["nmse"]
                for row in r[sweep]["points"]:
                    assert row["relative_degradation_db"] == pytest.approx(
                        10 * math.log10(row["nmse"] / base)
                    )


@pytest.mark.parametrize("name", ["ssfm_fno", "deeponet", "seno"])
def test_reference_and_known_error(tiny, name):
    plan = tiny(name)
    power = 5 if name == "seno" else 0
    options = {} if name == "seno" else {"count": {}}

    def run(label, factory):
        return paper.STUDIES[plan.study].evaluate(
            plan,
            label,
            factory,
            power,
            device="cpu",
            measure_time=False,
            **options,
        )

    ref = run("precise", physics.precise)
    if name == "seno":
        assert [r["power_dbm"] for r in ref["power"]["points"]] == list(range(11))
        for sweep in ("power", "distance"):
            for r in ref[sweep]["points"]:
                assert r["nmse"] == 0 and r["relative_degradation_db"] is None
                assert r["degradation_skipped"]
        return
    for row in ref["chained"] + ref.get("one_step", []):
        assert row["nmse"] == 0
    points = ref["transmission"]["cdc"]
    assert all(r["abs_delta_snr_db"] == 0 for r in points)
    for point in points:
        assert point["guard_symbols"] == 128
        pols = [row["reference"] for row in point["polarizations"].values()]
        ratio = sum(p["sum_sq_signal"] for p in pols) / sum(p["sum_sq_error"] for p in pols)
        assert point["reference_snr_db"] == pytest.approx(10 * math.log10(ratio))
    if name == "deeponet":
        assert len(ref["one_step"]) == len(ref["chained"]) == 10
        assert points[0]["reported_reference_snr_db"] == 26.1
        assert points[0]["reported_model_snr_db"] == 25.9
    else:
        assert [r["distance_km"] for r in points] == [800, 1600, 2400]
        for delta, coarse in zip(ref["improvement"], ref["coarse_ssfm"]["chained"], strict=True):
            assert delta["nmse_reduction"] == coarse["nmse"] > 0

    def perturb(test):
        def span(x, k):
            y = test.reference_span(x, k)
            return y * 1.25 if k == test.n_spans - 1 else y

        return span

    bad = run("perturbed", perturb)
    assert bad["chained"][-1]["nmse"] == pytest.approx(0.25**2)
    if name == "deeponet":
        assert bad["one_step"][-1]["nmse"] == pytest.approx(0.25**2)


def test_seno_direct_fibre_and_bases(tiny):
    p = tiny("seno")
    seen = []

    def direct(test):
        def span(x, k):
            km = test.channel.fiber.span_length_km
            y = test.propagator.forward(x, np.full(int(km // 20), 20000.0))
            if test.n_spans == 1:
                seen.append(km)
                return y * (1 + km / 1000)
            return y * (1 + test.launch_power_dbm / 100) if k == 4 else y

        return span

    r = paper.STUDIES[15].evaluate(p, "direct", direct, 5, device="cpu", measure_time=False)
    assert seen == list(range(20, 121, 20))
    for row in r["distance"]["points"]:
        assert row["nmse"] == pytest.approx((row["local_steps"] * 20 / 1000) ** 2)
    assert r["distance"]["worst_unseen_nmse_db"] == pytest.approx(20 * math.log10(0.12))
    assert r["distance"]["max_degradation_100_120_db"] == pytest.approx(20 * math.log10(120 / 80))
    assert r["power"]["points"][-1]["relative_degradation_db"] == pytest.approx(
        20 * math.log10(10 / 5)
    )


@pytest.mark.parametrize("steps", [4, 8])
def test_seno_shares_weights_and_changes_context(steps):
    model = build_model("seno", {"steps": steps}, 4)
    factory = surrogate_factory(model, 0.01)
    for k in range(1, 7):
        rule = paper_metrics._repeat(factory, k * steps // 4)
        assert rule.model.context().left == model.context().left * k // 4
        assert all(a is b for a, b in zip(model.parameters(), rule.model.parameters(), strict=True))
        assert model.config.steps == steps
