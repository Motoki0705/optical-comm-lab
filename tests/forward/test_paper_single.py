"""Paper comparisons on tiny frames. No use of real teachers or checkpoints."""

import json
import math
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch
import yaml

from optical_comm.data.storage import config_digest
from optical_comm.forward import (
    data,
    evaluate,
    link,
    paper,
    paper_metrics,
    physics,
    runner,
    train,
)
from optical_comm.forward.data import power_dir
from optical_comm.forward.models import build_model
from optical_comm.forward.models.base import SpanContext
from optical_comm.forward.models.operators import _modes
from optical_comm.forward.surrogate import chain_count, predict_steps, surrogate_factory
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
        (
            "ssfm_fno",
            "2348a3d5e9d8",
            "1a88d653a53061fb839dc06dd05c77f485f8b8a7880484675964a7629f192746",
        ),
        (
            "deeponet",
            "47897ffb8edd",
            "3374ae9e4a091ae14fde9f9123a5a754f1b44b9754694f4253df87f56c0cb847",
        ),
    ],
)
def test_published_plans(name, suffix, channel_hash):
    plan = paper.load_plan(name)
    assert plan.dataset_id == f"fwd_paper_{name}-{suffix}"
    assert plan.channel.config_hash() == channel_hash


@pytest.mark.parametrize(
    ("name", "study", "powers", "spans", "rate", "candidates"),
    [
        ("ssfm_fno", 12, [0], 30, 64, 1),
        ("deeponet", 7, [-3, 0, 3], 10, 28, 2),
        ("seno", 15, [5], 1, 30, 1),
        ("seno_p10", 15, [10], 1, 30, 1),
        ("seno_d120", 15, [5], 1, 30, 1),
    ],
)
def test_single_plans(name, study, powers, spans, rate, candidates):
    p = paper.load_plan(name)
    assert p.study == study and p.model.assumptions
    assert p.model.model == ("seno_samples" if study == 15 else name)
    assert p.channel.signal.symbol_rate_gbaud == rate
    assert p.channel.fiber.n_spans == spans and p.channel.amplifier.ase == (study != 15)
    assert p.training.powers_dbm == powers
    assert replace(p.training, powers_dbm=[0], scale_powers_mw=[1]) == replace(
        train.load_training_config(), powers_dbm=[0], scale_powers_mw=[1]
    )
    assert len(p.model.candidates()) == candidates
    assert [p.dataset.splits[s].frames for s in ("train", "val", "test")] == [
        200 if study == 15 else 4,
        1,
        2,
    ]
    assert all(s.symbols == 16384 for s in p.dataset.splits.values())
    assert evaluate.GUARD_SYMBOLS == 1024
    assert p.channel.cd_memory_symbols() + 2 * evaluate.GUARD_SYMBOLS < 16384
    if study == 15:
        assert p.model.steps == ([6] if name == "seno_d120" else [4])
        assert p.channel.fiber.span_length_km == 20 * p.model.steps[0]
        assert p.channel.cd_memory_symbols() * 4 / p.model.steps[0] == pytest.approx(
            10.79, abs=0.01
        )
        assert len(p.training.learning_rates) == 3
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
        ("seno", "model", {"steps": [4, 8]}),
        ("seno_d120", "model", {"steps": [4]}),
        ("seno_p10", "signal", {"symbol_rate_gbaud": 32}),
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
            step = {"ssfm_fno": 40000, "deeponet": 80000}.get(name, 20000)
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
        elif name.startswith("seno"):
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


@pytest.mark.parametrize("name", ["ssfm_fno", "deeponet", "seno", "seno_p10", "seno_d120"])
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
        if name in ("seno_p10", "seno_d120"):
            assert r["role"] == "baseline" and "power" not in r and "distance" not in r
            assert r["point"]["power_dbm"] == power
            assert r["point"]["distance_km"] == (400 if name == "seno_p10" else 120)
            assert r["complexity"]["total"] > 0 and r["timing_skipped"]
            continue
        for ref in r["reported_values"].values():
            assert {"source", "figure_table", "metric", "relation", "value", "unit"} <= ref.keys()
        cost = r["power"] if name == "seno" else r
        assert cost["complexity"]["total"] > 0 and cost["timing_skipped"]
        if name == "seno":
            assert [row["local_steps"] for row in r["distance"]["points"]] == list(range(1, 7))
            assert r["power"]["complexity"]["n_spans"] == 5
            for sweep in ("power", "distance"):
                base = r[sweep]["anchor"]["nmse"]
                for row in r[sweep]["points"]:
                    assert row["change_from_training_condition_db"] == pytest.approx(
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
                assert r["nmse"] == 0 and r["change_from_training_condition_db"] is None
                assert r["change_skipped"]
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


def test_seno_direct_fibre_and_training_anchors(tiny):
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
    assert r["distance"]["worst_beyond_80_km_nmse_db"] == pytest.approx(20 * math.log10(0.12))
    assert r["distance"]["points"][-1]["change_from_training_condition_db"] == pytest.approx(
        20 * math.log10(120 / 80)
    )
    assert r["power"]["points"][-1]["change_from_training_condition_db"] == pytest.approx(
        20 * math.log10(10 / 5)
    )


def test_seno_paired_baselines_and_split_isolation(tiny):
    records = {}
    training_and_val = set()
    for name in ("seno", "seno_p10", "seno_d120"):
        p = tiny(name)
        (power,) = p.training.powers_dbm
        for split in ("train", "val"):
            frames = runner.load_span_split(p.dataset_id, power, split, arrays=("tx_symbols",))
            training_and_val.add(frames.tx_symbols.tobytes())
        test = runner.load_span_split(p.dataset_id, power, "test", arrays=("tx_symbols",))
        records[name] = paper.STUDIES[15].evaluate(
            p, name, physics.precise, power, device="cpu", measure_time=False
        )
        assert "relative_degradation_db" not in json.dumps(records[name])
        assert "相対劣化" not in json.dumps(records[name], ensure_ascii=False)
    assert len(training_and_val) == 6 and test.tx_symbols.tobytes() not in training_and_val
    gen = records["seno"]
    for name, sweep in (("seno_p10", "power"), ("seno_d120", "distance")):
        base = records[name]
        assert base["test_symbols_sha256"] == gen["test_symbols_sha256"]
        assert base["test_frames"] == gen["test_frames"]
        assert base["point"]["nmse"] == 0
        assert "change_from_training_condition_db" not in base["point"]
        for key in (
            "launch_sha256",
            "sum_sq_signal",
            "span",
            "distance_km",
            "power_dbm",
            "local_steps",
        ):
            assert base["point"][key] == gen[sweep]["points"][-1][key]


def test_seno_sample_counts_and_legacy_config_hashes():
    spec = train.load_model_spec("seno")
    assert config_digest(asdict(spec)) == "15434984e404"
    old = [build_model("seno", cfg, 4) for cfg in spec.candidates()]
    assert [config_digest(asdict(m.config)) for m in old] == [
        "1312e0b63ddb",
        "dc260d6f9e63",
        "bcb0b175ea21",
        "1549f75b6921",
    ]
    assert [chain_count(m, 16384, 4, 20)["total"] for m in old] == [
        20040400,
        68808400,
        82978138.75,
        294583307.5,
    ]
    for m in old:
        assert m.n_params() == 413616
        clone = build_model("seno", asdict(m.config), 4)
        clone.load_state_dict(m.state_dict(), strict=True)

    cfg = paper.load_plan("seno").resolved()["candidates"][0]
    model = build_model("seno_samples", cfg, 4)
    assert model.n_params() == model.op_count().params == 404260
    assert [
        sum(p.numel() for p in group.parameters())
        for group in (model.branches, *model.encoder, model.norm, model.head)
    ] == [3200, 198272, 198272, 256, 4260]
    per_layer = 40 * (4 * 128**2 + 2 * 40 * 128 + 2 * 128 * 512 + 2 * 4 * 40 + 2 * (3 * 128 + 2))
    per_window = 40 * (4 * 32 * 24 + 3 * 128 + 2) + 2 * per_layer + 16 * 32 * (128 + 4)
    assert model.op_count().real_mults == (128 + 130 + 132 + 134) * per_window


@pytest.mark.parametrize("steps", [4, 6])
def test_seno_sample_tiling_and_checkpoint_gradients(steps):
    cfg = dict(block=8, width=8, ffn=16, head_width=4, layers=1, heads=2)
    model = build_model("seno_samples", dict(cfg, steps=steps), 4)
    factory = surrogate_factory(model, 0.01)
    one = paper_metrics._repeat(factory, 1).model
    assert all(a is b for a, b in zip(model.parameters(), one.parameters(), strict=True))
    assert one.context() == SpanContext(3, 8, 3)
    margin = 4 * steps - 1
    assert model.context() == SpanContext(margin, 8, margin)
    frames = torch.randn(1, 32, 16)
    # Independent periodic evolution at a stride of four symbols per window.
    expected = frames
    for _ in range(steps):
        expected = predict_steps(one, expected, 16)
    torch.testing.assert_close(predict_steps(model, frames, 24), expected, atol=2e-6, rtol=1e-5)
    model.train()
    x = torch.randn(1, model.context().length, 16)
    model(x).square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_deeponet_linear_control_and_first_span_error(tiny):
    p = tiny("deeponet")

    def run(label, factory):
        return paper.STUDIES[7].evaluate(
            p, label, factory, 0, device="cpu", measure_time=False, count={}
        )

    control = run("linear", physics.linear_span)
    for row in control["one_step"]:
        assert row["sum_sq_nonlinear"] > 0
        assert row["sum_sq_error"] == pytest.approx(row["sum_sq_nonlinear"])
        assert not row["nl_residual_withheld"] and row["nl_residual_nmse"] == pytest.approx(1)
    for row in control["chained"]:
        assert "sum_sq_nonlinear" not in row and row["nl_residual_skipped"]

    def first_only(test):
        def span(x, k):
            y = test.reference_span(x, k)
            return -y if k == 0 else y

        return span

    inverted = run("inverted", first_only)
    assert [r["nmse"] for r in inverted["one_step"]] == pytest.approx([4] + [0] * 9)
    assert inverted["chained"][0]["nmse"] == pytest.approx(4)
    # Matched ASE breaks exact sign symmetry after the first amplification.
    assert all(r["nmse"] > 0 for r in inverted["chained"][1:])


def _saved_divergence(plan, factory, power):
    options = {} if plan.study == 15 else {"count": {}}
    paper.STUDIES[plan.study].evaluate(
        plan, "unstable", factory, power, device="cpu", measure_time=True, **options
    )
    path = runner.outputs_root() / "paper" / "unstable" / power_dir(power) / "metrics.json"
    result = json.loads(path.read_text(), parse_constant=pytest.fail)
    assert result["status"] == "diverged" and result["reason"]
    return result


def test_seno_divergence_does_not_hide_worst_or_lose_finite_points(tiny, monkeypatch):
    plan = tiny("seno")

    def factory(test):
        def span(x, k):
            if test.channel.fiber.span_length_km == 120:
                return torch.full_like(x, math.nan)
            if test.launch_power_dbm == 5 and test.n_spans == 5 and k == 1:
                return torch.full_like(x, math.inf)
            assert torch.isfinite(x).all()
            return test.reference_span(x, k) * 1.01

        return span

    def time_finite(factory, test, seed):
        assert test.channel.fiber.span_length_km != 120 and test.n_spans == 1
        return {"n_spans": test.n_spans}

    monkeypatch.setattr(paper_metrics.timing, "measure", time_finite)
    result = _saved_divergence(plan, factory, 5)
    assert result["first_diverged_point"] == {"power_dbm": 5, "distance_km": 400}
    assert result["first_diverged_span"] == 2
    distance = result["distance"]
    ok, bad = distance["points"][-2:]
    assert ok["distance_km"] == 100 and ok["nmse"] == pytest.approx(1e-4)
    assert bad["distance_km"] == 120 and bad["status"] == "diverged"
    assert bad["nmse"] is bad["sum_sq_error"] is bad["nmse_db"] is None
    assert bad["timing_skipped"] and "zero" not in bad["nmse_db_skipped"]
    assert bad["change_from_training_condition_db"] is None and bad["change_status"] == "diverged"
    assert distance["worst_beyond_80_km_nmse_db"] is None
    assert distance["worst_beyond_80_km_status"] == "diverged"
    power = result["power"]
    assert power["anchor"]["status"] == "diverged" and power["timing_skipped"]
    assert power["points"][5]["first_diverged_span"] == 2
    assert power["points"][6]["nmse"] > 0 and power["points"][6]["change_status"] == "diverged"


@pytest.mark.parametrize(
    ("name", "index", "bad"), [("deeponet", 3, math.inf), ("ssfm_fno", 12, 1e200)]
)
def test_cdc_divergence_skips_invalid_dsp_and_timing(tiny, name, index, bad):
    plan = tiny(name)

    def factory(test):
        def span(x, k):
            assert torch.isfinite(x).all()
            y = test.reference_span(x, k)
            if k == index:
                y[0] = bad  # One polarization invalidates the pooled result.
            return y

        return span

    result = _saved_divergence(plan, factory, 0)
    assert result["timing_skipped"] and result["first_diverged_span"] == index + 1
    assert result["chained"][-1]["status"] == "diverged"
    assert result["chained"][-1]["nmse"] is None
    points = result["transmission"]["cdc"]
    for point in points:
        assert math.isfinite(point["reference_snr_db"])
        if point["span"] <= index:
            assert point["abs_delta_snr_db"] == 0
            continue
        assert point["model_snr_db"] is point["abs_delta_snr_db"] is None
        assert point["status"] == "diverged" and "zero" not in point["snr_skipped"]
        assert all(pol["model"]["snr_db"] is None for pol in point["polarizations"].values())
    if name == "deeponet":
        assert result["one_step"][index]["nl_residual_nmse"] is None
        assert result["one_step"][index]["status"] == "diverged"
        assert result["one_step"][index + 1]["nmse"] == 0
    else:
        first, *rest = result["improvement"]
        assert first["nmse_reduction"] > 0 and first["abs_snr_error_reduction_db"] is not None
        for row in rest:
            assert row["status"] == "diverged"
            assert row["nmse_reduction"] is row["abs_snr_error_reduction_db"] is None


@pytest.mark.parametrize("field_first", [True, False])
def test_mixed_frame_failures_keep_the_earliest_span(tiny, monkeypatch, field_first):
    plan = tiny("deeponet")
    split = runner.load_span_split(plan.dataset_id, 0, "test", arrays=("x", "tx_symbols"))
    meta = split.meta
    seeds = [data.frame_seed(meta["root_seed"], "test", 0, i) for i in range(2)]
    two = replace(
        split,
        x=np.repeat(split.x, 2, axis=0),
        tx_symbols=np.repeat(split.tx_symbols, 2, axis=0),
        meta={
            **meta,
            "n_frames": 2,
            "frames": [{"frame": i, "seed": data._seed_record(s)} for i, s in enumerate(seeds)],
        },
    )
    test = link.ForwardLink.build(plan.channel, 0, split.n_symbols, "cpu")
    # One frame loses its field at span 4, the other only fails in the receiver at span 10.
    lost, frame, received = (0 if field_first else 1), -1, 0
    recover = evaluate.recovered_symbols

    def factory(test):
        def span(x, k):
            nonlocal frame
            frame += k == 0
            y = test.reference_span(x, k)
            return y * math.nan if (frame, k) == (lost, 3) else y

        return span

    def receiver(*args):
        nonlocal received
        received += 1
        # Reference then model in each frame. The lost frame never reaches the model call.
        if received == (3 if field_first else 2):
            raise FloatingPointError
        return recover(*args)

    monkeypatch.setattr(evaluate, "recovered_symbols", receiver)
    errors = evaluate.SpanErrors([10])
    (point,) = evaluate.cdc_by_distance(factory, two, test, [10], errors=errors)
    assert received == 3 and frame == 1
    assert point["status"] == "diverged" and point["first_diverged_span"] == 4
    assert "field" in point["reason"] and "receiver" not in point["reason"]
    assert errors.report()["chained"][0]["first_diverged_span"] == 4


def test_nonfinite_reference_fails_run(tiny, monkeypatch):
    p = tiny("seno_d120")

    def invalid(self, x, k):
        return torch.full_like(x, math.nan)

    monkeypatch.setattr(link.ForwardLink, "reference_span", invalid)
    with pytest.raises(ValueError, match="non-finite reference"):
        train.run_training(
            p.model,
            p.training,
            p.dataset_id,
            track="paper",
            device="cpu",
            paper=p,
            evaluate=True,
            measure_time=False,
        )
    out = runner.outputs_root() / "paper" / p.model.name
    assert json.loads((out / "run_status.json").read_text())["status"] == "failed"
    assert not list(out.rglob("metrics.json"))


def test_nonfinite_launch_fails_before_comparison(tiny, monkeypatch):
    p = tiny("deeponet")
    read = runner.load_span_split

    def corrupt(*args, **kwargs):
        split = read(*args, **kwargs)
        x = split.x.copy()
        x[0, 0, 0, 0] = np.inf
        return replace(split, x=x)

    monkeypatch.setattr(runner, "load_span_split", corrupt)
    with pytest.raises(ValueError, match="non-finite test launch"):
        paper.STUDIES[7].evaluate(p, "invalid", physics.precise, 0, device="cpu", count={})
