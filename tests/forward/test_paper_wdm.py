"""Studies 8, 10 and 14: WDM plans on tiny CPU links only, no real teacher or checkpoint."""

import contextlib
import json
import math
import shutil
from dataclasses import replace
from functools import partial
from itertools import count

import h5py
import numpy as np
import pytest
import torch
import yaml

from optical_comm.data.generation import frame_seed
from optical_comm.data.storage import array_sha256
from optical_comm.evaluation.metrics import q_from_ber
from optical_comm.forward import (
    evaluate,
    link,
    paper,
    paper_metrics,
    paper_studies,
    physics,
    runner,
    train,
)
from optical_comm.forward.data import SpanSplit, power_dir, smooth_length
from optical_comm.forward.link import ForwardLink
from optical_comm.forward.models import build_model
from optical_comm.forward.models.base import SpanContext
from optical_comm.forward.surrogate import launch_powers_mw, predict_steps
from optical_comm.forward.teacher_steps import (
    StepRule,
    compare_steps,
    longest_step_km,
    record_holds,
)
from optical_comm.simulation import pipeline
from optical_comm.simulation.transmitter.modulation import bits_to_symbols, symbols_to_bits

SEQ, CODED = "seq2seq_fdd", "param_seq2seq"
WIDE, WIDE_LSTM, WIDE_SPAN1 = tuple(paper_studies.TRANSFORMER_PLANS)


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
    elif section in ("test", "dataset"):
        dataset, source = plan.dataset, values["dataset"]
        if section == "test":
            splits = dict(dataset.splits, test=replace(dataset.splits["test"], **change))
            invalid = replace(plan, dataset=replace(dataset, splits=splits))
            source["splits"]["test"].update(change)
        else:
            invalid = replace(plan, dataset=replace(dataset, **change))
            source.update(change)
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


# ------------------------------------------------------------------ study 14
def test_coded_plan():
    p = paper.load_plan(CODED)
    ch, fit = p.channel, p.training
    assert p.study == 14 and p.model.assumptions and p.model.changes_from_paper
    assert ch.link_length == 800_000 and ch.amplifier.ase
    powers = [1.5, 3.54, 4.68, 5.19, 5.64, 6.05]
    assert fit.powers_dbm == powers == list(paper_metrics.CODED_TRAINING_DBM)
    assert fit.scale_powers_mw == [pytest.approx(5 * 10 ** (x / 10)) for x in powers]
    assert fit == replace(
        train.load_training_config(),
        powers_dbm=fit.powers_dbm,
        scale_powers_mw=fit.scale_powers_mw,
        batch_positions=4200,
        initial_block=20,
    )
    train_split, val, test = (p.dataset.splits[s] for s in ("train", "val", "test"))
    assert (train_split.frames, val.frames, test.frames) == (2, 1, 4)
    assert {s.symbols for s in p.dataset.splits.values()} == {15000} and 15000 * 50 / 30 == 25000
    assert train_split.frames * ch.fiber.n_spans * 15000 == 300_000
    # 30000 independent symbols per power, each counted at all 10 spans.
    assert ch.cd_memory_symbols() + 2 * evaluate.GUARD_SYMBOLS < 15000
    # The test frames share one power key and come from a separate root seed.
    assert test.powers_dbm == (3.5,) and not test.store_spans
    assert p.dataset.seed_root("test") == 780314 != p.dataset.seed_root("train")
    assert p.dataset.seed_root("train") == p.dataset.seed_root("val") == 780014

    (config,) = p.resolved()["candidates"]
    model = build_model(p.model.model, config, 20)
    # 80 waveform features and four codes expanded to four values each.
    assert model.lstm.input_size == 96
    assert model.n_params() == lstm_params(96, 80, 3, 80) + 4 * 8 == 436592
    model.train()
    windows = []
    for transfer in (False, True):
        model.start_stage(transfer, fit.initial_block)
        windows.append(model.context())
    assert windows == [SpanContext(20, 20, 20), SpanContext(40, 300, 40)]
    assert model.eval().context() == SpanContext(40, 1000, 40)


def test_power_roles_of_the_paper_sweep():
    powers = paper_metrics.CODED_TEST_DBM
    assert len(powers) == 19 and (powers[0], powers[-1]) == (-2, 7)
    roles = {
        role: [p for p in powers if paper_metrics.power_role(p) == role]
        for role in ("trained", "interpolation", "extrapolation")
    }
    assert roles["trained"] == [1.5]
    assert roles["interpolation"] == [2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6]
    assert roles["extrapolation"] == [-2, -1.5, -1, -0.5, 0, 0.5, 1, 6.5, 7]
    assert paper_metrics.power_role(6.05) == "trained"


def test_code_vector_and_its_expansion():
    p = paper.load_plan(CODED)
    codes = paper_metrics.fixed_link_codes(p.channel)
    # 80 km / 80, 1 / (30 GBd x 20) in ps and 30 GBd / 50 GHz.
    assert codes == pytest.approx((1.0, 1.0 / 0.6, 0.6)) == p.model.config["fixed_codes"]
    config = dict(hidden=3, layers=1, pad=1, block=4, fixed_codes=codes)
    model = build_model("coded_seq2seq", config, 20).eval()
    power = launch_powers_mw([3.54], torch.device("cpu"))
    vector = model.code_vector(power[:, None])
    assert vector.tolist()[0] == pytest.approx([10**0.354, 1.0, 5 / 3, 0.6], rel=1e-6)
    assert vector[0, 0] == pytest.approx(2.259436, rel=1e-6)
    with torch.no_grad():
        for i, encoder in enumerate(model.encoders):
            encoder.weight[:] = torch.tensor([[1.0], [2.0], [3.0], [4.0]]) * (i + 1)
            encoder.bias[:] = 0.5
    seen = []
    model.lstm.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    x = torch.randn(1, 6, 81)
    x[..., -1] = power
    model(x)
    expected = [
        (i + 1) * w * code + 0.5
        for i, code in enumerate((10**0.354, 1.0, 5 / 3, 0.6))
        for w in (1, 2, 3, 4)
    ]
    assert torch.equal(seen[0][..., :80], x[..., :80])
    for step in seen[0][0, :, 80:]:
        assert step.tolist() == pytest.approx(expected, rel=1e-6)
    with pytest.raises(ValueError, match="nominal launch power"):
        model(x[..., :-1])
    with pytest.raises(ValueError, match="three fixed codes"):
        build_model("coded_seq2seq", dict(config, fixed_codes=[1.0]), 20)


WRONG_CODED = [
    ("fiber", {"n_spans": 9}),
    ("fiber", {"span_length_km": 50}),
    ("ssfm", {"max_step_km": 0.12}),
    ("signal", {"symbol_rate_gbaud": 25.0}),
    ("signal", {"channel_spacing_ghz": 40.0}),
    ("signal", {"modulation_order": 64}),
    ("config", {"block": 300}),
    ("config", {"initial_pad": 40}),
    ("config", {"transfer_pad": 20}),
    ("config", {"fixed_codes": [1.0, 1.0, 1.0]}),
    ("config", {"fixed_codes": []}),
    ("model", {"pads": [40, 20]}),
    ("training", {"batch_positions": 4000}),
    ("test", {"store_spans": True}),
    ("test", {"powers_dbm": [7.0]}),
    ("dataset", {"test_root_seed": None}),
    ("dataset", {"root_seed": 780314}),
    ("symbols", 15360),
]


@pytest.mark.parametrize(("section", "change"), WRONG_CODED)
def test_wrong_coded_plan_before_test(section, change, tmp_path, monkeypatch):
    rejected(CODED, 14, section, change, tmp_path, monkeypatch)


# ------------------------------------------------------------------ study 8
def test_transformer_plan_and_its_baselines_differ_in_the_network_only():
    plans = [paper.load_plan(name) for name in (WIDE, WIDE_LSTM, WIDE_SPAN1)]
    p, ch = plans[0], plans[0].channel
    assert {q.dataset_id for q in plans} == {p.dataset_id}
    assert all(q.channel == ch and q.training == p.training for q in plans)
    assert [q.training_spans for q in plans] == ["all", "all", [0]]
    assert [q.model.model for q in plans] == ["transformer", "bilstm", "bilstm"]
    assert all(q.study == 8 and q.model.assumptions and q.model.changes_from_paper for q in plans)
    assert p.training == replace(
        train.load_training_config(),
        powers_dbm=[2.5],
        scale_powers_mw=p.training.scale_powers_mw,
        batch_positions=512,
        time_limit_s=5400,
    )
    assert p.training.scale_powers_mw == [pytest.approx(21 * 10**0.25)]
    assert ch.link_length == 1_200_000 and ch.amplifier.ase
    assert [p.dataset.splits[s].frames for s in ("train", "val", "test")] == [2, 1, 2]
    (symbols,) = {s.symbols for s in p.dataset.splits.values()}
    assert symbols == 12288 and symbols * 50 / 30 == 20480

    band = 20 * 50 + 1.1 * 30
    # The smallest fast length that keeps third-order products from folding into the band.
    assert next(s for s in count(1) if smooth_length(s) and s * 30 >= 2 * band) == 70
    # Two edge carriers pass each other once at most within a frame.
    walk_off = 2 * math.pi * abs(ch.beta2) * ch.link_length * band * 1e9 * 30e9
    assert 5000 < walk_off < symbols
    # Comparison paper eqs. (9)-(10): the longer window covers the nonlinear memory.
    memory = abs(ch.beta2) / ch.alpha * 2 * math.pi * band * 1e9 * 30e9
    assert 91 < memory < 93
    # Q, K, V, output, two FFN layers and two norms, each with biases, per encoder layer.
    encoder = 281 * 80 + 3 * (4 * 80 * 81 + 81 * 320 + 321 * 80 + 2 * 160)
    for q in plans:
        for length, config in zip((45, 93), q.resolved()["candidates"], strict=True):
            model = build_model(q.model.model, config, 70)
            assert model.context().length == length and model.features == 280
            # One linear head on all time steps of the window.
            if q.model.model == "transformer":
                expected = encoder + (length * 80 + 1) * 280
            else:
                expected = lstm_params(280, 80, 3, 0) + (length * 160 + 1) * 280
            assert model.n_params() == expected
    rule = paper.STUDIES[8].step_rule
    assert all(q.step_check_powers == (2.5,) for q in plans)
    assert rule.max_nmse == paper.STUDIES[10].step_rule.max_nmse
    assert rule.fine_step_km == ch.ssfm.max_step_km / 2 and rule.n_symbols * 50 / 30 == 2560


WRONG_WIDE = [
    (WIDE, "fiber", {"n_spans": 10}),
    (WIDE, "amplifier", {"ase": False}),
    (WIDE, "ssfm", {"max_step_km": 0.0069}),  # the first spurious resonance is at 6.88 m
    (WIDE, "signal", {"n_channels": 19}),
    (WIDE, "signal", {"sps_sim": 84}),
    (WIDE, "signal", {"channel_spacing_ghz": 40.0}),
    (WIDE, "config", {"fdd": False}),
    (WIDE, "model", {"windows": [45]}),
    (WIDE, "model", {"model": "bilstm"}),
    (WIDE, "training", {"scale_powers_mw": [1.78]}),
    (WIDE, "training_spans", [0]),
    (WIDE, "dataset", {"check_spans": None}),
    (WIDE, "test", {"symbols": 6144}),
    (WIDE_LSTM, "training_spans", [0]),
    (WIDE_LSTM, "model", {"windows": [13]}),
    (WIDE_SPAN1, "training_spans", "all"),
    (WIDE_SPAN1, "signal", {"n_channels": 5}),
]


@pytest.mark.parametrize(("name", "section", "change"), WRONG_WIDE)
def test_wrong_transformer_plan_before_test(name, section, change, tmp_path, monkeypatch):
    rejected(name, 8, section, change, tmp_path, monkeypatch)


def test_only_a_plan_with_a_base_uses_foreign_teachers(tmp_path):
    values = paper.load_plan(WIDE_LSTM).source
    raw, _ = paper.load_config_mapping(WIDE_LSTM, "forward/paper")
    assert set(raw) == {"base", "model", "training_spans"} and raw["base"] == WIDE
    path = tmp_path / "plan.yaml"
    path.write_text(yaml.safe_dump({k: v for k, v in values.items() if k != "base"}))
    with pytest.raises(ValueError, match="expected paper_<name> channel"):
        paper.load_plan(path)


def test_base_must_be_a_plan_name_before_anything_is_written(tmp_path, monkeypatch):
    """Study 13 restricts no names, so the base alone decides where its teachers would go."""
    work, root = tmp_path / "work", tmp_path / "data" / "root"
    (work / "sub").mkdir(parents=True)
    root.mkdir(parents=True)
    monkeypatch.chdir(work)
    monkeypatch.setenv("NLC_DATASET_ROOT", str(root))
    monkeypatch.setattr(paper.data, "_simulate_file", lambda *a: pytest.fail("generation started"))
    values, _ = paper.load_config_mapping("kno", "forward/paper")
    # Every base below is a readable plan, so nothing but its form is wrong.
    for file in (work / "sub" / "other", tmp_path / "other"):
        file.write_text(yaml.safe_dump(values))
    path = work / "plan.yaml"
    for base in ("sub/other", "../other", "sub/../../other", str(tmp_path / "other"), "..", ""):
        name = f"paper_{base}"
        dataset = dict(values["dataset"], channel=name, name=f"fwd_{name}")
        path.write_text(yaml.safe_dump(dict(values, base=base, dataset=dataset)))
        before = sorted(tmp_path.rglob("*"))
        with pytest.raises(ValueError, match="single run name"):
            paper.main(["--plan", str(path), "generate", "--device", "cpu"])
        assert sorted(tmp_path.rglob("*")) == before


def test_base_is_a_repository_plan_of_the_same_study_without_a_base(tmp_path, monkeypatch):
    raw, _ = paper.load_config_mapping(WIDE_LSTM, "forward/paper")
    kno, _ = paper.load_config_mapping("kno", "forward/paper")
    names = dict(channel="paper_fdd_bilstm", name="fwd_paper_fdd_bilstm")
    foreign = dict(kno, base="fdd_bilstm", dataset=dict(kno["dataset"], **names))
    path = tmp_path / "plan.yaml"
    for values in (dict(raw, base=WIDE_LSTM), foreign):
        path.write_text(yaml.safe_dump(values))
        with pytest.raises(ValueError, match="plan of the same study without a base"):
            paper.load_plan(path)
    # A file of the same name in the working directory is not the base.
    expected = paper.load_plan(WIDE).dataset_id
    monkeypatch.chdir(tmp_path)
    (tmp_path / WIDE).write_text("study: 13")
    path.write_text(yaml.safe_dump(raw))
    assert paper.load_plan(path).dataset_id == expected


# ------------------------------------------------------------------ teacher step check
def test_longest_step_is_the_first_spurious_resonance():
    for name, band, metres in ((SEQ, 747e9, 13.15), (CODED, 233e9, 135.2), (WIDE, 1033e9, 6.88)):
        channel = paper.load_plan(name).channel
        step = 1000 * longest_step_km(channel)
        assert step == pytest.approx(metres, abs=0.05)
        # Phase mismatch of the widest mixing product over one step.
        assert abs(channel.beta2) * (2 * math.pi * band) ** 2 * step == pytest.approx(2 * math.pi)
        assert 1000 * channel.ssfm.max_step_km < step


def short_plan(max_step_km, name=SEQ):
    """Two spans and steps of kilometres. The step check itself never validates the plan."""
    plan = paper.load_plan(name)
    channel = plan.channel.with_overrides(
        {
            "fiber": {"n_spans": 2},
            "ssfm": {"max_step_km": max_step_km, "max_nonlinear_phase_deg": 100.0},
        }
    )
    symbols = 1344 if name == SEQ else 1536
    splits = {k: replace(s, symbols=symbols) for k, s in plan.dataset.splits.items()}
    return replace(plan, channel=channel, dataset=replace(plan.dataset, splits=splits))


def test_step_check_compares_the_same_launch_and_ase():
    plan = short_plan(8.0)
    rule = StepRule(fine_step_km=2.0, max_nmse=1.0, basis="test")
    record = compare_steps(plan, rule, "cpu")
    (point,) = record["points"]
    assert point["power_dbm"] == 8.5
    assert (point["teacher_steps_per_span"], point["fine_steps_per_span"]) == (10, 40)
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
    assert point["nmse_by_span"] == pytest.approx(expected, rel=1e-9)
    assert 0 < point["nmse_one_span"] < point["nmse_link"] and record["passed"]
    # A rule may name a shorter frame than the teachers'. The record says so.
    longer = replace(plan.dataset.splits["train"], symbols=16800)
    teachers = replace(plan, dataset=replace(plan.dataset, splits={"train": longer}))
    short = replace(rule, n_symbols=1344)
    assert not record_holds(teachers, rule, record)
    assert record_holds(teachers, short, record) and record["n_symbols"] == 1344
    again = compare_steps(teachers, short, "cpu")
    assert again["points"][0] | {"runtime_s": 0} == point | {"runtime_s": 0}
    timed = dict(runtime_s=0, points=[])
    assert again | timed == record | timed
    with pytest.raises(ValueError, match="twice the teacher.*Lower fine_step_km .*distance cap"):
        compare_steps(plan, replace(rule, fine_step_km=7.0), "cpu")


def test_step_check_also_limits_the_receiver_snr(monkeypatch):
    monkeypatch.setattr(evaluate, "GUARD_SYMBOLS", 128)
    plan, real = short_plan(8.0, CODED), paper.STUDIES[14].step_rule
    assert (real.fine_step_km, real.max_snr_db) == (0.01, 0.004)
    rule = replace(real, fine_step_km=2.0, max_nmse=1.0, max_snr_db=100.0)
    record = compare_steps(plan, rule, "cpu")
    assert record["passed"] and record["powers_dbm"] == [-2.0, 7.0]
    errors = []
    for point in record["points"]:
        assert set(point["delta_snr_db"]) == {"cdc", "dbp3", "dbp10"}
        errors.append(max(map(abs, point["delta_snr_db"].values())))
    low, high = sorted(errors)
    assert 0 < low < high
    # One failing power fails the check, and the other one keeps its own result.
    record = compare_steps(plan, replace(rule, max_snr_db=(low + high) / 2), "cpu")
    assert not record["passed"]
    assert sorted(point["passed"] for point in record["points"]) == [False, True]


def test_step_check_command_fails_loudly(monkeypatch, capsys):
    rule = paper.STUDIES[10].step_rule
    # The paper's fixed step at 1/100 of its reported NMSE.
    assert (rule.fine_step_km, rule.max_nmse) == (0.005, 0.0037 / 100)
    loose, plan = replace(rule, fine_step_km=4.0, max_nmse=1e-12), short_plan(8.0)
    monkeypatch.setitem(paper.STUDIES, 10, replace(paper.STUDIES[10], step_rule=loose))
    monkeypatch.setattr(paper, "load_plan", lambda name: plan)
    with pytest.raises(RuntimeError, match=r"study 10: the teacher step error .* at \[8.5\] dBm"):
        paper.main(["--plan", SEQ, "check-steps", "--device", "cpu"])
    record = json.loads(capsys.readouterr().out)
    assert not record["passed"] and record["points"][0]["nmse_link"] > record["max_nmse"]
    monkeypatch.undo()
    with pytest.raises(ValueError, match="study 13 has no teacher step check"):
        paper.main(["--plan", "kno", "check-steps", "--device", "cpu"])


# ------------------------------------------------------------------ tiny runs
@pytest.fixture(scope="module")
def teachers(tmp_path_factory):
    return tmp_path_factory.mktemp("teachers")


# One step per span is far from converged, and these teachers only exercise the code.
# Uncorrelated fields of equal power have NMSE 2.
TINY_LIMITS = {
    SEQ: dict(max_nmse=2.1),
    CODED: dict(max_nmse=2.1, max_snr_db=12.0),
    **dict.fromkeys((WIDE, WIDE_LSTM, WIDE_SPAN1), dict(max_nmse=2.1)),
}
TINY_TRANSFORMER = dict(width=4, ffn=4, heads=1, layers=1)


@pytest.fixture
def tiny(tmp_path, teachers, monkeypatch):
    monkeypatch.setenv("NLC_OUTPUTS_ROOT", str(tmp_path / "outputs"))
    monkeypatch.setenv("NLC_DATASET_ROOT", str(teachers))

    # The teacher's distance cap covers one span, in both independent propagation
    # paths. The paper's fixed step keeps its ratio to the cap: 2 or 10 per span.
    caps = {}

    def grid(span, power_w, max_phase_rad, max_step):
        return np.full(round(caps["teacher"] / max_step), span.length * max_step / caps["teacher"])

    monkeypatch.setattr(link, "nonlinear_phase_steps", grid)
    monkeypatch.setattr(pipeline, "nonlinear_phase_steps", grid)
    quick = partial(paper_metrics.timing.measure, warmup=0, repeats=1)
    monkeypatch.setattr(paper_metrics.timing, "measure", quick)

    def make(name, symbols, batch):
        real = paper.load_plan(name)
        caps["teacher"] = 1000 * real.channel.ssfm.max_step_km
        # Generation runs the real check at this size, with limits that fit it.
        study = paper.STUDIES[real.study]
        rule = replace(study.step_rule, **TINY_LIMITS[name])
        monkeypatch.setitem(paper.STUDIES, real.study, replace(study, step_rule=rule))
        values = real.source
        for spec in values["dataset"]["splits"].values():
            spec.update(frames=1, symbols=symbols)
        size = TINY_TRANSFORMER if name == WIDE else dict(hidden=4, layers=1)
        values["model"]["config"].update(size)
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


def tiny_coded(tiny, monkeypatch, powers):
    equalize = evaluate.dbp_equalize

    def one_step(rx, tx, channel, config, device):
        # The step counts have their own test.
        return equalize(rx, tx, channel, replace(config, steps_per_span=1), device)

    monkeypatch.setattr(evaluate, "dbp_equalize", one_step)
    monkeypatch.setattr(paper_metrics, "CODED_TEST_DBM", powers)
    return tiny(CODED, 3000, 300)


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


def use_rule(monkeypatch, study, **changes):
    entry = paper.STUDIES[study]
    rule = replace(entry.step_rule, **changes)
    monkeypatch.setitem(paper.STUDIES, study, replace(entry, step_rule=rule))


def test_failed_step_check_leaves_no_dataset(tiny, tmp_path, monkeypatch, capsys):
    p = tiny_seq(tiny)
    fresh = tmp_path / "fresh"
    monkeypatch.setenv("NLC_DATASET_ROOT", str(fresh))
    use_rule(monkeypatch, 10, max_nmse=0.0037 / 100)  # the study's own limit
    monkeypatch.setattr(paper.data, "generate", lambda *a, **k: pytest.fail("teacher generation"))
    capsys.readouterr()
    with pytest.raises(RuntimeError, match="study 10: the teacher step error"):
        paper.main(["--plan", p.dataset.source, "generate", "--device", "cpu"])
    record = json.loads(capsys.readouterr().out)
    assert not record["passed"] and record["points"][0]["nmse_link"] > record["max_nmse"]
    assert not fresh.exists()


def test_generation_runs_the_step_check_first_and_reuses_it(tiny, tmp_path, monkeypatch, capsys):
    p = tiny_seq(tiny)
    fresh = tmp_path / "fresh"
    monkeypatch.setenv("NLC_DATASET_ROOT", str(fresh))
    compare, simulate = paper.compare_steps, paper.data._simulate_file
    events, held = [], []

    @contextlib.contextmanager
    def lock(device):
        # The GPU lock is not reentrant: a nested one would wait for itself.
        assert device == "cpu" and not held
        held.append(True)
        yield
        held.pop()

    def checked(*args):
        assert held and not fresh.exists()
        events.append("check")
        return compare(*args)

    def simulated(cfg, channel, power, split, device):
        manifest = json.loads((fresh / p.dataset_id / "manifest.json").read_text())
        assert held and manifest["step_check"]["passed"]
        events.append(split)
        return simulate(cfg, channel, power, split, device)

    monkeypatch.setattr(paper, "_lock", lock)
    monkeypatch.setattr(paper, "compare_steps", checked)
    monkeypatch.setattr(paper.data, "_simulate_file", simulated)
    capsys.readouterr()
    assert paper.generate(p, "cpu") == p.dataset_id
    assert events == ["check", "train", "val", "test"]
    path = fresh / p.dataset_id / "manifest.json"
    record = json.loads(path.read_text())["step_check"]
    assert record == json.loads(capsys.readouterr().out.splitlines()[0])
    assert record["channel_hash"] == p.channel.config_hash() and record["n_symbols"] == 4200
    # Training frame 0 at 8.5 dBm, never a test seed.
    assert record["launch_seed"] == {"entropy": "780010", "spawn_key": [0, 1008500, 0]}
    assert (record["powers_dbm"], record["fine_step_km"], record["max_nmse"]) == ([8.5], 0.005, 2.1)

    # The stored record answers for the same plan, also when a file is missing.
    before = path.read_bytes()
    paper.generate(p, "cpu")
    assert events[4:] == [] and path.read_bytes() == before
    (fresh / p.dataset_id / power_dir(8.5) / "val.h5").unlink()
    paper.generate(p, "cpu")
    assert events[4:] == ["val"]


def measured(nmse, power=8.5):
    return {"points": [{"power_dbm": power, "nmse_by_span": nmse, "delta_snr_db": {}}]}


ALTERED_CHECKS = {
    "missing": None,
    "failed": {"passed": False},
    "study": {"study_id": 14},
    "channel": {"channel_hash": "0" * 64},
    "length": {"n_symbols": 16800},
    "seed": {"launch_seed": {"entropy": "780010", "spawn_key": [0, 1008500, 1]}},
    "power": {"powers_dbm": [5.0]},
    "more_powers": {"powers_dbm": [-2.0, 8.5]},
    "reference": {"fine_step_km": 0.01},
    "limit": {"max_nmse": 3.0},
    "snr_limit": {"max_snr_db": 1.0},
    "receivers": {"receivers": ["cdc"]},
    "measured": measured([0.1] * 14 + [2.2]),
    "measured_power": measured([0.1] * 15, power=5.0),
    "spans": measured([0.1] * 14),
    "no_measurement": measured([]),
    "no_points": {"points": []},
}


@pytest.mark.parametrize("change", ALTERED_CHECKS.values(), ids=ALTERED_CHECKS)
def test_altered_step_check_is_repeated(tiny, teachers, tmp_path, monkeypatch, change):
    p = tiny_seq(tiny)
    fresh = tmp_path / "fresh"
    shutil.copytree(teachers / p.dataset_id, fresh / p.dataset_id)
    monkeypatch.setenv("NLC_DATASET_ROOT", str(fresh))
    path = fresh / p.dataset_id / "manifest.json"
    good = json.loads(path.read_text())
    altered = {k: v for k, v in good.items() if k != "step_check"}
    if change is not None:
        altered["step_check"] = good["step_check"] | change
    path.write_text(json.dumps(altered))
    result, calls = dict(good["step_check"], passed=False), []

    def compare(plan, rule, device):
        calls.append(plan.dataset_id)
        return result

    monkeypatch.setattr(paper, "compare_steps", compare)
    with pytest.raises(RuntimeError, match="study 10: the teacher step error"):
        paper.generate(p, "cpu")
    assert json.loads(path.read_text()) == altered
    result["passed"] = True
    paper.generate(p, "cpu")
    assert json.loads(path.read_text()) == good
    paper.generate(p, "cpu")
    assert calls == [p.dataset_id] * 2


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


def test_coded_run_reload_and_evaluate_once(tiny, monkeypatch):
    p = tiny_coded(tiny, monkeypatch, (1.5, 3.5, 7.0))
    # Keep both stages affordable: the common minimum of stage 2 is 500 updates.
    fit = replace(p.training, transfer_min_updates=1)
    summary, r = run_once(replace(p, training=fit), CODED, monkeypatch)
    assert [(s["stage"], s["block"]) for s in summary["stages"]] == [
        ("main", 20),
        ("transfer", 300),
    ]
    assert summary["best"]["context"] == dict(left=40, out=1000, right=40)
    assert set(summary["best"]["validation"]["nmse"]) == set(map(str, fit.powers_dbm))
    assert summary["evaluation_status"] == "power_sweep_q"
    assert r["study_id"] == 14 and r["power_dbm"] == 3.5 and "status" not in r
    reported = {k: row["value"] for k, row in r["reported_values"].items()}
    assert reported == {"cdc": 0.06, "dbp3": 0.04, "dbp10": 0.04}
    assert [point["power_dbm"] for point in r["points"]] == [1.5, 3.5, 7]
    assert [point["role"] for point in r["points"]] == [
        "trained",
        "interpolation",
        "extrapolation",
    ]
    assert len({point["launch_sha256"] for point in r["points"]}) == 3
    for point in r["points"]:
        assert point["distance_km"] == 800 and point["nmse"] == point["chained"][-1]["nmse"] > 0
        assert set(point["receivers"]) == {"cdc", "dbp3", "dbp10"}
    assert r["timing"]["n_spans"] == 10 and r["complexity"] is None and r["complexity_skipped"]
    for metrics in r["mean_error"].values():
        rows = metrics["q_noise_loaded"]
        assert [rows[k]["n_points"] for k in ("all", "trained", "interpolation")] == [3, 1, 1]
        # One reference step per span leaves a BER of 8 to 42% at these powers.
        assert rows["all"]["mean_abs_db"] is None and rows["all"]["n_used"] == 0
        assert {x["status"] for x in rows["all"]["left_out"]} == {"reference_above_target"}
        assert metrics["snr"]["all"]["mean_abs_db"] > 0 and metrics["snr"]["all"]["n_used"] == 3

    # Test frames share no symbol sequence with training or validation.
    seen = {}
    for split, power in (("train", 1.5), ("val", 1.5), ("test", 3.5)):
        frames = train.data.load_span_split(p.dataset_id, power, split, arrays=("tx_symbols",))
        seen[split] = frames.tx_symbols.tobytes()
    assert len(set(seen.values())) == 3


def test_coded_reference_and_divergence(tiny, monkeypatch):
    p = tiny_coded(tiny, monkeypatch, (-2.0, 1.5, 3.5, 7.0))
    recover = evaluate.recovered_symbols

    def receiver(field, tx, test, name):
        # Only the 10-step receiver of the model fails, at 1.5 dBm.
        if name == "dbp10" and test.launch_power_dbm == 1.5 and marked["model"]:
            raise FloatingPointError
        marked["model"] = not marked["model"]
        return recover(field, tx, test, name)

    marked = {"model": False}

    def broken(test):
        def span(x, k):
            y = test.reference_span(x, k)
            return y * math.nan if test.launch_power_dbm == 7 and k == 4 else y

        return span

    monkeypatch.setattr(evaluate, "recovered_symbols", receiver)
    r = measure(p, "broken", broken)
    assert r["status"] == "diverged" and r["first_diverged_point"] == {"power_dbm": 1.5}
    low, trained, stored, high = r["points"]
    # The precise SSFM against itself, wherever nothing was broken.
    for point in (low, stored):
        assert "status" not in point and all(row["nmse"] == 0 for row in point["chained"])
        for row in point["receivers"].values():
            loaded = row["error_db"]["q_noise_loaded"], row["error_status"]["q_noise_loaded"]
            assert row["error_db"]["snr"] == 0
            # Only -2 dBm starts below the target BER of the added noise.
            assert loaded == (
                (0, "target_met") if point is low else (None, "reference_above_target")
            )
            errors = row["reference"]["ber"]["errors"]
            status = "measured" if errors >= 100 else "too_few_errors"
            assert row["error_status"]["q"] == (status if errors else "zero_errors_lower_bound")
    assert trained["nmse"] == 0 and trained["receivers"]["cdc"]["error_db"]["snr"] == 0
    assert trained["receivers"]["dbp10"]["status"] == "diverged"
    assert high["nmse"] is None and high["first_diverged_span"] == 5
    for row in high["receivers"].values():
        assert row["model"] is None and row["reference"]["snr_db"] is not None
        assert set(row["error_status"].values()) == {"diverged"}
    means = r["mean_error"]
    for name in ("cdc", "dbp3", "dbp10"):
        for role in ("all", "extrapolation"):
            row = means[name]["snr"][role]
            assert row["mean_abs_db"] is None and row["status"] == "diverged" and row["skipped"]
        assert means[name]["snr"]["interpolation"]["mean_abs_db"] == 0
    assert means["dbp3"]["snr"]["trained"]["mean_abs_db"] == 0
    assert means["dbp10"]["snr"]["trained"]["status"] == "diverged"


@pytest.fixture
def known_errors(monkeypatch):
    """One receiver's record from hand-counted bit errors, at a fictitious power."""
    monkeypatch.setattr(evaluate, "GUARD_SYMBOLS", 0)
    monkeypatch.setattr(
        evaluate, "recovered_symbols", lambda field, tx, test, name: field.reshape(2, -1)
    )
    bits = np.random.default_rng(3).integers(0, 2, (1, 2, 4096, 4), dtype=np.uint8)
    tx = bits_to_symbols(bits[0], 16)[None]
    split = SpanSplit(tx, tx, tx, tx, bits, {"n_frames": 1})

    def received(errors):
        """Flip bits column by column and move every symbol by a little."""
        wrong = bits[0].reshape(-1, 4).T.copy()
        wrong.reshape(-1)[:errors] ^= 1
        wrong = wrong.T.reshape(bits[0].shape)
        symbols = bits_to_symbols(wrong, 16)
        assert int((symbols_to_bits(symbols, 16) != bits[0]).sum()) == errors
        return [torch.from_numpy(symbols + 0.01)]

    def point(reference, model):
        row = paper_metrics._receiver_errors(
            "cdc", received(reference), received(model), {}, split, None
        )
        return dict(power_dbm=float(reference), receivers={"cdc": row})

    return point, received, tx


def test_q_error_from_known_bit_errors(known_errors):
    """A sparse or bounded Q never enters a mean unmarked."""
    point, received, tx = known_errors
    total = 2 * 4096 * 4
    good, sparse, empty = point(200, 150), point(200, 99), point(100, 0)
    row = good["receivers"]["cdc"]
    expected = q_from_ber(150 / total) - q_from_ber(200 / total)
    assert row["error_db"]["q"] == pytest.approx(expected) and expected > 0
    assert row["error_status"]["q"] == "measured"
    energy = [np.sum(np.abs(received(n)[0].numpy() - tx[0]) ** 2) for n in (200, 150)]
    assert row["error_db"]["snr"] == pytest.approx(10 * math.log10(energy[0] / energy[1]))
    assert sparse["receivers"]["cdc"]["error_status"]["q"] == "too_few_errors"
    assert empty["receivers"]["cdc"]["error_db"]["q"] is None
    assert empty["receivers"]["cdc"]["error_status"]["q"] == "zero_errors_lower_bound"

    worse = point(150, 200)
    mean = paper_metrics._mean_error([good, sparse, empty, worse], "cdc", "q")
    # The two usable errors have opposite signs and the same size.
    assert mean["mean_abs_db"] == pytest.approx(expected)
    assert (mean["n_points"], mean["n_used"]) == (4, 2)
    assert mean["left_out"] == [
        dict(power_dbm=200.0, status="too_few_errors"),
        dict(power_dbm=100.0, status="zero_errors_lower_bound"),
    ]
    alone = paper_metrics._mean_error([empty], "cdc", "q")
    assert alone["mean_abs_db"] is None and alone["skipped"] == "no usable value at these powers"


def test_noise_loaded_mean_uses_only_points_at_the_target_ber(monkeypatch, known_errors):
    point, _, _ = known_errors
    # 200 errors in 32768 bits need added noise for a BER of 4e-2.
    good = point(200, 150)
    met = good["receivers"]["cdc"]
    assert met["error_status"]["q_noise_loaded"] == met["noise_loaded"]["status"] == "target_met"
    assert abs(met["noise_loaded"]["ber_reference"] - 4e-2) <= 1 / 32768
    # Few errors exclude the direct Q only. Added noise gives both systems enough of them.
    sparse = point(50, 40)["receivers"]["cdc"]["error_status"]
    assert (sparse["q"], sparse["q_noise_loaded"]) == ("too_few_errors", "target_met")

    # 1500 errors are above the target already. This is a direct Q, stored as ``q`` only.
    noisy = point(1500, 1510)
    above = noisy["receivers"]["cdc"]
    assert above["error_status"] == dict(
        q="measured", q_noise_loaded="reference_above_target", snr="measured"
    )
    assert above["error_db"]["q"] == pytest.approx(
        q_from_ber(1510 / 32768) - q_from_ber(1500 / 32768)
    )
    assert above["error_db"]["q_noise_loaded"] is above["noise_loaded"]["delta_q_db"] is None
    # A model that is wrong in most bits has no Q.
    undefined = point(200, 32768)
    lost = undefined["receivers"]["cdc"]
    assert lost["error_status"]["q_noise_loaded"] == "undefined_q"
    assert lost["error_db"]["q_noise_loaded"] is None

    # The largest noise of the search cannot raise the BER to 0.49.
    load = evaluate.loaded_noise_q_error
    with monkeypatch.context() as patch:
        patch.setattr(evaluate, "loaded_noise_q_error", partial(load, target_ber=0.49))
        far = point(300, 310)
    missed = far["receivers"]["cdc"]
    assert missed["error_status"]["q_noise_loaded"] == "target_missed"
    assert missed["noise_loaded"]["ber_reference"] < 0.49 - 1 / 32768
    assert missed["error_db"]["q_noise_loaded"] is missed["noise_loaded"]["delta_q_db"] is None

    mean = paper_metrics._mean_error([good, noisy, far, undefined], "cdc", "q_noise_loaded")
    assert mean == dict(
        mean_abs_db=abs(met["error_db"]["q_noise_loaded"]),
        n_points=4,
        n_used=1,
        left_out=[
            dict(power_dbm=1500.0, status="reference_above_target"),
            dict(power_dbm=300.0, status="target_missed"),
            dict(power_dbm=200.0, status="undefined_q"),
        ],
    )
    alone = paper_metrics._mean_error([noisy], "cdc", "q_noise_loaded")
    assert alone["mean_abs_db"] is None and alone["skipped"] == "no usable value at these powers"


@pytest.mark.parametrize(("plan", "power", "sps"), [(CODED, 7.0, 20), (WIDE, 2.5, 70)])
def test_numbered_dbp_receivers(plan, power, sps, monkeypatch):
    # Without neighbours and ASE, only the Kerr effect of the carrier itself is left after CDC.
    channel = paper.load_plan(plan).channel.with_overrides(
        {
            "signal": {"n_channels": 1},
            "fiber": {"n_spans": 1},
            "amplifier": {"ase": False},
            "ssfm": {"max_step_km": 2.0, "max_nonlinear_phase_deg": 100.0},
        }
    )
    test = ForwardLink.build(channel, power, 1536, "cpu")
    used = []
    equalize = evaluate.dbp_equalize

    def spy(rx, tx, ch, config, device):
        used.append(config)
        return equalize(rx, tx, ch, config, device)

    monkeypatch.setattr(evaluate, "dbp_equalize", spy)
    seed = np.random.SeedSequence(2)
    _, tx, x = test.launch(seed)
    field = test.propagate(x, seed).numpy()

    def snr_db(name):
        symbols = evaluate.recovered_symbols(field, tx, test, name)
        return 10 * math.log10(np.sum(np.abs(tx) ** 2) / np.sum(np.abs(symbols - tx) ** 2))

    # 36, 50 and 66 dB at 2.5 dBm, 27, 41 and 57 dB at 7 dBm.
    cdc, three, ten = map(snr_db, ("cdc", "dbp3", "dbp10"))
    assert three > cdc + 10 and ten > three + 10
    assert [(c.steps_per_span, c.xi, c.sps) for c in used] == [(3, 1.0, sps), (10, 1.0, sps)]
    for name in ("dbp-3", "dbpx", "ffe", "3"):
        with pytest.raises(ValueError, match="unknown receiver"):
            evaluate.recovered_symbols(field, tx, test, name)


# ------------------------------------------------------------------ study 8, tiny runs
def tiny_wide(tiny, monkeypatch, name, *, dbp=False):
    recover = evaluate.recovered_symbols
    # The plan's own windows have their own test, and one run with DBP over 15 spans is enough.
    monkeypatch.setattr(evaluate, "GUARD_SYMBOLS", 128)
    if not dbp:
        monkeypatch.setattr(
            evaluate, "recovered_symbols", lambda y, tx, test, name: recover(y, tx, test, "cdc")
        )
    windows = (3, 5)
    monkeypatch.setattr(paper_studies, "TRANSFORMER_WINDOWS", windows)
    load = paper.read_plan

    def narrow(path):
        values, source = load(path)
        values["model"]["windows"] = list(windows)
        return values, source

    monkeypatch.setattr(paper, "read_plan", narrow)
    return tiny(name, 1050, 210)


def test_transformer_family_runs_on_one_dataset(tiny, teachers, monkeypatch):
    spans, propagate = [], ForwardLink.reference_span

    def counted(self, field, index):
        spans.append(self.n_spans)
        return propagate(self, field, index)

    records = {}
    for name, rows in ((WIDE, 15), (WIDE_LSTM, 15), (WIDE_SPAN1, 1)):
        p = tiny_wide(tiny, monkeypatch, name, dbp=name == WIDE)
        # The first plan generated the teachers. The others verify and reuse them.
        with monkeypatch.context() as patch:
            patch.setattr(paper.data, "_simulate_file", lambda *a: pytest.fail("generated again"))
            patch.setattr(paper, "compare_steps", lambda *a: pytest.fail("checked again"))
            assert paper.generate(p, "cpu") == p.dataset_id
        with monkeypatch.context() as patch:
            patch.setattr(ForwardLink, "reference_span", counted)
            summary, records[name] = run_once(p, name, monkeypatch)
        assert summary["train_positions"] == rows * 1050
        assert summary["evaluation_status"] == "full_band_nmse_and_q"
        assert [c["config"]["half_window"] for c in summary["candidates"]] == [1, 2]
    # The precise SSFM ran over one span for each timed scope, next to the Transformer only.
    assert spans == [1, 1]
    manifest = json.loads((teachers / p.dataset_id / "manifest.json").read_text())
    assert manifest["step_check"]["n_symbols"] == 1536 and manifest["config"]["check_spans"] == 1
    for file in manifest["files"].values():
        assert file["simulate_frame_check"]["spans_checked"] == 1

    r = records[WIDE]
    # The hash that the loader checked, so the record names the arrays that it was compared with.
    stored = manifest["files"][f"{power_dir(2.5)}/test.h5"]["arrays"]
    assert r["reference_sha256"] == stored["y"]["sha256"]
    assert r["study_id"] == 8 and r["ase"] and "status" not in r
    assert {k: v["value"] for k, v in r["reported_values"].items()} == {
        "NMSE改善率": 34,
        "Q誤差の改善量": 1.44,
    }
    for rows in (r["chained"], r["one_step"]):
        assert [row["span"] for row in rows] == list(range(1, 16))
    # The first span has the same input in both.
    assert r["one_step"][0]["nmse"] == pytest.approx(r["chained"][0]["nmse"])
    assert r["full_band_nmse"] == dict(distance_km=1200, nmse=r["chained"][-1]["nmse"])
    assert r["complexity"] is None and "73500" in r["complexity_skipped"]
    assert set(r["receivers"]) == {"cdc", "dbp3", "dbp10"}
    for system in ("reference", "model"):  # three different receivers, all at 70 sps
        assert len({row[system]["snr_db"] for row in r["receivers"].values()}) == 3
    timings = r["timing"], r["reference_timing"]
    assert [(t["n_spans"], t["repeats"], t["warmup"]) for t in timings] == [(1, 1, 0)] * 2

    for name in (WIDE_LSTM, WIDE_SPAN1):
        other = records[name]
        assert other["network"] == "bilstm" and "reference_timing" not in other
        change = paper_metrics.transformer_improvement(r, other)
        ours, theirs = (x["full_band_nmse"]["nmse"] for x in (r, other))
        assert change["baseline"] == name and change["nmse_improvement"] == 1 - ours / theirs
        assert "not confirmed" in change["comparison"]
    # The two baselines share the network and differ in their training spans.
    assert records[WIDE_LSTM]["full_band_nmse"] != records[WIDE_SPAN1]["full_band_nmse"]
    with pytest.raises(ValueError, match="then one of FDD-BiLSTM"):
        paper_metrics.transformer_improvement(other, r)


def test_transformer_errors_and_improvement(tiny, teachers, tmp_path, monkeypatch):
    p = tiny_wide(tiny, monkeypatch, WIDE)
    propagate = ForwardLink.reference_span
    ref = measure(p, "precise", physics.precise)
    # The stored teachers are complex64, so the precise SSFM repeats them up to rounding.
    assert all(row["nmse"] < 1e-14 for row in ref["chained"] + ref["one_step"])
    for row in ref["receivers"].values():
        assert abs(row["error_db"]["snr"]) < 1e-5 and row["error_db"]["q"] in (0, None)

    def tone(level):
        def neighbour(test):
            # On the outermost carrier, 500 GHz away, after the last span only.
            n = torch.arange(test.n_samples, dtype=torch.float64)
            phase = 2 * math.pi * 500 / 30 * test.n_symbols * n / test.n_samples
            wave = torch.polar(torch.ones_like(n), phase)

            def span(x, k):
                y = propagate(test, x, k)
                return y if k < 14 else y + level * y.abs().square().mean().sqrt() * wave

            return span

        return neighbour

    def broken(test):
        return lambda x, k: propagate(test, x, k) * (math.nan if k == 7 else 1)

    # The evaluation reads its reference from the stored teachers and never propagates it.
    monkeypatch.setattr(ForwardLink, "reference_span", lambda *a: pytest.fail("precise SSFM"))
    small, large, lost = (
        measure(p, label, factory)
        for label, factory in (("small", tone(0.1)), ("large", tone(0.2)), ("lost", broken))
    )
    for bad, nmse in ((small, 0.01), (large, 0.04)):
        assert bad["full_band_nmse"]["nmse"] == pytest.approx(nmse, rel=1e-6)
        assert bad["one_step"][-1]["nmse"] == pytest.approx(nmse, rel=1e-6)
        assert all(row["nmse"] < 1e-14 for row in bad["chained"][:-1])
    small, large, lost = (
        dict(small, network="transformer"),
        *(dict(r, network="bilstm") for r in (large, lost)),
    )
    change = paper_metrics.transformer_improvement(small, large)
    assert change["nmse_improvement"] == pytest.approx(0.75) and change["distance_km"] == 1200

    assert lost["status"] == "diverged" and lost["first_diverged_span"] == 8
    assert lost["timing_skipped"]
    change = paper_metrics.transformer_improvement(small, lost)
    assert change["nmse_improvement"] is None
    assert change["nmse_skipped"].startswith("baseline: non-finite model field")
    for row in change["q_error_reduction"].values():
        assert row["q"]["value_db"] is None and row["q"]["skipped"]["baseline"] == "diverged"

    for key, other in {
        "dataset_id": "fwd_other",
        "n_spans": 14,
        "test_symbols_sha256": "0" * 64,
        "launch_sha256": "0" * 64,
        "reference_sha256": "0" * 64,
        "test_frames": small["test_frames"][::-1] + [None],
    }.items():
        with pytest.raises(ValueError, match=f"differ in .*{key}"):
            paper_metrics.transformer_improvement(small, dict(large, **{key: other}))

    # Teachers of the same settings and seeds, but with other stored outputs.
    fresh = tmp_path / "fresh"
    shutil.copytree(teachers / p.dataset_id, fresh / p.dataset_id)
    key = f"{power_dir(2.5)}/test.h5"
    with h5py.File(fresh / p.dataset_id / key, "r+") as file:
        file["y"][0, -1, 0, 0] *= 1.001
        changed = array_sha256(file["y"][()])
    path = fresh / p.dataset_id / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["files"][key]["arrays"]["y"]["sha256"] = changed
    path.write_text(json.dumps(manifest))
    monkeypatch.setenv("NLC_DATASET_ROOT", str(fresh))
    other = dict(measure(p, "other_teachers", tone(0.2)), network="bilstm")
    assert other["dataset_id"] == small["dataset_id"] and other["reference_sha256"] == changed
    with pytest.raises(ValueError, match=r"differ in \['reference_sha256'\]"):
        paper_metrics.transformer_improvement(small, other)


IDENTITY = dict(
    study_id=8,
    split="test",
    dataset_id="fwd_paper_fdd_transformer-0",
    power_dbm=0.0,  # a value, not a missing one
    n_spans=15,
    test_frames=[dict(frame=0, seed=dict(entropy="1", spawn_key=[2, 0, 0]))],
    test_symbols_sha256="1" * 64,
    launch_sha256="2" * 64,
    reference_sha256="3" * 64,
)


def comparable(network, q, loaded, status="measured"):
    """The part of a study 8 record that the comparison reads."""
    row = dict(
        error_db=dict(q=q, q_noise_loaded=loaded),
        error_status=dict(q=status, q_noise_loaded="target_met"),
    )
    return dict(
        IDENTITY,
        network=network,
        method=network,
        full_band_nmse=dict(nmse=0.0 if network == "bilstm" else 0.01, distance_km=1200),
        receivers={name: row for name in paper_metrics.CODED_RECEIVERS},
    )


@pytest.mark.parametrize("key", IDENTITY)
def test_transformer_comparison_refuses_unidentified_records(key):
    pair = comparable("transformer", 0.1, 0.1), comparable("bilstm", 0.2, 0.2)
    paper_metrics.transformer_improvement(*pair)
    null = [dict(record, **{key: None}) for record in pair]
    absent = [{k: v for k, v in record.items() if k != key} for record in pair]
    for lost in (null, absent):
        # In either record, or equally in both.
        for records in ((lost[0], pair[1]), (pair[0], lost[1]), lost):
            with pytest.raises(ValueError, match=f"does not identify its .*{key}"):
                paper_metrics.transformer_improvement(*records)


def test_transformer_q_error_reduction():
    """|Q error| of the baseline minus that of the Transformer, or why there is none."""
    record = comparable
    ours = record("transformer", -0.1, 0.05)
    change = paper_metrics.transformer_improvement(ours, record("bilstm", 0.3, -0.02))
    assert change["nmse_improvement"] is None and change["nmse_skipped"] == "baseline: zero NMSE"
    for row in change["q_error_reduction"].values():
        assert row["q"]["value_db"] == pytest.approx(0.2)
        assert row["q_noise_loaded"]["value_db"] == pytest.approx(-0.03)
    few = record("bilstm", 0.3, 0.0, status="too_few_errors")
    row = paper_metrics.transformer_improvement(ours, few)["q_error_reduction"]["cdc"]
    assert row["q"] == dict(value_db=None, skipped={"baseline": "too_few_errors"})
    assert row["q_noise_loaded"]["value_db"] == pytest.approx(-0.05)
