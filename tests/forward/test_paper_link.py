"""Study 11: a learned SSFM fitted through every span at once, on tiny CPU links only."""

import json
import math
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch
import yaml

from optical_comm.data.storage import config_digest
from optical_comm.forward import (
    complexity,
    evaluate,
    link,
    paper,
    paper_metrics,
    physics,
    runner,
    train,
)
from optical_comm.forward.data import power_dir
from optical_comm.forward.link import ForwardLink
from optical_comm.forward.models import MODELS, build_model
from optical_comm.forward.models.ssfm import span_parameters
from optical_comm.forward.paper_studies import IMDD_PLANS
from optical_comm.forward.surrogate import chain_count, surrogate_factory
from optical_comm.forward.teacher_steps import _conditions
from optical_comm.forward.terminal_training import TerminalFrames
from optical_comm.simulation import pipeline
from optical_comm.simulation.config import load_channel_config

NAME = "learned_ssfm"


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def test_plan():
    p = paper.load_plan(NAME)
    assert p.study == 11 and p.model.assumptions and p.model.changes_from_paper
    assert p.channel.link_length == 800_000 and p.channel.amplifier.ase
    assert p.channel.cd_memory_symbols() + 2 * evaluate.GUARD_SYMBOLS < 16384
    common = train.load_training_config()
    # Whole frames are the only change to the common protocol besides the power.
    assert p.training == replace(
        common, powers_dbm=[0.0], scale_powers_mw=[1.0], batch_positions=16384
    )
    assert [p.dataset.splits[s].frames for s in ("train", "val", "test")] == [4, 1, 2]

    fixed = complexity.ssfm_link_count(16384, 4, 1, 10)["total"]
    params = {}
    for config in p.resolved()["candidates"]:
        assert config["physics"] == span_parameters(p.channel, p.training.scale)
        model = build_model(p.model.model, config, 4)
        params[config["shared"]] = model.n_params()
        count = chain_count(model, 16384, 4, 10)
        assert count["window"]["params"] == model.n_params()
        # The fixed step, plus two scales and the tap products, whatever is shared.
        assert count["total"] - fixed == 10 * (16 + 2 * 17)
    # One length, one phase coefficient and 17 taps for each independent step.
    assert params == {False: 10 * 19, True: 19}


@pytest.mark.parametrize(
    ("section", "change"),
    [
        ("fiber", {"n_spans": 9}),
        ("fiber", {"span_length_km": 10}),
        ("amplifier", {"ase": False}),
        ("ssfm", {"max_step_km": 1}),
        ("signal", {"symbol_rate_gbaud": 28}),
        ("signal", {"n_channels": 3, "channel_spacing_ghz": 40}),
        ("steps", [2]),
        ("model", {"n_spans": 20}),
        ("model", {"shared": [True]}),
        ("model", {"taps": 5}),
        ("model", {"block": 512, "pad": 64}),
        ("training", {"batch_positions": 4096}),
        ("training_spans", [9]),
    ],
)
def test_wrong_plan_before_test(section, change, tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("unexpected test access")

    monkeypatch.setattr(runner, "load_span_split", forbidden)
    plan = paper.load_plan(NAME)
    values = plan.source
    if section == "steps":
        invalid = replace(plan, model=replace(plan.model, steps=change))
        values["model"]["steps"] = change
    elif section == "model":
        config = {**plan.model.config, **change}
        invalid = replace(plan, model=replace(plan.model, config=config))
        values["model"]["config"] = config
    elif section == "training":
        invalid = replace(plan, training=replace(plan.training, **change))
        values["training"]["overrides"].update(change)
    elif section == "training_spans":
        invalid = replace(plan, training_spans=change)
        values["training_spans"] = change
    else:
        invalid = replace(plan, channel=plan.channel.with_overrides({section: change}))
        values["channel"]["overrides"].setdefault(section, {}).update(change)
    with pytest.raises(ValueError, match="study 11"):
        paper.STUDIES[11].evaluate(invalid, "wrong", physics.precise, 0, device="cpu", count={})
    path = tmp_path / "wrong.yaml"
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="study 11"):
        paper.main(["--plan", str(path), "train", "--device", "cpu"])


def small_link(n_symbols=64):
    channel = load_channel_config("test_dp16qam_32gbd_3x80km")
    return ForwardLink.build(channel, 3.0, n_symbols, "cpu")


def small_model(test, scale, *, shared):
    config = dict(n_spans=test.n_spans, shared=shared, block=test.n_symbols, pad=0)
    config["physics"] = span_parameters(test.channel, scale)
    return build_model("learned_ssfm_link", config, 4)


def distinct(model):
    """Move every coefficient, so that a swapped or repeated span changes the field."""
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for p in model.parameters():
            p += 0.02 * torch.randn(p.shape, dtype=p.dtype, generator=generator)
    return model


def frames_from(test, seed, scale, target):
    """The same coordinates as TerminalFrames.load, without teacher files."""
    _, _, x = test.launch(seed)
    draws = [test.ase(seed, k) / scale for k in range(test.n_spans - 1)]
    return x, TerminalFrames(
        x[None] / scale,
        torch.stack(draws)[None],
        target[None] * test.amplitude_gain / scale,
        [test.launch_power_dbm],
        4,
    )


@pytest.mark.parametrize("shared", [False, True])
def test_untrained_model_is_the_fixed_one_step_ssfm(shared):
    test, scale, seed = small_link(256), 0.03, np.random.SeedSequence(12)
    model = small_model(test, scale, shared=shared)
    _, _, x = test.launch(seed)
    fixed = test.propagate(x, seed, physics.coarse_ssfm(1)(test))
    initial = test.propagate(x, seed, surrogate_factory(model, scale)(test))
    torch.testing.assert_close(initial, fixed, rtol=1e-12, atol=1e-14)
    short = replace(test, channel=test.channel.with_overrides({"fiber": {"n_spans": 2}}))
    with pytest.raises(ValueError, match="trained for 3 spans"):
        surrogate_factory(model, scale)(short)


def test_common_rule_serves_any_span_index():
    # The common noiseless chain always runs to span 20, also on a shorter test link.
    test, scale = small_link(), 0.03
    config = {"physics": span_parameters(test.channel, scale)}
    span = surrogate_factory(build_model(NAME, config, 4), scale)(test)
    x = test.launch(np.random.SeedSequence(1))[2]
    assert torch.equal(span(x, 19), span(x, 0))
    with pytest.raises(IndexError):
        surrogate_factory(small_model(test, scale, shared=False), scale)(test)(x, 3)


@pytest.mark.parametrize("shared", [False, True])
def test_training_forward_is_the_physical_link(shared):
    test, scale, seed = small_link(), 0.03, np.random.SeedSequence(3)
    model = distinct(small_model(test, scale, shared=shared))
    outputs = []
    x = test.launch(seed)[2]
    span_fn = surrogate_factory(model, scale)(test)
    test.propagate(x, seed, span_fn, on_span=lambda k, a, y: outputs.append(y))
    _, frames = frames_from(test, seed, scale, outputs[-1])
    model.train()
    terminal = frames.terminal(model, torch.tensor([0]))
    assert terminal.requires_grad and not frames.noise.requires_grad
    torch.testing.assert_close(terminal.detach(), frames.targets, rtol=1e-11, atol=1e-12)
    # A frame is pooled with the others before the division.
    double = replace(
        frames,
        inputs=frames.inputs.repeat(2, 1, 1),
        noise=frames.noise.repeat(2, 1, 1, 1),
        targets=torch.cat((frames.targets, 3 * frames.targets)),
    )
    assert double.nmse(model) == pytest.approx([4 / 10])


@pytest.mark.parametrize("shared", [False, True])
def test_terminal_loss_gradient_matches_finite_differences(shared):
    test, scale, seed = small_link(), 0.03, np.random.SeedSequence(4)
    x = test.launch(seed)[2]
    outputs = []
    test.propagate(x, seed, on_span=lambda k, a, y: outputs.append(y))
    _, frames = frames_from(test, seed, scale, outputs[-1])
    model = distinct(small_model(test, scale, shared=shared))

    def loss():
        return frames.loss(model, 64, torch.Generator().manual_seed(0))

    loss().backward()
    assert len(model.rules) == (1 if shared else 3)
    for rule in model.rules:  # the first span as well as the last
        for parameter in rule.parameters():
            assert parameter.grad.isfinite().all() and parameter.grad.ne(0).any()
    first = model.rules[0].ssfm
    for parameter, index in (
        (first.fractions, (0,)),
        (first.coefficients, (0,)),
        (first.taps, (0, 0, 0, 8)),
        (first.taps, (0, 0, 0, 5)),
    ):
        with torch.no_grad():
            value, step, sides = float(parameter[index]), 1e-6, []
            for sign in (1, -1):
                parameter[index] = value + sign * step
                sides.append(float(loss()))
            parameter[index] = value
        numeric = (sides[0] - sides[1]) / (2 * step)
        assert float(parameter.grad[index]) == pytest.approx(numeric, rel=1e-5)
    with pytest.raises(ValueError, match="whole frames"):
        frames.loss(model, 32, torch.Generator())


@pytest.fixture(scope="module")
def teachers(tmp_path_factory):
    return tmp_path_factory.mktemp("teachers")


@pytest.fixture
def tiny(tmp_path, teachers, monkeypatch):
    monkeypatch.setenv("NLC_OUTPUTS_ROOT", str(tmp_path / "outputs"))
    monkeypatch.setenv("NLC_DATASET_ROOT", str(teachers))

    def grid(span, *args):
        return np.full(2, span.length / 2)

    # Two teacher steps per span in both independent propagation paths.
    monkeypatch.setattr(link, "nonlinear_phase_steps", grid)
    monkeypatch.setattr(pipeline, "nonlinear_phase_steps", grid)
    monkeypatch.setattr(evaluate, "GUARD_SYMBOLS", 128)
    values = paper.load_plan(NAME).source
    for split, spec in values["dataset"]["splits"].items():
        spec.update(frames=2 if split == "train" else 1, symbols=1024)
    values["model"]["config"]["block"] = 1024
    values["training"]["overrides"].update(
        batch_positions=1024,
        learning_rates=[0.001],
        candidate_updates=2,
        max_updates=30,
        validation_interval=10,
    )
    path = tmp_path / "plan.yaml"
    path.write_text(yaml.safe_dump(values))
    plan = paper.load_plan(path)
    if not (teachers / plan.dataset_id).exists():
        paper.generate(plan, "cpu")
    return plan


def test_terminal_frames_replay_the_stored_teacher(tiny):
    args = (tiny.training.powers_dbm, tiny.training.scale, tiny.channel, "cpu")
    frames = TerminalFrames.load(tiny.dataset_id, "train", *args)
    assert frames.positions == 2 * 1024 and frames.noise.shape == (2, 9, 2, 4096)
    teacher = train.data.load_span_split(tiny.dataset_id, 0, "train")
    gain = math.sqrt(tiny.channel.span_gain)
    # The stored span inputs must contain exactly the ASE that training replays.
    replayed = gain * teacher.y[:, :-1] + frames.noise.numpy() * tiny.training.scale
    rms = np.sqrt(np.mean(np.abs(teacher.x) ** 2))
    noise_rms = float(frames.noise.abs().square().mean().sqrt()) * tiny.training.scale
    assert np.abs(replayed - teacher.x[:, 1:]).max() < 1e-5 * rms < 1e-2 * noise_rms
    with pytest.raises(ValueError, match="only train and val"):
        TerminalFrames.load(tiny.dataset_id, "test", *args)


def test_run_reload_and_evaluate_once(tiny, monkeypatch):
    out = runner.outputs_root() / "paper" / NAME
    read, opened = runner.load_span_split, []

    def after_reload(dataset, power, split, **kwargs):
        assert split == "test"
        assert json.loads((out / "train_summary.json").read_text())["reload_check"]["matched"]
        opened.append(power)
        return read(dataset, power, split, **kwargs)

    monkeypatch.setattr(runner, "load_span_split", after_reload)
    summary = train.run_training(
        tiny.model,
        tiny.training,
        tiny.dataset_id,
        track="paper",
        device="cpu",
        paper=tiny,
        evaluate=True,
    )
    assert opened == [0.0]
    assert [c["config"]["shared"] for c in summary["candidates"]] == [False, True]
    assert summary["selected"] == min(summary["candidates"], key=lambda c: c["validation"]["score"])
    assert summary["epochs"] == 30 * 1024 / (2 * 1024)
    assert summary["evaluation_status"] == "learned_and_coarse_cdc"
    assert json.loads((out / "run_status.json").read_text())["status"] == "complete"

    # The selection score is the terminal error, and fitting lowers it from the fixed step.
    args = (tiny.training.powers_dbm, tiny.training.scale, tiny.channel, "cpu")
    val = TerminalFrames.load(tiny.dataset_id, "val", *args)
    (untrained,) = val.nmse(build_model(tiny.model.model, tiny.resolved()["candidates"][0], 4))
    best = summary["best"]["validation"]["nmse"]["0.0"]
    assert 0 < best < untrained
    # The independent accumulator sees the same error on the stored physical fields.
    model, info = train.load_best(out / "best.pt")
    split = train.data.load_span_split(tiny.dataset_id, 0, "val")
    physical = ForwardLink.build(tiny.channel, 0, split.n_symbols, "cpu")
    rows, _ = evaluate.chain(surrogate_factory(model, info["scale"]), split, physical)
    assert rows[-1]["span"] == 10 and rows[-1]["nmse"] == pytest.approx(best, rel=1e-9)

    text = (out / power_dir(0) / "metrics.json").read_text()
    r = json.loads(text, parse_constant=pytest.fail)
    assert r["study_id"] == 11 and r["split"] == "test" and r["ase"] and "status" not in r
    assert r["provenance"]["validation"] == summary["reload_check"]["validation"]
    assert r["reported_values"]["星座SNR差"]["value"] == 0.5
    assert r["speed_ratio_skipped"] and r["wdm_skipped"] and r["one_step_scope"]
    assert r["complexity"]["total"] > r["coarse_ssfm"]["complexity"]["total"] > 0
    assert r["timing"]["n_spans"] == r["coarse_ssfm"]["timing"]["n_spans"] == 10
    for record in (r, r["coarse_ssfm"]):
        for rows in (record["chained"], record["one_step"]):
            assert [row["span"] for row in rows] == list(range(1, 11))
        (point,) = record["transmission"]["cdc"]
        assert point["distance_km"] == 800 and set(point["polarizations"]) == {"X", "Y"}
        assert point["abs_delta_snr_db"] >= 0
    (gain,) = r["improvement"]
    assert gain["distance_km"] == 800
    assert gain["nmse_reduction"] == (
        r["coarse_ssfm"]["chained"][-1]["nmse"] - r["chained"][-1]["nmse"]
    )


def test_reference_known_error_and_divergence(tiny):
    def run(label, factory):
        paper.STUDIES[11].evaluate(
            tiny, label, factory, 0, device="cpu", measure_time=False, count={}
        )
        path = runner.outputs_root() / "paper" / label / power_dir(0) / "metrics.json"
        return json.loads(path.read_text(), parse_constant=pytest.fail)

    ref = run("precise", physics.precise)
    assert all(row["nmse"] == 0 for row in ref["chained"] + ref["one_step"])
    assert ref["improvement"][0]["nmse_reduction"] == ref["coarse_ssfm"]["chained"][-1]["nmse"] > 0
    fixed = run("fixed", physics.coarse_ssfm(1))
    assert fixed["improvement"][0]["nmse_reduction"] == 0
    assert fixed["improvement"][0]["abs_snr_error_reduction_db"] == 0

    def broken(test):
        def span(x, k):
            y = test.reference_span(x, k)
            return y * math.nan if k == 3 else y

        return span

    bad = run("broken", broken)
    assert bad["status"] == "diverged" and bad["first_diverged_span"] == 4
    assert [row["nmse"] for row in bad["chained"]] == [0] * 3 + [None] * 7
    assert "status" not in bad["coarse_ssfm"] and bad["timing_skipped"]
    (point,) = bad["transmission"]["cdc"]
    assert point["abs_delta_snr_db"] is None and point["snr_skipped"]
    (gain,) = bad["improvement"]
    assert gain["status"] == "diverged"
    assert gain["nmse_reduction"] is gain["abs_snr_error_reduction_db"] is None
    for reason in (gain["nmse_skipped"], gain["snr_skipped"]):
        assert reason.startswith("model: non-finite model field") and "coarse" not in reason


@pytest.mark.parametrize(("failing", "system"), [(2, "model"), (4, "coarse_ssfm")])
def test_receiver_failure_keeps_the_field_comparison(tiny, monkeypatch, failing, system):
    # Reference then model for the learned chain, then the same for the fixed step.
    recover, calls = evaluate.recovered_symbols, 0

    def receiver(*args):
        nonlocal calls
        calls += 1
        if calls == failing:
            raise FloatingPointError
        return recover(*args)

    monkeypatch.setattr(evaluate, "recovered_symbols", receiver)
    monkeypatch.setattr(paper_metrics.timing, "measure", lambda *args: {"measured": True})
    r = paper.STUDIES[11].evaluate(
        tiny, "receiver", physics.coarse_ssfm(2), 0, device="cpu", count={}
    )
    assert calls == 4 and r["status"] == "diverged" and "receiver" in r["reason"]
    lost, kept = (r, r["coarse_ssfm"]) if system == "model" else (r["coarse_ssfm"], r)
    assert lost["transmission"]["cdc"][0]["abs_delta_snr_db"] is None
    assert kept["transmission"]["cdc"][0]["abs_delta_snr_db"] is not None
    # Both chains stayed finite, so their errors, difference and timing remain.
    before, after = (rows["chained"][-1]["nmse"] for rows in (r["coarse_ssfm"], r))
    (gain,) = r["improvement"]
    assert gain["nmse_reduction"] == before - after != 0 and "nmse_skipped" not in gain
    assert gain["abs_snr_error_reduction_db"] is None and gain["status"] == "diverged"
    assert gain["snr_skipped"] == f"{system}: non-finite model receiver or CDC output"
    assert r["timing"] == r["coarse_ssfm"]["timing"] == {"measured": True}


MODEL_FILES = (
    "bilstm cgan co_lstm deeponet direct_bilstm fdd_bilstm fdd_transformer fno kno learned_ssfm "
    "ofdm_transformer param_seq2seq pino seno seq2seq_fdd ssfm_fno transformer"
).split()
PLANS = "co_lstm deeponet fdd_bilstm kno seno seno_d120 seno_p10 ssfm_fno".split()


def test_existing_models_plans_and_span_training_are_unchanged(tmp_path):
    # Values computed at 62cceab, before whole-link training existed.
    models = {}
    for name in MODEL_FILES:
        spec = train.load_model_spec(name)
        models[name] = [asdict(MODELS[spec.model][1](**c)) for c in spec.candidates()]
    assert config_digest(models) == "88d0cbd4c8a8"
    keys = ("dataset_id", "channel_hash", "candidates", "training", "training_spans")
    plans = [paper.load_plan(name).resolved() for name in PLANS]
    assert config_digest([{k: plan[k] for k in keys} for plan in plans]) == "c47d94d26882"
    # Study 11 as added after that, computed at b4be8ae.
    plan = paper.load_plan(NAME).resolved()
    assert config_digest([{k: plan[k] for k in keys}]) == "9c56e7b746c6"
    # Studies 10 and 14 at 5d584ad, before single-polarization channels existed.
    plans = [paper.load_plan(name).resolved() for name in ("param_seq2seq", "seq2seq_fdd")]
    assert config_digest([{k: plan[k] for k in keys} for plan in plans]) == "b28822c4365e"
    # Studies 2, 4 and 6 at ccd7011, before check frames could be shorter than the teachers.
    names = ("cgan", "cgan_1000km", "fno", "pino")
    plans = [paper.load_plan(name).resolved() for name in names]
    assert config_digest([{k: plan[k] for k in keys} for plan in plans]) == "b12866d32110"
    # What a stored step check must share with its plan, at 0ea486c, checked at both end powers.
    names = ("cgan", "cgan_1000km", "fno", "param_seq2seq", "pino", "seq2seq_fdd")
    checked = [paper.load_plan(name) for name in names]
    conditions = [_conditions(p, paper.STUDIES[p.study].step_rule) for p in checked]
    assert config_digest(conditions) == "e32d7056740f"
    # Study 5 as added after that. Only its step check names channels.
    added = paper.load_plan("ofdm_transformer")
    plan = added.resolved()
    assert config_digest([{k: plan[k] for k in keys}]) == "7594d522af54"
    conditions = _conditions(added, paper.STUDIES[5].step_rule)
    assert config_digest([conditions]) == "34869d9d9eec" and "channels" in conditions
    # Study 1 as added last, with a channel of its own in each plan.
    added = [paper.load_plan(name) for name in IMDD_PLANS]
    assert config_digest([{k: p.resolved()[k] for k in keys} for p in added]) == "4909424da06d"
    conditions = [_conditions(p, paper.STUDIES[1].step_rule) for p in added]
    assert config_digest(conditions) == "2fa1258ed970"

    # The common Learned SSFM still learns from single spans, on synthetic pairs.
    spec = train.load_model_spec(NAME)
    spec = replace(spec, config=dict(spec.config, block=32, pad=8), steps=[1, 2])
    cfg = replace(
        train.load_training_config(),
        batch_positions=128,
        candidate_updates=2,
        max_updates=12,
        validation_interval=4,
    )
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(6, 256, 16, generator=generator)
    y = x + 0.1 * torch.randn(6, 256, 16, generator=generator)
    (tmp_path / "tmp").mkdir()
    summary = dict(sps=4, candidates=[], stages=[], updates=0)
    pairs = train.Examples(x, y, cfg.powers_dbm)
    train._Trainer(spec, cfg, pairs, pairs, tmp_path, summary).fit()
    assert summary["best"]["validation"]["score"] == pytest.approx(0.27030297135837417, rel=1e-6)


@pytest.fixture
def float64():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(previous)


def test_common_cgan_and_pino_losses_are_unchanged(float64):
    # Values computed at 5d584ad, before both had a single-polarization version.
    # Biases before a BatchNorm have zero gradient up to rounding. In float32 the residue is as
    # large as Adam's eps, and the first discriminator step turns it into a CPU-dependent change.
    torch.manual_seed(3)
    cgan = build_model("cgan", {"half_window": 2, "width": 8}, 4)
    judge = cgan.discriminator()
    optimizer = torch.optim.Adam(judge.parameters(), lr=0.001)
    x, y = torch.randn(16, 5, 17), torch.randn(16, 1, 16)
    losses = train._adversarial_loss(cgan, x, y, judge, optimizer, 1.0)
    expected = [16.9626051614, 1.60164244936717]
    assert [float(v) for v in losses] == pytest.approx(expected, rel=1e-9, abs=0)
    pino = build_model("pino", {"width": 8, "basis": 4, "points": 3}, 4)
    losses = pino.losses(torch.randn(4, 20, 16), torch.Generator().manual_seed(1))
    expected = [4.47669639570617e-5, 1.07955674354291]
    assert [float(v) for v in losses] == pytest.approx(expected, rel=1e-9, abs=0)


@pytest.mark.parametrize(
    ("name", "score"),
    [("seq2seq_fdd", -0.003510824514650799), ("param_seq2seq", -0.004753990932131852)],
)
def test_common_seq2seq_training_is_unchanged(name, score, tmp_path):
    # Values computed at b4be8ae, before models had separate windows for stage 2.
    spec = train.load_model_spec(name)
    spec = replace(spec, config=dict(spec.config, block=32, hidden=8, layers=1), pads=[8])
    cfg = replace(
        train.load_training_config(),
        batch_positions=128,
        candidate_updates=2,
        max_updates=12,
        validation_interval=4,
        transfer_min_updates=4,
    )
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(6, 256, 16, generator=generator)
    y = x + 0.1 * torch.randn(6, 256, 16, generator=generator)
    (tmp_path / "tmp").mkdir()
    summary = dict(sps=4, candidates=[], stages=[], updates=0)
    pairs = train.Examples(x, y, cfg.powers_dbm)
    train._Trainer(spec, cfg, pairs, pairs, tmp_path, summary).fit()
    stages = [(s["stage"], s["block"], s["updates"]) for s in summary["stages"]]
    assert stages == [("main", 16, 8), ("transfer", 32, 4)]
    assert summary["best"]["validation"]["score"] == pytest.approx(score, abs=1e-6)
