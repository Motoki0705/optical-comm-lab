"""Study 5: an attention-free Transformer on single-polarization CO-OFDM, on tiny CPU links."""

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
from optical_comm.forward import link, paper, paper_metrics, paper_studies, physics, runner, train
from optical_comm.forward.data import power_dir
from optical_comm.forward.link import ForwardLink
from optical_comm.forward.models import build_model
from optical_comm.forward.models.base import field_to_steps
from optical_comm.forward.single_polarization import Y_SKIPPED
from optical_comm.forward.teacher_steps import record_holds

NAME = "ofdm_transformer"
SPANS = [1, 3, 5, 7, 9]  # spans 2, 4, 6, 8 and 10 of the paper
TINY_TEST_SEED = 905  # no test launches the frames of the plan's own test seed


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


# ------------------------------------------------------------------ model and training rules
def test_reported_multiplications_fit_exactly_two_projections():
    model = build_model("ofdm_transformer_sp", {}, 4)
    # Window 5 + 1 + 5 of four samples with I and Q: 88 reals in, 8 out.
    assert (model.context().length * model.features, model.features) == (88, 8)
    d, ffn = 256, 1024
    assert model.matrix_products() == 88 * d + 2 * d * d + 2 * d * ffn + d * 8 == 679_936
    link = 200 * 320 * 20  # DAC samples of the paper's count, times the spans of 1600 km
    assert link * model.matrix_products() == pytest.approx(8.701e11, rel=3e-4)
    for projections in (1, 3):
        other = model.matrix_products() + (projections - 2) * d * d
        assert abs(link * other / 8.701e11 - 1) > 0.09
    # The common dual-polarization adaptation keeps its single projection.
    common = build_model("ofdm_transformer", {}, 4)
    assert common.op_count().real_mults == 176 * d + d * d + 2 * d * ffn + d * 16 + 2 * (3 * d + 2)
    assert model.op_count().real_mults == model.matrix_products() + 2 * (3 * d + 2)
    biases = 4 * d + ffn + 8
    assert model.n_params() == model.op_count().params == 679_936 + biases + 2 * 2 * d

    x = torch.randn(3, 11, 8)
    assert model(x).shape == (3, 1, 8)
    target = torch.randn(5, 1, 8)
    assert float(model.loss(1.1 * target, target)) == pytest.approx(0.01, rel=1e-5)
    assert float(model.loss(0 * target, target)) == 1


def test_every_epoch_draws_from_one_training_span(tmp_path, monkeypatch):
    # Two frames of three spans. Every row holds the number of its span.
    marks = torch.arange(6)[:, None, None] % 3 + 1.0
    rows = (marks * torch.ones(6, 64, 8)).contiguous()
    pairs = train.Examples(rows, rows, [4.0], spans=3)
    seen = []
    sample = train.Examples.sample

    def watch(self, *args, **kwargs):
        x, y = sample(self, *args, **kwargs)
        seen.append(sorted(set(x.unique().tolist()) | set(y.unique().tolist())))
        return x, y

    monkeypatch.setattr(train.Examples, "sample", watch)
    spec = train.ModelSpec("small", "ofdm_transformer_sp", {"width": 8, "ffn": 8}, windows=[3])
    cfg = train.ScalarTrainingConfig(
        **{
            **vars(train.load_training_config()),
            "powers_dbm": [4.0],
            "scale_powers_mw": [1.0],
            "batch_positions": 32,  # four updates cover the 2 x 64 positions of one span
            "learning_rates": [1e-4],
            "candidate_updates": 1,
            "max_updates": 40,
            "validation_interval": 40,
        }
    )
    (tmp_path / "tmp").mkdir()
    summary = dict(sps=4, candidates=[], stages=[], updates=0)
    train._Trainer(spec, cfg, pairs, pairs, tmp_path, summary).fit()
    epochs = [seen[1 + i : 5 + i] for i in range(0, 40, 4)]  # after the only candidate update
    assert all(len(e) == 4 and e == [e[0]] * 4 and len(e[0]) == 1 for e in epochs)
    counts = [sum(e[0] == [span] for e in epochs) for span in (1.0, 2.0, 3.0)]
    (stage,) = summary["stages"]
    assert stage["epochs_by_span"] == counts and sum(counts) == 10 and min(counts) > 0

    # Other models still mix all rows in every update.
    seen.clear()
    generator = torch.Generator().manual_seed(0)
    pairs.sample(train.SpanContext(1, 1, 1), 32, generator)
    assert seen == [[1.0, 2.0, 3.0]] and replace(pairs, spans=1).positions == pairs.positions


# ------------------------------------------------------------------ plan
def test_plan():
    p = paper.load_plan(NAME)
    ch, fit, splits = p.channel, p.training, p.dataset.splits
    assert p.study == 5 and p.model.assumptions and p.model.changes_from_paper
    assert ch.link_length == 800_000 and not ch.amplifier.ase
    assert p.resolved()["channel"]["fiber"]["gamma_per_w_km"] == pytest.approx(1.4625)
    # 12,000 OFDM symbols of 320 samples in each of the five sets, 200 epochs at batch 1000.
    train_split = splits["train"]
    positions = train_split.frames * train_split.symbols
    assert positions == 12_000 * ch.ofdm.symbol_samples == 3_840_000
    assert p.training_spans == list(train_split.store_spans) == SPANS
    assert fit.validation_interval == positions // fit.batch_positions == 3840
    assert fit.max_updates == 200 * fit.validation_interval == 768_000
    assert fit.scale**2 == pytest.approx(10**0.4 * 1e-3)
    # The rate starts at 1e-4 and only decays.
    schedule = train.WarmupCosine(1e-4, round(fit.max_updates * fit.warmup_fraction), 768_000)
    assert list(fit.learning_rates) == [1e-4] and schedule.lr_at(0) == 1e-4 > schedule.lr_at(1000)
    assert not splits["test"].store_spans and p.dataset.seed_root("test") == 780505
    assert splits["val"].store_spans is True

    # Every tested signal fills the test frames with whole OFDM symbols.
    assert paper_metrics.OFDM_SUBCARRIERS == (256, 512, 1024, 2048)
    payload = {}
    for n in paper_metrics.OFDM_SUBCARRIERS:
        test = ch.with_overrides(paper_metrics.ofdm_test(n, ase=True))
        assert test.link_length == 1_600_000 and test.amplifier.ase and test.ofdm.n_used == n
        payload[n] = paper_metrics.ofdm.data_symbols(test.ofdm, splits["test"].symbols)
    assert payload == {256: 198 * 255, 512: 98 * 511, 1024: 48 * 1023, 2048: 23 * 2047}

    rule = paper.STUDIES[5].step_rule
    assert rule.fine_step_km == 0.01 and rule.max_nmse == pytest.approx(0.0206**2 / 100)
    checked = [ch.with_overrides(change) for change in rule.channels]
    assert [c.ofdm.fft_size for c in checked] == [256, 2048]
    assert all(c.fiber.n_spans == 20 and not c.amplifier.ase for c in checked)
    assert all(rule.n_symbols % c.ofdm.symbol_samples == 0 for c in checked)


WRONG = [
    ("fiber", {"n_spans": 20}),
    ("fiber", {"span_length_km": 50.0}),
    ("amplifier", {"ase": True}),
    ("amplifier", {"noise_figure_db": 4.0}),
    ("ssfm", {"max_step_km": 2.0}),
    ("ofdm", {"fft_size": 512, "cyclic_prefix": 128}),
    ("ofdm", {"cyclic_prefix": 32}),
    ("ofdm", {"sample_rate_gsps": 32.0}),
    ("ofdm", {"guard_subcarriers_low": 20}),
    ("single_polarization", {"gamma_sp_per_w_km": 1.4625}),
    ("config", {"width": 128}),
    ("model", {"windows": [5]}),
    ("training", {"batch_positions": 4096}),
    ("training", {"scale_powers_mw": [5.0]}),
    ("test", {"powers_dbm": [3.0]}),
    ("test", {"symbols": 62720}),
    ("test", {"symbols": 5120}),
    ("test", {"symbols": 409_600}),
    ("dataset", {"root_seed": 780505}),
]


@pytest.mark.parametrize(("section", "change"), WRONG)
def test_wrong_plan_before_test(section, change, tmp_path, monkeypatch):
    """Both the direct evaluation and the command line stop before any test access."""
    monkeypatch.setattr(runner, "load_span_split", lambda *a, **k: pytest.fail("test access"))
    plan = paper.load_plan(NAME)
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
    elif section == "test":
        splits = {**plan.dataset.splits, "test": replace(plan.dataset.splits["test"], **change)}
        invalid = replace(plan, dataset=replace(plan.dataset, splits=splits))
        values["dataset"]["splits"]["test"].update(change)
    elif section == "single_polarization":
        values["channel"][section].update(change)
        invalid = replace(plan, channel=type(plan.channel).wrap(plan.channel, change))
    else:
        invalid = replace(plan, channel=plan.channel.with_overrides({section: change}))
        values["channel"]["overrides"].setdefault(section, {}).update(change)
    with pytest.raises(ValueError, match="study 5"):
        paper.STUDIES[5].evaluate(invalid, "wrong", physics.precise, 4, device="cpu")
    path = tmp_path / "wrong.yaml"
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="study 5"):
        paper.main(["--plan", str(path), "train", "--device", "cpu"])


@pytest.mark.parametrize(
    ("samples", "error"),
    [
        # Two OFDM symbols of 2560 samples are both training symbols.
        (5120, "2048 subcarriers: .* at least one data symbol"),
        (7680, None),
        (64_000, None),
        # Beyond 327,680 samples 512 subcarriers carry more labels than the stored 256.
        (327_680, None),
        (345_600, "512 subcarriers: 274918 data symbols .* only 274890 stored"),
        (409_600, "512 subcarriers: 326018 data symbols .* only 325890 stored"),
    ],
)
def test_every_tested_signal_fits_the_stored_test_frames(samples, error, tmp_path):
    values = paper.load_plan(NAME).source
    values["dataset"]["splits"]["test"]["symbols"] = samples
    path = tmp_path / "plan.yaml"
    path.write_text(yaml.safe_dump(values))
    if error is None:
        assert paper.load_plan(path).dataset.splits["test"].symbols == samples
    else:
        with pytest.raises(ValueError, match=error):
            paper.load_plan(path)


def test_waveform_polarization_and_stored_spans_must_match(tmp_path):
    path = tmp_path / "plan.yaml"

    def loaded(name, change):
        values = paper.load_plan(name).source
        change(values)
        path.write_text(yaml.safe_dump(values))
        return paper.load_plan(path)

    # No study falls back to the other waveform.
    def base(name):
        return lambda v: v["channel"].update(base=name, overrides={})

    with pytest.raises(ValueError, match="study 5: .* wrong waveform"):
        loaded(NAME, base("sc_dp16qam_32gbd_20x80km"))
    with pytest.raises(ValueError, match="study 6: .* wrong waveform"):
        loaded("fno", base("ofdm_dp16qam_32gsps_20x80km"))
    with pytest.raises(ValueError, match="single-polarization OFDM"):
        loaded(NAME, lambda v: v["channel"].pop("single_polarization"))
    # The files may leave out only what the training does not read.
    for spans in ([1, 3], False):
        with pytest.raises(ValueError, match="span teachers"):
            loaded(NAME, lambda v, s=spans: v["dataset"]["splits"]["train"].update(store_spans=s))
    with pytest.raises(ValueError, match="span teachers"):
        loaded(NAME, lambda v: v["dataset"]["splits"]["val"].update(store_spans=SPANS))
    whole = loaded(NAME, lambda v: v["dataset"]["splits"]["train"].update(store_spans=True))
    assert whole.dataset_id != paper.load_plan(NAME).dataset_id


# ------------------------------------------------------------------ teacher step check
def test_step_check_holds_on_every_named_channel(monkeypatch):
    monkeypatch.setattr(paper_metrics, "OFDM_DBP_SPANS", (1,))
    plan = paper.load_plan(NAME)
    channels = [paper_metrics.ofdm_test(n, ase=False) for n in (256, 2048)]
    rule = replace(paper.STUDIES[5].step_rule, fine_step_km=0.1, n_symbols=7680, channels=channels)
    record = json.loads(json.dumps(paper.compare_steps(plan, rule, "cpu")))
    points = record["points"]
    assert record["passed"] and record_holds(plan, rule, record)
    assert record["powers_dbm"] == [4.0] and [p["channel"] for p in points] == channels
    for point in points:
        assert point["power_dbm"] == 4 and len(point["nmse_by_span"]) == 1
        assert (point["teacher_steps_per_span"], point["fine_steps_per_span"]) == (111, 800)
        assert 0 < point["nmse_link"] < rule.max_nmse / 100
    # Neither signal answers for the other, and a record without channels for none of them.
    bad = dict(points[1], nmse_by_span=[1.0])
    for wrong in (points[:1], points[::-1], [points[0]] * 2, [points[0], bad]):
        assert not record_holds(plan, rule, record | {"points": wrong})
    bare = [{k: v for k, v in p.items() if k != "channel"} for p in points]
    assert not record_holds(plan, rule, record | {"points": bare})
    assert not record_holds(plan, replace(rule, channels=channels[:1]), record)
    tight = replace(rule, max_nmse=0.99 * max(p["nmse_link"] for p in points))
    assert not record_holds(plan, tight, record | {"max_nmse": tight.max_nmse})


# ------------------------------------------------------------------ tiny runs
@pytest.fixture(scope="module")
def teachers(tmp_path_factory):
    return tmp_path_factory.mktemp("teachers")


@pytest.fixture
def tiny(tmp_path, teachers, monkeypatch):
    """Frames of 24 or 3 OFDM symbols, one SSFM step per span and a test link of two spans."""
    monkeypatch.setenv("NLC_OUTPUTS_ROOT", str(tmp_path / "outputs"))
    monkeypatch.setenv("NLC_DATASET_ROOT", str(teachers))

    def grid(span, power_w, max_phase_rad, max_step):
        return np.full(round(1000 / max_step), span.length * max_step / 1000)

    monkeypatch.setattr(link, "nonlinear_phase_steps", grid)
    quick = partial(paper_metrics.timing.measure, warmup=0, repeats=1)
    monkeypatch.setattr(paper_metrics.timing, "measure", quick)
    monkeypatch.setattr(paper_metrics, "OFDM_DBP_SPANS", (1, 2))
    study = paper.STUDIES[5]
    # Uncorrelated fields of equal power have NMSE 2. These teachers only exercise the code.
    channels = [paper_metrics.ofdm_test(n, ase=False) for n in (256, 2048)]
    rule = replace(study.step_rule, max_nmse=2.1, n_symbols=7680, channels=channels)
    monkeypatch.setitem(paper.STUDIES, 5, replace(study, step_rule=rule))
    values = paper.load_plan(NAME).source
    values["dataset"]["test_root_seed"] = TINY_TEST_SEED
    check = paper_studies._relaunched_test
    monkeypatch.setattr(
        paper_studies, "_relaunched_test", lambda p, power, seed: check(p, power, TINY_TEST_SEED)
    )
    for spec in values["dataset"]["splits"].values():
        spec.update(frames=1, symbols=7680)
    values["training"]["overrides"].update(max_updates=2, validation_interval=2)
    path = tmp_path / "plan.yaml"
    path.write_text(yaml.safe_dump(values))
    plan = paper.load_plan(path)
    if not (teachers / plan.dataset_id).exists():
        paper.generate(plan, "cpu")
    return plan


def test_run_reload_and_evaluate_once(tiny, teachers, monkeypatch):
    out = runner.outputs_root() / "paper" / NAME
    read, opened = runner.load_span_split, []

    def after_reload(dataset, power, split, **kwargs):
        assert split == "test" and tuple(kwargs["arrays"]) == ("tx_symbols",)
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
    assert opened == [4] and summary["evaluation_status"] == "evm_and_dbp_snr"
    assert json.loads((out / "run_status.json").read_text())["status"] == "complete"
    best = summary["best"]
    assert best["model"] == "ofdm_transformer_sp" and best["context"] == dict(
        left=5, out=1, right=5
    )
    assert summary["train_positions"] == 5 * 7680
    assert sum(summary["stages"][0]["epochs_by_span"]) == 1

    text = (out / power_dir(4) / "metrics.json").read_text()
    r = json.loads(text, parse_constant=pytest.fail)
    assert r["study_id"] == 5 and r["ase"] == [False, True] and "status" not in r
    assert r["provenance"]["validation"] == summary["reload_check"]["validation"]
    assert r["y_skipped"] == Y_SKIPPED and "both polarizations" not in text
    assert r["n_symbols_per_frame"] == 7680 and r["n_spans"] == r["timing"]["n_spans"] == 2
    values = {k: v["value"] for k, v in r["reported_values"].items()}
    assert list(values.values()) == [2.06, 3.97, 0.60, 1.02]
    assert [(e["ase"], e["reported_percent"]) for e in r["evm"]] == [(False, 2.06), (True, 3.97)]

    conditions = [(p["subcarriers"], p["ase"]) for p in r["points"]]
    assert conditions == [(n, a) for n in (256, 512, 1024, 2048) for a in (False, True)]
    assert len({p["launch_sha256"] for p in r["points"]}) == 4  # one launch for both ASE cases
    assert (
        r["test_frames"] == read(tiny.dataset_id, 4, "test", arrays=("tx_symbols",)).meta["frames"]
    )
    for point in r["points"]:
        assert [row["span"] for row in point["chained"]] == [1, 2]
        assert (
            point["evm_percent"] == pytest.approx(100 * math.sqrt(point["nmse"])) and point["nmse"]
        )
        assert [row["distance_km"] for row in point["dbp"]] == ([80, 160] if point["ase"] else [])
        payload = point["payload"]
        for row in point["dbp"]:
            x = row["polarizations"]["X"]
            assert row["guard_symbols"] == 0 and row["delta_snr_db"] == x["delta_snr_db"] < 0
            assert row["delta_snr_db"] == pytest.approx(
                row["model_snr_db"] - row["reference_snr_db"]
            )
            count = payload["ofdm_symbols"] * payload["data_subcarriers"]
            assert x["model"]["sum_sq_signal"] == pytest.approx(count, rel=0.05)

    # One factor fitted to the sent data hides a uniform error, and the record says so.
    for part in ("least-squares fit", "sent data", "uniform error", "no payload labels"):
        assert part in r["dbp_definition"]

    count = r["published_count"]
    assert count["transformer"] == pytest.approx(
        count["reported_values"]["Transformerの乗算数"]["value"], rel=3e-4
    )
    # The evaluated frames have no count by the common rules. Those of 65,536 samples stand apart.
    assert r["complexity"] is None and "(this run: 30720)" in r["complexity_skipped"]
    assert "reference_complexity" not in r
    common = r["common_rule_count"]
    assert "65,536 of them instead of the evaluated 7,680" in common["scope"]
    for system in ("model", "reference"):
        assert common[system]["n_symbols"] == common["n_symbols"] == 65_536
        assert common[system]["n_spans"] == 2 and common[system]["total"] > 0
    assert common["reference"]["steps_per_span"] == 1

    manifest = read_manifest(teachers / tiny.dataset_id)
    assert len(manifest["step_check"]["points"]) == 2 and manifest["step_check"]["passed"]


def test_training_rows_are_the_five_spans_only(tiny):
    args = (tiny.training, tiny.channel)
    rows = train.load_examples(
        tiny.dataset_id, "train", *args, fdd=True, device="cpu", training_spans=SPANS
    )
    test = ForwardLink.build(tiny.channel, 4.0, 7680, "cpu")
    seed = frame_seed(tiny.dataset.root_seed, "train", 4.0, 0)
    fields = []
    test.propagate(test.launch(seed)[2], seed, on_span=lambda k, x, y: fields.append((x, y)))
    assert len(fields) == 10 and rows.spans == len(rows.inputs) == 5
    inverse = [-test.channel.span_length]
    for row, k in enumerate(SPANS):
        x, y = fields[k]
        # CD-compensated outputs at unit power, as the paper trains on them.
        target = test.propagator.run(y, inverse, [])
        for found, field in ((rows.inputs, x), (rows.targets, target)):
            expected = field_to_steps((field[:1] / tiny.training.scale), 4).float()
            torch.testing.assert_close(found[row], expected, rtol=0, atol=2e-6)
        assert float(2 * rows.targets[row].square().mean()) == pytest.approx(1, rel=0.05)
    val = train.load_examples(
        tiny.dataset_id, "val", *args, fdd=True, device="cpu", training_spans=SPANS
    )
    assert len(val.inputs) == 10


def measure(plan, label, factory):
    paper.STUDIES[5].evaluate(plan, label, factory, 4, device="cpu", measure_time=False)
    path = runner.outputs_root() / "paper" / label / power_dir(4) / "metrics.json"
    r = json.loads(path.read_text(), parse_constant=pytest.fail)
    return r, {(p["subcarriers"], p["ase"]): p for p in r["points"]}


def last_span(change):
    """The precise link with one change to the output of its second span."""

    def factory(test):
        def span(x, k):
            y = test.reference_span(x, k)
            return change(y) if k == 1 else y

        return span

    return factory


def test_errors_from_known_changes(tiny, monkeypatch):
    monkeypatch.setattr(paper_metrics, "OFDM_SUBCARRIERS", (256, 2048))
    r, reference = measure(tiny, "precise", physics.precise)
    assert len(reference) == 4 and [e["evm_percent"] for e in r["evm"]] == [0, 0]
    for point in reference.values():
        assert [row["evm_percent"] for row in point["chained"]] == [0, 0]
        assert all(row["delta_snr_db"] == 0 for row in point["dbp"])

    # A turn by 0.01 rad is an EVM of 1 %. The single scale of the receiver removes it, except
    # that the ASE of the last amplifier does not turn.
    turn = complex(math.cos(0.01), math.sin(0.01))
    _, points = measure(tiny, "phase", last_span(lambda y: turn * y))
    for point in points.values():
        assert [row["evm_percent"] for row in point["chained"]] == [0, pytest.approx(1, rel=1e-4)]
        assert [abs(row["delta_snr_db"]) < 0.01 for row in point["dbp"]] == [True] * (
            2 * point["ase"]
        )

    def noisy(y):
        # White over the 120 GHz of the simulation. A quarter of it falls on the subcarriers.
        generator = torch.Generator().manual_seed(1)
        noise = torch.randn(y.shape[1], dtype=y.dtype, generator=generator)
        out = y.clone()
        out[0] += 0.1 * noise * y.norm() / noise.norm()
        return out

    r, points = measure(tiny, "noise", last_span(noisy))
    assert [e["evm_percent"] for e in r["evm"]] == [pytest.approx(10)] * 2
    for key, point in points.items():
        assert [row["evm_percent"] for row in point["chained"]] == [0, pytest.approx(10)]
        if point["ase"]:
            first, last = point["dbp"]
            before = reference[key]["dbp"][1]["reference_snr_db"]
            expected = -10 * math.log10(10 ** (-before / 10) + 0.1**2 / 4) - before
            assert first["delta_snr_db"] == 0 and expected < -0.8
            assert last["delta_snr_db"] == pytest.approx(expected, abs=0.15)


def test_too_few_stored_symbols_are_an_error(tiny, monkeypatch):
    read = runner.load_span_split

    def shortened(*args, **kwargs):
        split = read(*args, **kwargs)
        return replace(split, tx_symbols=split.tx_symbols[..., :5000])

    monkeypatch.setattr(runner, "load_span_split", shortened)
    with pytest.raises(ValueError, match="256 subcarriers: 5610 data symbols .* only 5000 stored"):
        measure(tiny, "short", physics.precise)


def test_divergence_at_one_condition(tiny, monkeypatch):
    monkeypatch.setattr(paper_metrics, "OFDM_SUBCARRIERS", (256, 2048))

    def factory(test):
        bad = test.channel.ofdm.fft_size == 256 and test.channel.amplifier.ase

        def span(x, k):
            y = test.reference_span(x, k)
            return y * math.inf if bad and k == 1 else y

        return span

    r, points = measure(tiny, "diverged", factory)
    assert r["status"] == "diverged" and r["first_diverged_span"] == 2 and r["timing_skipped"]
    lost = points.pop((256, True))
    assert lost["status"] == "diverged" and lost["evm_percent"] is lost["nmse"] is None
    assert [row["evm_percent"] for row in lost["chained"]] == [0, None]
    kept, last = lost["dbp"]
    assert kept["delta_snr_db"] == 0 and last["delta_snr_db"] is last["model_snr_db"] is None
    assert last["reference_snr_db"] > 0 and "non-finite" in last["reason"]
    assert all("status" not in p and p["nmse"] == 0 for p in points.values())
    assert all("status" not in e and e["evm_percent"] == 0 for e in r["evm"])
