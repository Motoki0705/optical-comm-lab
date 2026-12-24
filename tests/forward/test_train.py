"""CPU integration tests using only temporary teacher files and output trees."""

import json
import math
from dataclasses import asdict, replace

import pytest
import torch

from optical_comm.data.storage import write_manifest
from optical_comm.forward import data, train
from optical_comm.forward.evaluate import one_step_errors
from optical_comm.forward.link import ForwardLink
from optical_comm.forward.models import build_model
from optical_comm.forward.models.base import SpanContext, SpanSurrogate
from optical_comm.forward.surrogate import surrogate_factory
from optical_comm.simulation.config import load_channel_config

NAMES = ("bilstm", "fdd_bilstm", "transformer", "fdd_transformer", "seq2seq_fdd")
FIELDS = ("learned_ssfm", "ssfm_fno", "kno", "fno")
ADDITIONAL = (*FIELDS, "deeponet", "co_lstm")
COMMON = train.load_training_config()
POWERS = tuple(COMMON.powers_dbm)
TINY = replace(
    COMMON,
    batch_positions=512,
    candidate_updates=2,
    max_updates=24,
    validation_interval=8,
    initial_block=4,
    transfer_min_updates=4,
)


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def teachers(tmp_path_factory):
    root = tmp_path_factory.mktemp("teachers")
    cfg = replace(
        data.load_forward_dataset_config("tiny"),
        splits={
            "train": data.SplitSpec(2, 1024, POWERS),
            "val": data.SplitSpec(1, 1024, POWERS),
            "test": data.SplitSpec(1, 4096, POWERS),
        },
    )
    dataset_id = data.generate(cfg, root=root, device="cpu", log=lambda _: None)
    return root, dataset_id, load_channel_config(cfg.channel)


def small_spec(name):
    spec = train.load_model_spec(name)
    if name in FIELDS:
        config = dict(spec.config, block=128, pad=16)
        if name != "learned_ssfm":
            config.update(width=4, layers=2)
        return replace(spec, config=config)
    if name == "deeponet":
        return replace(spec, config=dict(spec.config, trunk_width=8))
    if name == "co_lstm":
        return replace(spec, config=dict(spec.config, hidden=8, block=32))
    config = dict(spec.config, layers=1)
    if spec.model == "transformer":
        config.update(width=8, heads=2, ffn=16)
    else:
        config.update(hidden=8)
    if spec.model == "seq2seq":
        config.update(block=32)
    return replace(spec, config=config)


def test_fixed_settings():
    assert COMMON.scale == pytest.approx(math.sqrt(0.007 / 6))
    assert POWERS == (0, 3, 6) and COMMON.batch_positions == 4096
    assert COMMON.learning_rates == [0.003, 0.001, 0.0003]
    assert COMMON.candidate_updates == 2000 and COMMON.max_updates == 40000
    assert COMMON.time_limit_s == 2700 and COMMON.initial_block == 16
    first = COMMON.first_stage_budget()
    assert first + COMMON.transfer_updates(first) <= 40000
    assert first + 1 + COMMON.transfer_updates(first + 1) > 40000
    assert COMMON.transfer_updates(20000) == 900 and COMMON.transfer_updates(5000) == 500
    for name in NAMES:
        spec = train.load_model_spec(name)
        models = [build_model(spec.model, c, 4) for c in spec.candidates()]
        lengths = [m.context().length for m in models]
        if spec.model == "seq2seq":
            assert lengths == [516, 524] and all(m.context().out == 512 for m in models)
        else:
            assert lengths == ([5, 13] if name.startswith("fdd") else [13, 25])
        assert all(m.config.layers == 3 and m.fdd == ("fdd" in name) for m in models)


def test_seeded_sampling_keeps_central_targets_aligned():
    seq = torch.arange(48).reshape(6, 8, 1)
    examples = train.Examples(seq, seq + 100, POWERS)
    ctx = SpanContext(1, 4, 1)
    x, y = examples.sample(ctx, 512, torch.Generator().manual_seed(7))
    assert torch.equal(x, examples.sample(ctx, 512, torch.Generator().manual_seed(7))[0])
    assert torch.equal(y, x[:, 1:-1] + 100)
    assert torch.equal((x // 8)[:, :1].expand_as(x), x // 8)
    assert x[:, 1, 0].unique().numel() > 36
    with pytest.raises(ValueError, match="divisible"):
        examples.sample(ctx, 7, torch.Generator())


def test_validation_aggregates_energy_before_averaging_logs():
    class Identity(SpanSurrogate):
        def context(self):
            return SpanContext(0, 1, 0)

        def forward(self, x):
            return x

    targets = torch.tensor([1, 3, 1, 2, 2, 2], dtype=torch.float32).view(6, 1, 1)
    errors = torch.tensor([1, 0, 2, 0, 1, 1], dtype=torch.float32).view(6, 1, 1)
    val = train.Examples(targets + errors, targets, POWERS)
    result = train.validate(Identity(None, 1), val, 4)
    assert list(result["nmse"].values()) == pytest.approx([0.1, 0.8, 0.25])
    assert result["score"] == pytest.approx(math.log10(0.1 * 0.8 * 0.25) / 3)


@pytest.mark.parametrize("name", NAMES + ADDITIONAL)
def test_selection_training_reload_and_evaluation(teachers, tmp_path, monkeypatch, name):
    root, dataset_id, channel = teachers
    loaded = []
    load_split = data.load_span_split
    out = tmp_path / "common" / name
    status = out / "run_status.json"

    def observe(dataset_id, power, split, **kwargs):
        assert json.loads(status.read_text())["status"] == "running"
        loaded.append((power, split))
        return load_split(dataset_id, power, split, **kwargs)

    monkeypatch.setattr(data, "load_span_split", observe)
    spec = small_spec(name)
    summary = train.run_training(
        spec,
        TINY,
        dataset_id,
        device="cpu",
        root=tmp_path,
        dataset_root=root,
    )
    assert loaded == [(p, split) for split in ("train", "val") for p in POWERS]
    assert json.loads(status.read_text())["status"] == "complete"
    assert summary["exception"] is None
    assert summary["updates"] == 24 and summary["stop_reason"] == "max_updates"
    assert summary["epochs"] == pytest.approx(24 * 512 / (3 * 2 * 3 * 1024))
    assert summary["possibly_unconverged"] and summary["wall_time_s"] > 0
    expected = 3 if name in ("ssfm_fno", "kno", "fno") else 6
    assert len(summary["candidates"]) == expected
    assert summary["selected"] == min(summary["candidates"], key=lambda c: c["validation"]["score"])
    assert summary["reload_check"]["matched"]
    assert summary["reload_check"]["validation"] == summary["best"]["validation"]
    assert json.loads((out / "train_summary.json").read_text())["best"] == summary["best"]
    logs = [json.loads(row) for row in (out / "train_log.jsonl").read_text().splitlines()]
    scores = [row["validation"]["score"] for row in logs if row["stage"] != "candidate"]
    assert min(scores) == summary["best"]["validation"]["score"]
    assert (out / "last.pt").is_file() and not list((out / "tmp").glob("*.pt"))
    model, info = train.load_best(out / "best.pt")
    assert info == summary["best"] and not model.training
    if name == "seq2seq_fdd":
        first, second = summary["stages"]
        assert [(s["block"], s["updates"]) for s in (first, second)] == [(4, 20), (32, 4)]
        assert second["learning_rate"] == pytest.approx(first["learning_rate"] / 10)
        assert all(row["validation_block"] == 32 for row in logs)
        assert model.context().out == 32
    if name in FIELDS or name == "co_lstm":
        train_block, val_block = (128, 1024) if name in FIELDS else (1, 32)
        assert all(row["block"] == train_block for row in logs)
        assert all(row["validation_block"] == val_block for row in logs)
        assert info["context"]["out"] == val_block

    split = load_split(dataset_id, 3.0, "val", root=root)
    check_physical_nmse(split, channel, model, info)


def check_physical_nmse(split, channel, model, info):
    # Check against physical fields using the independent F3 error accumulator.
    link = ForwardLink.build(channel, 3.0, split.n_symbols, "cpu")
    factory = surrogate_factory(model, info["scale"])
    errors = one_step_errors(factory, split, link)
    physical = sum(s["sum_sq_error"] for s in errors) / sum(s["sum_sq_signal"] for s in errors)
    assert physical == pytest.approx(info["validation"]["nmse"]["3.0"], rel=1e-6)


@pytest.mark.parametrize("existing", [None, "best.pt", "train_summary.json", "run_status.json"])
def test_training_rejects_existing_run(tmp_path, monkeypatch, existing):
    monkeypatch.setenv("NLC_OUTPUTS_ROOT", str(tmp_path))
    monkeypatch.setenv("NLC_DATASET_ROOT", str(tmp_path / "datasets"))
    run = tmp_path / "forward/common/fdd_bilstm"
    run.mkdir(parents=True)
    if existing:
        (run / existing).write_bytes(b"keep")

    with pytest.raises(FileExistsError):
        train.main(["--config", "fdd_bilstm", "--dataset", "waveform", "--device", "cpu"])
    assert {p.name: p.read_bytes() for p in run.iterdir()} == (
        {existing: b"keep"} if existing else {}
    )


@pytest.mark.parametrize("fail", [False, True])
def test_training_status_through_evaluation(teachers, tmp_path, monkeypatch, fail):
    root, dataset_id, _ = teachers
    path = tmp_path / "common/trial/run_status.json"
    cfg = replace(TINY, learning_rates=(1e-3,), candidate_updates=1, max_updates=1)
    observed = []

    def evaluate(*args, **kwargs):
        observed.append(json.loads(path.read_text()))
        if fail:
            raise RuntimeError("evaluation failed")

    monkeypatch.setattr(train.runner, "evaluate_method", evaluate)

    def run():
        train.run_training(
            small_spec("fdd_bilstm"),
            cfg,
            dataset_id,
            run="trial",
            device="cpu",
            root=tmp_path,
            dataset_root=root,
            evaluate=True,
        )

    if fail:
        with pytest.raises(RuntimeError, match="evaluation failed"):
            run()
    else:
        run()
    final = json.loads(path.read_text())
    running = {"status": "running", "run": "trial", "started": final["started"]}
    assert observed == [running] * (1 if fail else len(POWERS))
    assert final["finished"] >= final["started"]
    assert final["status"] == ("failed" if fail else "complete")
    if fail:
        assert final["error"] == "RuntimeError: evaluation failed"
        assert final["error"] in final["traceback"]


def test_cli_evaluate_after_reload_with_q_dataset(teachers, tmp_path, monkeypatch):
    root, dataset_id, _ = teachers
    qcfg = replace(
        data.load_forward_dataset_config("tiny"),
        splits={"test": data.SplitSpec(1, 4096, POWERS, store_spans=False)},
    )
    q_id = data.generate(qcfg, root=root, device="cpu", log=lambda _: None)
    spec = small_spec("seq2seq_fdd")
    model_path = tmp_path / "seq2seq.yaml"
    training_path = tmp_path / "training.yaml"
    model_path.write_text(json.dumps(asdict(spec)))
    training_path.write_text(json.dumps(asdict(TINY)))
    monkeypatch.setenv("NLC_DATASET_ROOT", str(root))
    monkeypatch.setenv("NLC_OUTPUTS_ROOT", str(tmp_path))
    train.main(
        [
            "--config",
            str(model_path),
            "--training",
            str(training_path),
            "--dataset",
            dataset_id,
            "--device",
            "cpu",
            "--track",
            "common",
            "--evaluate",
            "--q-dataset",
            q_id,
            "--no-timing",
        ]
    )
    out = tmp_path / "forward" / "common" / spec.name
    summary = json.loads((out / "train_summary.json").read_text())
    assert summary["reload_check"]["matched"]
    for power in POWERS:
        path = out / data.power_dir(power) / "metrics.json"
        metrics = json.loads(path.read_text())
        assert metrics["transmission_frames"]["dataset_id"] == q_id
        assert metrics["provenance"]["validation"] == summary["best"]["validation"]
        assert metrics["complexity"]["windows_per_span"] == 4096 // 32
        assert len(metrics["chained"]) == 3 and "dbp" in metrics["transmission"]


class Loading(Exception):
    """The examples were requested, after every check of the frame lengths."""


@pytest.fixture
def lengths(tmp_path, monkeypatch):
    """Common runs on manifests with the given test and Q frame lengths, stopped at loading."""
    tiny = data.load_forward_dataset_config("tiny")
    channel = load_channel_config(tiny.channel)

    def dataset(**symbols):
        splits = {k: data.SplitSpec(1, n, POWERS) for k, n in symbols.items()}
        cfg = replace(tiny, splits=splits)
        dataset_id = data.dataset_id_for(cfg, channel)
        manifest = {"dataset_id": dataset_id, "config": cfg.content(), "files": {}}
        (tmp_path / "datasets" / dataset_id).mkdir(parents=True, exist_ok=True)
        write_manifest(tmp_path / "datasets" / dataset_id, manifest)
        return dataset_id

    def loading(*args, **kwargs):
        raise Loading

    monkeypatch.setattr(train, "load_examples", loading)
    monkeypatch.setattr(train._Trainer, "fit", lambda self: pytest.fail("unexpected training"))

    def run(name, test, q=None, *, evaluate=True):
        train.run_training(
            small_spec(name),
            TINY,
            dataset(train=1024, val=1024, test=test),
            q_dataset_id=dataset(test=q) if q else None,
            device="cpu",
            root=tmp_path / "runs",
            dataset_root=tmp_path / "datasets",
            evaluate=evaluate,
        )

    return run


@pytest.mark.parametrize("name", ["fdd_bilstm", "bilstm", "fno"])
def test_uncountable_test_frames_stop_a_common_run_before_training(lengths, tmp_path, name):
    message = r"15360 symbols .* length 61440, .* counting rule requires a power-of-two FFT length"
    with pytest.raises(ValueError, match=message):
        lengths(name, 15360)
    out = tmp_path / "runs/common" / name
    assert json.loads((out / "run_status.json").read_text())["status"] == "failed"
    summary = json.loads((out / "train_summary.json").read_text())
    assert summary["updates"] == 0 and not summary["candidates"]
    assert "61440" in summary["exception"]


@pytest.mark.parametrize(
    "name,test,q,evaluate",
    [
        ("fdd_bilstm", 4096, None, True),
        ("fdd_bilstm", 15360, None, False),  # nothing is counted
        ("seq2seq_fdd", 4096, 15360, True),  # 480 blocks of 32
        ("fdd_bilstm", 4096, 3000, True),  # one output symbol per window
        ("fno", 4096, 3000, True),  # whole frames
    ],
)
def test_other_frame_lengths_reach_the_examples(lengths, name, test, q, evaluate):
    with pytest.raises(Loading):
        lengths(name, test, q, evaluate=evaluate)


@pytest.mark.parametrize("name", ["seq2seq_fdd", "co_lstm"])
def test_q_frames_that_the_blocks_cannot_tile_stop_before_training(lengths, name):
    with pytest.raises(ValueError, match=r"Q frames of 3000 symbols .* output block \[32\]"):
        lengths(name, 4096, 3000)


@pytest.mark.parametrize("stop", ["early_stopping", "time_limit"])
def test_stopping_before_update_cap(teachers, tmp_path, monkeypatch, stop):
    root, dataset_id, _ = teachers
    cfg = replace(
        TINY,
        learning_rates=(1e-3,),
        candidate_updates=1,
        validation_interval=2,
        patience=2,
        time_limit_s=1e-9 if stop == "time_limit" else 60,
    )

    def constant_validation(model, val, batch_positions):
        model.eval()
        return {"score": 0.0, "nmse": {str(p): 1.0 for p in val.powers}}

    monkeypatch.setattr(train, "validate", constant_validation)
    summary = train.run_training(
        small_spec("fdd_bilstm"), cfg, dataset_id, device="cpu", root=tmp_path, dataset_root=root
    )
    assert summary["stop_reason"] == stop
    assert summary["updates"] == (1 if stop == "time_limit" else 6)
    assert summary["best"]["updates"] == (1 if stop == "time_limit" else 2)
    assert summary["possibly_unconverged"] == (stop == "time_limit")


def test_reload_mismatch_prevents_test_and_records_error(teachers, tmp_path, monkeypatch):
    root, dataset_id, _ = teachers
    cfg = replace(TINY, learning_rates=(1e-3,), candidate_updates=1, max_updates=1)
    spec = small_spec("fdd_bilstm")
    load = train.load_best

    def corrupted(path, device):
        model, info = load(path, device)
        with torch.no_grad():
            model.head.bias.add_(10.0)
        return model, info

    monkeypatch.setattr(train, "load_best", corrupted)
    monkeypatch.setattr(train.runner, "evaluate_method", lambda *a, **kw: pytest.fail("test leak"))
    with pytest.raises(RuntimeError, match="reloaded best"):
        train.run_training(
            spec, cfg, dataset_id, device="cpu", root=tmp_path, dataset_root=root, evaluate=True
        )
    summary = json.loads((tmp_path / "common" / spec.name / "train_summary.json").read_text())
    assert not summary["reload_check"]["matched"]
    assert "reloaded best" in summary["exception"]


@pytest.mark.parametrize(
    "track,run",
    [("common", "run_status.json"), ("run_status.json", "ok"), ("a/run_status.json/b", "ok")],
)
def test_mirror_status_name_is_reserved(tmp_path, track, run):
    with pytest.raises(ValueError, match="run_status.json"):
        train.run_training(
            train.load_model_spec("ofdm_transformer"),
            TINY,
            "unused",
            device="cpu",
            root=tmp_path,
            track=track,
            run=run,
        )
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", ["ofdm_transformer", "param_seq2seq", "seno"])
def test_model_c_one_update_per_stage(teachers, tmp_path, name):
    root, dataset_id, channel = teachers
    spec = train.load_model_spec(name)
    transfer = name == "param_seq2seq"
    if transfer:
        spec = replace(spec, config=dict(spec.config, hidden=4, block=32))
    elif name == "seno":
        spec = replace(spec, config=dict(spec.config, width=8, ffn=16, head_width=4))
    else:
        spec = replace(spec, config=dict(spec.config, width=16, ffn=32))
    cfg = replace(
        TINY,
        learning_rates=(1e-3,),
        candidate_updates=1,
        max_updates=2 if transfer else 1,
        transfer_min_updates=1,
    )
    summary = train.run_training(
        spec,
        cfg,
        dataset_id,
        device="cpu",
        root=tmp_path,
        dataset_root=root,
        evaluate=True,
        measure_time=False,
    )
    assert len(summary["candidates"]) == (4 if name == "seno" else 2)
    assert all("validation" in candidate for candidate in summary["candidates"])
    assert summary["reload_check"]["matched"]
    model, info = train.load_best(tmp_path / "common" / name / "best.pt")
    split = data.load_span_split(dataset_id, 3.0, "val", root=root)
    check_physical_nmse(split, channel, model, info)
    assert summary["updates"] == cfg.max_updates
    if transfer:
        assert [s["block"] for s in summary["stages"]] == [4, 32]
    for p in POWERS:
        path = tmp_path / "common" / name / data.power_dir(p) / "metrics.json"
        metrics = json.loads(path.read_text())
        assert metrics["provenance"]["validation"] == summary["best"]["validation"]
        assert metrics["split"] == "test" and len(metrics["one_step"]) == 3
        assert set(metrics["transmission"]) == {"dbp", "cdc"}
