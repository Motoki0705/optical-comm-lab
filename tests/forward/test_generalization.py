"""Matched frames, frozen inference, distance handling and resumable publication."""

import csv
import hashlib
import json
from dataclasses import replace

import numpy as np
import pytest
import torch
import yaml
from matplotlib.figure import Figure
from matplotlib.text import Text

from optical_comm.data.storage import repo_root
from optical_comm.forward import data, runner, summary, train
from optical_comm.forward import generalization as gen
from optical_comm.forward.evaluate import GUARD_SYMBOLS, fixed_dbp
from optical_comm.forward.generalization_summary import _check_teachers, _figure, collect


def test_power_scale_preserves_small_signed_differences():
    rows = [
        dict(
            method=method,
            n_spans=20,
            power_dbm=0,
            training_power=True,
            dbp_delta_snr_db=-0.005,
            cdc_delta_snr_db=0.005,
        )
        for method in ("ssfm8", "param_seq2seq")
    ]
    fig = _figure(rows, distance=False)
    for ax in fig.axes:
        assert ax.get_yscale() == "symlog"
        assert ax.yaxis.get_transform().linthresh == 0.01
        assert {-0.01, 0, 0.01} <= set(ax.get_yticks())


@pytest.mark.parametrize("error", [0.0, 0.01])
def test_distance_scale_keeps_zero_visible(error):
    rows = [dict(method="ssfm8", n_spans=30, span=1, nmse=error, nmse_without_ase=0.02)]
    ax = _figure(rows, distance=True).axes[0]
    assert ax.get_yscale() == ("symlog" if error == 0 else "log")
    if error == 0:
        assert ax.yaxis.get_transform().linthresh == 0.02


@pytest.mark.parametrize("plan", gen.plans(), ids=lambda p: p.dataset_id)
def test_tracked_teachers(plan, tmp_path, monkeypatch):
    monkeypatch.setenv("NLC_DATASET_ROOT", str(tmp_path))
    directory = tmp_path / plan.dataset_id
    directory.mkdir()
    manifest = data.read_manifest(summary.DATASETS / plan.dataset_id)
    path = directory / "manifest.json"
    path.write_text(json.dumps(manifest))
    _check_teachers(plan)
    manifest["files"]["p+3.0dBm/test.h5"]["arrays"]["y"]["sha256"] = "0" * 64
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="teacher manifest arrays"):
        _check_teachers(plan)
    monkeypatch.setattr(summary, "DATASETS", tmp_path / "missing")
    with pytest.raises(FileNotFoundError, match="manifest"):
        _check_teachers(plan)


@pytest.mark.parametrize("explicit", [False, True])
def test_partial_report_requires_separate_output(tmp_path, monkeypatch, capsys, explicit):
    monkeypatch.chdir(tmp_path)
    published = tmp_path / "reports/forward/generalization"
    published.mkdir(parents=True)
    (published / "distance.svg").write_text("keep")
    args = ["--out", str(published)] if explicit else []
    with pytest.raises(SystemExit) as exc:
        gen.main(["summarize", "--methods", "cgan", *args])
    assert exc.value.code == 2 and "--out" in capsys.readouterr().err
    assert (published / "distance.svg").read_text() == "keep"


def test_preregistered_conditions():
    short, long = gen.plans()
    assert short.test.powers_dbm == (-3, 0, 1.5, 3, 4.5, 6, 7.5)
    assert long.test.powers_dbm == (3,)
    assert len(gen.METHODS) == 22
    pins = gen.checkpoint_pins()
    assert tuple(pins) == gen.METHODS and sum("sha256" in pin for pin in pins.values()) == 17
    assert set(summary.PHYSICS) - set(gen.METHODS) == {"precise"}
    assert long.channel.fiber.n_spans == 30
    assert (
        long.channel.with_overrides({"fiber": {"n_spans": 20}}).config_hash()
        == short.channel.config_hash()
    )
    assert long.dataset_id != short.dataset_id
    for plan in (short, long):
        assert set(plan.dataset.splits) == {"test"}
        assert plan.test.store_spans and (plan.test.frames, plan.test.symbols) == (4, 65536)
        assert plan.dataset.root_seed not in (20261219, 20261220)
        assert plan.dataset.shared_test_frames
        assert plan.dataset_id != data.dataset_id_for(
            replace(plan.dataset, shared_test_frames=False), plan.channel
        )
        dbp = fixed_dbp(plan.channel, 3)
        assert (dbp.xi, dbp.sps, dbp.steps_per_span) == (1, 4, 95)
    assert short.dataset.root_seed == long.dataset.root_seed


def test_published_rows_belong_to_the_listed_commits_and_weights():
    """The report names the same runs as the versioned list, without any stored record."""
    pins = gen.checkpoint_pins()
    for name in ("summary.csv", "spans.csv"):
        with (repo_root() / "reports/forward/generalization" / name).open() as stream:
            rows = list(csv.DictReader(stream))
        assert {row["method"] for row in rows} >= set(gen.METHODS) - set(summary.LINK)
        for row in rows:
            pin = pins[row["method"]]
            if pin["evaluation_git_commit"] is None:
                continue  # its new values are not published yet
            assert row["git_commit"] == pin["evaluation_git_commit"]
            assert row["checkpoint_sha256"] == pin.get("sha256", "")
            learned = "sha256" in pin
            assert row["training_git_commit"] == (pin["training_git_commit"] if learned else "")


@pytest.mark.parametrize(
    "change",
    [
        lambda v: v.update(training_git_commit="616e925"),
        lambda v: v["checkpoints"]["fno"].update(evaluation_git_commit="3314732"),
        lambda v: v["checkpoints"]["fno"].update(evaluation_git_commit=""),
        lambda v: v["checkpoints"]["fno"].update(training_git_commit=None),
        lambda v: v["checkpoints"].pop("fno"),
        lambda v: v["checkpoints"].update(linear={}),
    ],
)
def test_checkpoint_list_refuses_short_commits_and_other_methods(tmp_path, monkeypatch, change):
    file = "configs/forward/generalization_checkpoints.yaml"
    values = yaml.safe_load((repo_root() / file).read_text())
    own = values["checkpoints"]["fno"]
    own.update(training_git_commit="b" * 40, evaluation_git_commit=None)
    path = tmp_path / file
    path.parent.mkdir(parents=True)
    monkeypatch.setattr(gen, "repo_root", lambda: tmp_path)
    path.write_text(yaml.safe_dump(values))
    before, pins = values["training_git_commit"], gen.checkpoint_pins()
    assert (pins["fno"]["training_git_commit"], pins["fno"]["evaluation_git_commit"]) == (
        "b" * 40,
        None,
    )
    assert pins["bilstm"]["training_git_commit"] == before  # has none of its own
    change(values)
    path.write_text(yaml.safe_dump(values))
    with pytest.raises(ValueError, match="invalid common checkpoint list"):
        gen.checkpoint_pins()


def waiting(commit):
    """Commits of every method before its evaluation."""
    return {m: dict(training_git_commit=commit, evaluation_git_commit=None) for m in gen.METHODS}


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    monkeypatch.setenv("NLC_DATASET_ROOT", str(tmp_path / "data"))
    monkeypatch.setattr(summary, "DATASETS", tmp_path / "data")
    monkeypatch.setenv("NLC_OUTPUTS_ROOT", str(tmp_path / "out"))
    monkeypatch.setattr(runner, "_git", lambda: dict(git_commit="a" * 40, git_dirty_src=False))
    plans = []
    for plan, powers in zip(gen.plans(), [(1.5, 3), (3,)], strict=True):
        channel = plan.channel.with_overrides(
            {"ssfm": {"max_step_km": 80, "max_nonlinear_phase_deg": 100}}
        )
        cfg = replace(plan.dataset, splits={"test": data.SplitSpec(1, 4096, powers)})
        plans.append(gen.Plan(channel, cfg))
    monkeypatch.setattr(gen, "plans", lambda: plans)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(123)
        yield plans
    torch.set_num_threads(previous)


@pytest.fixture
def common(tiny, monkeypatch):
    """Exercise the real candidate selection, reload and validation paths on tiny CPU data."""
    channel = tiny[0].channel
    cfg = replace(
        train.load_training_config(),
        batch_positions=512,
        learning_rates=[0.001, 0.003],
        candidate_updates=1,
        max_updates=2,
        validation_interval=1,
        transfer_min_updates=1,
    )
    dataset = replace(
        data.load_forward_dataset_config("tiny"),
        channel=channel.name,
        splits={
            key: data.SplitSpec(1, n, cfg.powers_dbm) for key, n in (("train", 1024), ("val", 4096))
        },
    )
    wave = data.generate(dataset, channel=channel, device="cpu")
    specs = {
        "param_seq2seq": train.ModelSpec(
            "param_seq2seq", "param_seq2seq", dict(hidden=3, layers=1, block=128), pads=[2]
        ),
        "cgan": train.ModelSpec("cgan", "cgan", dict(width=4), windows=[3]),
        "direct_bilstm": train.ModelSpec(
            "direct_bilstm", "direct_bilstm", dict(layers=1, hidden=3), windows=[3]
        ),
    }
    monkeypatch.setattr(train, "load_channel_config", lambda _: channel)
    monkeypatch.setattr(train, "load_model_spec", specs.__getitem__)
    monkeypatch.setattr(train, "load_training_config", lambda: cfg)
    monkeypatch.setattr(summary, "WAVE", wave)
    pins = waiting("a" * 40)
    for name, spec in specs.items():
        train.run_training(spec, cfg, wave, device="cpu")
        payload = (runner.outputs_root() / "common" / name / "best.pt").read_bytes()
        pins[name].update(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
    monkeypatch.setattr(gen, "checkpoint_pins", lambda: pins)
    return pins


def test_first_evaluation_checks_frozen_weights(common):
    name = "param_seq2seq"
    path = runner.outputs_root() / "common" / name / "best.pt"
    payload = torch.load(path, map_location="cpu", weights_only=True)
    next(iter(payload["state_dict"].values())).add_(1)
    torch.save(payload, path)
    changed = path.read_bytes()
    assert len(changed) == common[name]["bytes"]
    methods = ["linear", name]
    with pytest.raises(ValueError, match="pinned checkpoint"):
        gen.evaluate(methods, "cpu")
    with pytest.raises(ValueError, match="pinned checkpoint"):
        collect(methods)
    # Even if the replacement was pinned, its validation must reproduce the original.
    common[name]["sha256"] = hashlib.sha256(changed).hexdigest()
    with pytest.raises(ValueError, match="validation replay mismatch"):
        gen.evaluate(methods, "cpu")
    assert not (runner.outputs_root() / gen.TRACK).exists()


def test_selection_history_required(common):
    name = "param_seq2seq"
    path = runner.outputs_root() / "common" / name / "train_summary.json"
    original = path.read_text()
    for reason in (
        "missing selection history",
        "candidate grid",
        "validation minimum",
        "reload_check validation",
    ):
        run = json.loads(original)
        if reason == "missing selection history":
            del run["candidates"]
        elif reason == "candidate grid":
            run["candidates"][0]["config"]["hidden"] += 1
        elif reason == "validation minimum":
            run["selected"] = next(c for c in run["candidates"] if c != run["selected"])
        else:
            run["reload_check"]["validation"]["nmse"]["0.0"] += 1
        path.write_text(json.dumps(run))
        with pytest.raises(ValueError, match=reason):
            gen.checkpoint(name)


def test_dirty_evaluation_refused(tiny, monkeypatch):
    monkeypatch.setattr(runner, "_git", lambda: dict(git_commit="a" * 40, git_dirty_src=True))
    with pytest.raises(ValueError, match="clean evaluation commit"):
        gen.evaluate(["linear"], "cpu")
    assert not runner.outputs_root().exists()


def _reject_record(path, methods, mutate, reason):
    original = path.read_bytes()
    record = json.loads(original)
    mutate(record)
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match=reason):
        gen.evaluate(methods, "cpu")
    with pytest.raises(ValueError, match=reason):
        collect(methods)
    assert json.loads(path.read_text()) == record
    path.write_bytes(original)


def _snapshot(directory):
    return {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in directory.rglob("*") if p.is_file()}


@pytest.mark.filterwarnings("ignore:Glyph .* missing from font")
def test_frozen_cli(tmp_path, monkeypatch, tiny, common):
    short, long = tiny
    gen.main(["generate", "--device", "cpu"])
    first, second, extended = [
        data.load_span_split(plan.dataset_id, power, "test")
        for plan, power in ((short, 1.5), (short, 3), (long, 3))
    ]
    assert np.array_equal(first.tx_bits, second.tx_bits)
    assert np.array_equal(second.y, extended.y[:, :20])
    assert first.meta["frames"] == second.meta["frames"] == extended.meta["frames"]
    assert not np.array_equal(first.x[:, 0], second.x[:, 0])
    manifest = data.read_manifest(tmp_path / "data" / long.dataset_id)
    file = manifest["files"]["p+3.0dBm/test.h5"]
    assert file["simulate_frame_check"]["tx_bits_equal"]
    assert len(file["arrays"]["y"]["sha256"]) == 64
    assert "generalization generate --device cpu" in manifest["regenerate"]
    gen.main(["generate", "--device", "cpu"])

    first.meta["frames"][0]["seed"]["entropy"] = "wrong"
    with pytest.raises(ValueError, match=r"p\+1\.5dBm/test\.h5 .*seed power 0 dBm"):
        first.frame_seeds()
    root = runner.outputs_root()
    before = _snapshot(root / "common")
    seen = set()
    run_metrics = runner.waveform_metrics

    def observe(factory, split, link, spans, record):
        method = record["method"]
        if method not in ("param_seq2seq", "cgan"):
            return run_metrics(factory, split, link, spans, record)
        power = split.meta["power_dbm"]

        def check_input(model, args):
            values = args[0][..., -1]
            assert torch.allclose(values, torch.full_like(values, 10 ** (power / 10)))
            seen.add((method, split.n_spans, power))

        with factory.model.register_forward_pre_hook(check_input):
            return run_metrics(factory, split, link, spans, record)

    monkeypatch.setattr(runner, "waveform_metrics", observe)
    methods = ["linear", "ssfm1", "param_seq2seq", "direct_bilstm", "cgan"]
    command = ["evaluate", "--device", "cpu", "--methods", *methods]
    gen.main(command)
    assert seen == {
        ("param_seq2seq", 20, 1.5),
        ("param_seq2seq", 20, 3),
        ("param_seq2seq", 30, 3),
        ("cgan", 20, 1.5),
        ("cgan", 20, 3),
    }
    path = long.path("param_seq2seq", 3)
    r = json.loads(path.read_text())
    source = r["provenance"]
    checkpoint = root / "common/param_seq2seq/best.pt"
    assert source["checkpoint"] == str(checkpoint)
    assert source["checkpoint_sha256"] == hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert source["validation_replay"] == source["best"]["validation"]
    assert source["scale"] == train.load_training_config().scale
    assert source["training_git_commit"] == "a" * 40
    assert source["git_commit"] == "a" * 40 and source["dataset_id"] == long.dataset_id
    for key in ("chained", "chained_without_ase"):
        assert [point["span"] for point in r[key]] == list(range(1, 31))
    assert r["fixed_dbp"] == fixed_dbp(long.channel, 3).to_dict()
    for rx in ("dbp", "cdc"):
        t = r["transmission"][rx]
        assert t["model"]["ber"]["bits"] == 8 * (4096 - 2 * GUARD_SYMBOLS)
        assert t["paired"]["delta_snr_db"] == t["model"]["snr_db"] - t["reference"]["snr_db"]
        assert "unpaired" in json.loads(short.path("cgan", 1.5).read_text())["transmission"][rx]
    for link in ("cgan", "direct_bilstm"):
        missing = json.loads(long.path(link, 3).read_text())
        assert missing["status"] == "unavailable" and "distance" in missing["reason"]
        assert "transmission" not in missing
    # With a single teacher step the one-step SSFM reproduces the full 30-span chain.
    exact = json.loads(long.path("ssfm1", 3).read_text())
    assert exact["chained"][-1]["nmse"] < 1e-10

    # Results are published only after the list names the commit that evaluated them.
    with pytest.raises(ValueError, match="linear: the list of checkpoints has no evaluation"):
        gen.main(["summarize", "--methods", *methods, "--out", str(tmp_path / "early")])
    assert not (tmp_path / "early").exists()
    for pin in common.values():
        pin["evaluation_git_commit"] = "a" * 40

    # Inspect the rendered text even on CI hosts without a Japanese font.
    monkeypatch.setattr(summary, "_font", lambda: "DejaVu Sans")
    labels = {}
    save = Figure.savefig

    def capture(fig, path, **kwargs):
        labels[path.stem] = {t.get_text() for t in fig.findobj(Text)}
        save(fig, path, **kwargs)

    monkeypatch.setattr(Figure, "savefig", capture)
    out = tmp_path / "report"
    gen.main(["summarize", "--methods", *methods, "--out", str(out)])
    assert {
        "20 スパンでの電力汎化",
        "送信電力の合計 [dBm]",
        "SNR 差 [dB]（方式 − 精密 SSFM）",
        "固定 DBP",
        "CDC",
        "学習電力",
        "未学習電力",
        "W CGAN（非対比較）",
    } <= labels["power"]
    assert {
        "+3 dBm での距離汎化",
        "スパン数",
        "連結 NMSE",
        "ASE あり",
        "ASE なし",
        "R 電力符号付き Seq2Seq-FDD",
    } <= labels["distance"]
    for name in ("summary.csv", "spans.csv"):
        payload = (out / name).read_bytes()
        assert b"\r" not in payload and payload.endswith(b"\n")
    rows = list(csv.DictReader((out / "summary.csv").read_text().splitlines()))
    assert len(rows) == 3 * len(methods)
    assert {row["training_power"] for row in rows} == {"True", "False"}
    assert sum(row["status"] == "unavailable" for row in rows) == 2
    assert len((out / "spans.csv").read_text().splitlines()) == 1 + 3 * (20 + 20 + 30)
    repeat = tmp_path / "repeat"
    gen.main(["summarize", "--methods", *methods, "--out", str(repeat)])
    for name in ("power", "distance"):
        assert (out / f"{name}.png").read_bytes().startswith(b"\x89PNG")
        payload = (out / f"{name}.svg").read_bytes()
        assert payload == (repeat / f"{name}.svg").read_bytes()
        assert all(line == line.rstrip() for line in payload.splitlines())
        svg = payload.decode()
        assert "<svg " in svg and "<dc:date>" not in svg

    # A crash before atomic publication can leave a directory, but no final JSON.
    path.unlink()
    saved = _snapshot(root / gen.TRACK)
    gen.main(command)
    assert json.loads(path.read_text())["chained"] == r["chained"]
    assert saved.items() <= _snapshot(root / gen.TRACK).items()
    assert _snapshot(root / "common") == before
    assert not (root / "reference").exists()
    # A different method cannot hide incompatible records behind --methods.
    _reject_record(
        path,
        ["linear"],
        lambda r: r["provenance"].update(git_commit="b" * 40),
        "evaluation commit mismatch",
    )
    _reject_record(
        path,
        ["linear"],
        lambda r: r["provenance"].update(git_dirty_src=True),
        "clean evaluation commit",
    )
    _reject_record(
        path,
        methods,
        lambda r: r["provenance"]["validation_replay"].update(score=123),
        "invalid validation replay",
    )
    for key in ("chained", "chained_without_ase"):
        _reject_record(path, methods, lambda r, k=key: r[k][14].update(nmse=0), "inconsistent NMSE")
    _reject_record(
        short.path("direct_bilstm", 3),
        methods,
        lambda r: r.update(received_nmse=0),
        "inconsistent NMSE",
    )
    original = checkpoint.read_bytes()
    checkpoint.write_bytes(original + b"changed")
    with pytest.raises(ValueError, match="pinned checkpoint"):
        gen.main(command)
    checkpoint.write_bytes(original)
    r["chained"].pop()
    path.write_text(json.dumps(r))
    with pytest.raises(ValueError, match="incomplete chained"):
        gen.main(command)
    assert json.loads(path.read_text()) == r


def test_commits_per_method(tiny, common, monkeypatch):
    """New weights of one method join the old records of another, each with its own commits."""
    name, methods = "param_seq2seq", ["linear", "param_seq2seq"]
    root = runner.outputs_root()
    gen.generate("cpu")
    gen.evaluate(methods, "cpu")
    for pin in common.values():
        pin["evaluation_git_commit"] = "a" * 40
    old, _ = collect(methods)
    assert {(r["training_git_commit"], r["git_commit"]) for r in old if r["checkpoint"]} == {
        ("a" * 40, "a" * 40)
    }

    def at(commit):
        monkeypatch.setattr(runner, "_git", lambda: dict(git_commit=commit, git_dirty_src=False))

    # Another version trains it again. The old records and weights move away.
    for track in ("common", gen.TRACK):
        (root / "superseded" / track).mkdir(parents=True)
        (root / track / name).rename(root / "superseded" / track / name)
    at("b" * 40)
    cfg = replace(train.load_training_config(), max_updates=3)
    monkeypatch.setattr(train, "load_training_config", lambda: cfg)
    train.run_training(train.load_model_spec(name), cfg, summary.WAVE, device="cpu")
    payload = (root / "common" / name / "best.pt").read_bytes()
    common[name].update(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
    with pytest.raises(ValueError, match=f"{name}: inconsistent common training record"):
        gen.checkpoint(name)  # the list still names the old training commit
    common[name].update(training_git_commit="b" * 40)

    # A third version evaluates it. The listed commits of the others admit no other version.
    at("c" * 40)
    before = _snapshot(root / gen.TRACK)
    for wrong in ([name], ["linear"], methods):
        with pytest.raises(ValueError, match="evaluation commit mismatch with the list"):
            gen.evaluate(wrong, "cpu")
    common[name].update(evaluation_git_commit=None)
    gen.evaluate([name], "cpu")
    after = _snapshot(root / gen.TRACK)
    assert before.items() < after.items()
    path = tiny[1].path(name, 3)
    at("d" * 40)  # a second version cannot continue what the third began
    path.unlink()
    with pytest.raises(ValueError, match="evaluation commit mismatch"):
        gen.evaluate([name], "cpu")
    at("c" * 40)
    gen.evaluate([name], "cpu")

    # The report may come from any later version, but only with the listed commits.
    at("d" * 40)
    with pytest.raises(ValueError, match=f"{name}: the list of checkpoints has no evaluation"):
        collect(methods)
    assert {r["git_commit"] for r in collect(["linear"])[0]} == {"a" * 40}
    common[name].update(evaluation_git_commit="b" * 40)
    with pytest.raises(ValueError, match="evaluation commit mismatch"):
        collect(methods)
    common[name].update(evaluation_git_commit="c" * 40)
    rows, _ = collect(methods)
    assert {(r["method"], r["training_git_commit"], r["git_commit"]) for r in rows} == {
        ("linear", None, "a" * 40),
        (name, "b" * 40, "c" * 40),
    }
    assert [r for r in rows if r["method"] == "linear"] == [
        r for r in old if r["method"] == "linear"
    ]

    # The old records do not fit the new weights, even with their commit.
    record = json.loads(path.read_text())
    stale = json.loads(
        (
            root / "superseded" / gen.TRACK / name / path.relative_to(root / gen.TRACK / name)
        ).read_text()
    )
    stale["provenance"]["git_commit"] = "c" * 40
    path.write_text(json.dumps(stale))
    with pytest.raises(ValueError, match="provenance mismatch"):
        collect(methods)
    path.write_text(json.dumps(record))
    common[name].update(training_git_commit="a" * 40)
    with pytest.raises(ValueError, match="inconsistent common training record"):
        collect(methods)


def test_missing_checkpoint_refused_before_physics(tiny, monkeypatch):
    pins = {**waiting("a" * 40), "param_seq2seq": gen.checkpoint_pins()["param_seq2seq"]}
    pins["param_seq2seq"]["evaluation_git_commit"] = None
    monkeypatch.setattr(gen, "checkpoint_pins", lambda: pins)
    with pytest.raises(FileNotFoundError, match="best.pt"):
        gen.main(["evaluate", "--device", "cpu", "--methods", "linear", "param_seq2seq"])
    assert not runner.outputs_root().exists()
