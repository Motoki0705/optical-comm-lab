"""Exercise paper comparison with short, isolated CPU runs at all planned powers."""

import csv
import json
import math
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from optical_comm.data.storage import default_dataset_root, repo_root
from optical_comm.forward import (
    evaluate,
    link,
    paper,
    paper_metrics,
    paper_studies,
    paper_summary,
    runner,
    train,
)
from optical_comm.forward.data import power_dir
from optical_comm.forward.single_polarization import intensity_levels
from optical_comm.simulation import pipeline

COMMIT = "1" * 40
QUEUE = "fwd78-paper-queue.json"


# Frame length, model settings and training batch of every plan. One rate and two updates suffice.
LSTM = dict(hidden=4, layers=1)
FNO = dict(width=4, layers=1, block=64, pad=8)
SENO = dict(width=4, layers=1, heads=1, ffn=8, head_width=4)
OLD = {
    "kno": (1024, FNO, 128),
    "co_lstm": (4096, LSTM, 128),
    "fdd_bilstm": (1024, LSTM, 128),
}
NEW = {
    "ssfm_fno": (1024, FNO, 512),
    "deeponet": (1024, dict(trunk_width=4, layers=1), 512),
    "seno": (1024, SENO, 512),
    "seno_p10": (1024, SENO, 512),
    "seno_d120": (1024, SENO, 512),
    "learned_ssfm": (1024, dict(block=1024), 1024),
    "seq2seq_fdd": (4200, LSTM, 600),
    "param_seq2seq": (3000, LSTM, 300),
    "fno": (1024, FNO, 128),
    "cgan": (1024, {}, 500),
    "cgan_1000km": (1024, {}, 500),
    "pino": (1024, dict(width=8, layers=1, basis=4, points=4), 64),
    "fdd_transformer": (1050, dict(width=4, ffn=4, heads=1, layers=1), 210),
    "fdd_transformer_bilstm": (1050, LSTM, 210),
    "fdd_transformer_bilstm_span1": (1050, LSTM, 210),
    "ofdm_transformer": (7680, {}, 1000),
    # Two of the six fibres of study 1, one of each format.
    "direct_bilstm": (1024, LSTM, 64),
    "direct_bilstm_pam4_d32": (1024, LSTM, 64),
}
# No test launches the frames of the test seeds of these plans.
TEST_SEEDS = {"ofdm_transformer": 905, "direct_bilstm": 901, "direct_bilstm_pam4_d32": 901}
WINDOWS = {"deeponet": [3], **dict.fromkeys(paper_studies.TRANSFORMER_PLANS, [3, 5])}


def shrink(name):
    symbols, model, batch = {**OLD, **NEW}[name]
    cfg, _ = paper.read_plan(name)
    cfg["model"]["config"].update(model)
    if name in WINDOWS:
        cfg["model"]["windows"] = WINDOWS[name]
    if name == "fdd_bilstm":
        cfg["channel"]["overrides"]["signal"]["channel_spacing_ghz"] = 1707 * 30 / 1024
    if name in TEST_SEEDS:
        cfg["dataset"]["test_root_seed"] = TEST_SEEDS[name]
    for spec in cfg["dataset"]["splits"].values():
        spec.update(symbols=symbols, frames=1)
    cfg["training"]["overrides"].update(
        batch_positions=batch,
        learning_rates=[0.001, 0.003] if name in OLD else [0.001],
        max_updates=2,
        candidate_updates=1,
        validation_interval=1,
    )
    if name == "pino":
        cfg["training"]["overrides"]["transfer_fraction"] = 1.0
    if name == "ofdm_transformer":  # its width is fixed, so validate once
        cfg["training"]["overrides"]["validation_interval"] = 2
    return cfg


def loosen(patch):
    """Limits that short frames with one or two teacher steps per span can meet."""
    patch.setattr(evaluate, "GUARD_SYMBOLS", 128)
    patch.setattr(paper_metrics, "CODED_TEST_DBM", (1.5, 3.5))
    patch.setattr(paper_metrics, "FNO_TEST_DBM", (-5.0, 0.0, 1.0))
    patch.setattr(paper_studies, "TRANSFORMER_WINDOWS", (3, 5))
    patch.setattr(paper_studies, "IMDD_TEST_SEED", TEST_SEEDS["direct_bilstm"])
    patch.setattr(paper_metrics, "OFDM_DBP_SPANS", (1, 2))
    check = paper_studies._relaunched_test
    patch.setattr(
        paper_studies,
        "_relaunched_test",
        lambda p, power, seed: check(p, power, TEST_SEEDS.get(p.model.name, seed)),
    )
    for number, study in list(paper.STUDIES.items()):
        if study.step_rule:
            # Uncorrelated fields of equal power have NMSE 2.
            limits = dict(max_nmse=2.1, max_snr_db=study.step_rule.max_snr_db and 40.0)
            if study.ofdm:
                ends = [paper_metrics.ofdm_test(n, ase=False) for n in (256, 2048)]
                limits.update(n_symbols=7680, channels=ends)
            rule = replace(study.step_rule, **limits)
            patch.setitem(paper.STUDIES, number, replace(study, step_rule=rule))


# These plans are also evaluated with a link that diverges, at this power of their test file.
DIVERGED = {
    "ssfm_fno": 0,
    "deeponet": 0,
    "seno": 5,
    "fno": 0,
    "param_seq2seq": 3.5,
    "ofdm_transformer": 4,
    "direct_bilstm": 5,
}


def broken_link(test):
    """The precise SSFM, except for infinity after one span of some conditions."""
    km, dbm, spans = test.channel.fiber.span_length_km, test.launch_power_dbm, test.n_spans
    at = {30: 12, 15: 3, 10: 3, 5: 1, 2: 1, 1: 0}[spans]
    lost = {15: dbm == 1, 5: dbm == 10, 1: km == 120}.get(spans, True)
    if spans == 2:  # study 5, at one of its eight conditions
        lost = test.channel.ofdm.fft_size == 2048 and test.channel.amplifier.ase
    if intensity_levels(test.channel):
        lost = True

    def span(x, k):
        y = test.reference_span(x, k)
        return y * math.inf if lost and k == at else y

    return span


def shorten(root, patch):
    """Allow a few teacher steps per span, set in the returned mapping, on one thread."""
    cap = {}

    def grid(span, power_w, max_phase_rad, max_step):
        n = round(cap["m"] / max_step)
        return np.full(n, span.length / n)

    equalize, read_plan = evaluate.dbp_equalize, paper.read_plan

    def one_step(rx, tx, channel, config, device):
        return equalize(rx, tx, channel, replace(config, steps_per_span=1), device)

    def windowed(path):
        cfg, source = read_plan(path)
        if cfg["study"] == 8:  # a baseline is compared with the settings of its base
            cfg["model"]["windows"] = WINDOWS["fdd_transformer"]
        return cfg, source

    patch.setenv("NLC_OUTPUTS_ROOT", str(root / "outputs"))
    patch.setenv("NLC_DATASET_ROOT", str(root / "datasets"))
    patch.setattr(runner, "_git", lambda: dict(git_commit=COMMIT, git_dirty_src=False))
    patch.setattr(link, "nonlinear_phase_steps", grid)
    patch.setattr(pipeline, "nonlinear_phase_steps", grid)
    patch.setattr(evaluate, "dbp_equalize", one_step)
    patch.setattr(paper, "read_plan", windowed)
    return cap


def short_plan(root, name, cap):
    """A plan from its shortened file, with its coarse teacher steps."""
    path = root / f"{name}.yaml"
    path.write_text(yaml.safe_dump(shrink(name)))
    plan = paper.load_plan(path)
    # One teacher step per span, or two where the model itself takes one.
    cap["m"] = 1000 * plan.channel.ssfm.max_step_km * (1 + (plan.study in (11, 12)))
    return plan


def train_all(root, names, patch):
    """Teachers, training and evaluation of short frames, with the real checks of a run."""
    plans, cap = {}, shorten(root, patch)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for name in names:
            plan = short_plan(root, name, cap)
            if name == "param_seq2seq":  # its second stage takes at least 500 updates
                plan = replace(plan, training=replace(plan.training, transfer_min_updates=1))
            plans[name] = plan
            paper.generate(plan, "cpu")
            train.run_training(
                plan.model,
                plan.training,
                plan.dataset_id,
                device="cpu",
                track="paper",
                paper=plan,
                evaluate=True,
                measure_time=False,
            )
            if name in DIVERGED:
                patch.setenv("NLC_OUTPUTS_ROOT", str(root / "broken"))
                options = dict(device="cpu", measure_time=False)
                if plan.study in (7, 12):
                    options["count"] = {}
                paper.STUDIES[plan.study].evaluate(
                    plan, name, broken_link, DIVERGED[name], **options
                )
                patch.setenv("NLC_OUTPUTS_ROOT", str(root / "outputs"))
    finally:
        torch.set_num_threads(threads)
    return plans


@pytest.fixture(scope="module")
def unrun():
    """The committed plans, for the studies that a test leaves out."""
    return {n: paper.load_plan(n) for s in paper_summary.STUDIES.values() for n in s.plans}


@pytest.fixture(scope="module")
def runs(tmp_path_factory, unrun):
    root = tmp_path_factory.mktemp("paper")
    with pytest.MonkeyPatch.context() as patch:
        plans = train_all(root, OLD, patch)
    return unrun | plans, root / "outputs/forward/paper"


@pytest.fixture(scope="module")
def new_runs(tmp_path_factory, unrun):
    root = tmp_path_factory.mktemp("paper-new")
    with pytest.MonkeyPatch.context() as patch:
        loosen(patch)
        plans = train_all(root, NEW, patch)
    return unrun | plans, root / "outputs/forward/paper"


def row(plan, action, status="complete", minute=0, **changes):
    """One row of a queue record. Rows are ordered by their start, not by their file."""
    return (
        dict(
            study=plan.study,
            name=plan.model.name,
            action=action,
            status=status,
            exit_code={"running": None, "complete": 0, "skipped_complete": 0}.get(status, 1),
            git_commit=COMMIT,
            started=f"2026-12-25T{minute // 60:02}:{minute % 60:02}:00Z",
            dataset_dir=str(default_dataset_root() / plan.dataset_id),
            run_dir=str(runner.outputs_root() / "paper" / plan.model.name),
        )
        | changes
    )


def write_queue(rows, name=QUEUE):
    path = runner.outputs_root().parent / "logs" / name
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(rows))


def published(plans, root, names, tmp_path, monkeypatch):
    """Copies of finished runs, their queue rows and their tracked manifests."""
    monkeypatch.setattr(paper, "load_plan", plans.__getitem__)
    monkeypatch.setenv("NLC_OUTPUTS_ROOT", str(tmp_path / "outputs"))
    datasets = root.parents[2] / "datasets"
    monkeypatch.setenv("NLC_DATASET_ROOT", str(datasets))
    tracked = tmp_path / "tracked"
    monkeypatch.setattr(paper_summary.summary, "DATASETS", tracked)
    out = runner.outputs_root() / "paper"
    for name in names:
        dataset = plans[name].dataset_id
        (tracked / dataset).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(datasets / dataset / "manifest.json", tracked / dataset / "manifest.json")
        # Deliberately leave behind all checkpoints.
        shutil.copytree(root / name, out / name, ignore=shutil.ignore_patterns("*.pt"))
    write_queue([row(plans[n], action) for n in names for action in ("generate", "train")])
    return out


@pytest.fixture
def records(runs, tmp_path, monkeypatch):
    return published(*runs, OLD, tmp_path, monkeypatch)


@pytest.fixture
def new_records(new_runs, tmp_path, monkeypatch):
    loosen(monkeypatch)
    return lambda *names: published(*new_runs, names or NEW, tmp_path, monkeypatch)


def read(path: Path):
    return json.loads(path.read_text())


@pytest.mark.filterwarnings("ignore:Glyph .*:UserWarning")
def test_comparison(records, tmp_path, monkeypatch):
    monkeypatch.setattr(paper_summary.summary, "_font", lambda: "DejaVu Sans")
    out = tmp_path / "report"
    before = {p: p.read_bytes() for p in records.rglob("*") if p.is_file()}
    paper_summary.main(["--out", str(out)])
    assert before == {p: p.read_bytes() for p in records.rglob("*") if p.is_file()}
    assert (out / "comparison.svg").is_file()
    report = (out / "README.md").read_text()
    assert "部分再現" in report and "CDC後のSNR差" in report
    assert b"\r" not in (out / "summary.csv").read_bytes()
    with (out / "summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    # Readers by position: the columns of the first report, then the two that came later.
    assert list(rows[0])[-10:] == (
        ["status", "run_id", "dataset_id", "git_commit", "updates", "stop_reason"]
        + ["possibly_unconverged", "run_reason", "series", "ratio"]
    )
    with (repo_root() / "docs/forward/reported_values.csv").open() as stream:
        for ref in csv.DictReader(stream):
            assert any(ref.items() <= row.items() for row in rows)
    data = {r["point"]: r for r in rows if r["measured"]}
    assert len(data) == 17
    for r in data.values():
        assert r["git_commit"] == COMMIT and r["status"] == "完了"
        assert r["reason"] and r["dataset_id"] == paper.load_plan(r["run_id"]).dataset_id
    for p in (-3, 0, 3, 6):
        rec = read(records / "kno" / power_dir(p) / "metrics.json")
        row = data[f"{p} dBm"]
        assert float(row["measured"]) == rec["chained"][19]["nmse"]
        assert row["judgment"] == "参考" and row["value"] == "0.0035"
        assert float(data["全20段"]["measured"]) == rec["complexity"]["total"]
        assert int(data["共有モデル"]["measured"]) == rec["complexity"]["window"]["params"]
    rec = read(records / "co_lstm" / power_dir(0) / "metrics.json")
    for cdc, quiet in zip(rec["transmission"]["cdc"], rec["chained_without_ase"], strict=True):
        km = int(cdc["distance_km"])
        for pol, v in cdc["polarizations"].items():
            row = data[f"{km} km {pol}"]
            assert float(row["measured"]) == v["delta_snr_db"]
            assert row["numeric_range"] == ("範囲内" if abs(v["delta_snr_db"]) < 0.5 else "範囲外")
        row = data[f"{km} km ASEなし"]
        assert row["figure_table"] == "図4" and row["value"] == ""
        assert float(row["measured"]) == quiet["nmse"]
    for mw, reported in zip(
        (0.1, 0.25, 0.5, 1, 2), (0.000132, 0.000292, 0.000421, 0.00143, 0.00699), strict=True
    ):
        row = data[f"{mw} mW/ch"]
        assert row["judgment"] == "参考" and float(row["value"]) == reported
        assert row["condition"].endswith(row["point"])
        rec = read(records / "fdd_bilstm" / power_dir(10 * math.log10(mw)) / "metrics.json")
        assert float(row["measured"]) == rec["chained_without_ase"][0]["nmse"]
    for row in rows:
        if row["run_id"] in OLD and row["metric"] in (
            "nMSE",
            "MSE",
            "FNO MSE",
            "KNO時間",
            "C-SSFM時間",
        ):
            assert not row["measured"] and row["judgment"] == "比較不可"


@pytest.mark.parametrize(
    ("run", "file", "keys", "bad"),
    [
        ("kno", "config.json", ("channel_hash",), "other"),
        ("kno", "train_summary.json", ("reload_check", "matched"), False),
        ("kno", "train_summary.json", ("reload_check", "validation", "score"), 45),
        ("kno", "train_summary.json", ("selected", "learning_rate"), 0.05),
        ("kno", "train_summary.json", ("git_dirty_src",), True),
        ("kno", "train_summary.json", ("git_commit",), ""),
        ("kno", "metrics.json", ("provenance", "git_commit"), "2" * 40),
        ("kno", "metrics.json", ("provenance", "git_dirty_src"), True),
        ("kno", "metrics.json", ("provenance", "checkpoint"), "last.pt"),
        ("kno", "metrics.json", ("dataset_id",), "other"),
        ("kno", "metrics.json", ("n_frames",), 81),
        ("kno", "metrics.json", ("transmission_frames", "dataset_id"), "wrong"),
        ("co_lstm", "train_summary.json", ("evaluation_status",), "other"),
        ("kno", "metrics.json", ("chained", -1, "nmse"), -1),
        (
            "co_lstm",
            "metrics.json",
            ("transmission", "cdc", 0, "polarizations", "X", "delta_snr_db"),
            7,
        ),
        ("fdd_bilstm", "metrics.json", ("power_mw_per_channel",), 5),
        ("fdd_bilstm", "metrics.json", ("ase",), True),
    ],
)
def test_reject_entire_run(records, run, file, keys, bad):
    path = records / run
    if file == "metrics.json":
        path /= power_dir(0)
    blob = target = read(path / file)
    for key in keys[:-1]:
        target = target[key]
    target[keys[-1]] = bad
    (path / file).write_text(json.dumps(blob))
    rows = paper_summary.collect(records)
    group = [r for r in rows if r["run_id"] == run]
    assert group and all(
        r["status"] == "除外" and r["run_reason"] and not r["measured"] for r in group
    )
    assert any(r["status"] == "完了" for r in rows)


def test_no_partial_results(records):
    shutil.rmtree(records / "fdd_bilstm")
    status = records / "co_lstm/run_status.json"
    status.write_text(json.dumps(dict(read(status), status="running")))
    (records / "kno" / power_dir(6) / "metrics.json").unlink()
    write_queue([row(paper.load_plan(n), "train") for n in ("kno", "co_lstm")])
    group = {r["run_id"]: r for r in paper_summary.collect(records) if r["run_id"]}
    assert not any(r["measured"] for r in paper_summary.collect(records))
    assert {
        n: (group[n]["status"], group[n]["run_reason"]) for n in ("kno", "co_lstm", "fdd_bilstm")
    } == {
        "kno": ("未完了", "記録欠落 metrics.json"),
        "co_lstm": ("未完了", "run_status=running"),
        "fdd_bilstm": ("未実施", "run・キュー記録なし"),
    }


def state(records, name="kno"):
    """Status, reason and whether numbers are shown, the same in every row of one plan."""
    rows = [r for r in paper_summary.collect(records) if r["run_id"] == name]
    ((status, reason),) = {(r["status"], r["run_reason"]) for r in rows}
    assert (status == "完了") == any(r["measured"] is not None for r in rows)
    return status, reason


# The rows of one plan as (action, status), oldest first, with the resulting state.
QUEUES = {
    "skipped rows confirm a completed training": (
        ["generate complete", "train complete", "generate skipped_complete"]
        + ["train skipped_complete"],
        ("完了", ""),
    ),
    "a later attempt that completed": (
        ["generate complete", "train failed", "generate skipped_complete", "train complete"],
        ("完了", ""),
    ),
    "nothing but a skipped row": (
        ["generate skipped_complete", "train skipped_complete"],
        ("未完了", "キュー train=skipped_complete、complete の記録なし"),
    ),
    "a later failure": (
        ["generate complete", "train complete", "train failed"],
        ("未完了", "キュー train=failed"),
    ),
    "a repeated job in its first stage": (
        ["generate complete", "train complete", "generate running"],
        ("未完了", "キュー generate=running"),
    ),
    **{
        status: (["generate complete", f"train {status}"], ("未完了", f"キュー train={status}"))
        for status in (
            "running",
            "lost",
            "cancelled",
            "time_limit",
            "incomplete",
            "existing_incomplete",
            "checkout_changed",
            "gpu_lock_wait_timeout",
        )
    },
    "no row at all": ([], ("完了", "キュー記録なし")),
}


@pytest.mark.parametrize(("rows", "expected"), QUEUES.values(), ids=QUEUES)
def test_queue_states(records, rows, expected):
    plan = paper.load_plan("kno")
    rows = [row(plan, *r.split(), minute=i) for i, r in enumerate(rows)]
    # The newest row decides, whichever file and position it has.
    write_queue(rows[1::2][::-1])
    write_queue(rows[::2], "fwd78-paper-a.json")
    assert state(records) == expected


@pytest.mark.filterwarnings("ignore:Glyph .*:UserWarning")
def test_the_documented_commands_reach_the_summary(unrun, tmp_path, monkeypatch):
    """``generate`` and ``train`` as in docs/forward/paper.md, which write no queue record."""
    cap = shorten(tmp_path, monkeypatch)
    plan = short_plan(tmp_path, "kno", cap)
    for action in ("generate", "train"):
        paper.main(["--plan", str(tmp_path / "kno.yaml"), action, "--device", "cpu"])
    monkeypatch.setattr(paper, "load_plan", (unrun | {"kno": plan}).__getitem__)
    monkeypatch.setattr(paper_summary.summary, "_font", lambda: "DejaVu Sans")
    tracked = tmp_path / "tracked"
    monkeypatch.setattr(paper_summary.summary, "DATASETS", tracked)
    root = runner.outputs_root() / "paper"
    assert state(root) == ("未完了", f"追跡する manifest.json なし（datasets/{plan.dataset_id}/）")
    (tracked / plan.dataset_id).mkdir(parents=True)
    manifest = Path(plan.dataset_id) / "manifest.json"
    shutil.copyfile(default_dataset_root() / manifest, tracked / manifest)
    paper_summary.main(["--out", str(tmp_path / "report")])
    with (tmp_path / "report/summary.csv").open() as stream:
        rows = {r["point"]: r for r in csv.DictReader(stream) if r["run_id"] == "kno"}
    assert {(r["status"], r["run_reason"]) for r in rows.values()} == {("完了", "キュー記録なし")}
    assert float(rows["6 dBm"]["measured"]) == metrics(root, "kno", 6)["chained"][19]["nmse"]
    assert "| 完了（キュー記録なし）" in (tmp_path / "report/README.md").read_text()
    # Every other check still applies to a direct run.
    altered(root, "kno", None, assign("git_dirty_src", value=True))
    assert state(root) == ("除外", "記録不整合 training git")
    (root / "kno/run_status.json").write_text(
        json.dumps(dict(run="kno", track="paper", status="failed"))
    )
    assert state(root) == ("未完了", "run_status=failed")


@pytest.mark.parametrize("text", ["[{", "{}x", '[{"study": 13}]', "[1]"])
def test_damaged_queue_file(records, text):
    """Only a plan without a completed training in another file becomes uncertain."""
    logs = runner.outputs_root().parent / "logs"
    write_queue([row(paper.load_plan(n), "train") for n in ("kno", "co_lstm")])
    (logs / "fwd78-paper-gpu9.json").write_text(text)
    assert state(records, "kno") == state(records, "co_lstm") == ("完了", "")
    named = ("未完了", "読めないキュー記録 fwd78-paper-gpu9.json")
    assert state(records, "fdd_bilstm") == state(records, "deeponet") == named


def test_a_running_plan_does_not_disturb_the_others(records):
    before = [r for r in paper_summary.collect(records) if r["study_id"] != "15"]
    plan = paper.load_plan("seno_p10")
    write_queue([row(plan, "generate"), row(plan, "train", "running", 1)], "fwd78-paper-f20.json")
    (records / "seno_p10").mkdir()
    (records / "seno_p10/run_status.json").write_text("{")
    rows = paper_summary.collect(records)
    assert [r for r in rows if r["study_id"] != "15"] == before
    (penalty,) = {(r["status"], r["run_reason"]) for r in rows if "seno_p10" in r["run_id"]}
    assert penalty == ("未実施", "seno: run・キュー記録なし、seno_p10: キュー train=running")


def test_queue_before_the_run_exists(records):
    plan = paper.load_plan("kno")
    shutil.rmtree(records / "kno")
    write_queue([row(plan, "generate", "step_check_failed")], "fwd78-paper-gpu4.json")
    write_queue([])
    assert state(records) == ("未完了", "キュー generate=step_check_failed、run未作成")


@pytest.mark.parametrize(
    "bad",
    [
        dict(git_commit="b" * 40),
        dict(run_dir="/another/kno"),
        dict(dataset_dir="/another/data"),
        dict(exit_code=5),
        dict(started=None),
    ],
    ids=lambda bad: next(iter(bad)),
)
def test_queue_row_of_another_run(records, bad):
    write_queue([row(paper.load_plan("kno"), "train", **bad)])
    status, reason = state(records)
    assert status == "除外" and reason.startswith("記録不整合")


def test_skipped_row_of_a_later_commit(records):
    """The skipping job ran from a newer base. The commit of the training row counts."""
    plan = paper.load_plan("kno")
    later = row(plan, "train", "skipped_complete", 1, git_commit="b" * 40)
    write_queue([row(plan, "train"), later])
    assert state(records) == ("完了", "")


def test_relations():
    assert paper_summary._range("<", 0.5, 0.5) == "範囲外"
    assert paper_summary._range("<", 0.49, 0.5) == "範囲内"
    assert paper_summary._range("=", 0.5, 0.5) == "範囲内"
    assert paper_summary._range("=", 0.499999, 0.5) == "範囲外"
    assert paper_summary._range("≈", 0.49, 0.5) == "許容幅不明"
    assert paper_summary._range("≤", 0.5, 0.5) == "範囲内"
    assert paper_summary._range("≤", 0.51, 0.5) == "範囲外"
    assert paper_summary._range(">", 95, 95) == "範囲外"


def assert_rejected(records, run, reason):
    rows = [r for r in paper_summary.collect(records) if r["run_id"] == run]
    assert rows and all(
        r["status"] == "除外" and reason in r["run_reason"] and r["measured"] is None for r in rows
    )


@pytest.mark.parametrize("stage", ["candidate", "main"])
@pytest.mark.parametrize(
    ("bad", "reason"),
    [
        ("wrong power", "validation powers"),
        (-1, "validation NMSE"),
        (float("inf"), "validation NMSE"),
        (float("nan"), "validation NMSE"),
        (1e-6, "validation score"),
    ],
)
def test_recompute_every_validation(records, stage, bad, reason):
    path = records / "co_lstm"
    summary = read(path / "train_summary.json")
    log = path / "train_log.jsonl"
    events = [json.loads(line) for line in log.read_text().splitlines()]
    if stage == "candidate":
        # Change both copies of a non-winning candidate so log equality alone passes.
        i = next(i for i, c in enumerate(summary["candidates"]) if c != summary["selected"])
        summary["candidates"][i]["validation"] = events[i]["validation"]
    else:
        i = len(summary["candidates"])  # Intermediate validation, before the last step.
    ratios = events[i]["validation"]["nmse"]
    if bad == "wrong power":
        ratios["3.0"] = ratios.pop("0.0")
    else:
        ratios["0.0"] = bad
    (path / "train_summary.json").write_text(json.dumps(summary))
    log.write_text("".join(json.dumps(event) + "\n" for event in events))
    assert_rejected(records, "co_lstm", reason)


def retrained(root, name, change):
    """Change the stages of a training record, and make its log, its best and the metrics fit."""
    path = root / name
    s, log = read(path / "train_summary.json"), path / "train_log.jsonl"
    events = [json.loads(line) for line in log.read_text().splitlines()]
    n = len(s["candidates"])
    candidates, main = events[:n], events[n:]
    change(s, candidates, main)
    for stage in s["stages"]:
        last = [e for e in main if e["stage"] == stage["stage"]][-1]
        stage["validation"] = last["validation"]
        last.update(stage)
    winner = min(main, key=lambda e: e["validation"]["score"])
    s["best"].update(
        {k: winner[k] for k in ("stage", "learning_rate", "validation")},
        updates=winner["main_updates"],
    )
    s["reload_check"]["validation"] = winner["validation"]
    stops = [stage["stop_reason"] for stage in s["stages"]]
    s.update(
        updates=main[-1]["main_updates"],
        stop_reason="time_limit" if "time_limit" in stops else stops[0],
        possibly_unconverged=stops[0] != "early_stopping" or stops[-1] == "time_limit",
    )
    (path / "train_summary.json").write_text(json.dumps(s))
    log.write_text("".join(json.dumps(event) + "\n" for event in candidates + main))
    for file in path.glob("*/metrics.json"):
        record = read(file)
        record["provenance"].update(s["best"])
        file.write_text(json.dumps(record))


def ends(updates, reason, seconds=1.0):
    """The main stage ends after some updates, for this reason and after this time."""

    def change(s, _, main):
        del main[updates:]
        s["stages"][0].update(updates=updates, stop_reason=reason, wall_time_s=seconds)
        s["main_wall_time_s"] = seconds + 0.01

    return change


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (ends(2, "max_updates"), ""),
        (ends(1, "max_updates"), "main stop_reason"),
        (ends(1, "early_stopping"), "main stop_reason"),
        (ends(2, "early_stopping"), "main stop_reason"),
        # The time limit of the plan is 2700 s, and nothing else may pass it.
        (ends(1, "time_limit", 2700.4), ""),
        (ends(2, "time_limit", 2700.4), ""),
        (ends(1, "time_limit", 2690), "main stop_reason"),
        (ends(2, "max_updates", 2700.4), "main stop_reason"),
        (lambda s, *_: s["stages"][0].update(budget=3), "main budget"),
    ],
)
def test_why_a_stage_ended(records, change, reason):
    retrained(records, "kno", change)
    if reason:
        assert_rejected(records, "kno", reason)
    else:
        rows = [r for r in paper_summary.collect(records) if r["run_id"] == "kno"]
        assert {(r["status"], r["possibly_unconverged"]) for r in rows} == {("完了", True)}


@pytest.mark.parametrize("patience", [1, 2])
def test_early_stopping_needs_its_stale_validations(runs, records, monkeypatch, patience):
    """Two updates and two validations, the second without a new best."""
    plan = paper.load_plan("kno")
    changed = replace(plan, training=replace(plan.training, patience=patience))
    monkeypatch.setattr(paper, "load_plan", (runs[0] | {"kno": changed}).__getitem__)

    def change(s, _, main):
        ends(2, "early_stopping")(s, _, main)
        s["training"]["patience"] = patience
        main[1]["validation"] = main[0]["validation"]

    retrained(records, "kno", change)
    (records / "kno/config.json").write_text(json.dumps(changed.resolved()))
    if patience == 1:
        rows = [r for r in paper_summary.collect(records) if r["run_id"] == "kno"]
        assert {(r["status"], r["possibly_unconverged"]) for r in rows} == {("完了", False)}
    else:
        assert_rejected(records, "kno", "main stop_reason")


def test_candidate_budget(records):
    def change(s, candidates, _):
        for candidate in (*s["candidates"], s["selected"], *candidates):
            candidate["budget"] = 7

    retrained(records, "kno", change)
    assert_rejected(records, "kno", "candidate budget")


def one_stage(seconds):
    """Seq2Seq with the updates of both stages in the first."""

    def change(s, _, main):
        first, second = s["stages"]
        s["stages"] = [first | dict(updates=2, budget=2, wall_time_s=seconds)]
        main[1].update(s["stages"][0], validation=second["validation"])
        s["main_wall_time_s"] = seconds + 0.01

    return change


def without_transfer(seconds):
    def change(s, _, main):
        del main[1:], s["stages"][1:]
        s["stages"][0].update(wall_time_s=seconds, stop_reason="time_limit")
        s["main_wall_time_s"] = seconds + 0.01

    return change


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (one_stage(1.0), "training stages"),
        (one_stage(2700.1), "main budget"),
        # Half of the time belongs to the first stage here. The second one gets what is left.
        (without_transfer(1351), "training stages"),
        (without_transfer(2701), ""),
        (lambda s, *_: s["stages"][1].update(budget=2), "transfer budget"),
    ],
)
def test_the_two_stages_of_seq2seq(new_records, change, reason):
    root = new_records("seq2seq_fdd")
    retrained(root, "seq2seq_fdd", change)
    if reason:
        assert_rejected(root, "seq2seq_fdd", reason)
    else:
        rows = [r for r in paper_summary.collect(root) if r["run_id"] == "seq2seq_fdd"]
        assert {(r["status"], r["stop_reason"]) for r in rows} == {("完了", "time_limit")}


@pytest.mark.parametrize(("span", "stage"), [(1, "main"), (3, "transfer")])
@pytest.mark.parametrize(
    ("bad", "reason"), [(dict(budget=5), "budget"), (dict(stop_reason="time_limit"), "stop_reason")]
)
def test_budget_of_every_span_network(new_records, span, stage, bad, reason):
    root = new_records("pino")
    log = root / f"pino/span{span}/train_log.jsonl"
    events = [json.loads(line) for line in log.read_text().splitlines()]
    events[-1].update(bad)
    log.write_text("".join(json.dumps(event) + "\n" for event in events))

    def change(record):
        record["spans"][span - 1]["stages"][0].update(bad)
        if "stop_reason" in bad:
            record["stop_reason"] = "time_limit"

    altered(root, "pino", None, change)
    assert_rejected(root, "pino", f"{stage} {reason}")


def test_the_real_budgets_of_the_plans(unrun):
    """docs/forward/paper.md: 38,277 updates and a transfer of 4.5 % in study 10."""
    record = dict(stages=[dict(updates=38_277)])
    (main, transfer) = paper_summary._stages(record, unrun["seq2seq_fdd"])
    assert (main.budget, transfer.budget, transfer.deadline_s) == (38_277, 1_722, 2700)
    assert main.deadline_s == pytest.approx(2700 * 38_277 / 40_000)
    for name, budget in (("ofdm_transformer", 768_000), ("pino", 60_000), ("cgan_1000km", 160_000)):
        assert [p.budget for p in paper_summary._stages(record, unrun[name])] == [budget]


@pytest.mark.parametrize("source", ["quiet", "other power", "both series"])
def test_kno_reference_energy(records, source):
    root = records / "kno"
    path = root / power_dir(6) / "metrics.json"
    rec = read(path)
    if source == "quiet":
        rec["chained"][-1] = rec["chained_without_ase"][-1]
    else:
        other = read(root / power_dir(3) / "metrics.json")
        rec["chained"][-1] = other["chained"][-1]
        if source == "both series":
            rec["one_step"][-1] = other["one_step"][-1]
    path.write_text(json.dumps(rec))
    assert_rejected(records, "kno", "study 13 reference energy of chained span 20")


@pytest.mark.parametrize("run", ["fdd_bilstm", "co_lstm"])
def test_quiet_reference_energy(records, run):
    path = records / run / power_dir(0) / "metrics.json"
    rec = read(path)
    if run == "fdd_bilstm":
        other = read(records / run / power_dir(-10) / "metrics.json")
        rec["chained_without_ase"] = other["chained_without_ase"]
    else:
        # Preserve the ratio at both distances while changing its denominator.
        for row in rec["chained_without_ase"]:
            row["sum_sq_signal"] *= 2
            row["sum_sq_error"] *= 2
    path.write_text(json.dumps(rec))
    assert_rejected(records, run, "reference energy of chained_without_ase")


@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_manifest_hashes(records, split):
    path = paper_summary.summary.DATASETS / paper.load_plan("kno").dataset_id / "manifest.json"
    manifest = read(path)
    manifest["files"][f"{power_dir(6)}/{split}.h5"]["arrays"]["tx_bits"]["sha256"] = "0" * 64
    path.write_text(json.dumps(manifest))
    assert_rejected(records, "kno", "teacher manifest arrays")


def test_missing_tracked_manifest(records):
    path = paper_summary.summary.DATASETS / paper.load_plan("co_lstm").dataset_id / "manifest.json"
    path.unlink()
    rows = [r for r in paper_summary.collect(records) if r["run_id"] == "co_lstm"]
    assert all(
        r["status"] == "未完了" and "manifest.json" in r["run_reason"] and r["measured"] is None
        for r in rows
    )


def test_every_study_has_what_the_report_needs():
    """A new study is one entry, one measure and the rules of its ledger rows."""
    assert {n: paper_summary.STUDIES[n].plans for n in (3, 9, 13)} == {
        3: ("fdd_bilstm",),
        9: ("co_lstm",),
        13: ("kno",),
    }
    series = {}
    extra = {key: (rule,) for key, (_, rule) in paper_summary.EXTRA.items()}
    for key, rules in [*paper_summary.RULES.items(), *extra.items()]:
        for rule in rules:
            assert rule.caveat and set(rule.plans) <= set(paper_summary.STUDIES[key[0]].plans)
            series.setdefault(key[0], set()).add(rule.series)
    assert paper_summary.WRITTEN.keys() == paper_summary.STUDIES.keys()
    for number, study in paper_summary.STUDIES.items():
        assert study.caveat and study.main and set(study.main) <= series[number]


def metrics(root, name, power=0.0):
    return read(root / name / power_dir(power) / "metrics.json")


# The record of each study: stored power of the test file and the numbers at some points.
def recorded(root):
    yield (
        "ssfm_fno",
        (r := metrics(root, "ssfm_fno")),
        {
            f"{p['distance_km']:g} km{suffix}": p["abs_delta_snr_db"]
            for suffix, source in (("", r), (" 粗1段のみ", r["coarse_ssfm"]))
            for p in source["transmission"]["cdc"]
        },
    )
    r = metrics(root, "learned_ssfm")
    yield (
        "learned_ssfm",
        r,
        {
            "800 km": r["transmission"]["cdc"][0]["abs_delta_snr_db"],
            "800 km 粗1段のみ": r["coarse_ssfm"]["transmission"]["cdc"][0]["abs_delta_snr_db"],
        },
    )
    r = metrics(root, "deeponet")
    (cdc,) = r["transmission"]["cdc"]
    yield (
        "deeponet",
        r,
        {
            "0 dBm": r["chained"][9]["nmse"],
            "0 dBm 80 km": r["chained"][0]["nmse"],
            "0 dBm DeepONet": cdc["model_snr_db"],
            "0 dBm SSFM": cdc["reference_snr_db"],
            "0 dBmの差": cdc["abs_delta_snr_db"],
        },
    )
    r = metrics(root, "seno", 5)
    powers, lengths = ([p["nmse_db"] for p in r[k]["points"]] for k in ("power", "distance"))
    p10, d120 = metrics(root, "seno_p10", 10), metrics(root, "seno_d120", 5)
    yield (
        "seno",
        r,
        {
            "0〜10 dBmの最大": max(powers),
            "100・120 kmの最大": max(lengths[4:]),
            "40 km": lengths[1],
            # Eq. (S1) with the model that was trained at the tested condition.
            "10 dBm": 10 * math.log10(r["power"]["points"][10]["nmse"] / p10["point"]["nmse"]),
            "120 km": 10 * math.log10(r["distance"]["points"][5]["nmse"] / d120["point"]["nmse"]),
        },
    )
    r = metrics(root, "seq2seq_fdd", 8.5)
    yield "seq2seq_fdd", r, {"1200 km": r["chained"][14]["nmse"]}
    r = metrics(root, "param_seq2seq", 3.5)
    q = [abs(p["receivers"]["dbp3"]["error_db"]["q"]) for p in r["points"]]
    yield "param_seq2seq", r, {"3段DBP後 直接Q": sum(q) / 2}
    r = metrics(root, "fno")
    low, trained, high = r["points"]
    yield (
        "fno",
        r,
        {
            "学習電力の最大NMSE": trained["chained"][14]["nmse"],
            "外挿の最大NMSE": low["chained"][14]["nmse"],
            "内挿の最大 CDC後": abs(high["receivers"]["cdc"]["error_db"]["snr"]),
        },
    )
    r = metrics(root, "cgan")
    yield (
        "cgan",
        r,
        {
            "200 km −2 dBm 電力": r["points"][0]["power_nmse"],
            "200 km 4.5 dBm 振幅": r["points"][7]["amplitude_nmse"],
            "200 km 式(10)": r["published_count"]["gan"],
        },
    )
    r = metrics(root, "cgan_1000km")
    yield "cgan_1000km", r, {"1000 km 0 dBm 電力": r["points"][0]["power_nmse"]}
    r = metrics(root, "pino")
    yield (
        "pino",
        r,
        {"3 dBm 増幅前": 100 * r["points"][2]["symbol_mse_80_km"]["before_gain"]["share_below"]},
    )
    r = metrics(root, "fdd_transformer", 2.5)
    points = {}
    for name, label in paper_summary.BASELINES.items():
        change = paper_metrics.transformer_improvement(r, metrics(root, name, 2.5))
        points[f"BiLSTM（{label}）比"] = 100 * change["nmse_improvement"]
        value = change["q_error_reduction"]["dbp10"]["q"]["value_db"]
        points[f"10段DBP後 直接Q BiLSTM（{label}）比"] = value
    yield "fdd_transformer", r, points
    r = metrics(root, "ofdm_transformer", 4)
    quiet, noisy = (r["points"][i]["chained"][-1] for i in (6, 7))  # 2048 subcarriers
    snr = [abs(d["model_snr_db"] - d["reference_snr_db"]) for d in r["points"][1]["dbp"]]
    evm = [100 * math.sqrt(e["sum_sq_error"] / e["sum_sq_signal"]) for e in (quiet, noisy)]
    yield (
        "ofdm_transformer",
        r,
        {
            "2048副搬送波 ASEなし": evm[0],
            "2048副搬送波 ASEあり": evm[1],
            "256副搬送波 4距離の最小": min(snr),
            "256副搬送波 4距離の最大": max(snr),
            "重み行列": 679_936 * 64_000 * 20,
        },
    )
    for name, fibre in (
        ("direct_bilstm", "OOK 80 km D17"),
        ("direct_bilstm_pam4_d32", "PAM4 80 km D32"),
    ):
        r = metrics(root, name, 15)
        points = {
            f"{fibre} 15 dBm 複素場": r["nmse"],
            f"{fibre} 15 dBm 振幅": r["amplitude_nmse"],
            f"{fibre} 15 dBm スペクトル": r["spectrum"]["nmse"],
            f"{fibre} 15 dBm 搬送波を除くスペクトル": r["spectrum"]["nmse_without_carrier"],
        }
        yield name, r, points


@pytest.mark.filterwarnings("ignore:Glyph .*:UserWarning")
def test_new_studies(new_records, tmp_path, monkeypatch):
    monkeypatch.setattr(paper_summary.summary, "_font", lambda: "DejaVu Sans")
    root = new_records()
    paper_summary.main(["--out", str(tmp_path / "report")])
    rows = paper_summary.collect(root)
    with (repo_root() / "docs/forward/reported_values.csv").open() as stream:
        for ref in csv.DictReader(stream):
            assert any(ref.items() <= r.items() for r in rows)
    ours = [r for r in rows if set(r["run_id"].split(" + ")) & set(NEW)]
    assert {r["status"] for r in ours} == {"完了"} and not any(r["run_reason"] for r in ours)
    found = {(r["run_id"].split(" + ")[0], r["point"], r["metric"]): r for r in ours if r["point"]}
    for name, record, points in recorded(root):
        assert record["method"] == name
        for point, value in points.items():
            (r,) = (r for (run, at, _), r in found.items() if (run, at) == (name, point))
            assert r["measured"] == pytest.approx(value, rel=1e-12), (name, point)
            assert r["judgment"] == "参考" and r["reason"]
    for r in ours:
        if r["measured"] is None:
            assert r["judgment"] == "比較不可" and r["reason"] and r["ratio"] is None
        elif r["ratio"] is not None:
            measured, reported = r["measured"], float(r["value"])
            ratio = abs(measured) / reported
            if r["study_id"] == "15":  # both in dB
                ratio = 10 ** (measured / 10) / 10 ** (reported / 10)
            assert r["ratio"] == pytest.approx(ratio)
    # Shares, counts and SNR levels have no place on the axis of error ratios.
    assert {r["study_id"] for r in ours if r["ratio"] is None} >= {"2", "4", "7", "8"}
    assert not any(
        r["ratio"] for r in ours if r["unit"] in ("%", "回", "s") and r["metric"] != "EVM"
    )
    text = (tmp_path / "report/README.md").read_text()
    lines = [line for line in text.splitlines() if line.startswith("| ")][1:]
    assert [line.split()[1] for line in lines[1:]] == [str(n) for n in range(1, 16)]


def altered(root, name, power, change):
    path = root / name / (power_dir(power) if power is not None else "")
    path /= "metrics.json" if power is not None else "train_summary.json"
    record = read(path)
    change(record)
    path.write_text(json.dumps(record))


def assign(*keys, value):
    def change(record):
        for key in keys[:-1]:
            record = record[key]
        record[keys[-1]] = value(record[keys[-1]]) if callable(value) else value

    return change


def scaled(*rows):
    """Another launch power behind the same ratio."""

    def change(record):
        for keys in rows:
            for energy in ("sum_sq_error", "sum_sq_signal"):
                assign(*keys, energy, value=lambda v: 2 * v)(record)

    return change


def bump(value):
    return value * 1.001


CDC_0 = ("transmission", "cdc", 0)
RATIOS = [
    *(((), key) for key in ("nmse", "amplitude_nmse", "power_nmse")),
    *((("spectrum",), key) for key in ("nmse", "nmse_without_carrier")),
]
TAMPERED = [
    ("ssfm_fno", 0, assign(*CDC_0, "model_snr_db", value=bump), "pooled SNR"),
    ("ssfm_fno", 0, scaled(("chained", 0)), "study 12 reference energy of chained span 10"),
    ("ssfm_fno", 0, assign("coarse_ssfm", "chained", 1, "nmse", value=bump), "NMSE"),
    ("learned_ssfm", 0, assign("coarse_ssfm", *CDC_0, "abs_delta_snr_db", value=0.1), "abs_delta"),
    ("deeponet", 3, scaled(("chained", 9)), "study 7 reference energy of chained span 10"),
    ("deeponet", 0, assign("one_step", 4, "nmse", value=bump), "NMSE"),
    ("seq2seq_fdd", 8.5, assign("full_band_nmse", "nmse", value=bump), "full_band_nmse"),
    ("param_seq2seq", 3.5, assign("mean_error", "cdc", "q", "all", "mean_abs_db", value=bump), "Q"),
    (
        "param_seq2seq",
        3.5,
        assign("points", 0, "receivers", "cdc", "error_db", "q", value=0.01),
        "receiver differences",
    ),
    ("fno", 0, assign("largest", "trained", "nmse", "value", value=bump), "largest error"),
    ("fno", 0, assign("points", 2, "power_dbm", value=2.0), "test sweep"),
    ("fno", 0, scaled(*(("points", 1, "chained", k) for k in range(15))), "launch energy"),
    ("cgan", 0, assign("test_symbols_sha256", value="0" * 64), "test sweep"),
    ("cgan", 0, assign("published_count", "data_samples", value=1), "data length"),
    ("pino", 0, assign("points", 0, "role", value="interpolation"), "test sweep"),
    ("fdd_transformer", 2.5, assign("reference_sha256", value="0" * 64), "test frames"),
    ("seno", 5, scaled(("power", "points", 3)), "study 15 point 3 dBm 400 km"),
    ("seno", 5, assign("distance", "worst_beyond_80_km_nmse_db", value=-60.0), "worst NMSE"),
    # Both stages, every span network and each metric that ranks the checkpoints.
    ("seq2seq_fdd", None, assign("stages", 1, "updates", value=2), "main log"),
    ("param_seq2seq", None, assign("best", "stage", value="other"), "best validation"),
    ("cgan", None, assign("reload_check", "validation", "score", value=bump), "validation score"),
    ("pino", None, assign("spans", 2, "best", "validation", "score", value=bump), "validation"),
    ("pino", None, assign("spans", 3, "stages", 0, "learning_rate", value=0.1), "main log"),
    ("pino", None, assign("best", "validation", "nmse_span2", value={}), "assembled link"),
    ("ofdm_transformer", 4, assign("ase", value=False), "study/ASE"),
    ("ofdm_transformer", 4, assign("points", 7, "evm_percent", value=bump), "study 5 test"),
    ("ofdm_transformer", 4, assign("points", 5, "chained", 1, "evm_percent", value=bump), "1024"),
    # The launch, without ASE after every span and with ASE after the first.
    ("ofdm_transformer", 4, scaled(("points", 2, "chained", 1)), "study 5 reference energy at 512"),
    (
        "ofdm_transformer",
        4,
        scaled(("points", 7, "chained", 0)),
        "study 5 reference energy at 2048",
    ),
    ("ofdm_transformer", 4, assign("points", 1, "dbp", 1, "delta_snr_db", value=bump), "DBP"),
    ("ofdm_transformer", 4, assign("points", 3, "dbp", 0, "model_snr_db", value=bump), "pooled"),
    ("ofdm_transformer", 4, assign("published_count", "per_sample", value=bump), "count"),
    ("ofdm_transformer", None, assign("reload_check", "validation", "score", value=0), "score"),
    ("direct_bilstm", 10, assign("direct_detection", "symbols", value=1), "symbol errors"),
    ("direct_bilstm", 10, assign("spectrum", "band_ghz", value=bump), "band of the precise"),
    # A ratio alone, and both of its sums behind the same ratio.
    *(
        ("direct_bilstm", 0, assign(*at, key, value=bump), f"study 1 ratio {key}")
        for at, key in RATIOS
    ),
    *(
        ("direct_bilstm", 0, scaled((*at, "sums", key)), f"study 1 reference sum of {key}")
        for at, key in RATIOS
    ),
    ("direct_bilstm", 0, assign("dispersion_ps_per_nm_km", value=32), "study 1 fibre"),
    ("direct_bilstm", None, assign("best", "validation", "score", value=bump), "best validation"),
]


@pytest.mark.parametrize(
    ("name", "power", "change", "reason"), TAMPERED, ids=lambda v: v if isinstance(v, str) else ""
)
def test_reject_altered_new_run(new_records, name, power, change, reason):
    names = [name] if name != "fdd_transformer" else [name, *paper_summary.BASELINES]
    root = new_records(*names)
    assert all(r["status"] == "完了" for r in paper_summary.collect(root) if r["run_id"] == name)
    altered(root, name, power, change)
    assert_rejected(root, name, reason)


def series_of(record, written):
    """Every series, ratio and receiver that one part of a record must hold."""
    keys = [(key,) for key in (*written.fields, *written.ratios)]
    keys += [("transmission", "cdc", i) for i in range(len(written.cdc))]
    return keys + [("receivers", name) for name in written.receivers]


def assert_nothing_may_be_missing(root, name, power, study):
    written = paper_summary.WRITTEN[study]
    path = root / name / power_dir(power) / "metrics.json"
    whole = path.read_text()
    parts = range(len(written.parts(json.loads(whole))))
    for keys in series_of(json.loads(whole), written):
        # In the last part alone, and in all of them, where no part tells of the others.
        for where in {parts[-1:], parts}:
            record = json.loads(whole)
            for i in where:
                part = written.parts(record)[i]
                for key in keys[:-1]:
                    part = part[key]
                del part[keys[-1]]
            path.write_text(json.dumps(record))
            assert_rejected(root, name, "記録不整合 missing ")
    path.write_text(whole)
    assert {r["status"] for r in paper_summary.collect(root) if r["run_id"] == name} == {"完了"}


@pytest.mark.parametrize(("name", "power"), [("kno", 6), ("co_lstm", 0), ("fdd_bilstm", -10)])
def test_no_series_may_be_missing(records, name, power):
    assert_nothing_may_be_missing(records, name, power, paper.load_plan(name).study)


@pytest.mark.parametrize(
    ("name", "power"),
    [
        ("direct_bilstm", 15),
        ("cgan", 0),
        ("pino", 0),
        ("ofdm_transformer", 4),
        ("fno", 0),
        ("deeponet", 3),
        ("fdd_transformer", 2.5),
        ("seq2seq_fdd", 8.5),
        ("learned_ssfm", 0),
        ("ssfm_fno", 0),
        ("param_seq2seq", 3.5),
    ],
)
def test_no_new_series_may_be_missing(new_records, name, power):
    assert_nothing_may_be_missing(new_records(name), name, power, paper.load_plan(name).study)


def swap(root, name, *places):
    """Exchange the contents of two places, each (power, *keys), but not their labels."""
    paths = [root / name / power_dir(power) / "metrics.json" for power, *_ in places]
    records, found = {path: read(path) for path in paths}, []
    for path, (_, *keys) in zip(paths, places, strict=True):
        place = records[path]
        for key in keys:
            place = place[key]
        found.append(place)
    contents = [{k: v for k, v in p.items() if k not in ("span", "distance_km")} for p in found]
    for place, new in zip(found, contents[::-1], strict=True):
        place.update(new)
    for path, record in records.items():
        path.write_text(json.dumps(record))


@pytest.mark.parametrize("powers", [(0, 3), (-3, 3)])
def test_snr_records_of_two_powers(new_records, powers):
    root = new_records("deeponet")
    swap(root, "deeponet", *((power, *CDC_0) for power in powers))
    first = min(powers, key=[-3, 0, 3].index)
    assert_rejected(root, "deeponet", f"reference after CDC at {first} dBm 800 km")


@pytest.mark.parametrize("system", [(), ("coarse_ssfm",)], ids=["model", "coarse step"])
def test_snr_records_of_two_distances(new_records, system):
    root = new_records("ssfm_fno")
    swap(root, "ssfm_fno", *((0, *system, "transmission", "cdc", i) for i in (0, 2)))
    assert_rejected(root, "ssfm_fno", "reference after CDC at 0 dBm 800 km")


def test_snr_records_of_two_distances_per_polarization(records):
    swap(records, "co_lstm", *((0, "transmission", "cdc", i) for i in (0, 1)))
    assert_rejected(records, "co_lstm", "reference after CDC at 0 dBm 800 km")


@pytest.mark.parametrize(
    ("name", "power", "km"),
    [("param_seq2seq", 3.5, 800), ("fno", 0, 1200), ("cgan", 0, 200), ("pino", 0, 320)],
)
def test_sweep_receivers_of_two_powers(new_records, name, power, km):
    """All powers send the same symbols. The stored field names the record of its own power."""
    root = new_records(name)
    points = metrics(root, name, power)["points"]
    i = [p["power_dbm"] for p in points].index(power)
    swap(root, name, *((power, "points", k, "receivers") for k in (i, i - 1)))
    assert_rejected(root, name, f"reference after CDC at {power} dBm {km} km")


def test_sweep_receivers_repeated_at_another_power(new_records):
    root = new_records("cgan")
    copy = metrics(root, "cgan")["points"][6]["receivers"]
    altered(root, "cgan", 0, assign("points", 7, "receivers", value=copy))
    assert_rejected(root, "cgan", "one reference cdc at several powers")


def test_receivers_of_another_power_in_study_8(new_records):
    root = new_records("fdd_transformer")
    keys = ("receivers", "cdc", "reference", "per_frame", "snr_db", 0)
    altered(root, "fdd_transformer", 2.5, assign(*keys, value=lambda v: v + 0.01))
    assert_rejected(root, "fdd_transformer", "reference after CDC at 2.5 dBm 1200 km")


def test_dbp_records_of_two_distances(new_records):
    root = new_records("ofdm_transformer")
    swap(root, "ofdm_transformer", *((4, "points", 1, "dbp", i) for i in (0, 1)))
    assert_rejected(root, "ofdm_transformer", "order of the distances after DBP")


def test_record_of_another_power(new_records):
    """The reference sums of study 1 name the power of the fields behind them."""
    root = new_records("direct_bilstm")
    other = metrics(root, "direct_bilstm", 10)
    altered(root, "direct_bilstm", 5, lambda r: r.update(other, power_dbm=5.0))
    assert_rejected(root, "direct_bilstm", "study 1 reference sum of nmse")


def test_a_finished_fibre_does_not_wait_for_the_others(new_records):
    rows = paper_summary.collect(new_records("direct_bilstm_pam4_d32"))
    rows = [r for r in rows if r["study_id"] == "1"]
    states = {r["run_id"]: r["status"] for r in rows}
    assert states.pop("direct_bilstm_pam4_d32") == "完了" and set(states.values()) == {"未実施"}
    assert len(states) == 5 and [r["measured"] for r in rows].count(None) < len(rows)
    line = next(x for x in paper_summary._readme(rows).splitlines() if x.startswith("| 1 "))
    assert "direct_bilstm_pam4_d32: 完了" in line and "OOK 振幅nMSE ― ／ <0.008" in line
    assert "、未実施 8点 ／ <0.005（比が1以下 0/12点）" in line


@pytest.mark.filterwarnings("ignore:Glyph .*:UserWarning")
def test_a_mean_over_some_powers_says_so(new_records, tmp_path, monkeypatch):
    root = new_records("param_seq2seq")

    def outputs():
        paper_summary.main(["--out", str(tmp_path / "report")])
        texts = [(tmp_path / "report" / name).read_text() for name in ("README.md", "summary.csv")]
        with (tmp_path / "report/summary.csv").open() as stream:
            rows = {r["point"]: r for r in csv.DictReader(stream) if r["study_id"] == "14"}
        return texts[0], (tmp_path / "report/comparison.svg").read_text(), rows

    monkeypatch.setattr(paper_summary.summary, "_font", lambda: "DejaVu Sans")
    readme, svg, rows = outputs()
    assert "電力 CDC後" not in readme + svg and "2/2電力の平均" in rows["CDC後 直接Q"]["reason"]
    # The reference has 1634 errors after CDC and 1613 after DBP at the lower power.
    monkeypatch.setattr(paper_metrics, "MIN_BIT_ERRORS", 1620)

    def scarce(record):
        for receiver in ("dbp3", "dbp10"):
            record["points"][0]["receivers"][receiver]["error_status"]["q"] = "too_few_errors"
            mean = paper_metrics._mean_error(record["points"], receiver, "q")
            record["mean_error"][receiver]["q"]["all"] = mean

    altered(root, "param_seq2seq", 3.5, scarce)
    readme, svg, rows = outputs()
    used = "平均した電力 3段DBP後 1/2・10段DBP後 1/2"
    line = next(x for x in readme.splitlines() if x.startswith("| 14 "))
    assert used in line and used in svg and "19電力" not in readme + svg
    assert "2/2電力の平均" in rows["CDC後 直接Q"]["reason"]
    for receiver in ("3段DBP後", "10段DBP後"):
        row = rows[f"{receiver} 直接Q"]
        assert row["measured"] and "19電力" not in row["reason"]
        assert row["reason"].endswith("1/2電力の平均、too_few_errors 1点を除外")
    # No power has a noise-loaded value, so there is no mean to qualify.
    assert not rows["CDC後 雑音負荷Q"]["measured"] and "0/2" in rows["CDC後 雑音負荷Q"]["reason"]


def test_penalty_needs_both_runs_on_one_test(new_records):
    root = new_records("seno", "seno_p10", "seno_d120")
    altered(root, "seno_p10", 10, assign("test_symbols_sha256", value="0" * 64))
    shutil.rmtree(root / "seno_d120")
    rows = {r["point"]: r for r in paper_summary.collect(root) if r["study_id"] == "15"}
    assert (rows["10 dBm"]["status"], rows["10 dBm"]["run_reason"]) == (
        "除外",
        "記録不整合 test frames of both SENO runs",
    )
    assert rows["120 km"]["status"] == "未完了" and rows["120 km"]["measured"] is None
    assert rows["120 km"]["run_reason"] == "seno_d120: 記録欠落 run_status.json"
    # What rests on the general model alone is not affected.
    assert rows["40 km"]["judgment"] == "参考" and rows["40 km"]["measured"] < 10
    line = next(x for x in paper_summary._readme(list(rows.values())).splitlines() if "SENO" in x)
    assert "seno: 完了" in line and "seno + seno_p10: 除外" in line


def loaded(ber):
    """A noise loading that ended at another reference BER but claims the target."""

    def change(r):
        noise = r["noise_loaded"]
        delta = evaluate.q_from_ber(noise["ber_model"]) - evaluate.q_from_ber(ber)
        noise.update(ber_reference=ber, delta_q_db=delta, status="target_met")

    return change


def miscounted(system, errors=0, divisor=1, **stated):
    """Other counts of one system, where the report states Q for them or keeps the old one."""

    def change(r):
        own = r[system]
        frames = own["per_frame"]
        frames["errors"][0] += errors
        frames["bits"] = [n // divisor for n in frames["bits"]]
        own["ber"]["errors"] += errors
        if divisor > 1:
            own["ber"] = evaluate.ber_report(sum(frames["errors"]), sum(frames["bits"]))
            stated.update({k: own["ber"][k] for k in ("q_db", "q_is_lower_bound")})
        own.update(stated)

    return change


Q_ORIGINS = {
    "target met at BER 0.1": (loaded(0.1), "noise-loaded Q of cdc"),
    "target just missed": (loaded(0.0405), "noise-loaded Q of cdc"),
    "one error more, in one place": (
        assign("model", "ber", "errors", value=lambda n: n + 1),
        "Q of cdc from its error count",
    ),
    "500 errors more under the old Q": (miscounted("model", 500), "Q of cdc from its error count"),
    "no lower bound at zero errors": (
        miscounted("reference", q_is_lower_bound=False, q_db=12.0),
        "Q of cdc from its error count",
    ),
    "half the bits in the model": (miscounted("model", divisor=2), "bits/guard of cdc"),
    "half the bits in both": (
        lambda r: [miscounted(s, divisor=2)(r) for s in ("model", "reference")],
        "bits/guard of cdc",
    ),
    "another guard in the model": (assign("model", "guard_symbols", value=0), "bits/guard of cdc"),
}


@pytest.mark.parametrize(("change", "reason"), Q_ORIGINS.values(), ids=Q_ORIGINS)
@pytest.mark.parametrize(
    ("name", "power"),
    [("param_seq2seq", 3.5), ("fdd_transformer", 2.5), ("pino", 0), ("cgan", 0), ("fno", 0)],
)
def test_q_must_follow_from_its_counts(new_records, name, power, change, reason):
    """Every copy of a difference fits here, so only what lies behind it is wrong."""

    def tamper(record):
        points = record.get("points", [record])
        r = points[-1]["receivers"]["cdc"]
        change(r)
        paired = evaluate.paired_difference(r["model"], r["reference"])
        r["error_db"].update(q=paired["delta_q_db"], q_noise_loaded=r["noise_loaded"]["delta_q_db"])
        status = paired["delta_q_status"]
        if (
            status == "measured"
            and min(r[s]["ber"]["errors"] for s in ("model", "reference")) < 100
        ):
            status = "too_few_errors"
        r["error_status"].update(q=status, q_noise_loaded=r["noise_loaded"]["status"])
        for metric in ("q", "q_noise_loaded") if name == "param_seq2seq" else ():
            mean = paper_metrics._mean_error(points, "cdc", metric)
            record["mean_error"]["cdc"][metric]["all"] = mean

    root = new_records(name)
    altered(root, name, power, tamper)
    assert_rejected(root, name, reason)


@pytest.mark.parametrize(
    ("name", "power", "change", "reason"),
    [
        ("seno", 5, assign("distance", "worst_beyond_80_km_nmse_db", value=-60.0), "worst NMSE"),
        ("seno_p10", 10, assign("role", value="generalization"), "study 15 role"),
        ("fdd_transformer", 2.5, assign("reference_sha256", value="0" * 64), "test frames"),
        ("fdd_transformer", None, assign("best", "stage", value="other"), "best validation"),
        ("fdd_transformer_bilstm", 2.5, assign("one_step", 4, "nmse", value=bump), "NMSE"),
    ],
    ids=lambda v: v if isinstance(v, str) else "",
)
def test_an_excluded_run_feeds_no_comparison(new_records, name, power, change, reason):
    study = 15 if "seno" in name else 8
    root = new_records(*paper_summary.STUDIES[study].plans)
    altered(root, name, power, change)
    rows = [r for r in paper_summary.collect(root) if r["study_id"] == str(study)]
    ours = [r for r in rows if name in r["run_id"].split(" + ")]
    assert any(" + " in r["run_id"] for r in ours)
    for r in ours:
        assert r["status"] == "除外" and reason in r["run_reason"] and r["measured"] is None
        assert " + " not in r["run_id"] or r["run_reason"].startswith(f"{name}: 記録不整合")
    others = [r for r in rows if r not in ours and r["point"]]
    assert (len(others) > 0) == (name not in ("seno", "fdd_transformer"))
    assert {r["status"] for r in others} <= {"完了"}


def test_diverged_models_have_a_reason_and_no_number(new_runs, new_records):
    root = new_records(*DIVERGED)
    broken_runs = new_runs[1].parents[2] / "broken/forward/paper"
    for name, power in DIVERGED.items():
        broken = metrics(broken_runs, name, power)
        whole = metrics(root, name, power)
        # The precise SSFM stands in for the model, without a count or a checkpoint of its own.
        kept = ("method", "provenance", "published_count")
        broken.update({key: whole[key] for key in kept if key in whole})
        altered(root, name, power, lambda record, new=broken: (record.clear(), record.update(new)))
    everything = paper_summary.collect(root)
    rows = [r for r in everything if r["run_id"] in DIVERGED and r["point"]]
    assert {r["status"] for r in rows} == {"完了"}
    lost = {(r["run_id"], r["point"]) for r in rows if r["judgment"] == "発散"}
    assert lost == {
        *(("ssfm_fno", f"{km} km") for km in (1600, 2400)),
        *(("deeponet", f"0 dBm{part}") for part in ("", " DeepONet", "の差")),
        *(("fno", f"内挿の最大{part}") for part in ("NMSE", " CDC後", " 10段DBP後")),
        *(("seno", point) for point in ("100・120 kmの最大", "0〜10 dBmの最大")),
        *(
            ("param_seq2seq", f"{receiver}後 {q}")
            for receiver in ("CDC", "3段DBP", "10段DBP")
            for q in ("直接Q", "雑音負荷Q")
        ),
        *(
            ("ofdm_transformer", f"2048副搬送波 {part}")
            for part in ("ASEあり", "4距離の最小", "4距離の最大")
        ),
        *(
            ("direct_bilstm", f"OOK 80 km D17 5 dBm {part}")
            for part in ("複素場", "振幅", "スペクトル", "搬送波を除くスペクトル")
        ),
    }
    for r in rows:
        if r["judgment"] == "発散":
            assert r["measured"] is None and "モデルが発散（" in r["reason"] and r["ratio"] is None
    # The precise SSFM in place of a model has zero error, which a logarithmic axis cannot hold.
    zero = next(r for r in rows if (r["run_id"], r["point"]) == ("fno", "学習電力の最大NMSE"))
    assert zero["measured"] == 0 and not zero["ratio"] and zero["numeric_range"] == "範囲内"
    assert "発散 1点" in paper_summary._readme(everything)
    lines = {title.split()[0]: text for title, text, _ in paper_summary._lines(rows) if title}
    assert lines["14"] == "発散"
