"""Exercise paper comparison with short, isolated CPU runs at all planned powers."""

import csv
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from optical_comm.data.storage import default_dataset_root, repo_root
from optical_comm.forward import link, paper, paper_summary, runner, train
from optical_comm.forward.data import power_dir
from optical_comm.simulation import pipeline

COMMIT = "1" * 40
QUEUE = "fwd78-paper-queue.json"


# Frame length, model settings and training batch of every plan. One rate and two updates suffice.
LSTM = dict(hidden=4, layers=1)
TINY = {
    "kno": (1024, dict(width=4, layers=1, block=64, pad=8), 128),
    "co_lstm": (4096, LSTM, 128),
    "fdd_bilstm": (1024, LSTM, 128),
}


def shrink(name):
    symbols, model, batch = TINY[name]
    cfg, _ = paper.read_plan(name)
    cfg["model"]["config"].update(model)
    if name == "fdd_bilstm":
        cfg["channel"]["overrides"]["signal"]["channel_spacing_ghz"] = 1707 * 30 / 1024
    for spec in cfg["dataset"]["splits"].values():
        spec.update(symbols=symbols, frames=1)
    cfg["training"]["overrides"].update(
        batch_positions=batch,
        learning_rates=[0.001, 0.003],
        max_updates=2,
        candidate_updates=1,
        validation_interval=1,
    )
    return cfg


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("paper")
    plans, cap = {}, {}

    def grid(span, power_w, max_phase_rad, max_step):  # one teacher step per span
        return np.full(round(cap["m"] / max_step), span.length * max_step / cap["m"])

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("NLC_OUTPUTS_ROOT", str(root / "outputs"))
        patch.setenv("NLC_DATASET_ROOT", str(root / "datasets"))
        patch.setattr(runner, "_git", lambda: dict(git_commit=COMMIT, git_dirty_src=False))
        patch.setattr(link, "nonlinear_phase_steps", grid)
        patch.setattr(pipeline, "nonlinear_phase_steps", grid)
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            for name in TINY:
                path = root / f"{name}.yaml"
                path.write_text(yaml.safe_dump(shrink(name)))
                plan = plans[name] = paper.load_plan(path)
                cap["m"] = 1000 * plan.channel.ssfm.max_step_km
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
        finally:
            torch.set_num_threads(threads)
        yield plans, root / "outputs/forward/paper"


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


@pytest.fixture
def records(runs, tmp_path, monkeypatch):
    plans, root = runs
    monkeypatch.setattr(paper, "load_plan", plans.__getitem__)
    monkeypatch.setenv("NLC_OUTPUTS_ROOT", str(tmp_path / "outputs"))
    datasets = root.parents[2] / "datasets"
    monkeypatch.setenv("NLC_DATASET_ROOT", str(datasets))
    tracked = tmp_path / "tracked"
    monkeypatch.setattr(paper_summary.summary, "DATASETS", tracked)
    for plan in plans.values():
        (tracked / plan.dataset_id).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(
            datasets / plan.dataset_id / "manifest.json",
            tracked / plan.dataset_id / "manifest.json",
        )
    # Deliberately leave behind all checkpoints.
    copied = shutil.copytree(
        root, runner.outputs_root() / "paper", ignore=shutil.ignore_patterns("*.pt")
    )
    write_queue([row(p, action) for p in plans.values() for action in ("generate", "train")])
    return copied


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
    assert "部分再現" in report and "ΔSNR の絶対値が 0.5 未満" in report
    assert b"\r" not in (out / "summary.csv").read_bytes()
    with (out / "summary.csv").open() as stream:
        rows = list(csv.DictReader(stream))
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
        if row["run_id"] and row["metric"] in ("nMSE", "MSE", "FNO MSE", "KNO時間", "C-SSFM時間"):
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
    group = [r for r in rows if r.get("run_id") == run]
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
    group = {r["run_id"]: r for r in paper_summary.collect(records) if r.get("run_id")}
    assert not any(r["measured"] for r in paper_summary.collect(records))
    assert {
        n: (group[n]["status"], group[n]["run_reason"]) for n in paper_summary.PLANS.values()
    } == {
        "kno": ("未完了", "記録欠落 metrics.json"),
        "co_lstm": ("未完了", "run_status=running"),
        "fdd_bilstm": ("未実施", "run・キュー記録なし"),
    }


def state(records, name="kno"):
    """Status, reason and whether numbers are shown, the same in every row of one plan."""
    rows = [r for r in paper_summary.collect(records) if r.get("run_id") == name]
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
    "no row at all": ([], ("未完了", "キュー記録なし")),
}


@pytest.mark.parametrize(("rows", "expected"), QUEUES.values(), ids=QUEUES)
def test_queue_states(records, rows, expected):
    plan = paper.load_plan("kno")
    rows = [row(plan, *r.split(), minute=i) for i, r in enumerate(rows)]
    # The newest row decides, whichever file and position it has.
    write_queue(rows[1::2][::-1])
    write_queue(rows[::2], "fwd78-paper-a.json")
    assert state(records) == expected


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
    rows = [r for r in paper_summary.collect(records) if r.get("run_id") == run]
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
    assert_rejected(records, "kno", "KNO reference energy span 20")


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
    assert_rejected(records, run, "noiseless reference energy")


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
    rows = [r for r in paper_summary.collect(records) if r.get("run_id") == "co_lstm"]
    assert all(
        r["status"] == "未完了" and "manifest.json" in r["run_reason"] and r["measured"] is None
        for r in rows
    )
