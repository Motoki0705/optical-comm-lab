"""Compare recorded paper-track tests with the ledger, without opening checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure

from optical_comm.data.storage import canonical_json, default_dataset_root, repo_root
from optical_comm.forward import data, evaluate, paper, runner, summary, train
from optical_comm.forward.data import power_dir
from optical_comm.forward.models.ssfm import span_parameters
from optical_comm.forward.paper import PaperPlan
from optical_comm.forward.summary import Record, _check, _read
from optical_comm.forward.teacher_steps import record_holds

# A record that breaks any of these is excluded with its reason. Nothing else is caught.
INVALID = (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, ArithmeticError)

# The first report (F11). tests/forward/test_paper_single.py pins these three plans.
PLANS = {13: "kno", 9: "co_lstm", 3: "fdd_bilstm"}
DBM = (-3, 0, 3, 6)
MW = (0.1, 0.25, 0.5, 1, 2)
KM = (800, 1600)
KNO = tuple(f"{p:g} dBm" for p in DBM)
CDC = tuple(f"{km} km {pol}" for km in KM for pol in "XY")
QUIET = tuple(f"{km} km ASEなし" for km in KM)
WDM = tuple(f"{p:g} mW/ch" for p in MW)


class Rule(NamedTuple):
    """Test points next to one reported value, and the caveat of that comparison."""

    points: tuple[str, ...]  # empty excludes the comparison explicitly
    caveat: str
    plans: tuple[str, ...] = ()  # runs behind the points, by default the study's first plan


# (study, source, figure, condition, metric, unit) -> rules. Values and relations stay in the CSV.
RULES: dict[tuple[int | str, ...], tuple[Rule, ...]] = {
    (13, "原報", "抄録", "PDM-16QAM 1600 km −3〜6 dBm", "正規化MSE", "1"): (
        Rule(KNO, "同一ASEで20段の電界を比較。原報の分母・観測点・ASE処理は未確認"),
    ),
    (13, "原報", "表V", "h=32 1600 km 6 dBm", "MSE", "1"): (
        Rule((), "MSEの正規化が未確認。抄録の正規化MSEと区別"),
    ),
    (13, "原報", "表V", "h=32 1600 km 6 dBm", "FNO MSE", "1"): (Rule((), "比較対象のFNOは未測定"),),
    (13, "原報", "表V", "h=32", "パラメータ数", "個"): (
        Rule(("共有モデル",), "核の構成・モード数・重み共有に仮定あり"),
    ),
    (13, "原報", "表IV", "1600 km h=32", "KNO実乗算", "回/偏波シンボル"): (
        Rule(("全20段",), "4 spsで共通の計数規則を使用。原報の計数範囲は未確認"),
    ),
    (13, "原報", "表IV", "1600 km 0.1 km刻み", "SSFM実乗算", "回/偏波シンボル"): (
        Rule((), "paperの計数記録はKNOのみ"),
    ),
    (13, "原報", "表V", "h=32", "学習時間", "s"): (
        Rule((), "機器・学習量・探索を含む計時範囲の一致を確認できない"),
    ),
    **{
        (13, "原報", "表IV", "1600 km GPU型番未確認", metric, "s"): (
            Rule((), "原報のGPU型番・計時系列長が不明"),
        )
        for metric in ("KNO時間", "SSFM時間")
    },
    (9, "R", "§5.1.2", "QPSK・16QAM・64QAM 各距離", "SNR差", "dB"): (
        Rule(CDC, "総説の複数変調に対し16QAMのみ。0 dBm、同一ASE、CDC後の差の絶対値で照合"),
    ),
    (9, "R", "§5.1.2", "長距離 ASEあり・なし 名称に揺れあり", "nMSE", "1"): (
        Rule((), "総説はASE条件混在。原報図4の無ASE電界NMSEとは別"),
    ),
    **{
        (3, "原報", "図3(b)", f"5波 400 km ASEなし {point}", "正規化MSE", "1"): (
            Rule((point,), "全帯域の終端電界。波長間隔を近似しPMDを省略、損失・学習量を変更"),
        )
        for point in WDM
    },
    **{
        (3, "原報", "図5(b)", "5波 1040 km 5 dBm/ch 16384 symbols/波/偏波 RTX 3090", metric, "s"): (
            Rule((), "距離・電力・系列長・計時機器が異なる"),
        )
        for metric in ("推論時間", "C-SSFM時間", "NP-SSFM時間")
    },
}

# Rows without a ledger row of their own, directly after the named one.
EXTRA: dict[tuple[int | str, ...], tuple[Record, Rule]] = {
    # No numeric Fig. 4 reference. Never assign the review's 0.02 to these points.
    (9, "R", "§5.1.2", "長距離 ASEあり・なし 名称に揺れあり", "nMSE", "1"): (
        dict(
            figure_table="図4",
            source="原報",
            extraction="",
            condition="0 dBm ASEなし",
            metric="NMSE",
            relation="",
            value="",
        ),
        Rule(QUIET, "図4に対応する原報値CSVの数値行なし"),
    ),
}


def _check_teachers(plan: PaperPlan) -> None:
    """The dataset ID encodes configuration only. Compare every recorded array."""
    cfg = plan.dataset
    tracked = summary.DATASETS / plan.dataset_id / "manifest.json"
    actual = default_dataset_root() / plan.dataset_id / "manifest.json"
    files = {f"{power_dir(p)}/{split}.h5": (p, split) for p, split in cfg.files()}
    rule = paper.STUDIES[plan.study].step_rule
    reference = _read(tracked)
    for manifest in (reference, _read(actual)):
        _check(
            manifest["dataset_id"] == plan.dataset_id
            and manifest["config"] == cfg.content()
            and manifest["channel_hash"] == plan.channel.config_hash()
            and manifest["files"].keys() == files.keys(),
            "teacher manifest identity/files",
        )
        _check(rule is None or record_holds(plan, rule, manifest.get("step_check")), "step check")
        for key, (power, split) in files.items():
            record = manifest["files"][key]
            arrays = record["arrays"]
            # x and y exist only where the plan stores the field of every span.
            stored = cfg.splits[split].store_spans
            names = {a for a in data.ARRAYS if stored or a not in ("x", "y")}
            _check(
                record["split"] == split
                and record["power_dbm"] == power
                and arrays.keys() == names
                and all(re.fullmatch("[0-9a-f]{64}", a["sha256"]) for a in arrays.values())
                and arrays == reference["files"][key]["arrays"],
                f"teacher manifest arrays {key}",
            )
            data.checked_frame_seeds(
                record["frames"],
                cfg.seed_root(split),
                split,
                power,
                cfg.splits[split].frames,
                seed_power_dbm=cfg.seed_power(power, split),
            )


def _check_score(validation: Record, plan: PaperPlan) -> None:
    # Replay train.validate in training-power order, including its zero-error floor.
    powers = list(map(str, plan.training.powers_dbm))
    metric = summary.SELECTION_METRICS.get(plan.model.model, "nmse")
    _check(validation.keys() == {metric, "score"}, "validation powers")
    ratios = validation[metric]
    _check(ratios.keys() == set(powers), "validation powers")
    _check(
        all(type(r) in (int, float) and 0 <= r < math.inf for r in ratios.values()),
        "validation NMSE",
    )
    score = sum(math.log10(max(ratios[p], sys.float_info.min)) for p in powers) / len(powers)
    _check(validation["score"] == score, "validation score")


def _replay(s: Record, directory: Path, plan: PaperPlan) -> None:
    """Follow one trainer through its log: candidates, every stage and the best validation."""
    best, stages = s["best"], s["stages"]
    # Diverged candidates have no validation. check_selection requires their stop reason.
    for candidate in s["candidates"]:
        if "validation" in candidate:
            _check_score(candidate["validation"], plan)
    _check(s["reload_check"]["matched"] is True, "reload_check")
    _check_score(s["reload_check"]["validation"], plan)
    # A stage summary has only the last validation, which need not be the best.
    log = [json.loads(line) for line in (directory / "train_log.jsonl").read_text().splitlines()]
    n, end, step = len(s["candidates"]), 0, plan.training.validation_interval
    for candidate, event in zip(s["candidates"], log[:n], strict=True):
        _check(candidate.items() <= event.items(), "candidate log")
    main = rest = log[n:]
    for event in main:
        _check_score(event["validation"], plan)
    for stage in stages:
        start, end = end, end + stage["updates"]
        updates = [*range((start // step + 1) * step, end, step), end]
        events, rest = rest[: len(updates)], rest[len(updates) :]
        _check(
            [e["main_updates"] for e in events] == updates
            and all(
                e["updates"] == e["main_updates"] - start
                and all(e[key] == stage[key] for key in ("stage", "config", "learning_rate"))
                for e in events
            )
            and stage.items() <= events[-1].items()
            and stage["stop_reason"] in ("early_stopping", "max_updates", "time_limit"),
            "main log",
        )
    _check(not rest, "main log")
    _check(0 < best["updates"] <= s["updates"] == end <= plan.training.max_updates, "updates")
    winner = min(main, key=lambda e: e["validation"]["score"])
    _check(
        winner["main_updates"] == best["updates"]
        and all(winner[k] == best[k] for k in ("stage", "learning_rate", "validation")),
        "best validation",
    )


def _spans(s: Record, path: Path, plan: PaperPlan) -> list[str]:
    """Study 4 selects and trains span 1, then every later span from the weights before it."""
    shared = {"n_spans", "launch_symbols"}
    config = {k: v for k, v in plan.model.config.items() if k not in shared}
    config["physics"] = span_parameters(plan.channel, plan.training.scale)
    spec, cfg = replace(plan.model, model="pino_sp", config=config), plan.training
    first, *later = parts = s["spans"]
    _check([p["span"] for p in parts] == list(range(1, plan.channel.fiber.n_spans + 1)), "spans")
    summary.check_selection(dict(first, model=asdict(spec)), spec, cfg, plan.channel)
    rate = first["selected"]["learning_rate"] * cfg.transfer_lr_ratio
    for part in parts:
        _replay(part, path / f"span{part['span']}", plan)
        before, after = part["best"]["validation"], part["reload_check"]["validation"]
        _check(train.validation_matches(before, after), "reload_check")
    for part in later:
        (stage,) = part["stages"]
        _check(
            part["candidates"] == []
            and stage["stage"] == "transfer"
            and stage["config"] == part["best"]["config"] == first["selected"]["config"]
            and math.isclose(stage["learning_rate"], rate)
            and stage["budget"] == cfg.transfer_updates(first["updates"]),
            "span transfer",
        )
    # The assembled link repeats the validation of its spans.
    best, reloaded = s["best"]["validation"], s["reload_check"]["validation"]
    scores = [p["best"]["validation"]["score"] for p in parts]
    linked = {f"nmse_span{p['span']}": p["best"]["validation"]["nmse"] for p in parts}
    _check(
        s["reload_check"]["matched"] is True
        and train.validation_matches(best, reloaded)
        and train.validation_matches({"score": sum(scores) / len(scores), **linked}, best)
        and s["best"]["updates"] == s["updates"] == sum(p["updates"] for p in parts)
        and canonical_json(s["best"]["config"])
        in [canonical_json(c) for c in plan.resolved()["candidates"]],
        "assembled link",
    )
    return [p["stages"][-1]["stop_reason"] for p in parts]


def _training(path: Path, plan: PaperPlan) -> Record:
    cfg = plan.resolved()
    _check(canonical_json(_read(path / "config.json")) == canonical_json(cfg), "config.json")
    s = _read(path / "train_summary.json")
    for key in ("study", "track", "dataset_id", "model", "training", "training_spans"):
        _check(canonical_json(s[key]) == canonical_json(cfg[key]), f"train_summary {key}")
    _check(s["run"] == path.name and s["exception"] is None, "run/exception")
    _check(
        s["git_dirty_src"] is False and bool(re.fullmatch("[0-9a-f]{40}", s["git_commit"])),
        "training git",
    )
    expected = paper.STUDIES[plan.study].status
    _check(s.get("evaluation_status") == expected, "evaluation_status")
    best = s["best"]
    _check(
        best["sps"] == s["sps"] == plan.channel.signal.sps_sim
        and best["scale"] == s["scale"] == plan.training.scale,
        "sps/scale",
    )
    if plan.model.model == "pino_link":
        stops = _spans(s, path, plan)
        stop, unconverged = stops[-1], any(stop != "early_stopping" for stop in stops)
    else:
        _replay(s, path, plan)
        summary.check_selection(s, plan.model, plan.training, plan.channel)
        # Stage 2 of Seq2Seq always runs a fixed share of stage 1, so stage 1 decides.
        stops = [stage["stop_reason"] for stage in s["stages"]]
        stop, unconverged = stops[0], stops[0] != "early_stopping" or stops[-1] == "time_limit"
    _check(
        s["stop_reason"] == ("time_limit" if "time_limit" in stops else stop)
        and s["possibly_unconverged"] is unconverged,
        "stop_reason",
    )
    return s


def _energies(row: Record) -> tuple[float, float]:
    error, signal = row["sum_sq_error"], row["sum_sq_signal"]
    _check(0 <= error < math.inf and 0 < signal < math.inf, "error/signal")
    return error, signal


def _nmse(rows: list[Record], spans: Sequence[int]) -> list[float]:
    _check([r["span"] for r in rows] == list(spans), "NMSE spans")
    for row in rows:
        error, signal = _energies(row)
        _check(math.isfinite(row["nmse"]) and row["nmse"] == error / signal, "NMSE")
    return [r["nmse"] for r in rows]


def _quiet_nmse(r: Record, plan: PaperPlan, spans: Sequence[int]) -> list[float]:
    rows = r["chained_without_ase"]
    values = _nmse(rows, spans)
    # Each noiseless EDFA exactly restores the span loss. Before any EDFA the
    # reference energy is therefore the stored launch energy divided by its gain.
    split = data.load_span_split(plan.dataset_id, r["power_dbm"], "test", arrays=("x",))
    launch = split.x[:, 0].astype(np.complex128)
    expected = float(np.sum(np.abs(launch) ** 2)) / plan.channel.span_gain
    # Allow accumulated complex128 FFT roundoff over up to 40,000 SSFM steps.
    _check(
        all(math.isclose(row["sum_sq_signal"], expected, rel_tol=1e-8) for row in rows),
        "noiseless reference energy",
    )
    return values


def _kno_nmse(r: Record, plan: PaperPlan) -> float:
    spans = range(1, 21)
    _nmse(r["one_step"], spans)
    values = _nmse(r["chained"], spans)
    # Both metrics use the very same stored pre-EDFA field. Also bind them to
    # the hash-verified test data so replacing both rows cannot change the power.
    split = data.load_span_split(plan.dataset_id, r["power_dbm"], "test", arrays=("y",))
    for i, (one, chain) in enumerate(zip(r["one_step"], r["chained"], strict=True)):
        y = split.y[:, i].astype(np.complex128)
        expected = float(np.sum(np.abs(y) ** 2))
        _check(
            one["sum_sq_signal"] == chain["sum_sq_signal"]
            and math.isclose(chain["sum_sq_signal"], expected, rel_tol=1e-12),
            f"KNO reference energy span {i + 1}",
        )
    return values[-1]


def _delta(pol: Record) -> float | None:
    for side in ("reference", "model"):
        r = pol[side]
        error, signal = _energies(r)
        _check(
            math.isclose(r["snr_db"], 10 * math.log10(signal / error), abs_tol=1e-12)
            if error
            else r["snr_db"] is None,
            "SNR",
        )
    ref, model = pol["reference"], pol["model"]
    _check(ref["sum_sq_signal"] == model["sum_sq_signal"], "CDC signal")
    delta = summary._difference(model["snr_db"], ref["snr_db"])
    _check(pol["delta_snr_db"] == delta, "delta_snr_db")
    return delta


def _records(path: Path, plan: PaperPlan, s: Record) -> list[Record]:
    """The evaluator's record of every stored test power: this run, these frames, best.pt."""
    test = plan.dataset.splits["test"]
    records = []
    for dbm in test.powers_dbm:
        r = _read(path / power_dir(dbm) / "metrics.json")
        _check(
            r["method"] == path.name and r["track"] == "paper" and r["power_dbm"] == dbm,
            "method/track/power",
        )
        _check(
            r["dataset_id"] == plan.dataset_id
            and r["split"] == "test"
            and (r["n_frames"], r["n_symbols_per_frame"], r["n_spans"])
            == (test.frames, test.symbols, plan.channel.fiber.n_spans),
            "test dataset/dimensions",
        )
        # The evaluator of study 13 is shared with the common conditions and names neither.
        named = plan.study == 13 or (
            r["study_id"] == plan.study and r["ase"] is plan.channel.amplifier.ase
        )
        _check(named, "study/ASE")
        prov = r["provenance"]
        _check(
            prov["git_commit"] == s["git_commit"]
            and prov["git_dirty_src"] is False
            and prov["checkpoint"] == "best.pt"
            and s["best"].items() <= prov.items(),
            "metrics provenance",
        )
        records.append(r)
    return records


class Run(NamedTuple):
    info: Record
    records: list[Record]  # empty unless the run is complete and its files passed the checks
    plan: PaperPlan


type Values = dict[str, tuple[float | None, str]]  # point -> value and note


def _bilstm(run: Run) -> Values:
    values: Values = {}
    for point, power, r in zip(WDM, MW, run.records, strict=True):
        _check(
            r["figure_table"] == "図3(b)"
            and r["n_channels"] == 5
            and r["distance_km"] == 400
            and math.isclose(r["power_mw_per_channel"], power, rel_tol=1e-12)
            and math.isclose(10 ** (r["power_dbm"] / 10), power, rel_tol=1e-12),
            "図3(b) conditions",
        )
        (nmse,) = _quiet_nmse(r, run.plan, [5])
        values[point] = nmse, ""
    return values


def _co_lstm(run: Run) -> Values:
    (r,) = run.records
    refs = r["reported_values"]
    _check(
        r["power_dbm"] == 0
        and refs["delta_snr_db"]
        == dict(
            source="R", figure_table="§5.1.2", metric="SNR差", relation="<", value=0.5, unit="dB"
        )
        and refs["chained_without_ase"]
        == dict(source="原報", figure_table="図4", metric="NMSE", ase=False, csv_row=None),
        "reported_values",
    )
    values: Values = {
        point: (nmse, "")
        for point, nmse in zip(QUIET, _quiet_nmse(r, run.plan, (10, 20)), strict=True)
    }
    for km, cdc in zip(KM, r["transmission"]["cdc"], strict=True):
        _check(
            cdc["distance_km"] == km == cdc["span"] * 80
            and cdc["guard_symbols"] == evaluate.GUARD_SYMBOLS,
            "CDC distance/guard",
        )
        for pol in "XY":
            delta = _delta(cdc["polarizations"][pol])
            values[f"{km} km {pol}"] = delta, "誤差和ゼロでSNR差が未定義" if delta is None else ""
    return values


def _kno(run: Run) -> Values:
    plan = run.plan
    test, spans = plan.dataset.splits["test"], plan.channel.fiber.n_spans
    values: Values = {}
    for point, power, r in zip(KNO, DBM, run.records, strict=True):
        _check(r["power_dbm"] == power and spans == 20, "KNO conditions")
        _check(
            r["transmission_frames"]
            == dict(
                dataset_id=plan.dataset_id,
                n_frames=test.frames,
                n_symbols_per_frame=test.symbols,
                q_dataset_status="no separate Q dataset",
            ),
            "transmission_frames",
        )
        values[point] = _kno_nmse(r, plan), ""
        count = r["complexity"]
        summary._complexity(count, "span", test.symbols, spans)
        for key, v in (("共有モデル", count["window"]["params"]), ("全20段", count["total"])):
            _check(0 < v < math.inf and values.setdefault(key, (v, ""))[0] == v, "KNO complexity")
    return values


def _jobs(root: Path, plan: PaperPlan) -> list[Record]:
    """This plan's rows in all queue records, oldest first."""
    rows = []
    for path in sorted((root.parents[1] / "logs").glob("fwd78-paper-*.json")):
        for job in json.loads(path.read_text()):
            if (job["study"], job["name"]) == (plan.study, plan.model.name):
                run_dir = Path(job["run_dir"]).resolve()
                _check(run_dir == (root / plan.model.name).resolve(), "queue run_dir")
                rows.append(job)
    return sorted(rows, key=lambda job: datetime.fromisoformat(job["started"]))


def _queued(jobs: list[Record], exists: bool) -> tuple[Record | None, str]:
    """The completed training, or why there is none. The newest row of the plan decides.

    ``skipped_complete`` repeats the checks of an earlier job, so it only confirms one."""
    if not jobs:
        return None, "キュー記録なし" if exists else ""
    newest = jobs[-1]
    state = f"キュー {newest['action']}={newest['status']}"
    done = [j for j in jobs if (j["action"], j["status"]) == ("train", "complete")]
    if newest["action"] == "train" and newest["status"] in ("complete", "skipped_complete"):
        if done:
            return done[-1], ""
        state += "、complete の記録なし"
    return None, state if exists else state + "、run未作成"


def _run(root: Path, plan: PaperPlan) -> Run:
    path = root / plan.model.name
    info = dict(
        run_id=path.name,
        dataset_id=plan.dataset_id,
        git_commit="",
        updates="",
        stop_reason="",
        possibly_unconverged="",
        status="未完了",
        run_reason="",
    )
    records: list[Record] = []
    try:
        jobs = _jobs(root, plan)
        job, info["run_reason"] = _queued(jobs, path.exists())
        if not jobs and not path.exists():
            info.update(status="未実施", run_reason="run・キュー記録なし")
        if job is None:
            return Run(info, records, plan)
        status = _read(path / "run_status.json")
        _check(status["run"] == path.name and status["track"] == "paper", "run_status identity")
        if status["status"] != "complete":
            info["run_reason"] = f"run_status={status['status']}"
            return Run(info, records, plan)
        s = _training(path, plan)
        _check(
            job["exit_code"] == 0
            and job["git_commit"] == s["git_commit"]
            and Path(job["dataset_dir"]).resolve()
            == (default_dataset_root() / plan.dataset_id).resolve(),
            "queue train",
        )
        if not (summary.DATASETS / plan.dataset_id / "manifest.json").is_file():
            info["run_reason"] = f"追跡する manifest.json なし（datasets/{plan.dataset_id}/）"
            return Run(info, records, plan)
        _check_teachers(plan)
        records = _records(path, plan, s)
    except FileNotFoundError as exc:
        info["run_reason"] = f"記録欠落 {Path(exc.filename).name}"
    except INVALID as exc:
        info.update(status="除外", run_reason=f"記録不整合 {exc}")
    else:
        info.update(
            status="完了",
            git_commit=s["git_commit"],
            updates=s["updates"],
            stop_reason=s["stop_reason"],
            possibly_unconverged=s["possibly_unconverged"],
        )
    return Run(info, records, plan)


class Study(NamedTuple):
    plans: tuple[str, ...]
    measure: Callable[..., Values]  # all points of the run or runs that a rule names


# A new study needs its line here, its measure and one rule for each of its ledger rows.
STUDIES = {
    13: Study((PLANS[13],), _kno),
    9: Study((PLANS[9],), _co_lstm),
    3: Study((PLANS[3],), _bilstm),
}


def _measure(measure: Callable[..., Values], runs: Sequence[Run]) -> tuple[Record, Values]:
    """The values behind one comparison, or none with the reason of the first obstacle."""
    infos = [run.info for run in runs]
    done = [i for i in infos if i["status"] == "完了"]
    info = {k: " + ".join(dict.fromkeys(str(i[k]) for i in infos)) for k in infos[0]}
    if len(infos) == 1:
        info = dict(infos[0])
    if len(done) == len(infos):
        try:
            return info, measure(*runs)
        except INVALID as exc:
            info.update(status="除外", run_reason=f"記録不整合 {exc}")
    elif len(infos) > 1:
        failed = [i for i in infos if i["status"] != "完了"]
        info["status"] = failed[0]["status"]
        info["run_reason"] = "、".join(f"{i['run_id']}: {i['run_reason']}" for i in failed)
    info.update(dict.fromkeys(("git_commit", "updates", "stop_reason", "possibly_unconverged"), ""))
    return info, {}


def _range(relation: str, measured: float, reported: float) -> str:
    if relation == "≈":
        return "許容幅不明"
    within = {
        "<": measured < reported,
        "≤": measured <= reported,
        ">": measured > reported,
        "=": measured == reported,
    }[relation]
    return "範囲内" if within else "範囲外"


def _rows(ref: Record, rule: Rule, info: Record, values: Values) -> list[Record]:
    """One ledger row, or a row without a number, at every test point of a rule."""
    rows = []
    for point in rule.points or ("",):
        measured, note = values[point] if point and values else (None, "")
        judgment, numeric = info["status"], ""
        if measured is not None and ref["value"]:
            compared = abs(measured) if ref["metric"] == "SNR差" else measured
            numeric = _range(ref["relation"], compared, float(ref["value"]))
            judgment = "参考" if rule.caveat else numeric
        elif values:
            judgment = "比較不可"
        rows.append(
            dict(
                ref,
                **info,
                point=point,
                measured=measured,
                numeric_range=numeric,
                judgment=judgment,
                reason="。".join(filter(None, (rule.caveat, note))),
            )
        )
    return rows


def collect(root: Path) -> list[Record]:
    runs = {n: _run(root, paper.load_plan(n)) for study in STUDIES.values() for n in study.plans}
    with (repo_root() / "docs/forward/reported_values.csv").open(encoding="utf-8") as stream:
        sources = list(csv.DictReader(stream))
    rules = RULES.copy()
    measured: dict[tuple[str, ...], tuple[Record, Values]] = {}
    rows = []
    for ref in sources:
        number = int(ref["study_id"])
        if number not in STUDIES:
            rows.append(
                dict(
                    ref,
                    point="",
                    measured="",
                    numeric_range="",
                    judgment="未実施",
                    reason="先行3研究の対象外",
                    status="未実施",
                )
            )
            continue
        study, metric = STUDIES[number], ref["metric"]
        key = (number, ref["source"], ref["figure_table"], ref["condition"], metric, ref["unit"])
        _check(key in rules, f"unknown or duplicate ledger row: {key}")
        if number == 9 and metric == "SNR差":
            _check(ref["relation"] == "<" and float(ref["value"]) == 0.5, "R §5.1.2")
        pairs = [(ref, rule) for rule in rules.pop(key)]
        if extra := EXTRA.get(key):
            pairs.append(({**ref, **extra[0]}, extra[1]))
        for source, rule in pairs:
            names = rule.plans or study.plans[:1]
            if names not in measured:
                measured[names] = _measure(study.measure, [runs[n] for n in names])
            rows += _rows(source, rule, *measured[names])
    _check(not rules, f"missing ledger rows: {list(rules)}")
    return rows


def _figure(rows: list[Record]) -> Figure:
    fig = Figure(figsize=(11.6, 3.9), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.09)
    panels = (
        (13, KNO, "KNO  ·  1600 km", "電力 [dBm]", "累積電界 NMSE", "抄録の上限"),
        (9, CDC, "Co-LSTM  ·  0 dBm", "距離 [km] ／ 偏波", "|ΔSNR| [dB]", "総説の上限"),
        (3, WDM, "FDD-BiLSTM  ·  400 km", "電力 [mW/ch]", "無 ASE 全帯域 NMSE", "図3(b)"),
    )
    fig.suptitle("論文条件の部分再現　｜　条件差を含む参考比較", fontsize=14)
    for ax, (study, points, name, x, y, label) in zip(fig.subplots(1, 3), panels, strict=True):
        group = {r["point"]: r for r in rows if r["study_id"] == str(study)}
        data = [group[p] for p in points]
        ref = [float(r["value"]) for r in data]
        measured = [abs(r["measured"]) if r["measured"] is not None else None for r in data]
        ax.set_title(f"{study}   {name}", fontsize=11, loc="left")
        ax.set_xticks(
            range(len(points)),
            [p.replace(" km", "") if study == 9 else p.split()[0] for p in points],
        )
        ax.set(xlabel=x, ylabel=y, xlim=(-0.4, len(points) - 0.6))
        ax.grid(axis="y", alpha=0.22)
        if study == 3:
            ax.plot(ref, "s--", color="#bb5218", mfc="white", label=label)
        else:
            ax.axhline(ref[0], color="#bb5218", ls="--", label=f"{label} < {ref[0]}")
        if any(v is not None for v in measured):
            ax.plot(measured, "o", color="#00617a", label="測定")
        else:
            status = data[0]["status"]
            ax.text(
                0.5,
                0.74,
                "SNR差未定義" if status == "完了" else status,
                transform=ax.transAxes,
                ha="center",
                color="#42515d",
                bbox=dict(facecolor="white", edgecolor="none"),
            )
        if study != 9 and 0 not in measured:
            ax.set_yscale("log")
        else:
            ax.set_ylim(bottom=0)
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.22), ncols=2, fontsize=9, frameon=False
        )
    return fig


def _readme(rows: list[Record]) -> str:
    lines = []
    for study, name in PLANS.items():
        group = [r for r in rows if r["study_id"] == str(study)]
        first = group[0]
        if first["status"] != "完了":
            result = first["run_reason"]
        else:
            scored = [r for r in group if r["numeric_range"]]
            result = (
                "、".join(
                    f"{r['point']} {r['measured']:.5g}"
                    for r in scored
                    if r["point"] in KNO + CDC + WDM
                )
                or "SNR差未定義"
            )
            bounds = [r for r in scored if r["relation"] == "<"]
            if bounds:
                n = sum(r["numeric_range"] == "範囲内" for r in bounds)
                metric = "ΔSNR の絶対値が " if study == 9 else ""
                result += f"（{metric}{bounds[0]['value']} 未満 {n}/{len(bounds)} 点）"
            if first["possibly_unconverged"]:
                result += "。上限停止、収束未確認"
        lines.append(f"| {study} {name} | {first['status']} | {result} |")
    table = "\n".join(lines)
    return f"""# 論文条件での順方向伝搬（部分再現）

| 研究・run ID | 状態 | 終端電界 NMSE（研究9は CDC 後の ΔSNR、dB） |
| --- | --- | --- |
{table}

![原報・総説の値と独立 test での測定値](comparison.svg)

青丸が測定値、橙は原報・総説の上限または図3(b)の値。NMSE は無次元で、
全フレーム・両偏波の誤差エネルギーの和を精密 SSFM の電界エネルギーの和で割った。
左右は対数軸（ゼロを含む場合は線形）、中央は差の絶対値で、表と
[CSV](summary.csv) には符号付きのモデル − 精密 SSFM を残した。

## 比較の限界

[再現計画](../../../docs/forward/paper.md)に沿って伝送・教師・構成・学習・評価が
すべて一致した場合だけを条件一致と呼ぶ。今回は一部を復元して差を明記した部分再現。
全件で共通の Adam と正規化 MSE、学習 seed 0 を使用。validation の1段誤差で選んだ
重みで各電力2フレームの独立 test を評価する。ばらつきや差の原因は特定できない。
共通条件での順位付けには使わない。

- **13 KNO** は 28 GBd・16QAM、80 km × 20。単波・4 sps・全段共有を仮定し、
  分散傾斜を省略。共通の核・損失・学習率探索を用いた。抄録の正規化 MSE < 0.0035 に
  同一 ASE での累積電界 NMSE を併記。表Vの MSE 0.0033 は分母不明で比較不可。
  表IVの全段実乗算と表Vのパラメータ数は計数範囲・構成に差があり参考。
- **9 Co-LSTM** は 32 GBd・16QAM、0 dBm。系列長を 13000 から 16384 に変更。
  幅80、窓5または13、512出力ごとの状態リセットと共通 ASE 注入を仮定した。
  各距離で両端各1024シンボルを除外。総説 R §5.1.2 の SNR 差 < 0.5 dB は複数変調の目安。
  図4の無 ASE 累積 NMSE は原報の数値がなく、総説の nMSE < 0.02 と分けた。
- **3 FDD-BiLSTM** は図3(b)の5波・400 km・無 ASE、波長当たり5電力で全帯域を評価。
  第1段だけで学習。間隔を 49.998779296875 GHz に近似し PMD を省略。
  10 sps、幅80、γ=1.3 W⁻¹ km⁻¹ を仮定し、Smooth L1・300 epoch から共通の学習条件に変更。

## CSV と再生成

[原報値](../../../docs/forward/reported_values.csv)の全行を保持し、
対応点ごとに point と measured を追記。numeric_range は数値だけの照合で、
「<」は厳密な未満、「=」は記載値との一致、「≈」は許容幅不明として判定を保留する。
条件差や未確認事項があれば judgment は「参考」。機器差などは reason を参照。
対象外や記録なしは未実施、生成中・実行中・失敗・記録欠落は未完了、不整合は除外。
run_reason に理由を残し、全電力の検査を通るまで測定値を空欄にする。
run_id と dataset_id は計画上の識別子、git_commit は採用した実行の版。

リポジトリ直下で実行する。日本語フォント（Noto Sans CJK JP 等）が必要。
集計は全候補・全検証時点の電力別 NMSE から選択スコアを再計算する。
[追跡した manifest](../../../datasets/) と実行側の全分割・全電力の配列ハッシュを照合し、
test の HDF5 から分母の確認に使う配列だけを読み、ハッシュを検証する。
研究13は各段の教師出力 y と1段・累積の両記録、研究3・9は送信場 x と
スパン損失から求めた無 ASE の基準エネルギーを照合する。重みの読込や推論は行わない。
別ディレクトリに出し、キューの進行や版の違いを確認する。

```bash
main=/home/kamimura/projects/optical-comm-lab
out=$(mktemp -d)
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/src"
export NLC_OUTPUTS_ROOT="$main/outputs" NLC_DATASET_ROOT="$main/datasets"
"$main/.venv-nlc/bin/python" -m optical_comm.forward.paper_summary --out "$out"
diff -ru reports/forward/paper "$out"
```
"""


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reports/forward/paper"))
    parser.add_argument("--png", action="store_true", help="also save a PNG preview")
    args = parser.parse_args(argv)
    root = runner.outputs_root() / "paper"
    out = args.out.resolve()
    _check(not out.is_relative_to(root.resolve()), "cannot write into the paper runs")
    rows = collect(root)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as temp:
        stage = Path(temp)
        (stage / "README.md").write_text(_readme(rows), encoding="utf-8")
        with (stage / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
            fields = list(dict.fromkeys(k for row in rows for k in row))
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        with rc_context(
            {
                "font.family": summary._font(),
                "svg.fonttype": "none",
                "svg.hashsalt": "forward-paper",
            }
        ):
            fig = _figure(rows)
            svg = stage / "comparison.svg"
            fig.savefig(svg, metadata={"Date": None})
            # Matplotlib emits trailing spaces in multi-line SVG paths.
            svg.write_text(
                re.sub(r"[ \t]+\n", "\n", svg.read_text(encoding="utf-8")), encoding="utf-8"
            )
            if args.png:
                fig.savefig(stage / "comparison.png", dpi=140)
        for path in stage.iterdir():
            path.replace(out / path.name)


if __name__ == "__main__":
    main()
