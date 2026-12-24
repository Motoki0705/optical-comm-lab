"""Read the fixed common test runs, without loading checkpoints or rerunning inference."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import warnings
from collections import Counter
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Literal

import numpy as np
from matplotlib import font_manager, rc_context
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionStyle
from matplotlib.path import Path as PlotPath
from matplotlib.transforms import Bbox
from scipy.optimize import linear_sum_assignment

from optical_comm.data.storage import canonical_json, read_manifest, repo_root
from optical_comm.evaluation.metrics import ber_report, q_from_ber
from optical_comm.forward import runner, timing, train
from optical_comm.forward.data import ForwardDatasetConfig, SplitSpec, dataset_id_for, power_dir
from optical_comm.forward.evaluate import (
    GUARD_SYMBOLS,
    PAPER_TARGET_BER,
    fixed_dbp,
    loaded_q_status,
    paired_difference,
)
from optical_comm.forward.link import ForwardLink
from optical_comm.forward.models import MODELS
from optical_comm.forward.models.ssfm import span_parameters
from optical_comm.simulation.config import ChannelConfig, load_channel_config

type Record = dict[str, Any]
PHYSICS = ("precise", "linear", "ssfm1", "ssfm2", "ssfm4", "ssfm8")
LINK = ("direct_bilstm", "cgan")
POWERS = (0, 3, 6)
WAVE = "fwd_sc_dp16qam_32gbd_20x80km-b0a21cf13978"
Q64 = "fwd_sc_dp16qam_32gbd_20x80km_q64-438f34ab7fb0"
DATASETS = repo_root() / "datasets"
COST = "real_mults_per_pol_symbol"
# Validation metric that ranks the checkpoints. All other models use the span "nmse".
SELECTION_METRICS = {
    "direct_bilstm": "received_nmse",
    "direct_bilstm_sp": "received_nmse",
    "cgan": "abs_delta_snr_db",
    "cgan_sp": "received_power_nmse",
}
RX_FIELDS = (
    "delta_snr_db delta_q_db delta_q_status delta_q_low95_db delta_q_high95_db "
    "loaded_delta_q_db loaded_status loaded_reference_ber"
).split()
FIELDS = [
    *(
        "method power_dbm family derivative comparison run_dir exclusion_reason git_commit "
        "invocation dataset_id q_dataset_id root_seed seed selected_window selected_pad "
        "selected_steps learning_rate "
        "updates stop_reason main_wall_time_s wall_time_s train_gpu_s"
    ).split(),
    COST,
    "params",
    *(f"{rx}_{key}" for rx in runner.RECEIVERS for key in RX_FIELDS),
    *(
        "one_step_nmse chained_nmse_20 received_nmse propagation_s chain_s "
        "propagation_speedup chain_speedup peak_extra_memory_bytes"
    ).split(),
]


def _check(ok: bool, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def _read(path: Path) -> Record:
    record = json.loads(path.read_text(encoding="utf-8"))
    _check(isinstance(record, dict), f"invalid object in {path.name}")
    return record


@dataclass(frozen=True)
class _Conditions:
    channel: ChannelConfig
    root_seed: int
    wave: SplitSpec
    q: SplitSpec


def _conditions() -> _Conditions:
    # Read the versioned manifests, independent of the mutable data-generation YAML.
    wave_manifest = read_manifest(DATASETS / WAVE)
    q_manifest = read_manifest(DATASETS / Q64)
    wave = ForwardDatasetConfig.from_mapping(wave_manifest["config"])
    q = ForwardDatasetConfig.from_mapping(q_manifest["config"])
    channel = load_channel_config(wave.channel)
    for name, manifest, cfg in ((WAVE, wave_manifest, wave), (Q64, q_manifest, q)):
        _check(manifest["dataset_id"] == name == dataset_id_for(cfg, channel), "manifest ID")
    _check(wave.channel == q.channel and wave.root_seed == q.root_seed, "Q dataset")
    return _Conditions(channel, wave.root_seed, wave.splits["test"], q.splits["test"])


def check_selection(
    s: Record, spec: train.ModelSpec, cfg: train.TrainingConfig, channel: ChannelConfig
) -> None:
    # run_training records the original spec, then injects physics and materializes
    # the model's dataclass defaults before it writes each candidate.
    _check(canonical_json(s["model"]) == canonical_json(asdict(spec)), "model spec")
    config_class = MODELS[spec.model][1]
    expected: list[tuple[str, float]] = []
    for config in spec.candidates():
        if spec.model in train.PHYSICS_MODELS:
            config["physics"] = span_parameters(channel, cfg.scale)
        params = canonical_json(asdict(config_class(**config)))
        expected.extend((params, rate) for rate in cfg.learning_rates)
    _check(bool(s.get("candidates")) and bool(s.get("stages")), "missing selection history")
    actual = [(canonical_json(c["config"]), c["learning_rate"]) for c in s["candidates"]]
    _check(Counter(actual) == Counter(expected), "candidate grid")

    _check(
        all("validation" in c or c.get("stop_reason") == "diverged" for c in s["candidates"]),
        "missing candidate validation",
    )
    viable = [c for c in s["candidates"] if "validation" in c]
    _check(
        bool(viable) and all(math.isfinite(c["validation"]["score"]) for c in viable),
        "candidate validation",
    )
    chosen = min(viable, key=lambda c: c["validation"]["score"])
    _check(chosen == s["selected"], "selected candidate is not validation minimum")
    stages = s["stages"]
    names = [stage["stage"] for stage in stages]
    _check(
        names == ["main"] or (spec.model in train.SEQ_MODELS and names == ["main", "transfer"]),
        "training stages",
    )
    rate = chosen["learning_rate"]
    rates = {"main": rate, "transfer": rate * cfg.transfer_lr_ratio}
    best = s["best"]
    _check(best["stage"] in names and best["model"] == spec.model, "best stage/model")
    for stage in (*stages, best):
        _check(
            stage["config"] == chosen["config"] and stage["learning_rate"] == rates[stage["stage"]],
            "stage config/learning_rate",
        )

    # Match the tolerances used by _Trainer.fit when it reloads best.pt.
    before = best["validation"]
    after = s["reload_check"]["validation"]
    metric = SELECTION_METRICS.get(spec.model, "nmse")
    _check(
        before.keys() == after.keys() == {"score", metric}
        and before[metric].keys() == set(map(str, cfg.powers_dbm))
        and train.validation_matches(before, after),
        "reload_check validation",
    )


def _training(path: Path, channel: ChannelConfig) -> tuple[Record, Record]:
    _check(path.is_dir(), "missing run directory")
    status = _read(path / "run_status.json")
    _check(status["status"] == "complete", f"run_status={status['status']}")
    s = _read(path / "train_summary.json")
    _check(s["run"] == s["model"]["name"] == path.name == status["run"], "run/model")
    # TrainingConfig accepts tuples, which the run JSON stores as lists.
    training = train.load_training_config()
    expected = json.loads(json.dumps(asdict(training)))
    _check(s["training"] == expected, "training config/seed")
    _check(s["exception"] is None, f"training exception {s['exception']}")
    _check(s["reload_check"]["matched"] is True, "reload_check failed")
    _check(s["dataset_id"] == WAVE and s["track"] == "common", "training dataset/track")
    _check(s["device"] == "cuda" and s["git_dirty_src"] is False, "training device/source")
    for name in ("best.pt", "last.pt", "train_log.jsonl"):
        file = path / name
        _check(file.is_file() and file.stat().st_size > 0, f"missing or empty {name}")

    spec = train.load_model_spec(repo_root() / "configs/forward/model" / f"{path.name}.yaml")
    check_selection(s, spec, training, channel)
    chosen = s["selected"]
    cfg = chosen["config"]
    _check(
        math.isfinite(s["wall_time_s"]) and s["wall_time_s"] >= s["main_wall_time_s"] > 0,
        "training time",
    )
    _check(s["stop_reason"] in ("early_stopping", "time_limit", "max_updates"), "stop_reason")
    _check(s["updates"] == sum(stage["updates"] for stage in s["stages"]) > 0, "updates")
    gpu = [stage.get("physics_gpu_s") for stage in s["stages"]]
    _check(all(v is None or (math.isfinite(v) and v >= 0) for v in gpu), "physics_gpu_s")
    return s, dict(
        seed=s["training"]["seed"],
        selected_window=2 * cfg["half_window"] + 1 if "half_window" in cfg else None,
        selected_pad=cfg.get("pad"),
        selected_steps=cfg.get("steps"),
        learning_rate=chosen["learning_rate"],
        updates=s["updates"],
        stop_reason=s["stop_reason"],
        main_wall_time_s=s["main_wall_time_s"],
        wall_time_s=s["wall_time_s"],
        train_gpu_s=sum(gpu) if None not in gpu else None,
    )


def _difference(a: float | None, b: float | None) -> float | None:
    return None if a is None or b is None else a - b


def _receiver(t: Record, comparison: str, q: SplitSpec) -> Record:
    model, ref = t["model"], t["reference"]
    delta = t[comparison]
    _check(delta == paired_difference(model, ref), f"{comparison} differences")
    _check(math.isfinite(delta["delta_snr_db"]), "delta_snr_db")
    # Same simultaneous 95% coverage as physics_summary.csv (Bonferroni).
    intervals = []
    for side in (model, ref):
        b = side["ber"]
        _check(b["bits"] == q.frames * (q.symbols - 2 * GUARD_SYMBOLS) * 8, "test bits")
        _check(side["q_is_lower_bound"] == (b["errors"] == 0), "Q bound")
        _check(side["q_db"] == ber_report(b["errors"], b["bits"])["q_db"], "Q/counts")
        intervals.append(ber_report(b["errors"], b["bits"], 0.975))
    a, b = intervals
    noise = t["noise_loaded"]
    target = noise["target_ber"]
    _check(target == PAPER_TARGET_BER, "target_ber")
    br = noise["ber_reference"]
    dq = noise["delta_q_db"]
    _check(0 <= br <= 1 and 0 <= noise["ber_model"] <= 1, "loaded BER")
    status = loaded_q_status(noise, b)
    if status in ("target_met", "undefined_q"):
        _check(dq == _difference(q_from_ber(noise["ber_model"]), q_from_ber(br)), "loaded Q")
    return dict(
        delta_snr_db=delta["delta_snr_db"],
        delta_q_db=delta["delta_q_db"],
        delta_q_status=delta["delta_q_status"],
        delta_q_low95_db=_difference(a["q_db_ci_low"], b["q_db_ci_high"]),
        delta_q_high95_db=_difference(a["q_db_ci_high"], b["q_db_ci_low"]),
        loaded_delta_q_db=dq if status == "target_met" else None,
        loaded_status=status,
        loaded_reference_ber=br,
    )


def _complexity(count: Record, family: str, symbols: int, spans: int) -> None:
    _check(
        count["unit"] == "real multiplications per polarization symbol, all spans"
        and count["n_spans"] == spans
        and count["n_symbols"] == symbols
        and count["total"] > 0,
        "complexity unit/dimensions",
    )
    if family == "physics":
        return  # Checked independently against physics_summary.csv.
    link = family == "link"
    parts = count["per_link" if link else "per_span"]
    keys = (
        ("network", "scaling", "linear_ase") if link else ("network", "scaling", "linear", "gain")
    )
    _check(
        set(parts) == (set(keys) if link else {*keys, "total"})
        and all(math.isfinite(parts[k]) and parts[k] >= 0 for k in keys),
        "complexity parts",
    )
    subtotal = sum(parts[k] for k in keys)
    if not link:
        _check(math.isclose(parts["total"], subtotal, rel_tol=1e-12), "per_span total")
    expected = subtotal if link else subtotal * spans
    _check(math.isclose(count["total"], expected, rel_tol=1e-12), "complexity total")


def _metrics(
    r: Record, row: Record, training: Record | None, reference: Record, conditions: _Conditions
) -> Record:
    p = row["power_dbm"]
    _check(r["method"] == row["method"] and r["power_dbm"] == p, "method/power_dbm")
    _check(r["track"] == ("common" if training else "common/physics"), "track")
    _check(r["dataset_id"] == WAVE and r["split"] == "test", "dataset_id/split")
    wave, q = conditions.wave, conditions.q
    spans = conditions.channel.fiber.n_spans
    _check(
        (r["n_frames"], r["n_symbols_per_frame"], r["n_spans"])
        == (wave.frames, wave.symbols, spans),
        "link",
    )
    _check(
        r["transmission_frames"]
        == dict(dataset_id=Q64, n_frames=q.frames, n_symbols_per_frame=q.symbols),
        "transmission_frames",
    )
    prov = r["provenance"]
    _check(bool(prov["git_commit"]) and prov["git_dirty_src"] is False, "git provenance")
    if training:
        _check(prov["git_commit"] == training["git_commit"], "git_commit")
        _check(
            prov["checkpoint"] == "best.pt" and training["best"].items() <= prov.items(),
            "checkpoint/validation",
        )
    count = r["complexity"]
    values = {
        COST: count["total"],
        "params": count["window"]["params"] if training else 0,
        "git_commit": prov["git_commit"],
    }
    _complexity(count, row["family"], wave.symbols, spans)
    _check(not training or values["params"] > 0, "params")
    comparison = row["comparison"]
    if row["family"] == "link":
        _check(r["comparison"] == comparison, "comparison")
        values["received_nmse"] = r["received_nmse"]
    else:
        for key in ("one_step", "chained"):
            _check([x["span"] for x in r[key]] == list(range(1, spans + 1)), f"{key} spans")
        one = r["one_step"]
        values["one_step_nmse"] = sum(x["sum_sq_error"] for x in one) / sum(
            x["sum_sq_signal"] for x in one
        )
        values["chained_nmse_20"] = r["chained"][-1]["nmse"]
    _check(all(v >= 0 for k, v in values.items() if "nmse" in k), "NMSE")
    _check(r["fixed_dbp"] == reference["fixed_dbp"], "fixed_dbp")
    for rx in runner.RECEIVERS:
        t = r["transmission"][rx]
        base = reference["transmission"][rx]
        _check(t["reference"] == base["reference"], f"{rx} reference")
        for key in ("noise_seed", "noise_sigma", "ber_reference"):
            _check(t["noise_loaded"][key] == base["noise_loaded"][key], f"{rx} {key}")
        for field, value in _receiver(t, comparison, q).items():
            values[f"{rx}_{field}"] = value

    _check(
        r["timing"]["n_symbols"] == wave.symbols and r["timing"]["n_spans"] == spans,
        "timing dimensions",
    )
    values.update(_timing(r["timing"], reference["timing"]))
    _check(all(math.isfinite(x) for x in values.values() if isinstance(x, float)), "nonfinite")
    return values


def _timing(t: Record, baseline: Record) -> Record:
    values: Record = {}
    _check(t["device"] == "cuda" and t["device_name"] == baseline["device_name"], "GPU")
    _check(t["precision"] == "torch.complex128", "timing setup")
    _check(t["warmup"] == timing.WARMUP and t["repeats"] == timing.REPEATS, "repeats")
    _check(t["peak_extra_memory_bytes"] > 0, "GPU memory")
    values["peak_extra_memory_bytes"] = t["peak_extra_memory_bytes"]
    for scope in ("propagation", "chain"):
        key = f"{scope}_s"
        samples = t[key]["all"]
        _check(
            len(samples) == timing.REPEATS and all(math.isfinite(v) and v > 0 for v in samples), key
        )
        values[key] = statistics.median(samples)
        _check(values[key] == t[key]["median"], f"{key} median")
        values[f"{scope}_speedup"] = baseline[key]["median"] / values[key]
    return values


def _invocations(path: Path) -> list[tuple[str, str, str]]:
    if not path.is_file():
        return []
    return re.findall(
        r"^\| `fwd78-physics-(\w+)-p(\d+)` \| `([a-f0-9]{32})` \|",
        path.read_text(encoding="utf-8"),
        re.MULTILINE,
    )


def _index_physics(root: Path) -> None:
    """Archive all physics jobs once, using host IDs observed independently of the metrics."""
    runs = _invocations(root / "run_log.md")
    ids = {(m, p): i for m, p, i in runs}
    expected = {(m, str(p)) for m in PHYSICS for p in POWERS}
    _check(
        ids.keys() == expected and len(runs) == len(set(ids.values())) == len(expected),
        "missing or duplicate physics invocation in run_log.md",
    )
    conditions = _conditions()
    refs = {}
    rows = []
    for method in PHYSICS:
        for p in POWERS:
            record = _read(root / "physics" / method / power_dir(p) / "metrics.json")
            if method == "precise":
                _check(
                    record["fixed_dbp"] == fixed_dbp(conditions.channel, p).to_dict(), "fixed_dbp"
                )
                refs[p] = record
            link = ForwardLink.build(conditions.channel, p, conditions.wave.symbols, "cpu")
            _check(record["complexity"] == runner.physics_count(method, link), "physics complexity")
            row = dict(method=method, power_dbm=p, family="physics", comparison="paired")
            values = _metrics(record, row, None, refs[p], conditions)
            rows.append(dict(**row, **values, invocation=ids[method, str(p)]))
    fields = [
        "method",
        "power_dbm",
        COST,
        *(f"{rx}_{key}" for rx in runner.RECEIVERS for key in RX_FIELDS),
        "one_step_nmse",
        "chained_nmse_20",
        "propagation_s",
        "chain_s",
        "propagation_speedup",
        "peak_extra_memory_bytes",
        "invocation",
    ]
    with TemporaryDirectory(dir=root) as directory:
        staged = Path(directory) / "physics_summary.csv"
        with staged.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fields, lineterminator="\n")
            writer.writeheader()
            for row in rows:
                row[COST] = int(row[COST])
                writer.writerow({key: row[key] for key in fields})
        (root / staged.name).hardlink_to(staged)


def _physics_row(
    index: list[Record], runs: list[tuple[str, str, str]], row: Record, values: Record
) -> None:
    """Join the archived physics table, including its host invocation, only on agreement."""
    matches = [
        entry
        for entry in index
        if entry["method"] == row["method"] and entry["power_dbm"] == str(row["power_dbm"])
    ]
    _check(len(matches) == 1, "missing or duplicate physics_summary.csv row")
    source = matches[0]
    for field, value in values.items():
        if field in ("git_commit", "params", "chain_speedup"):
            continue
        cell = source[field]
        if isinstance(value, (int, float)):
            _check(bool(cell) and float(cell) == value, f"physics_summary.csv mismatch in {field}")
        else:
            _check(cell == (value or ""), f"physics_summary.csv mismatch in {field}")
    invocation = source["invocation"]
    _check(
        bool(invocation) and sum(r["invocation"] == invocation for r in index) == 1,
        "empty or duplicate invocation in physics_summary.csv",
    )
    ids = [i for m, p, i in runs if m == row["method"] and p == str(row["power_dbm"])]
    _check(
        ids == [invocation] and sum(i == invocation for _, _, i in runs) == 1,
        "missing, duplicate or mismatched invocation in run_log.md",
    )
    values["invocation"] = invocation


def collect(root: Path) -> list[Record]:
    """Physics jobs are independent. Each training run must pass at all three powers."""
    table = root / "physics_summary.csv"
    index: list[Record] = []
    if table.is_file():
        with table.open(encoding="utf-8", newline="") as stream:
            index = list(csv.DictReader(stream))
    runs = _invocations(root / "run_log.md")
    conditions = _conditions()
    channel = conditions.channel
    root_seed = conditions.root_seed
    gpu = None
    models = sorted(p.stem for p in (repo_root() / "configs/forward/model").glob("*.yaml"))
    refs: dict[int, Record] = {}
    rows: list[Record] = []
    errors = (OSError, ValueError, KeyError, TypeError, ArithmeticError, AttributeError)
    for name in (*PHYSICS, *models):
        physical = name in PHYSICS
        path = (root / "physics" if physical else root) / name
        group: list[Record] = [
            dict(
                method=name,
                power_dbm=p,
                run_dir=str(path.resolve()),
                exclusion_reason="",
                family="physics" if physical else "link" if name in LINK else "span",
                derivative=not physical,
                comparison="unpaired" if name == "cgan" else "paired",
            )
            for p in POWERS
        ]
        rows.extend(group)
        try:
            training, meta = (None, {}) if physical else _training(path, channel)
        except errors as exc:
            for row in group:
                row["exclusion_reason"] = str(exc)
            continue

        pending: list[Record] = []
        for row in group:
            p = row["power_dbm"]
            try:
                record = _read(path / power_dir(p) / "metrics.json")
                if name == "precise":
                    _check(record["fixed_dbp"] == fixed_dbp(channel, p).to_dict(), "fixed_dbp")
                else:
                    _check(p in refs, "missing valid precise SSFM")
                device = record["timing"]["device_name"]
                _check(
                    isinstance(device, str)
                    and bool(device.strip())
                    and (gpu is None or device == gpu),
                    f"GPU mismatch ({device} vs {gpu})",
                )
                values = _metrics(record, row, training, refs.get(p, record), conditions)
                if physical:
                    _physics_row(index, runs, row, values)
                    if name == "precise":
                        if gpu is None:  # First valid precise in fixed power order.
                            gpu = device
                        refs[p] = record
                elif pending:
                    for key in (COST, "params"):
                        _check(pending[0][key] == values[key], f"inconsistent {key}")
                pending.append(values)
            except errors as exc:
                row["exclusion_reason"] = f"{power_dir(p)} {exc}"
                if not physical:
                    for member in group:
                        member["exclusion_reason"] = row["exclusion_reason"]
                    break
                pending.append({})
        else:
            for row, values in zip(group, pending, strict=True):
                if not row["exclusion_reason"]:
                    row.update(
                        meta, **values, dataset_id=WAVE, q_dataset_id=Q64, root_seed=root_seed
                    )
    # Include noncanonical --run names for audit, never as extra candidates.
    for entry in sorted(root.glob("*/run_status.json")):
        if entry.parent.name not in models:
            rows.extend(
                dict(
                    method=entry.parent.name,
                    power_dbm=p,
                    run_dir=str(entry.parent.resolve()),
                    exclusion_reason="noncanonical common run name",
                )
                for p in POWERS
            )
    return rows


MARKERS = {0: "o", 3: "^", 6: "s"}
FAMILIES: dict[str, tuple[Literal["full", "none", "left"], str, str]] = {
    "physics": ("full", "#244561", "物理基準"),
    "span": ("none", "#007765", "派生・スパン型"),
    "link": ("left", "#b14319", "派生・全区間型"),
}
PLOTS = {
    "complexity": (COST, "実数乗算数 [回 / 復元位置]"),
    "gpu": ("propagation_s", "GPU 伝搬時間 propagation_s [秒 / フレーム]"),
    "loaded": (COST, "実数乗算数 [回 / 復元位置]"),
}

# Keep letters stable across figures and as more common runs finish (README §4).
METHOD_NAMES = {
    "precise": "精密 SSFM",
    "linear": "線形",
    "ssfm1": "SSFM1",
    "ssfm2": "SSFM2",
    "ssfm4": "SSFM4",
    "ssfm8": "SSFM8",
    "bilstm": "非分離 BiLSTM",
    "transformer": "Transformer",
    "deeponet": "DeepONet",
    "seno": "SENO",
    "fno": "FNO",
    "kno": "KNO",
    "fdd_bilstm": "FDD-BiLSTM",
    "fdd_transformer": "FDD-Transformer",
    "seq2seq_fdd": "Seq2Seq-FDD",
    "co_lstm": "Co-LSTM",
    "ofdm_transformer": "OFDM Transformer（単一キャリア版）",
    "param_seq2seq": "電力符号付き Seq2Seq-FDD",
    "learned_ssfm": "Learned SSFM",
    "ssfm_fno": "S-SSFM＋FNO",
    "pino": "PINO",
    "direct_bilstm": "直接 BiLSTM",
    "cgan": "CGAN",
}
LETTERS = {
    "precise": "A",
    "linear": "B",
    "ssfm1": "C",
    "ssfm2": "D",
    "ssfm4": "E",
    "ssfm8": "F",
    "bilstm": "G",
    "transformer": "H",
    "deeponet": "I",
    "seno": "J",
    "fno": "K",
    "kno": "L",
    "fdd_bilstm": "M",
    "fdd_transformer": "N",
    "seq2seq_fdd": "O",
    "co_lstm": "P",
    "ofdm_transformer": "Q",
    "param_seq2seq": "R",
    "learned_ssfm": "S",
    "ssfm_fno": "T",
    "pino": "U",
    "direct_bilstm": "V",
    "cgan": "W",
}


def _check_letters() -> None:
    _check(LETTERS.keys() == METHOD_NAMES.keys(), "method letter missing or unknown")
    _check(all(re.fullmatch("[A-Z]", code) for code in LETTERS.values()), "invalid method letter")
    _check(len(set(LETTERS.values())) == len(LETTERS), "duplicate method letter")


_check_letters()


def _power(p: int) -> str:
    return f"{p:+d} dBm" if p else "0 dBm"


# Separate rows for Q without a point estimate, in axes coordinates.
STRIP_Y = {p: -0.20 - 0.12 * i for i, p in enumerate(POWERS)}
type LabelGroups = dict[int | None, list[tuple[Line2D, str]]]


class _StripLeader(ConnectionStyle.Arc3):
    """Route between rows, entering both the label and the marker vertically."""

    def connect(self, posA: tuple[float, float], posB: tuple[float, float]) -> PlotPath:
        x, y = posA
        u, v = posB
        # Even on a long run, stay clear of the 6 pt label and 4 pt marker
        # half-heights. Scale the bends with the 16 pt separation at any DPI.
        step = (v - y) / 16
        return PlotPath(
            [posA, (x, y + 7 * step), (u, v - 5 * step), posB],
            [PlotPath.MOVETO, PlotPath.LINETO, PlotPath.LINETO, PlotPath.LINETO],
        )


type Leader = ConnectionStyle.Arc3 | ConnectionStyle.Angle
# Keep near-coincident powers legible without displacing measurements.
_MARKER_SIZE = 5
_STRIP_SIZE = 3.5
_MARKER_GAP = _MARKER_SIZE / math.sqrt(2)  # Clear square corners.


def _label_layout(
    anchors: np.ndarray, cells: np.ndarray, costs: np.ndarray, shared: np.ndarray
) -> tuple[np.ndarray, list[Leader]]:
    """Check the actual connector shapes and reassign obstructed leaders."""
    # Allow 0.1 pt for rounding when Matplotlib clips a path in display pixels.
    half = _MARKER_SIZE / 2 + 0.1
    markers = [Bbox.from_bounds(x - half, y - half, 2 * half, 2 * half) for x, y in anchors]
    coincident = (anchors[:, None] == anchors).all(axis=2)
    straight = ConnectionStyle.Arc3()
    vertical = ConnectionStyle.Angle(angleA=0, angleB=90)
    horizontal = ConnectionStyle.Angle()
    penalty = costs[np.isfinite(costs)].max() + 1
    best_count = len(anchors) + 1
    for _ in range(16):
        slots = linear_sum_assignment(costs)[1]
        boxes = [Bbox.from_bounds(x - 8, y - 6, 16, 12) for x, y in cells[slots]]
        styles: list[Leader] = []
        conflicts = []
        for i, slot in enumerate(slots):
            routes = (
                (horizontal, vertical, straight) if shared[i] else (straight, vertical, horizontal)
            )
            for route in routes:
                path = route(tuple(cells[slot]), tuple(anchors[i]), shrinkA=0, shrinkB=_MARKER_GAP)
                if not any(
                    (not coincident[i, j] and path.intersects_bbox(marker, filled=False))
                    or (i != j and path.intersects_bbox(boxes[j], filled=False))
                    for j, marker in enumerate(markers)
                ):
                    styles.append(route)
                    break
            else:
                conflicts.append((i, slot))
                styles.append(routes[0])
        if not conflicts:
            return slots, styles
        if len(conflicts) < best_count:
            best_count = len(conflicts)
            best = slots, styles
        # Avoid merely swapping two labels that point to the same location.
        for i, slot in conflicts:
            costs[coincident[i], slot] += penalty
    warnings.warn(f"{best_count} obstructed leaders remain after label placement", stacklevel=2)
    return best


def _point_labels(ax: Axes, points: list[tuple[Line2D, str]], *, strip: bool) -> None:
    """Assign labels to distinct cells in physical points, independent of export DPI."""
    if not points:
        return
    units = 72 / ax.figure.dpi
    width, height = np.asarray(ax.bbox.size) * units
    anchors = np.array(
        [
            (line.get_transform().transform(np.asarray(line.get_xydata())[0]) - ax.bbox.min) * units
            for line, _ in points
        ]
    )
    # At 8 pt the two characters fit in 16 x 12 pt. Reserve marker space
    # before assigning any labels, including for coincident measurements.
    # For coincident points, share a horizontal leader with vertical branches
    # to one row on either side. Two rows of 33 cells fit even 66 equal points.
    _, group, counts = np.unique(anchors, axis=0, return_inverse=True, return_counts=True)
    shared = counts[group] > 1
    xs = np.arange(10, width - 9, 16 if shared.any() else 17)
    row_step = 13
    clearance = 11
    if strip:
        ys = np.array([anchors[0, 1] - 16])
    else:
        ys = np.arange(9, height - 8, row_step)
    cells = np.array([(x, y) for y in ys for x in xs])
    offsets = cells[None, :, :] - anchors[:, None, :]
    costs = (offsets**2).sum(axis=2)
    blocked = (np.abs(offsets) < [13, clearance]).all(axis=2).any(axis=0)
    costs[:, blocked] = np.inf
    if shared.any() and not strip:
        # Prefer the nearest clear row above and below. Keep other cells
        # available if a neighbouring group occupies those rows.
        dy = np.abs(offsets[:, :, 1])
        outside = (dy < clearance) | (dy >= clearance + row_step)
        costs[shared[:, None] & outside] += width**2 + height**2
    if strip:
        # Minimum squared distance preserves the order along the strip.
        _, slots = linear_sum_assignment(costs)
        styles: list[Leader] = [_StripLeader()] * len(points)
    else:
        slots, styles = _label_layout(anchors, cells, costs, shared)
    for index, slot in enumerate(slots):
        line, code = points[index]
        ax.annotate(
            code,
            xy=np.asarray(line.get_xydata())[0],
            xycoords=line.get_transform(),
            xytext=tuple(offsets[index, slot]),
            textcoords="offset points",
            annotation_clip=False,
            ha="center",
            va="center",
            fontsize=8,
            color=line.get_color(),
            gid=f"label-{line.get_gid()}",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.3),
            arrowprops=dict(
                arrowstyle="-",
                connectionstyle=styles[index],
                lw=0.6,
                color=line.get_color(),
                shrinkA=0,
                shrinkB=_STRIP_SIZE / 2 + 0.5 if strip else _MARKER_GAP,
            ),
        )


def _panel(ax: Axes, rows: list[Record], x: str, y: str) -> LabelGroups:
    groups: LabelGroups = {None: []}
    ax.set_xscale("log")
    ax.grid(alpha=0.22)
    ax.set_axisbelow(True)
    ax.margins(x=0.08, y=0.15)
    for row in rows:
        p, method = row["power_dbm"], row["method"]
        gid = f"{y}-{method}-{p}"
        code = f"{LETTERS[method]}{p}"
        if method == "precise" and x == "propagation_s":
            ax.axvline(
                row[x],
                ls=("--", "-.", ":")[POWERS.index(p)],
                lw=1,
                color="#516578",
                gid=f"ref-{gid}",
            )
        if row[y] is None:
            if y == "dbp_delta_q_db":
                # A separate categorical strip, never a guessed value on the dB scale.
                bound = row["dbp_delta_q_status"] == "zero_errors_lower_bound"
                (line,) = ax.plot(
                    row[x],
                    STRIP_Y[p],
                    "x" if bound else "+",
                    markersize=_STRIP_SIZE,
                    transform=ax.get_xaxis_transform(),
                    clip_on=False,
                    color="#744a7a",
                    gid=f"missing-{gid}",
                )
                groups.setdefault(p, []).append((line, code))
            continue
        fill, color, _ = FAMILIES[row["family"]]
        (line,) = ax.plot(
            row[x],
            abs(row[y]),
            marker=MARKERS[p],
            color=color,
            fillstyle=fill,
            markerfacecoloralt="white",
            markersize=_MARKER_SIZE,
            gid=gid,
        )
        groups[None].append((line, code))
    if y == "dbp_delta_q_db":
        for p, strip_y in STRIP_Y.items():
            ax.text(
                -0.01,
                strip_y,
                _power(p),
                transform=ax.transAxes,
                color="#744a7a",
                fontsize=9,
                ha="right",
                va="center",
            )
    # Keep exact zero visible, with room below it for the entire marker.
    ax.set_yscale("symlog", linthresh=0.01)
    ax.set_ylim(bottom=-0.002)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    return groups


def comparison_figure(records: list[Record], name: str) -> Figure:
    rows = [r for r in records if not r["exclusion_reason"]]
    x, xlabel = PLOTS[name]
    loaded = name == "loaded"
    if loaded:
        metrics = ("dbp_loaded_delta_q_db", "cdc_loaded_delta_q_db")
        labels = ("固定 DBP 後の |ΔQ| [dB]", "CDC 後の |ΔQ| [dB]")
        title = "雑音負荷時の誤差（基準 BER 4%）"
    else:
        metrics = ("dbp_delta_q_db", "dbp_delta_snr_db")
        labels = ("固定 DBP 後の |ΔQ| [dB]", "固定 DBP 後の |ΔSNR| [dB]")
        title = "精密 SSFM との差（追加雑音なし）"
    exclusions: list[str] = []
    if loaded:
        reasons = {
            "reference_above_target": "基準 BER が既に 4% 超",
            "target_missed": "基準 BER 4% 未達",
            "undefined_q": "Q 未定義",
        }
        for rx in runner.RECEIVERS:
            for power in POWERS:
                group = [r for r in rows if r["power_dbm"] == power]
                for status, reason in reasons.items():
                    methods = [r["method"] for r in group if r[f"{rx}_loaded_status"] == status]
                    if not methods:
                        continue
                    scope = "全方式" if len(methods) == len(group) else "・".join(methods)
                    if len(scope) > 40:
                        scope = f"{len(methods)} 方式（内訳は CSV）"
                    exclusions.append(f"{rx.upper()} {_power(power)}（{scope}、{reason}）")
    families = {r["method"]: r["family"] for r in rows}
    key = [m for m in METHOD_NAMES if m in families]
    # Reserve a separate four-column key below both plots and the bound strip.
    key_height = 0.28 * math.ceil(len(key) / 4)
    footer = 0.20 * max(0, len(exclusions) - 1)
    bottom = key_height + footer + (1.15 if loaded else 3.18)
    height = bottom + 6.4
    fig = Figure(figsize=(18, height))
    fig.subplots_adjust(
        left=0.065, right=0.98, bottom=bottom / height, top=1 - 1.25 / height, wspace=0.18
    )
    fig.suptitle(title, fontsize=16, y=1 - 0.10 / height)
    fig.text(0.98, 1 - 0.34 / height, "縦軸は 0.01 dB まで線形、以降は対数", ha="right", fontsize=9)
    fig.text(
        0.5,
        1 - 1.03 / height,
        "英字は方式、数字は送信電力 [dBm]（例　A3 ＝ 精密 SSFM、+3 dBm）",
        ha="center",
        fontsize=10,
    )
    for i, method in enumerate(key):
        row, column = divmod(i, 4)
        fig.text(
            0.055 + column * 0.235,
            (key_height + footer + 0.24 - row * 0.28) / height,
            f"{LETTERS[method]}　{METHOD_NAMES[method]}",
            color=FAMILIES[families[method]][1],
            fontsize=10,
            gid=f"method-{method}",
        )
    axes = fig.subplots(1, 2, sharex=True)
    panels = []
    for ax, y, ylabel in zip(axes, metrics, labels, strict=True):
        panels.append(_panel(ax, rows, x, y))
        ax.set(xlabel=xlabel, ylabel=ylabel)
    # The second panel can extend the shared x limits.
    for ax, groups in zip(axes, panels, strict=True):
        for strip_power, points in groups.items():
            _point_labels(ax, points, strip=strip_power is not None)
    legend = [
        Line2D([], [], marker=m, ls="", color="0.3", label=_power(p)) for p, m in MARKERS.items()
    ]
    legend.extend(
        Line2D([], [], marker="o", ls="", fillstyle=style, color=color, label=text)
        for style, color, text in FAMILIES.values()
    )
    fig.legend(
        handles=legend,
        loc="upper center",
        ncols=6,
        bbox_to_anchor=(0.5, 1 - 0.43 / height),
        frameon=False,
    )
    if exclusions:
        fig.text(
            0.5,
            0.08 / height,
            "除外　" + "、".join(exclusions),
            ha="center",
            wrap=True,
            va="bottom",
            fontsize=9,
        )
    elif not loaded:
        fig.text(
            0.55,
            (bottom - 1.13) / height,
            "× 誤りゼロで Q が下限　＋ Q 未定義（いずれも点推定なし）",
        )
        fig.text(0.55, (bottom - 1.55) / height, "+3 / +6 dBm は |ΔSNR| を主指標とする")
        if name == "gpu":
            fig.text(
                0.55, (bottom - 1.97) / height, "精密 SSFM の縦線　破線 0、一点鎖線 +3、点線 +6 dBm"
            )
    if any(r["comparison"] == "unpaired" for r in rows):
        fig.text(0.04, 1 - 0.34 / height, "CGAN は非対比較", fontsize=9)
    return fig


def _font() -> str:
    names = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Noto Sans CJK JP", "IPAexGothic", "IPAGothic", "Yu Gothic", "Hiragino Sans"):
        if name in names:
            return name
    raise SystemExit("作図には Noto Sans CJK JP 等の日本語フォントが必要です。")


def _publish(out: Path, staged: Path) -> None:
    """Replace just our seven files, restoring the previous set on a failed rename."""
    files = [f"{plot}.{ext}" for plot in PLOTS for ext in ("png", "svg")] + ["summary.csv"]
    with ExitStack() as rollback:
        for name in files:
            target = out / name
            if target.exists() or target.is_symlink():
                if not target.is_file():
                    raise OSError(f"invalid output file {target}")
                backup = target.replace(staged / f"old-{name}")
                rollback.callback(backup.replace, target)
            source = staged / name
            if source.exists():
                source.replace(target)
                rollback.callback(target.unlink)
        rollback.pop_all()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=["common"], default="common")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--out", type=Path, default=Path("reports/forward/common"))
    mode.add_argument(
        "--index-physics",
        action="store_true",
        help="create physics_summary.csv once from metrics and run_log.md, then exit",
    )
    args = parser.parse_args(argv)
    root = runner.outputs_root() / args.track
    if args.index_physics:
        _index_physics(root)
        return
    rows = collect(root)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for row in rows:
        if reason := row["exclusion_reason"]:
            print(f"除外 {row['method']} {_power(row['power_dbm'])}　{reason}")
    empty = all(row["exclusion_reason"] for row in rows)
    with TemporaryDirectory(dir=out) as directory:
        staged = Path(directory)
        if not empty:
            with rc_context({"font.family": _font()}):
                for name in PLOTS:
                    fig = comparison_figure(rows, name)
                    for ext in ("png", "svg"):
                        fig.savefig(staged / f"{name}.{ext}", dpi=160)
        with (staged / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        _publish(out, staged)
    if empty:
        raise SystemExit("集計できる結果がありません。summary.csv の除外理由を確認してください。")


if __name__ == "__main__":
    main()
