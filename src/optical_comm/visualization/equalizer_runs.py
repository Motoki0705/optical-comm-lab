"""Compute and save the views of the finished equalizers."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from optical_comm.data.windowing import complex_to_real
from optical_comm.evaluation.evaluator import evaluate
from optical_comm.experiments.runner import apply_gain
from optical_comm.experiments.spec import outputs_root, power_tag
from optical_comm.reporting.records import RunRecord, read_record
from optical_comm.reporting.styles import label_for
from optical_comm.simulation.config import ChannelConfig
from optical_comm.training.checkpoint import load_best
from optical_comm.visualization import equalizer_figures as figures
from optical_comm.visualization import equalizers, methods
from optical_comm.visualization.equalizers import Score
from optical_comm.visualization.runs import (
    REFERENCE,
    TRACK,
    _device,
    _finished,
    _powers,
    _save,
    _stored,
    _window,
)

BASELINES = ("dbp_ideal", "dbp_1step_filtered", "dbp_1step_unfiltered", "linear")
LEARNED = (
    "triplet_nn", "bilstm", "cnn_bilstm", "mlp", "cnn", "ltne_sc_derived",
    "transformer", "masked_transformer", "nleformer", "performer", "preformer",
)  # fmt: skip
COMPARED = ("triplet_nn", "bilstm", "cnn_bilstm", "masked_transformer", "transformer")
TRAINED_POWERS = (0.0, 3.0, 6.0)
FINISHED = ("complete", "capped")
WINDOWS = 256


def _record(track: str, entry: str, power: float) -> RunRecord:
    name = f"{entry}__{power_tag(power)}"
    return read_record(track, name, outputs_root() / track / name, None, True)


def _done(entry: str, power: float, track: str = TRACK) -> RunRecord:
    record = _record(track, entry, power)
    if record.status not in FINISHED:
        raise ValueError(f"{record.key} is not a finished run (status: {record.status})")
    return record


def _repeats(entry: str, power: float) -> list[tuple[str, RunRecord]]:
    """The same method trained again: with a longer budget, or from another seed."""
    seeds = sorted((outputs_root() / "ablation").glob(f"{entry}_seed*__{power_tag(power)}"))
    found = [("seed", _record("ablation", p.name.split("__")[0], power)) for p in seeds]
    found.append(("extended", _record("common_extended", entry, power)))
    return [(kind, record) for kind, record in found if record.status in FINISHED]


def run_accuracy(
    powers: Sequence[float] = TRAINED_POWERS,
    *,
    entries: Sequence[str] = (*BASELINES, *LEARNED),
    out: Path | None = None,
) -> Path:
    """Reported Q of every method by launch power, with the results of repeated trainings."""
    powers = _powers(powers)
    middle = powers[len(powers) // 2]
    reference = {p: _done(REFERENCE, p) for p in powers}
    rows, runs = [], {}
    moved: list[float] = []
    for entry in entries:
        records = {p: _done(entry, p) for p in powers}
        repeats = {p: _repeats(entry, p) for p in powers}
        for p, record in records.items():
            again = {r.key: {"kind": k, **Score.read(r.test or {}).record()} for k, r in repeats[p]}
            own = Score.read(record.test or {})
            runs[record.key] = {
                **own.record(),
                "gain_over_dsp_only_db": own.q_db - Score.read(reference[p].test or {}).q_db,
                "repeats": again,
            }
            moved.extend(abs(v["q_db"] - own.q_db) for v in again.values())
        rows.append(
            figures.AccuracyRow(
                label_for(records[middle]),
                records[middle].learned_method,
                {p: Score.read(r.test or {}) for p, r in records.items()},
                {p: [(k, Score.read(r.test or {})) for k, r in v] for p, v in repeats.items()},
            )
        )
    datasets = {r.dataset_id for r in reference.values()}
    datasets |= {_done(e, p).dataset_id for e in entries for p in powers}
    if len(datasets) != 1:
        raise ValueError(f"the runs used different data: {sorted(map(str, datasets))}")
    rows.sort(key=lambda r: r.scores[middle].q_db, reverse=True)
    base = {p: Score.read(r.test or {}) for p, r in reference.items()}
    return _save(
        "accuracy",
        "-".join(power_tag(p) for p in powers),
        {
            "dataset_id": datasets.pop(),
            "powers_dbm": powers,
            "entries": list(entries),
            "source": "stored test metrics of finished runs, nothing recomputed",
        },
        {
            "dsp_only": {f"{p:g}": s.record() for p, s in base.items()},
            "runs": runs,
            "repeat_change_db": {
                "count": len(moved),
                "median": float(np.median(moved)) if moved else None,
                "max": max(moved, default=None),
            },
        },
        lambda: figures.accuracy_figure(rows, base),
        out=out,
    )


def run_correction(
    runs: Sequence[str] = COMPARED,
    power: float = 3.0,
    *,
    device: str = "auto",
    root: Path | None = None,
    out: Path | None = None,
) -> Path:
    """Needed against applied correction, by the size of the distortion before it."""
    if not 1 <= len(runs) <= len(figures.COLORS):
        raise ValueError(f"choose 1 to {len(figures.COLORS)} runs")
    baseline = "dbp_1step_filtered"
    has_baseline = _record(TRACK, baseline, power).status in FINISHED and baseline not in runs
    done = _finished([*runs, *([baseline] if has_baseline else [])], power, device, root)
    window, order = _window(done.val), done.val.modulation_order
    tx = done.val.tx[:, :, window].astype(np.complex128)
    outputs = [symbols[:, :, window].astype(np.complex128) for symbols, _ in done.recovered]
    labels = [label_for(r) for r in done.records]
    data = {
        label: equalizers.correction(y, outputs[0], tx, order)
        for label, y in zip(labels[1:], outputs[1:], strict=True)
    }
    return _save(
        "correction",
        f"{done.dataset}-{power_tag(power)}",
        {**done.conditions, "size_quantiles": list(equalizers.SIZE_QUANTILES)},
        {
            path: {
                "label": label,
                "q_db": metrics["q_db"],
                "size": data[label].size.tolist(),
                "count": data[label].count.tolist(),
                "applied": data[label].applied.tolist(),
                "remaining": data[label].remaining.tolist(),
                "worse": data[label].worse.tolist(),
            }
            for path, label, (_, metrics) in list(
                zip(done.paths, labels, done.recovered, strict=True)
            )[1:]
        },
        lambda: figures.correction_figure(data, labels[-1] if has_baseline else None, power),
        out=out,
    )


def run_power_transfer(
    runs: Sequence[str] = COMPARED,
    *,
    trained: Sequence[float] = TRAINED_POWERS,
    device: str = "auto",
    root: Path | None = None,
    out: Path | None = None,
) -> Path:
    """Models trained at one launch power, used unchanged at every stored one."""
    trained = _powers(trained)
    records = {entry: {p: _done(entry, p) for p in trained} for entry in runs}
    if any(not r.learned_method for by_power in records.values() for r in by_power.values()):
        raise ValueError("only learned runs are tied to a training power")
    first = next(iter(records.values()))[trained[0]]
    dataset = first.config["run"]["dataset"]
    powers = _powers(first.config["dataset_config"]["launch_powers_dbm"])
    data, conditions, _ = _stored(dataset, powers, "val", root)
    reference = {p: Score.read(_done(REFERENCE, p).val or {}) for p in powers}
    scores: dict[str, dict[float, dict[float, Score]]] = {}
    device, lock = _device(device)
    with lock:
        for by_power in records.values():
            table: dict[float, dict[float, Score]] = {}
            for own, record in by_power.items():
                gain, stored = methods.stored_gain(record.run_dir), record.val or {}
                table[own] = {}
                for p, val in data.items():
                    recovered = methods.recover_learned(record.run_dir, val.inputs(), device)
                    recovered = apply_gain(recovered, gain) if gain else recovered
                    metrics = evaluate(recovered, val, confidence=stored["confidence"])
                    table[own][p] = Score.read(metrics)
                    change = metrics["snr_db"]["total"] - stored["snr_db"]["total"]
                    if p == own and abs(change) > methods.SNR_TOLERANCE_DB:
                        raise RuntimeError(f"{record.key}: SNR differs from the run by {change} dB")
            scores[label_for(next(iter(by_power.values())))] = table
    return _save(
        "power-transfer",
        dataset,
        {**conditions, "runs": list(runs), "trained_powers_dbm": trained},
        {
            "dsp_only": {f"{p:g}": s.record() for p, s in reference.items()},
            "models": {
                name: {
                    f"{own:g}": {
                        "by_power": {f"{p:g}": s.record() for p, s in used.items()},
                        "worse_than_dsp_only_dbm": [
                            p for p, s in used.items() if s.q_db < reference[p].q_db
                        ],
                    }
                    for own, used in by_own.items()
                }
                for name, by_own in scores.items()
            },
        },
        lambda: figures.transfer_figure(scores, reference),
        out=out,
    )


def _windows(rx: np.ndarray, size: int, count: int, span: slice) -> np.ndarray:
    """``count`` windows spread evenly over the evaluated positions of every row, real-valued."""
    per_row = max(1, count // rx.shape[0])
    starts = np.linspace(span.start, span.stop - size, per_row).astype(int)
    x = complex_to_real(rx)
    return np.stack([row[s : s + size] for row in x for s in starts])


def run_influence(
    runs: Sequence[str] = LEARNED,
    power: float = 3.0,
    *,
    windows: int = WINDOWS,
    device: str = "auto",
    root: Path | None = None,
    out: Path | None = None,
) -> Path:
    """Which neighbours move the output of every learned model."""
    records = [_done(entry, power) for entry in runs]
    if any(not r.learned_method for r in records):
        raise ValueError("the influence of neighbours is defined for learned runs")
    dataset = records[0].config["run"]["dataset"]
    data, conditions, channel = _stored(dataset, [power], "val", root)
    val = data[float(power) + 0.0]
    span = _window(val)
    reach: dict[str, equalizers.Reach] = {}
    contexts: dict[str, Any] = {}
    device, lock = _device(device)
    with lock:
        for record in records:
            model, info = load_best(record.run_dir / "checkpoints" / "best.pt", map_location=device)
            context = model.context_spec()
            size, middle = context.left + context.out + context.right, context.out // 2
            x = _windows(val.rx / np.float32(info["normalization"]["scale"]), size, windows, span)
            share = equalizers.influence(model, torch.from_numpy(x).to(device), middle)
            name = label_for(record)
            reach[name] = equalizers.Reach.of(share, context, middle)
            contexts[name] = [context.left, context.out, context.right]
    q = {label_for(r): Score.read(r.val or {}) for r in records}
    order = sorted(reach, key=lambda n: q[n].q_db, reverse=True)
    memory = channel.cd_memory_symbols() if isinstance(channel, ChannelConfig) else None
    return _save(
        "influence",
        f"{dataset}-{power_tag(power)}",
        {**conditions, "runs": list(runs), "windows": windows},
        {
            "cd_memory_symbols": memory,
            "models": {
                n: {
                    "context": contexts[n],
                    "q_db": q[n].q_db,
                    "own_share": reach[n].own,
                    "neighbours_within_8": reach[n].within(8),
                    "half_within": reach[n].covering(0.5),
                    "90_percent_within": reach[n].covering(0.9),
                }
                for n in order
            },
        },
        lambda: figures.influence_figure({n: reach[n] for n in order}, q, memory, power),
        {n: np.stack([r.offset, r.share]) for n, r in reach.items()},
        out,
    )
