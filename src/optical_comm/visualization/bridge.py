"""Do equalizers score the same on signals that an approximate forward model made?

Every forward model propagates the stored validation frames with the launched
field and the ASE of the precise SSFM. The finished equalizers of the common
comparison are then applied to all of these signals without any change.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from scipy.stats import spearmanr

from optical_comm.baselines import dsp_only
from optical_comm.data.schema import SequenceSplit
from optical_comm.evaluation.evaluator import evaluate
from optical_comm.experiments.runner import apply_gain
from optical_comm.experiments.spec import power_tag
from optical_comm.forward import data, summary
from optical_comm.forward.evaluate import GUARD_SYMBOLS, eval_positions, recovered_symbols
from optical_comm.forward.link import ForwardLink
from optical_comm.reporting.records import RunRecord
from optical_comm.reporting.styles import TEXT, label_for
from optical_comm.simulation.channels import load_channel
from optical_comm.simulation.config import load_channel_config
from optical_comm.visualization import forward_models as models
from optical_comm.visualization import methods
from optical_comm.visualization.equalizer_figures import short
from optical_comm.visualization.equalizer_runs import LEARNED, _done
from optical_comm.visualization.figures import _power, _style
from optical_comm.visualization.runs import REFERENCE, _device, _save

PRECISE = "precise"
GAP = LinearSegmentedColormap.from_list(
    "gap", ["#a83a00", "#f47230", "#f3f2ef", "#5b9fea", "#0e3d7e"]
)
CLIP_DB = 2.0


@dataclass(frozen=True)
class Cell:
    """One equalizer on one signal."""

    q_db: float | None  # None: half of the bits or more are wrong
    is_lower_bound: bool
    snr_db: float
    errors_by_frame: tuple[int, ...]

    @classmethod
    def read(cls, metrics: Mapping[str, Any]) -> Cell:
        return cls(
            metrics["q_db"],
            metrics["q_is_lower_bound"],
            metrics["snr_db"]["total"],
            tuple(int(n) for n in metrics["per_frame"]["errors"]),
        )

    @property
    def rank_key(self) -> float:
        return -np.inf if self.q_db is None else self.q_db


type Table = Mapping[str, Mapping[str, Cell]]  # signal -> equalizer -> result


def rank_agreement(table: Table, signal: str) -> float | None:
    """Spearman correlation of the equalizers' Q on ``signal`` and on the precise one.

    ``None`` when all equalizers have the same Q on one of them, so there is no order.
    """
    names = list(table[PRECISE])
    pairs = [[table[s][n].rank_key for n in names] for s in (signal, PRECISE)]
    if any(len(set(q)) == 1 for q in pairs):
        return None
    return float(spearmanr(*pairs).statistic)


def bridge_figure(table: Table, labels: Mapping[str, str], power: float) -> Figure:
    """Q on every approximate signal minus Q on the precise one, and the ranking it gives."""
    truth = table[PRECISE]
    columns = sorted(truth, key=lambda n: truth[n].rank_key, reverse=True)
    gaps = {
        s: np.array([row[n].rank_key - truth[n].rank_key for n in columns])
        for s, row in table.items()
        if s != PRECISE
    }
    rows = sorted(gaps, key=lambda s: float(np.max(np.abs(gaps[s]))))
    fig = Figure(figsize=(16, 0.36 * len(rows) + 3.4), layout="constrained")
    grid, before, rank = fig.subplots(1, 3, width_ratios=[3.4, 0.75, 0.75])

    values = np.array([gaps[s] for s in rows])
    norm = TwoSlopeNorm(0, -CLIP_DB, CLIP_DB)
    image = grid.imshow(np.clip(values, -CLIP_DB, CLIP_DB), cmap=GAP, norm=norm, aspect="auto")
    for (i, j), value in np.ndenumerate(values):
        text = f"{value:+.1f}".replace("-", "−") if abs(value) >= 0.05 else "0.0"
        text = text if np.isfinite(value) else "—"
        dark = abs(value) > 0.6 * CLIP_DB
        grid.text(j, i, text, ha="center", va="center", fontsize=9, color="w" if dark else TEXT)
    heads = [
        f"{'補正なし' if n == REFERENCE else short(labels[n])}\n{truth[n].rank_key:.1f} dB"
        for n in columns
    ]
    grid.set_xticks(range(len(columns)), heads, fontsize=9, rotation=38, ha="left")
    grid.xaxis.tick_top()
    grid.set_yticks(range(len(rows)), [models.label(s) for s in rows])
    grid.tick_params(length=0, colors=TEXT)
    for side in grid.spines.values():
        side.set_visible(False)
    grid.set_xlabel("補正モデル（数字は、精密 SSFM の信号での Q）", color=TEXT)
    grid.set_ylabel("信号を作った順伝播モデル", color=TEXT)
    fig.colorbar(image, ax=grid, location="bottom", shrink=0.5, aspect=45, extend="both",
                 label="Q の差 [dB]（順伝播モデルの信号 − 精密 SSFM の信号）")  # fmt: skip

    y = np.arange(len(rows))
    for ax in (before, rank):
        _style(ax)
        ax.set_yticks(y, [""] * len(rows))
        ax.set_ylim(len(rows) - 0.5, -0.5)
        ax.tick_params(axis="y", length=0)
    change = [table[s][REFERENCE].snr_db - truth[REFERENCE].snr_db for s in rows]
    before.plot(change, y, "o", ms=7.5, color=TEXT)
    before.axvline(0, color=TEXT, lw=1, ls="--")
    before.set_xscale("symlog", linthresh=1)
    low, high = min(-1.0, min(change)) * 1.6, max(1.0, max(change)) * 1.6
    ticks = [t for t in (-100, -10, -1, 0, 1, 10, 100) if low <= t <= high]
    before.set_xticks(ticks, [f"{t:+d}".replace("-", "−") if t else "0" for t in ticks])
    before.set_xlim(low, high)
    before.set_xlabel("SNR の差 [dB]\n±1 の外は対数目盛", color=TEXT)
    before.set_title("補正する前の差", fontsize=11, color=TEXT)
    agreement = [rank_agreement(table, s) for s in rows]
    rank.plot([np.nan if a is None else a for a in agreement], y, "o", ms=7.5, color=TEXT)
    rank.axvline(1, color=TEXT, lw=1, ls="--")
    rank.set_xlabel("順位相関\n1 なら同じ順位", color=TEXT)
    rank.set_title("補正モデルの順位", fontsize=11, color=TEXT)
    fig.suptitle(
        f"近似した信号でも、補正モデルを正しく評価できるか（{_power(power)}、validation）",
        fontsize=13,
        color=TEXT,
    )
    return fig


def _split(rx: np.ndarray, frames: data.SpanSplit, record: RunRecord, guard: int) -> SequenceSplit:
    """The recovered symbols as input of runs trained on the same channel's sequence data."""
    mask = np.zeros((rx.shape[0], rx.shape[-1]), dtype=bool)
    mask[:, eval_positions(rx.shape[-1], guard)] = True
    meta = {"dataset_id": record.dataset_id, "split": "val", "power_dbm": frames.meta["power_dbm"]}
    return SequenceSplit(rx, frames.tx_symbols, frames.tx_bits, mask, meta)


def run_bridge(
    equalizers: Sequence[str] = LEARNED,
    power: float = 3.0,
    *,
    forwards: Sequence[str] = models.PAIRED,
    guard: int = GUARD_SYMBOLS,
    device: str = "auto",
    root: Path | None = None,
    out: Path | None = None,
) -> Path:
    """Apply finished equalizers to the signals of the forward models."""
    records = {entry: _done(entry, power) for entry in dict.fromkeys((REFERENCE, *equalizers))}
    if any(not r.learned_method for entry, r in records.items() if entry != REFERENCE):
        raise ValueError("the comparison takes learned runs")
    names = ("x_rx", "tx_symbols", "tx_bits")
    frames = data.load_span_split(summary.WAVE, power, "val", root=root, arrays=names)
    channel = load_channel_config(frames.meta["channel"])
    trained_on = {load_channel(r.config["dataset_config"]["channel"]) for r in records.values()}
    hashes = {c.config_hash() for c in trained_on} | {channel.config_hash()}
    if hashes != {frames.meta["channel_hash"]}:
        raise ValueError("the equalizers and the forward models need the same channel")
    seeds, n_spans = frames.frame_seeds(), channel.fiber.n_spans
    table: dict[str, dict[str, Cell]] = {}
    weights: dict[str, str | None] = {}
    device, lock = _device(device)
    with lock:
        link = ForwardLink.build(channel, power, frames.n_symbols, device)
        for signal in (PRECISE, *forwards):
            if signal == PRECISE:
                fields = list(frames.x_rx)
            else:
                model, weights[signal] = models.load_model(signal, device)
                fields = [models.fields_after(model, link, s, [n_spans])[n_spans] for s in seeds]
                del model
            rx = np.stack([
                recovered_symbols(f, frames.tx_symbols[i], link, "cdc")
                for i, f in enumerate(fields)
            ])  # fmt: skip
            split = _split(rx, frames, records[REFERENCE], guard)
            table[signal] = {}
            for entry, record in records.items():
                if entry == REFERENCE:
                    recovered = dsp_only.recover(split.inputs())
                else:
                    recovered = methods.recover_learned(record.run_dir, split.inputs(), device)
                if gain := methods.stored_gain(record.run_dir):
                    recovered = apply_gain(recovered, gain)
                table[signal][entry] = Cell.read(evaluate(recovered, split))
            if torch.device(device).type == "cuda":
                torch.cuda.empty_cache()
    return _save(
        "bridge",
        f"{channel.name}-{power_tag(power)}",
        {
            "forward_dataset_id": summary.WAVE,
            "equalizer_dataset_id": records[REFERENCE].dataset_id,
            "split": "val",
            "power_dbm": power,
            "guard_symbols": guard,
            "equalizers": list(records),
            "forwards": list(forwards),
            "weights_sha256": weights,
        },
        {
            signal: {
                "rank_agreement": rank_agreement(table, signal),
                "equalizers": {
                    entry: {
                        "q_db": c.q_db,
                        "q_is_lower_bound": c.is_lower_bound,
                        "snr_db": c.snr_db,
                        "bit_errors_by_frame": list(c.errors_by_frame),
                    }
                    for entry, c in row.items()
                },
            }
            for signal, row in table.items()
        },
        lambda: bridge_figure(table, {e: label_for(r) for e, r in records.items()}, power),
        out=out,
    )
