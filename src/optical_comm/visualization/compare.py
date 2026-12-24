"""One self-contained HTML page to compare two models: cost, accuracy and constellation.

The page has one tab per kind of model, and both tabs share one layout. Accuracy
and cost are the reported ones of the finished evaluations. Constellations, and
the SNR printed below them, come from validation data and are computed here.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from optical_comm.evaluation.metrics import snr_db
from optical_comm.forward import data, runner, summary
from optical_comm.forward.evaluate import GUARD_SYMBOLS, eval_positions
from optical_comm.forward.link import ForwardLink
from optical_comm.reporting.styles import label_for
from optical_comm.reporting.tables import rmps_per_pol
from optical_comm.simulation.config import load_channel_config
from optical_comm.simulation.transmitter.modulation import constellation
from optical_comm.visualization import forward_models as models
from optical_comm.visualization.equalizer_figures import short
from optical_comm.visualization.equalizer_runs import (
    BASELINES,
    FINISHED,
    LEARNED,
    TRAINED_POWERS,
    _record,
)
from optical_comm.visualization.explorer import density_sheet, embed
from optical_comm.visualization.figures import iq_limit
from optical_comm.visualization.link import recover_at
from optical_comm.visualization.runs import REFERENCE, TRACK, _device, _finished, _powers, _save
from optical_comm.visualization.runs import _window as evaluated_window

TEMPLATE = Path(__file__).with_name("compare.html")
PRECISE = "precise"
SHOWN_SPANS = (1, 2, 5, 10, 15, 20)
CELLS = 72


@dataclass(frozen=True)
class Column:
    """One number per launch power and model in the table; ``None`` where undefined."""

    title: str
    digits: int  # significant digits when ``scientific``, else decimals
    values: list[list[float | None]]  # [power][model]
    scientific: bool = False
    floor: list[list[bool]] | None = None  # the value is a lower bound


@dataclass(frozen=True)
class Tab:
    """One kind of model. The first model is the reference that the others are held against."""

    title: str
    note: str  # how to read the accuracy
    models: list[str]
    learned: list[bool]
    chosen: tuple[int, int]
    cost: list[list[float | None]]  # [power][model], real multiplications per polarization symbol
    score: Column  # vertical axis of the cost chart
    score_is_error: bool  # smaller is better, drawn on a log axis
    columns: list[Column]
    distances_km: list[float]
    snr_db: np.ndarray  # [power, model, distance]
    density: np.ndarray  # [power, model, distance, B, B]
    curve_title: str
    curve_x_label: str
    curve_x: list[float]
    curves: list[list[list[float | None]]]  # [power][model][x]
    curve_log: bool
    curve_floor: list[list[list[bool]]] | None = None

    def record(self) -> dict[str, Any]:
        """What the page reads, without the images."""
        return {
            **{
                k: getattr(self, k)
                for k in (
                    "title", "note", "models", "learned", "cost", "score_is_error", "distances_km",
                    "curve_title", "curve_x_label", "curve_x", "curves", "curve_log", "curve_floor",
                )
            },
            "chosen": list(self.chosen),
            "score": vars(self.score),
            "columns": [vars(c) for c in self.columns],
            "snr_db": [
                [[None if np.isnan(v) else round(float(v), 3) for v in row] for row in rows]
                for rows in self.snr_db
            ],
        }  # fmt: skip


def page(tabs: Sequence[Tab], *, powers: Sequence[float], limit: float, order: int) -> str:
    rows = []
    for tab in tabs:
        sheets = [base64.b64encode(density_sheet(d)).decode() for d in tab.density]
        rows.append({**tab.record(), "sheets": [f"data:image/png;base64,{s}" for s in sheets]})
    return embed(
        TEMPLATE,
        {
            "powers": list(powers),
            "cells": tabs[0].density.shape[-1],
            "limit": limit,
            "levels": np.unique(np.round(constellation(order).real, 9)).tolist(),
            "tabs": rows,
        },
    )


def cell_counts(symbols: np.ndarray, limit: float, cells: int = CELLS) -> np.ndarray:
    """Symbols per (Q, I) cell over ``-limit .. limit``."""
    points = symbols.ravel()
    counts, _, _ = np.histogram2d(points.imag, points.real, bins=cells, range=[[-limit, limit]] * 2)
    return counts.astype(np.int64)


def _pair(names: Sequence[str], *wanted: str) -> tuple[int, int]:
    """Positions of the two models shown first; the first and last one if they are absent."""
    a, b = (names.index(w) if w in names else d for w, d in zip(wanted, (1, -1), strict=True))
    return a, b % len(names)


def forward_metrics(method: str, power: float) -> dict[str, Any]:
    track = "common/physics" if method in summary.PHYSICS else "common"
    path = runner.outputs_root() / track / method / data.power_dir(power) / "metrics.json"
    record: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    found = (record["method"], record["dataset_id"], record["power_dbm"])
    if found != (method, summary.WAVE, power):
        raise ValueError(f"{path} belongs to another evaluation")
    return record


def _gap(record: Mapping[str, Any], receiver: str) -> float | None:
    """Reported SNR of the model minus the one of the precise SSFM."""
    rows = record["transmission"][receiver]
    if rows["model"]["snr_db"] is None:
        return None
    return float(rows["model"]["snr_db"] - rows["reference"]["snr_db"])


def forward_tab(
    powers: Sequence[float],
    methods: Sequence[str],
    *,
    spans: Sequence[int],
    guard: int,
    limit: float,
    device: str,
    root: Path | None,
) -> tuple[Tab, dict[str, str | None]]:
    names = [PRECISE, *(m for m in methods if m != PRECISE)]
    records = {p: {m: forward_metrics(m, p) for m in names} for p in powers}
    snr = np.full((len(powers), len(names), len(spans)), np.nan)
    density = np.zeros((*snr.shape, CELLS, CELLS), dtype=np.int64)
    weights: dict[str, str | None] = {}
    channel = None
    for i, power in enumerate(powers):
        frames = data.load_span_split(summary.WAVE, power, "val", root=root)
        channel = load_channel_config(frames.meta["channel"])
        if channel.config_hash() != frames.meta["channel_hash"]:
            raise ValueError("the channel file changed after the data were generated")
        link = ForwardLink.build(channel, power, frames.n_symbols, device)
        window, last = eval_positions(frames.n_symbols, guard), channel.fiber.n_spans
        sent = frames.tx_symbols[:, :, window].astype(np.complex128)
        for j, name in enumerate(names):
            own = [last] if name in summary.LINK else list(spans)
            if name == PRECISE:
                fields = [
                    {k: frames.x_rx[f] if k == last else frames.x[f, k] for k in own}
                    for f in range(len(sent))
                ]
            else:
                model, weights[name] = models.load_model(name, device)
                fields = [models.fields_after(model, link, s, own) for s in frames.frame_seeds()]
                del model
            for k in own:
                symbols = np.stack([
                    recover_at(link, torch.tensor(f[k], device=device), tx, k)[:, window]
                    for f, tx in zip(fields, frames.tx_symbols, strict=True)
                ])  # fmt: skip
                column = list(spans).index(k)
                snr[i, j, column] = snr_db(symbols, sent)
                density[i, j, column] = cell_counts(symbols, limit)
            if torch.device(device).type == "cuda":
                torch.cuda.empty_cache()
    assert channel is not None

    def table(read: Any) -> list[list[Any]]:
        # The reference differs from itself by rounding only, which would stretch the axes.
        return [[None if m == PRECISE else read(records[p][m]) for m in names] for p in powers]

    def chained(record: Mapping[str, Any]) -> list[float | None]:
        rows = {r["span"]: r["nmse"] for r in record.get("chained", ())}
        if not rows:  # a whole-link model has the field at the end only
            rows = {channel.fiber.n_spans: record["received_nmse"]}
        return [rows.get(k) or None for k in spans_all]

    spans_all = range(1, channel.fiber.n_spans + 1)
    curves = [[c or [None] * len(spans_all) for c in row] for row in table(chained)]
    after_dbp = table(lambda r: _gap(r, "dbp"))
    tab = Tab(
        title="順伝播モデル",
        note="「DBP 後の SNR のずれ」は、モデルの信号と精密 SSFM の信号に同じ補償（DBP）をかけ、"
        "その後の SNR を比べた差の大きさです。",
        models=["精密 SSFM", *(models.label(m) for m in names[1:])],
        learned=[m not in summary.PHYSICS and m != PRECISE for m in names],
        chosen=_pair(names, "param_seq2seq", "bilstm"),
        cost=[[records[p][m]["complexity"]["total"] for m in names] for p in powers],
        score=Column(
            "DBP 後の SNR のずれ [dB]",
            2,
            [[None if v is None else abs(v) or None for v in row] for row in after_dbp],
        ),
        score_is_error=True,
        columns=[
            Column("波形の誤差（NMSE）", 2, [[c[-1] for c in row] for row in curves], True),
            Column("DBP 後の SNR の差 [dB]", 2, after_dbp),
            Column("分散補償後の SNR の差 [dB]", 2, table(lambda r: _gap(r, "cdc"))),
        ],
        distances_km=[k * channel.span_length / 1e3 for k in spans],
        snr_db=snr,
        density=density,
        curve_title="距離と波形の誤差（NMSE）",
        curve_x_label="距離 [km]",
        curve_x=[k * channel.span_length / 1e3 for k in spans_all],
        curves=curves,
        curve_log=True,
    )
    return tab, weights


def equalizer_tab(
    powers: Sequence[float],
    entries: Sequence[str],
    *,
    limit: float,
    device: str,
    root: Path | None,
) -> Tab:
    names = [REFERENCE, *(e for e in entries if e != REFERENCE)]
    done = {p: _finished(names, p, device, root) for p in powers}
    first = done[powers[0]]
    swept = _powers(first.records[0].config["dataset_config"]["launch_powers_dbm"])
    snr = np.zeros((len(powers), len(names), 1))
    density = np.zeros((*snr.shape, CELLS, CELLS), dtype=np.int64)
    for i, p in enumerate(powers):
        window = evaluated_window(done[p].val)
        for j, (symbols, metrics) in enumerate(done[p].recovered):
            snr[i, j, 0] = metrics["snr_db"]["total"]
            density[i, j, 0] = cell_counts(symbols[:, :, window], limit)

    def stored(key: str) -> list[list[Any]]:
        runs = [[_record(TRACK, e, p) for p in swept] for e in names]
        return [[(r.test or {}).get(key) if r.status in FINISHED else None for r in row]
                for row in runs]  # fmt: skip

    def tested(read: Any) -> list[list[float | None]]:
        return [[read(r.test or {}) for r in done[p].records] for p in powers]

    curves, floors = stored("q_db"), stored("q_is_lower_bound")
    channel_km = first.records[0].config["dataset_config"]["channel"]
    floor = [[bool((r.test or {})["q_is_lower_bound"]) for r in done[p].records] for p in powers]
    quality = Column("Q [dB]", 2, tested(lambda t: t["q_db"]), floor=floor)
    return Tab(
        title="補正モデル",
        note="平均二乗誤差で学習したモデルは、出力が星座点に寄るため SNR が高く出ます。"
        "精度は SNR ではなく Q で比べてください。",
        models=[
            "補正なし（DSP only）" if e == REFERENCE else short(label_for(r))
            for e, r in zip(names, first.records, strict=True)
        ],
        learned=[r.learned_method for r in first.records],
        chosen=_pair(names, "bilstm", "dbp_1step_filtered"),
        # Theoretical counts as in the reports: DBP has no executed one.
        cost=[[rmps_per_pol(r)[0] or None for r in done[p].records] for p in powers],
        score=quality,
        score_is_error=False,
        columns=[
            quality,
            Column("SNR [dB]", 2, tested(lambda t: t["snr_db"]["total"])),
            Column("ビット誤り率", 2, tested(lambda t: t["ber"]["total"]["ber"]), True),
        ],
        distances_km=[load_channel_config(channel_km).link_length / 1e3],
        snr_db=snr,
        density=density,
        curve_title="送信電力と Q [dB]",
        curve_x_label="送信電力 [dBm]",
        curve_x=swept,
        curves=[curves for _ in powers],
        curve_log=False,
        curve_floor=[[[bool(v) for v in row] for row in floors] for _ in powers],
    )


def run_compare(
    powers: Sequence[float] = TRAINED_POWERS,
    *,
    methods: Sequence[str] = models.PAIRED,
    entries: Sequence[str] = (*LEARNED, *BASELINES),
    spans: Sequence[int] = SHOWN_SPANS,
    guard: int = GUARD_SYMBOLS,
    device: str = "auto",
    root: Path | None = None,
    forward_root: Path | None = None,
    out: Path | None = None,
) -> Path:
    """Write the page for the forward models and the equalizers of the common comparisons."""
    powers = _powers(powers)
    limit, order = 0.8 * iq_limit(16), 16
    resolved, lock = _device(device)
    with lock:
        forward, weights = forward_tab(
            powers, methods, spans=spans, guard=guard, limit=limit, device=resolved,
            root=forward_root,
        )  # fmt: skip
    equalizer = equalizer_tab(powers, entries, limit=limit, device=device, root=root)
    tabs = [forward, equalizer]
    return _save(
        "compare",
        "models",
        {
            "forward_dataset_id": summary.WAVE,
            "powers_dbm": powers,
            "forwards": list(methods),
            "equalizers": list(entries),
            "spans": list(spans),
            "guard_symbols": guard,
            "weights_sha256": weights,
            "source": "accuracy and cost: stored test metrics; constellations and SNR: val",
        },
        {tab.title: tab.record() for tab in tabs},
        page(tabs, powers=powers, limit=limit, order=order),
        out=out,
    )
