"""Report figures (matplotlib, 150 dpi PNG) drawn only from saved run outputs.

Each function returns the written path, or raises :class:`NothingToPlot` with the
reason when no saved output can be drawn (the caller records the reason). Values
shown are those of the tables: test metrics after the validation-fitted gain
correction. Zero-error results are drawn as open symbols (Q is a lower bound) and
runs that are declared but not complete are named in the figure note.

Figures use :class:`matplotlib.figure.Figure` directly (no pyplot state).
"""

from __future__ import annotations

import textwrap
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory

from optical_comm.reporting.records import RunRecord, lookup
from optical_comm.reporting.styles import (
    FALLBACK,
    GREY,
    GRID,
    OKABE_ITO,
    STYLES,
    TEXT,
    label_for,
    style_for,
)
from optical_comm.reporting.tables import LEARNED_TOLERANCE, References, q_value

DPI = 150
LEARNED_OFFSET_DB = 0.3
DBP_DASHES: tuple[Any, ...] = ("--", (0, (6, 2, 1, 2)), (0, (2, 1.5)), (0, (8, 3)))
LOWER_BOUND_NOTE = (
    "Open symbols: zero test errors (BER is the one-sided 95 % upper bound, Q a lower bound)."
)


class NothingToPlot(Exception):
    """No saved output for this figure (the message says why)."""


def _new(width: float, height: float, nrows: int = 1, ncols: int = 1) -> tuple[Figure, Any]:
    fig = Figure(figsize=(width, height), layout="constrained")
    axes = fig.subplots(nrows, ncols, squeeze=False)
    for ax in axes.flat:
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=TEXT, labelsize=9)
    return fig, axes


def _note(fig: Figure, lines: Sequence[str]) -> float:
    """Caption below the axes (``bbox_inches='tight'`` keeps it in the image).

    Returns the approximate figure-fraction y of its bottom edge.
    """
    width = int(fig.get_figwidth() * 15)
    text = "\n".join(textwrap.fill(line, width) for line in lines if line)
    if not text:
        return -0.01
    fig.text(0.0, -0.01, text, ha="left", va="top", fontsize=7.5, color=TEXT)
    return -0.01 - (text.count("\n") + 1) * 7.5 * 1.3 / 72 / fig.get_figheight()


def _save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight", pad_inches=0.12, metadata={"Software": None})
    return path


def _not_complete(records: Sequence[RunRecord]) -> list[str]:
    """``entry (status at powers)`` for every declared run that is not complete."""
    groups: dict[tuple[str, str], list[str]] = {}
    for r in records:
        if not r.complete:
            power = "" if r.power_dbm is None else f"{r.power_dbm:+g}"
            groups.setdefault((r.base_name, r.status.replace("_", " ")), []).append(power)
    return [f"{e} ({s} at {', '.join(p)} dBm)" for (e, s), p in groups.items()]


def _proxy(color: str, marker: str, linestyle: Any = "none", **kw: Any) -> Line2D:
    return Line2D([], [], color=color, marker=marker, linestyle=linestyle, **kw)


def _groups(records: Sequence[RunRecord]) -> dict[tuple[str, str], list[RunRecord]]:
    out: dict[tuple[str, str], list[RunRecord]] = {}
    for r in records:
        out.setdefault((r.track, r.base_name), []).append(r)
    return out


def _not_learned(record: RunRecord) -> bool:
    return record.learned_method and lookup(record.train_summary, "learned") is False


# --- Q and SNR vs launch power ------------------------------------------------------------


def power_sweep(
    records: Sequence[RunRecord],
    dataset: str,
    path: Path,
    tracks: Sequence[str] = ("common_comparison", "paper_reproduction"),
) -> Path:
    """Q and SNR vs launch power: training-free methods as lines, learned as markers."""
    chosen = [r for r in records if r.dataset == dataset and r.track in tracks and r.expected]
    if not any(r.complete for r in chosen):
        raise NothingToPlot(f"no complete run on dataset {dataset}")
    groups = _groups(chosen)
    baselines = {k: g for k, g in groups.items() if g[0].method != "learned"}
    learned = {k: g for k, g in groups.items() if g[0].method == "learned"}
    fig, axes = _new(11.5, 4.6, 1, 2)
    ax_q, ax_snr = axes[0]
    handles: list[Line2D] = []
    labels: list[str] = []
    dbp_index = 0
    any_bound = False
    for group in baselines.values():
        done = sorted((r for r in group if r.complete), key=lambda r: float(r.power_dbm or 0))
        if not done:
            continue
        style = style_for(done[0])
        linestyle = style.linestyle
        if style is STYLES["dbp_multistep"]:
            linestyle = DBP_DASHES[dbp_index % len(DBP_DASHES)]
            dbp_index += 1
        x = [float(r.power_dbm or 0) for r in done]
        q = [q_value(r) for r in done]
        snr = [lookup(r.test, "snr_db.total") for r in done]
        reference = done[0].method == "dsp_only"  # drawn on top: linear often coincides
        kw = {
            "color": style.color,
            "linestyle": linestyle,
            "linewidth": 1.2 if reference else 2.0,
            "zorder": 4 if reference else 2,
        }
        ax_q.plot(x, [v for v, _ in q], marker="o", markersize=3.2, **kw)
        ax_snr.plot(x, snr, marker="o", markersize=3.2, **kw)
        bound = [(xi, v) for xi, (v, b) in zip(x, q, strict=True) if b and v is not None]
        if bound:
            any_bound = True
            ax_q.plot(
                *zip(*bound, strict=True),
                linestyle="none",
                marker="^",
                markersize=7,
                markerfacecolor="white",
                markeredgecolor=style.color,
            )
        handles.append(_proxy(style.color, "o", linestyle, markersize=3.2, linewidth=1.6))
        labels.append(label_for(done[0]))
    n = len(learned)
    offsets = np.linspace(-LEARNED_OFFSET_DB, LEARNED_OFFSET_DB, n) if n > 1 else np.zeros(n)
    not_learned: list[str] = []
    for offset, group in zip(offsets, learned.values(), strict=True):
        done = [r for r in group if r.complete]
        if not done:
            continue
        style = style_for(done[0])
        for r in done:
            px = float(r.power_dbm or 0) + float(offset)
            pq, pbound = q_value(r)
            any_bound |= pbound
            face = "white" if pbound else style.color
            kw = {"marker": style.marker, "markersize": 7, "linestyle": "none"}
            ax_q.plot(
                [px],
                [pq],
                markerfacecolor=face,
                markeredgecolor=style.color,
                markeredgewidth=1.3,
                **kw,
            )
            ax_snr.plot(
                [px],
                [lookup(r.test, "snr_db.total")],
                color=style.color,
                markeredgecolor="white",
                markeredgewidth=0.6,
                **kw,
            )
            if _not_learned(r):
                not_learned.append(f"{r.base_name} ({r.power_dbm:+g} dBm)")
        label = label_for(done[0]) + ("*" if any(_not_learned(r) for r in done) else "")
        handles.append(
            _proxy(
                style.color,
                style.marker,
                markersize=7,
                markeredgecolor="white",
                markeredgewidth=0.6,
            )
        )
        labels.append(label)
    ax_q.set_ylabel("Q from BER [dB]", color=TEXT)
    ax_snr.set_ylabel("SNR [dB]", color=TEXT)
    for ax in (ax_q, ax_snr):
        ax.set_xlabel("Launch power per channel [dBm]", color=TEXT)
    dataset_ids = sorted({str(r.dataset_id) for r in chosen if r.complete})
    fig.suptitle(f"{dataset}  ({', '.join(dataset_ids)}), test split", fontsize=10, color=TEXT)
    fig.legend(handles, labels, loc="outside right upper", fontsize=8, frameon=False)
    notes = [
        "Q and SNR after the validation-fitted gain correction. Learned models are measured "
        f"at the marked powers only; their markers are offset by up to +-{LEARNED_OFFSET_DB} dB "
        "horizontally for legibility.",
        LOWER_BOUND_NOTE if any_bound else "",
        (
            "* validation MSE not below zero compensation (training not successful): "
            + ", ".join(not_learned)
        )
        if not_learned
        else "",
        "Not complete: " + "; ".join(_not_complete(chosen)) if _not_complete(chosen) else "",
    ]
    _note(fig, notes)
    return _save(fig, path)


# --- training curves ------------------------------------------------------------------------


def training_curves(records: Sequence[RunRecord], track: str, power: float, path: Path) -> Path:
    """Validation MSE ratio per epoch for every learned run at one power."""
    runs = [
        r
        for r in records
        if r.track == track and r.power_dbm == power and r.learned_method and r.expected
    ]
    logs = [(r, r.train_log()) for r in runs]
    drawn = [(r, log) for r, log in logs if any(e.get("val_mse_ratio") is not None for e in log)]
    if not drawn:
        raise NothingToPlot(f"no training log in {track} at {power:+g} dBm")
    fig, axes = _new(10, 5.2)
    ax = axes[0][0]
    tolerance = next(
        (lookup(r.train_summary, "learned_tolerance") for r, _ in drawn if r.train_summary),
        LEARNED_TOLERANCE,
    )
    threshold = 1.0 - float(tolerance)
    ax.axhline(threshold, color=GREY, linestyle="--", linewidth=1.0)
    ax.annotate(
        f"MSE-below-zero-compensation threshold 1 - {tolerance:g}",
        (1.0, threshold),
        xycoords=("axes fraction", "data"),
        xytext=(-2, 3),
        textcoords="offset points",
        ha="right",
        fontsize=7.5,
        color=TEXT,
    )
    top = 0.0
    handles, labels = [], []
    for r, log in drawn:
        style = style_for(r)
        epochs = [e["epoch"] for e in log if e.get("val_mse_ratio") is not None]
        ratios = [e["val_mse_ratio"] for e in log if e.get("val_mse_ratio") is not None]
        top = max(top, max(ratios))
        ax.plot(epochs, ratios, color=style.color, linewidth=1.5)
        best = lookup(r.train_summary, "best_epoch")
        if best in epochs:
            ax.plot(
                [best],
                [ratios[epochs.index(best)]],
                marker=style.marker,
                markersize=6,
                color=style.color,
                markeredgecolor="white",
                linestyle="none",
            )
        status = "" if r.complete else f" ({r.status.replace('_', ' ')})"
        handles.append(_proxy(style.color, style.marker, "-", markersize=6, linewidth=1.5))
        labels.append(label_for(r) + status)
    clipped = top > 1.1
    if clipped:
        ax.set_ylim(top=1.1)
    ax.set_xlabel("Epoch", color=TEXT)
    ax.set_ylabel("Validation MSE / zero-compensation MSE", color=TEXT)
    fig.suptitle(
        f"Training curves, {track}, {power:+g} dBm (main run after LR selection)",
        fontsize=10,
        color=TEXT,
    )
    fig.legend(handles, labels, loc="outside right upper", fontsize=8, frameon=False)
    no_log = [r.base_name for r, log in logs if (r, log) not in drawn]
    _note(
        fig,
        [
            "Markers: selected (minimum validation MSE) epoch. Below the dashed line the MSE is "
            "below zero compensation (training success only: a lower MSE does not imply a Q "
            "gain; see Delta Q in the tables).",
            "Values above 1.1 are clipped." if clipped else "",
            "No training log: " + ", ".join(no_log) if no_log else "",
        ],
    )
    return _save(fig, path)


# --- constellations ------------------------------------------------------------------------


def _best(candidates: Sequence[RunRecord]) -> RunRecord | None:
    """Highest validation Q (selection never uses test)."""
    scored = [(lookup(r.val, "q_db"), r) for r in candidates if lookup(r.val, "q_db") is not None]
    return max(scored, key=lambda t: float(t[0]))[1] if scored else None


def _corrected_x(record: RunRecord) -> tuple[np.ndarray, np.ndarray] | None:
    sample = record.sample()
    if sample is None:
        return None
    gain = lookup(record.test, "gain_correction.X")
    a = complex(gain["re"], gain["im"]) if isinstance(gain, Mapping) else 1.0
    return np.asarray(sample["recovered"][0]) / a, np.asarray(sample["tx"][0])


def constellations(
    records: Sequence[RunRecord],
    track: str,
    dataset: str,
    power: float,
    path: Path,
    extra_runs: Sequence[str] = (),
) -> Path:
    """X-polarization constellations: DSP only, best DBP, best learned (+ selected runs)."""
    at = [
        r
        for r in records
        if r.track == track and r.dataset == dataset and r.power_dbm == power and r.complete
    ]
    by_key = {r.key: r for r in records}
    panels: list[tuple[str, RunRecord]] = []
    missing: list[str] = []
    for title, candidates in (
        ("DSP only (equalizer input)", [r for r in at if r.method == "dsp_only"]),
        ("Best DBP", [r for r in at if r.method == "dbp"]),
        ("Best learned", [r for r in at if r.learned_method]),
    ):
        best = _best(candidates)
        if best is None:
            missing.append(title)
        else:
            panels.append(
                (title if title.startswith("DSP") else f"{title}: {label_for(best)}", best)
            )
    for key in extra_runs:
        record = by_key.get(key)
        if record is None or not record.complete:
            missing.append(f"{key} ({'unknown' if record is None else record.status})")
        elif all(record is not p for _, p in panels):
            panels.append((label_for(record), record))
    data: list[tuple[str, RunRecord, tuple[np.ndarray, np.ndarray]]] = []
    for title, record in panels:
        xy = _corrected_x(record)
        if xy is not None:
            data.append((title, record, xy))
    if not data:
        raise NothingToPlot(f"no prediction sample in {track}/{dataset} at {power:+g} dBm")
    fig, axes = _new(3.4 * len(data), 3.9, 1, len(data))
    limit = 1.05 * max(float(np.nanmax(np.abs(np.r_[y.real, y.imag]))) for _, _, (y, _) in data)
    for ax, (title, record, (y, tx)) in zip(axes[0], data, strict=True):
        style = style_for(record)
        ax.scatter(
            y.real, y.imag, s=2.0, alpha=0.5, color=style.color, linewidths=0, rasterized=True
        )
        ideal = np.unique(np.round(tx, 6))
        ax.plot(ideal.real, ideal.imag, "+", color=OKABE_ITO["black"], markersize=6)
        ax.set_xlim(-limit, limit)
        ax.set_ylim(-limit, limit)
        ax.set_aspect("equal")
        q, bound = q_value(record)
        q_text = "Q undefined" if q is None else f"Q {'>=' if bound else '='} {q:.2f} dB (test)"
        ax.set_title(f"{title}\n{q_text}", fontsize=8.5, color=TEXT)
        ax.set_xlabel("In-phase", color=TEXT)
    axes[0][0].set_ylabel("Quadrature", color=TEXT)
    fig.suptitle(f"{dataset}, {track}, {power:+g} dBm, X polarization", fontsize=10, color=TEXT)
    _note(
        fig,
        [
            "First 2048 evaluated test positions of frame 0, each output divided by its "
            "validation-fitted gain (the decision input); + marks the transmitted constellation. "
            "'Best' = highest validation Q among complete runs at this power. The received signal "
            "after the common DSP is the DSP-only output.",
            "Not available: " + "; ".join(missing) if missing else "",
        ],
    )
    return _save(fig, path)


# --- ablation ------------------------------------------------------------------------------


def _q_ci(record: RunRecord) -> tuple[float | None, float | None]:
    total = lookup(record.test, "ber.total") or {}
    return total.get("q_db_ci_low"), total.get("q_db_ci_high")


def ablation_family(
    rows: Sequence[Mapping[str, Any]],
    records: Sequence[RunRecord],
    refs: References,
    family: str,
    path: Path,
) -> Path:
    """Changed run vs partner, one row per pair (test Q with 95 % CP intervals)."""
    by_key = {r.key: r for r in records}
    keys = [str(k) for row in rows for k in (row["run"], row["partner"]) if k]
    if not any(k in by_key and by_key[k].complete for k in keys):
        raise NothingToPlot(f"no complete run in ablation family {family}")
    fig, axes = _new(10, 1.3 + 0.55 * len(rows))
    ax = axes[0][0]
    side = blended_transform_factory(ax.transAxes, ax.transData)
    any_bound = False
    dsp_q: set[float] = set()
    power = sorted({float(row["power_dbm"]) for row in rows})
    ylabels = []
    for i, row in enumerate(rows):
        run = by_key.get(str(row["run"]))
        partner = by_key.get(str(row["partner"])) if row["partner"] else None
        entry = str(row["run"]).split("/")[-1].split("__")[0]
        other = "" if not row["partner"] else str(row["partner"]).split("/")[-1].split("__")[0]
        power_label = f" ({row['power_dbm']:+g} dBm)" if len(power) > 1 else ""
        ylabels.append(
            f"{row['component']}{power_label}\n{entry}" + (f" vs {other}" if other else "")
        )
        points = []
        for record, is_partner in ((partner, True), (run, False)):
            if record is None or not record.complete:
                continue
            q, bound = q_value(record)
            if q is None:
                continue
            any_bound |= bound
            low, high = _q_ci(record)
            err = [[q - low if low is not None else 0.0], [high - q if high is not None else 0.0]]
            style = style_for(record)
            color = OKABE_ITO["black"] if is_partner else style.color
            face = "white" if (bound or is_partner) else color
            ax.errorbar(
                [q],
                [i],
                xerr=err,
                fmt=style.marker if not is_partner else "o",
                markersize=7,
                color=color,
                markerfacecolor=face,
                markeredgewidth=1.3,
                elinewidth=1.0,
                capsize=2,
                zorder=3,
            )
            points.append(q)
            ref = refs.get(record)
            if ref is not None and q_value(ref)[0] is not None:
                dsp_q.add(round(float(q_value(ref)[0] or 0.0), 9))
        if len(points) == 2:
            ax.plot(points, [i, i], color=GREY, linewidth=1.0, zorder=2)
            dq = row.get("delta_q_vs_partner_db")
            if dq is not None:
                prefix = {"lower_bound": ">=", "upper_bound": "<="}.get(
                    str(row["delta_q_kind"]), ""
                )
                raw = row.get("delta_q_vs_partner_raw_db")
                raw_prefix = {"lower_bound": ">=", "upper_bound": "<="}.get(
                    str(row.get("delta_q_kind_raw")), ""
                )
                raw_text = "" if raw is None else f" (raw {raw_prefix}{raw:+.2f})"
                if row.get("delta_q_sign_differs"):
                    raw_text += " sign differs"
                ax.annotate(
                    f"{prefix}{dq:+.2f} dB{raw_text}",
                    (max(points), i),
                    xytext=(8, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=7.5,
                    color=TEXT,
                )
        status = [
            f"{name}: {rec.status.replace('_', ' ') if rec else 'not run'}"
            for name, rec, key in ((entry, run, row["run"]), (other, partner, row["partner"]))
            if key and (rec is None or not rec.complete)
        ]
        if status:
            ax.text(
                0.01,
                i - 0.32,
                "; ".join(status),
                transform=side,
                fontsize=7,
                color=GREY,
                va="center",
            )
    for q in sorted(dsp_q):
        ax.axvline(q, color=OKABE_ITO["black"], linestyle=":", linewidth=1.0)
        ax.annotate(
            "DSP only",
            (q, 0.0),
            xycoords=("data", "axes fraction"),
            xytext=(2, 3),
            textcoords="offset points",
            fontsize=7.5,
            color=TEXT,
        )
    ax.set_yticks(range(len(rows)), ylabels, fontsize=7.5)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlabel("Test Q [dB]", color=TEXT)
    family_style = STYLES.get(family, FALLBACK)
    handles = [
        _proxy(family_style.color, family_style.marker, markersize=7),
        _proxy(OKABE_ITO["black"], "o", markersize=7, markerfacecolor="white"),
    ]
    fig.legend(
        handles,
        ["changed run", "partner (reference)"],
        loc="outside right upper",
        fontsize=8,
        frameon=False,
    )
    fig.suptitle(
        f"Ablation: {family} ({', '.join(f'{p:+g}' for p in power)} dBm, test split)",
        fontsize=10,
        color=TEXT,
    )
    _note(
        fig,
        [
            "Error bars: 95 % Clopper-Pearson interval of each Q (bits treated as independent; the "
            "frame-to-frame spread is larger). Differences below 0.1 dB are not claimed.",
            "Q and the annotated difference are gain-corrected (primary); '(raw ...)' is the "
            "same difference without the gain correction.",
            LOWER_BOUND_NOTE if any_bound else "",
        ],
    )
    return _save(fig, path)


# --- Performer scaling -----------------------------------------------------------------------


def performer_scaling(rows: Sequence[Mapping[str, Any]], path: Path) -> Path:
    """Exact vs FAVOR+ attention: peak memory and latency vs window length (log-log)."""
    if not rows:
        raise NothingToPlot("empty scaling record")
    fig, axes = _new(11, 4.3, 1, 2)
    ax_mem, ax_lat = axes[0]
    kinds = (
        ("exact", "transformer", "Exact softmax (Transformer)"),
        ("favor", "performer", "FAVOR+ (Performer)"),
    )
    memory_seen = False
    handles, labels = [], []
    for attention, family, label in kinds:
        part = sorted(
            (r for r in rows if r["attention"] == attention), key=lambda r: r["input_length"]
        )
        if not part:
            continue
        style = STYLES[family]
        lengths = [int(r["input_length"]) for r in part]
        memory = [r.get("peak_memory_bytes") for r in part]
        latency = [float(r["latency_median_s"]) * 1e3 for r in part]
        kw = {"color": style.color, "marker": style.marker, "markersize": 6, "linewidth": 1.6}
        if any(m is not None for m in memory):
            memory_seen = True
            ax_mem.plot(
                [n for n, m in zip(lengths, memory, strict=True) if m is not None],
                [m / 2**20 for m in memory if m is not None],
                **kw,
            )
        ax_lat.plot(lengths, latency, **kw)
        features = part[0].get("n_features")
        handles.append(_proxy(style.color, style.marker, "-", markersize=6, linewidth=1.6))
        labels.append(label + (f", m = {features}" if features else ""))
    for ax in (ax_mem, ax_lat):
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xlabel("Window length L_in [symbols]", color=TEXT)
    ax_mem.set_ylabel("Peak device memory [MiB]", color=TEXT)
    ax_lat.set_ylabel("Median latency per batch [ms]", color=TEXT)
    if not memory_seen:
        ax_mem.text(
            0.5,
            0.5,
            "peak memory not recorded (CPU run)",
            transform=ax_mem.transAxes,
            ha="center",
            va="center",
            fontsize=9,
            color=GREY,
        )
    bench = rows[0].get("benchmark") or {}
    device = bench.get("device_name") or bench.get("device") or "unknown device"
    fig.suptitle(
        f"Attention cost vs window length ({device}, {bench.get('precision', '?')})",
        fontsize=10,
        color=TEXT,
    )
    fig.legend(handles, labels, loc="outside right upper", fontsize=8, frameon=False)
    windows = rows[0].get("windows_per_batch")
    _note(
        fig,
        [
            f"Untrained models with ContextSpec(L/4, L/2, L/4), {windows} windows per batch, "
            "inference mode; optical_comm.models.performer.analysis.attention_scaling.",
        ],
    )
    return _save(fig, path)


# --- label placement --------------------------------------------------------------------------

_CANDIDATES = (
    (6, 3),
    (6, -11),
    (6, 15),
    (6, -23),
    (6, 27),
    (-6, 3),
    (-6, -11),
    (6, 39),
    (6, -35),
    (-6, 15),
    (-6, -23),
)


def place_labels(
    fig: Figure, ax: Any, items: Sequence[tuple[float, float, str]], fontsize: float = 7.5
) -> None:
    """Annotate points, choosing per label the first offset that overlaps no earlier label
    and no data point (greedy, deterministic; positions after the final layout)."""
    fig.draw_without_rendering()
    scale = fig.dpi / 72.0
    height = fontsize * 1.3 * scale
    obstacles = []
    for x, y, _ in items:
        px, py = ax.transData.transform((x, y))
        obstacles.append((px - 6 * scale, py - 6 * scale, px + 6 * scale, py + 6 * scale))

    def overlaps(box: tuple[float, float, float, float]) -> bool:
        return any(
            box[0] < o[2] and o[0] < box[2] and box[1] < o[3] and o[1] < box[3] for o in obstacles
        )

    for x, y, text in sorted(items, key=lambda t: (t[0], t[1], t[2])):
        px, py = ax.transData.transform((x, y))
        width = len(text) * fontsize * 0.56 * scale
        chosen, box = _CANDIDATES[0], (0.0, 0.0, 0.0, 0.0)
        for dx, dy in _CANDIDATES:
            left = px + dx * scale if dx > 0 else px + dx * scale - width
            bottom = py + dy * scale - 0.3 * height
            box = (left, bottom, left + width, bottom + height)
            if not overlaps(box):
                chosen = (dx, dy)
                break
        else:
            dx, dy = chosen
            left = px + dx * scale
            box = (left, py + dy * scale, left + width, py + dy * scale + height)
        obstacles.append(box)
        dx, dy = chosen
        far = abs(dy) > 10
        ax.annotate(
            text,
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=fontsize,
            color=TEXT,
            ha="left" if dx > 0 else "right",
            va="center",
            arrowprops={
                "arrowstyle": "-",
                "color": GREY,
                "linewidth": 0.5,
                "shrinkA": 0,
                "shrinkB": 3,
            }
            if far
            else None,
        )


def _bound_arrow(ax: Any, x: float, y: float, kind: str | None, color: str) -> None:
    if kind in ("lower_bound", "upper_bound"):
        up = kind == "lower_bound"
        ax.annotate(
            "",
            (x, y),
            xytext=(0, 13 if up else -13),
            textcoords="offset points",
            arrowprops={
                "arrowstyle": "<-",
                "color": color,
                "linewidth": 1.0,
                "shrinkA": 0,
                "shrinkB": 4,
            },
        )


def _missing_box(fig: Figure, title: str, lines: Sequence[str], top: float) -> None:
    if not lines:
        return
    width = int(fig.get_figwidth() * 15)
    body = "\n".join(textwrap.fill(line, width) for line in lines)
    fig.text(
        0.0,
        top - 0.02,
        f"{title}\n{body}",
        ha="left",
        va="top",
        fontsize=7.5,
        color=TEXT,
        bbox={"boxstyle": "round,pad=0.4", "facecolor": "#F5F5F5", "edgecolor": GREY},
    )


# --- common scatter: ΔQ vs RMPS per polarization symbol ---------------------------------------


def sign_change_note(
    rows: Sequence[Mapping[str, Any]],
    corrected: str = "y_delta_q_db",
    raw: str = "y_delta_q_raw_db",
    label: str = "label",
) -> str:
    """One line naming the points whose ΔQ sign differs between corrected and raw."""
    flipped = [
        f"{r[label]} {r['power_dbm']:+g} dBm ({r[corrected]:+.2f} / {r[raw]:+.2f})"
        for r in rows
        if r.get("delta_q_sign_differs")
    ]
    if not flipped:
        return ""
    return "Sign of Delta Q differs between gain-corrected and raw (corrected / raw dB): " + (
        "; ".join(flipped)
    )


def claim_change_note(rows: Sequence[Mapping[str, Any]], label: str = "label") -> str:
    """One line naming the points whose 0.1 dB claim differs between corrected and raw."""
    changed = [
        f"{r[label]} {r['power_dbm']:+g} dBm ({r['delta_q_claim']} / {r['delta_q_claim_raw']})"
        for r in rows
        if r.get("delta_q_claim_differs")
    ]
    if not changed:
        return ""
    return (
        "Conclusion at the 0.1 dB level depends on the gain correction (corrected / raw): "
        + "; ".join(changed)
    )


def common_scatter(
    points: Any, records: Sequence[RunRecord], path: Path, *, raw: bool = False
) -> Path:
    """All common-track methods on one RMPS-vs-ΔQ plane; marker = power, colour = method.

    ``points`` is the :func:`optical_comm.reporting.focus.scatter_points` table. ``raw``
    draws ΔQ without the gain correction (``y_delta_q_raw_db``); the default is the
    gain-corrected (primary) ΔQ.
    """
    y_key, kind_key, plotted_key = (
        ("y_delta_q_raw_db", "delta_q_kind_raw", "plotted_raw")
        if raw
        else ("y_delta_q_db", "delta_q_kind", "plotted")
    )
    rows = points.to_dict("records")
    drawn = [r for r in rows if r[plotted_key]]
    if not drawn:
        raise NothingToPlot("no complete common-track run with RMPS and a DSP-only reference")
    by_key = {r.key: r for r in records}
    fig, axes = _new(12, 7.2)
    ax = axes[0][0]
    ax.set_xscale("log")
    ax.axhline(0.0, color=OKABE_ITO["black"], linewidth=1.0)
    labels: list[tuple[float, float, str]] = []
    any_bound = False
    entries = list(dict.fromkeys(r["entry"] for r in drawn))
    for entry in entries:
        mine = sorted((r for r in drawn if r["entry"] == entry), key=lambda r: r["power_dbm"])
        record = by_key[mine[0]["run"]]
        style = style_for(record)
        xs = [float(r["x_plotted"]) for r in mine]
        ys = [float(r[y_key]) for r in mine]
        ax.plot(
            xs,
            ys,
            color=style.color,
            linewidth=0.8,
            alpha=0.7,
            linestyle="-" if record.learned_method else "--",
        )
        for r, x, y in zip(mine, xs, ys, strict=True):
            bound = r[kind_key] in ("lower_bound", "upper_bound")
            any_bound |= bound
            ax.plot(
                [x],
                [y],
                linestyle="none",
                marker=r["marker"],
                markersize=8,
                markerfacecolor="white" if bound else style.color,
                markeredgecolor=style.color if bound else "white",
                markeredgewidth=1.2,
                zorder=3,
            )
            _bound_arrow(ax, x, y, r[kind_key], style.color)
        top = max(range(len(ys)), key=lambda i: ys[i])
        labels.append((xs[top], ys[top], str(mine[0]["label"])))
    ax.set_xlabel(
        "Real multiplications per polarization symbol (theoretical, incl. feature "
        "generation; log scale)",
        color=TEXT,
    )
    ax.set_ylabel(
        f"Delta Q vs DSP only [dB], {'raw (no gain correction)' if raw else 'gain-corrected'}"
        " (same test data and power)",
        color=TEXT,
    )
    powers = sorted({float(r["power_dbm"]) for r in rows})
    marker_of = {float(r["power_dbm"]): r["marker"] for r in rows}
    handles = [_proxy("#555555", marker_of[p], markersize=8) for p in powers]
    names = [f"{p:+g} dBm" for p in powers]
    handles += [
        _proxy("#555555", "None", "-", linewidth=0.8),
        _proxy("#555555", "None", "--", linewidth=0.8),
    ]
    names += ["learned (points of one method joined)", "training-free"]
    handles.append(_proxy(OKABE_ITO["black"], "None", "-", linewidth=1.0))
    names.append("DSP only (Delta Q = 0 dB)")
    if any_bound:
        handles.append(_proxy("#555555", "o", markersize=8, markerfacecolor="white"))
        names.append("open + arrow: zero test errors (Delta Q is a bound)")
    fig.legend(handles, names, loc="outside right upper", fontsize=8, frameon=False)
    ax.set_title(
        "Common comparison: compensation vs complexity (test split, "
        + ("raw Q, no gain correction)" if raw else "gain-corrected Q, primary)"),
        fontsize=10.5,
        color=TEXT,
    )
    place_labels(fig, ax, labels)
    bottom = _note(
        fig,
        [
            "Colour = method (shared hues are told apart by the labels); marker = launch power. "
            "x positions are offset deterministically for legibility: "
            "+-0.02 decade between the powers of one method and 0.06 decade between methods "
            "whose RMPS lie within 0.03 decade; true values in common_scatter_points.csv.",
            "RMPS: learned and linear = complexity.json rmps_theoretical_per_pol_symbol (half the "
            "per-DP-slot value); DBP = Hamgini et al. Eq. 9 (NFFT 1024 overlap-save, DBP sps; NL "
            "exponent and intensity filter not counted). DSP only has 0 multiplications: the "
            "Delta Q = 0 line.",
            (
                "Raw: each run's Q and the DSP-only Q both without the validation-fitted gain "
                "correction (*_raw.json). The primary figure is common_scatter_rmps_dq.png "
                "(gain-corrected)."
                if raw
                else "Gain-corrected: each run's Q and the DSP-only Q both after their own "
                "validation-fitted gain correction (raw variant: common_scatter_rmps_dq_raw.png)."
            ),
            sign_change_note(rows),
            claim_change_note(rows),
        ],
    )
    grouped: dict[tuple[str, str], list[str]] = {}
    for r in rows:
        if not r[plotted_key]:
            status = str(r["status"]).replace("_", " ")
            if r["status"] == "complete":
                status = "no RMPS or no DSP-only reference" + (" or no raw metrics" if raw else "")
            grouped.setdefault((str(r["label"]), status), []).append(f"{r['power_dbm']:+g}")
    missing = [f"{label}: {status} at {', '.join(p)} dBm" for (label, status), p in grouped.items()]
    _missing_box(fig, "Missing (not drawn):", ["; ".join(missing)] if missing else [], bottom)
    return _save(fig, path)


# --- Performer / Preformer focus ---------------------------------------------------------------


def focus_figure(table: Any, records: Sequence[RunRecord], power: float, path: Path) -> Path:
    """Delta Q and throughput vs RMPS per polarization symbol for the focus runs at one power."""
    from optical_comm.reporting.focus import HYPOTHESIS_DELTA_Q_DB, HYPOTHESIS_RMPS_BAND

    rows = [r for r in table.to_dict("records") if r["power_dbm"] == power]
    drawn = [r for r in rows if r["status"] == "complete" and r["rmps_theoretical_per_pol_symbol"]]
    if not drawn:
        raise NothingToPlot(f"no complete focus run at {power:+g} dBm")
    by_key = {r.key: r for r in records}
    fig, axes = _new(12.5, 5.2, 1, 2)
    ax_q, ax_t = axes[0]
    low, high = HYPOTHESIS_RMPS_BAND
    ax_q.fill_between(
        [low, high],
        HYPOTHESIS_DELTA_Q_DB,
        HYPOTHESIS_DELTA_Q_DB + 1.0,
        color=OKABE_ITO["bluish_green"],
        alpha=0.12,
        linewidth=0,
    )
    ax_q.annotate(
        "hypothesis: ~1e5 mult./pol. symbol, +2-3 dB",
        (low, HYPOTHESIS_DELTA_Q_DB + 1.0),
        xytext=(2, 3),
        textcoords="offset points",
        fontsize=7,
        color=TEXT,
    )
    ax_q.axhline(0.0, color=OKABE_ITO["black"], linewidth=0.9)
    q_labels, t_labels = [], []
    any_bound = False
    for r in drawn:
        record = by_key[r["run"]]
        style = style_for(record)
        x = float(r["rmps_theoretical_per_pol_symbol"])
        dq = r["delta_q_db"]
        if dq is not None:
            bound = r["delta_q_kind"] in ("lower_bound", "upper_bound")
            any_bound |= bound
            executed = r["rmps_executed_per_pol_symbol"]
            if executed and executed != x:
                ax_q.plot([x, executed], [dq, dq], color=style.color, linewidth=0.7, alpha=0.6)
                ax_q.plot([executed], [dq], marker="|", markersize=8, color=style.color)
            ax_q.plot(
                [x],
                [dq],
                linestyle="none",
                marker=style.marker,
                markersize=8,
                markerfacecolor="white" if bound else style.color,
                markeredgecolor=style.color if bound else "white",
                markeredgewidth=1.2,
            )
            _bound_arrow(ax_q, x, float(dq), r["delta_q_kind"], style.color)
            q_labels.append((x, float(dq), record.base_name))
        throughput = r["bench_throughput_symbols_per_s"]
        if throughput:
            ax_t.plot(
                [x],
                [float(throughput)],
                linestyle="none",
                marker=style.marker,
                markersize=8,
                color=style.color,
                markeredgecolor="white",
            )
            t_labels.append((x, float(throughput), record.base_name))
    for ax in (ax_q, ax_t):
        ax.set_xscale("log")
        ax.set_xlabel("Real multiplications per polarization symbol (theoretical)", color=TEXT)
    ax_t.set_yscale("log")
    ax_q.set_ylabel("Delta Q vs DSP only [dB]", color=TEXT)
    ax_t.set_ylabel("Inference throughput [pol. symbols/s]", color=TEXT)
    devices = sorted({str(r["bench_device_name"]) for r in drawn if r["bench_device_name"]})
    batch = sorted({int(r["bench_batch_positions"]) for r in drawn if r["bench_batch_positions"]})
    ax_t.set_title(
        f"{', '.join(devices) or 'no benchmark'}; batch {batch or '-'} positions",
        fontsize=8.5,
        color=TEXT,
    )
    fig.suptitle(
        f"Performer / Preformer focus at {power:+g} dBm (test split)", fontsize=10.5, color=TEXT
    )
    place_labels(fig, ax_q, q_labels)
    place_labels(fig, ax_t, t_labels)
    missing = [f"{r['run']} ({str(r['status']).replace('_', ' ')})" for r in rows if r not in drawn]
    _note(
        fig,
        [
            "Filled marker: theoretical multiplications; '|' joined to it: executed "
            "multiplications of the implementation. Shaded: the hypothesis to test (not a "
            "selection criterion).",
            LOWER_BOUND_NOTE.replace("Q a lower bound", "Delta Q a bound") if any_bound else "",
            "Delta Q is gain-corrected (primary); raw values in performer_preformer_focus.csv.",
            sign_change_note(drawn, "delta_q_db", "delta_q_raw_db", "entry"),
            claim_change_note(drawn, "entry"),
            "Missing: " + "; ".join(missing) if missing else "",
        ],
    )
    return _save(fig, path)


def boundary_profiles(profiles: Sequence[tuple[RunRecord, Mapping[str, Any]]], path: Path) -> Path:
    """MSE vs block offset and vs distance to the nearest segment boundary (relative to mean)."""
    usable = [(r, p) for r, p in profiles if p.get("block") or p.get("segment")]
    if not usable:
        raise NothingToPlot(
            "no analysis/boundary_profile.json; run python -m optical_comm.reporting.analysis "
            "<run_dir> after training"
        )
    fig, axes = _new(12, 4.6, 1, 2)
    ax_b, ax_s = axes[0]
    handles, labels = [], []
    for record, profile in usable:
        style = style_for(record)
        for ax, part, key in (
            (ax_b, "block", "by_block_offset"),
            (ax_s, "segment", "by_boundary_distance"),
        ):
            section = profile.get(part)
            if not section:
                continue
            mean = float(section["mse"])
            index = section[key]["index"]
            mse = [None if v is None else float(v) / mean for v in section[key]["mse"]]
            ax.plot(index, mse, color=style.color, marker=style.marker, markersize=3, linewidth=1.2)
        handles.append(_proxy(style.color, style.marker, "-", markersize=4, linewidth=1.2))
        labels.append(f"{record.base_name} ({record.power_dbm:+g} dBm)")
    ax_b.set_xlabel("Offset within the output block", color=TEXT)
    ax_s.set_xlabel("Distance to the nearest L0 segment boundary [tokens]", color=TEXT)
    for ax in (ax_b, ax_s):
        ax.axhline(1.0, color=GREY, linestyle="--", linewidth=0.8)
        ax.set_ylabel("MSE / mean MSE", color=TEXT)
    fig.legend(handles, labels, loc="outside right upper", fontsize=8, frameon=False)
    fig.suptitle(
        "Error vs position in block and segment (test split, frozen best.pt)",
        fontsize=10.5,
        color=TEXT,
    )
    _note(
        fig,
        [
            "Both polarizations pooled, after the validation-fitted gain correction. "
            "Right panel: models with segments (Preformer) only."
        ],
    )
    return _save(fig, path)
