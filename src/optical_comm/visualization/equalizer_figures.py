"""Figures of the finished equalizers, drawn from the values computed in ``equalizers``."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.ticker import StrMethodFormatter

from optical_comm.reporting.styles import TEXT
from optical_comm.visualization.equalizers import Correction, Reach, Score
from optical_comm.visualization.figures import DENSITY, _power, _power_colors, _style
from optical_comm.visualization.forward_figures import COLORS, OTHER, REFERENCE

REPEAT_STYLE = {
    "extended": ("s", "#f47230", "学習の上限を延ばした結果"),
    "seed": ("D", "#00b894", "乱数を変えた結果"),
}
SHORT = {
    "DBP 32 steps/span": "DBP 32分割/スパン",
    "DBP 1 step/span, filtered": "DBP 1分割（帯域制限）",
    "DBP 1 step/span": "DBP 1分割",
    "Linear 2x2 FIR": "線形 FIR",
    "LTNE-derived (SC, not original LTNE)": "LTNE 派生（SC 版）",
}


def short(label: str) -> str:
    return SHORT.get(label, label)


@dataclass(frozen=True)
class AccuracyRow:
    label: str
    learned: bool
    scores: Mapping[float, Score]  # by launch power
    repeats: Mapping[float, Sequence[tuple[str, Score]]] = field(default_factory=dict)


def accuracy_figure(rows: Sequence[AccuracyRow], reference: Mapping[float, Score]) -> Figure:
    """Q of every method per launch power, with the results of repeated trainings."""
    powers = list(reference)
    fig = Figure(figsize=(16, 0.42 * len(rows) + 2.2), layout="constrained")
    axes = fig.subplots(1, len(powers), squeeze=False)[0]
    y = np.arange(len(rows))[::-1]
    for i, (ax, power) in enumerate(zip(axes, powers, strict=True)):
        _style(ax)
        ax.axvline(reference[power].q_db, color=TEXT, linewidth=1, linestyle="--")
        for height, row in zip(y, rows, strict=True):
            score, repeats = row.scores.get(power), row.repeats.get(power, ())
            if score is None:
                continue
            values = [score.q_db, *(s.q_db for _, s in repeats)]
            ax.plot([min(values), max(values)], [height] * 2, color=REFERENCE, lw=2, zorder=1)
            for kind, repeat in repeats:
                marker, color, _ = REPEAT_STYLE[kind]
                ax.plot(repeat.q_db, height, marker, ms=6, mfc="white", mec=color, mew=1.7)
            if score.high is not None:
                ax.plot([score.low, score.high], [height] * 2, color=TEXT, lw=1, zorder=2)
            color = COLORS[0] if row.learned else TEXT
            marker = ">" if score.is_lower_bound else "o"
            ax.plot(score.q_db, height, marker, ms=8, color=color, mec="white", zorder=3)
            ax.annotate(
                score.text,
                (1.01, height),
                xycoords=("axes fraction", "data"),
                va="center",
                fontsize=9.5,
                color=TEXT,
            )
        ax.set_yticks(y, [short(r.label) for r in rows] if i == 0 else [""] * len(rows))
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.7, len(rows) - 0.3)
        ax.set_xlabel("Q [dB]（破線は補正なし、右の数字は値）", color=TEXT)
        ax.set_title(_power(power), fontsize=11.5, color=TEXT)
    first = axes[0]
    first.plot([], [], "o", ms=8, color=COLORS[0], label="学習型")
    first.plot([], [], "o", ms=8, color=TEXT, label="学習しない方式と線形")
    if any(s.is_lower_bound for r in rows for s in r.scores.values()):
        first.plot([], [], ">", ms=8, color=TEXT, label="誤り 0 個（値は下限）")
    used = {kind for r in rows for found in r.repeats.values() for kind, _ in found}
    for kind, (marker, color, name) in REPEAT_STYLE.items():
        if kind in used:
            first.plot([], [], marker, ms=6, mfc="white", mec=color, mew=1.7, label=name)
    fig.legend(loc="outside lower center", ncols=5, frameon=False, fontsize=10)
    fig.suptitle("補正モデルの精度と、学習をやり直したときのばらつき", fontsize=13, color=TEXT)
    return fig


def correction_figure(data: Mapping[str, Correction], baseline: str | None, power: float) -> Figure:
    """Applied correction, remaining error and harm, against the size of the distortion."""
    fig = Figure(figsize=(16, 5.6), layout="constrained")
    applied, left, worse = fig.subplots(1, 3)
    colors = iter(COLORS)
    size = next(iter(data.values())).size
    for name, values in data.items():
        reference = name == baseline
        look: dict[str, Any] = {
            "color": TEXT if reference else next(colors),
            "linestyle": ":" if reference else "-",
            "linewidth": 2,
            "marker": "o",
            "markersize": 5,
        }
        applied.plot(values.size, values.applied, label=short(name), **look)
        left.plot(values.size, values.remaining, **look)
        worse.plot(values.size, 100 * values.worse, **look)
    applied.axhline(1, color=TEXT, linewidth=1, linestyle="--")
    left.plot(size, size, color=OTHER, linewidth=1.4, linestyle="--")
    left.annotate("補正なし", (size[-2], size[-2]), xytext=(-8, 4), textcoords="offset points",
                  ha="right", fontsize=9.5, color=TEXT)  # fmt: skip
    applied.set_title("1. 必要な補正のうち、実際に動かした割合", fontsize=11, color=TEXT)
    applied.set_ylabel("実際の補正 ÷ 必要な補正（1 なら過不足なし）", color=TEXT)
    left.set_title("2. 補正した後に残ったずれ", fontsize=11, color=TEXT)
    left.set_ylabel("補正後のずれ（1 = 判定の境界まで）", color=TEXT)
    worse.set_title("3. 補正でかえって悪くなったシンボル", fontsize=11, color=TEXT)
    worse.set_ylabel("正しい点から遠ざかった割合 [%]", color=TEXT)
    for ax in (applied, left, worse):
        _style(ax)
        ax.set_xlim(0, None)
        ax.set_ylim(min(0, ax.get_ylim()[0]), None)
        ax.set_xlabel("補正前のずれ（1 = 判定の境界まで）", color=TEXT)
    fig.legend(loc="outside lower center", ncols=6, frameon=False, fontsize=10)
    fig.suptitle(
        f"補正モデルは、大きい歪みも直せているか（{_power(power)}、validation）",
        fontsize=13,
        color=TEXT,
    )
    return fig


def transfer_figure(
    data: Mapping[str, Mapping[float, Mapping[float, Score]]], reference: Mapping[float, Score]
) -> Figure:
    """Q of models trained at one launch power (inner key 1) and used at others (inner key 2)."""
    fig = Figure(figsize=(3.25 * len(data) + 0.6, 4.9), layout="constrained")
    axes = fig.subplots(1, len(data), squeeze=False, sharey=True)[0]
    trained = sorted({p for by_power in data.values() for p in by_power})
    colors = dict(zip(trained, _power_colors(trained), strict=True))
    base = np.array([reference[p].q_db for p in reference])
    for ax, (name, by_power) in zip(axes, data.items(), strict=True):
        _style(ax)
        ax.plot(list(reference), base, color=OTHER, lw=2, ls="--", label="補正なし（DSP only）")
        for own, scores in by_power.items():
            x, color = list(scores), colors[own]
            ax.plot(
                x, [scores[p].q_db for p in x], color=color, lw=2, label=f"{_power(own)} で学習"
            )
            for p in x:
                marker = "^" if scores[p].is_lower_bound else "o"
                ax.plot(p, scores[p].q_db, marker, color=color, ms=5)
            ax.plot(own, scores[own].q_db, "o", ms=12, mfc="none", mec=color, mew=1.8)
        ax.set_title(short(name), fontsize=11, color=TEXT)
        ax.set_xlabel("使うときの送信電力 [dBm]", color=TEXT)
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    axes[0].set_ylabel("Q [dB]", color=TEXT)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=5, frameon=False, fontsize=10)
    fig.suptitle(
        "学習した電力から外れても使えるか（丸で囲んだ点が学習した電力、validation）",
        fontsize=13,
        color=TEXT,
    )
    return fig


def influence_figure(
    data: Mapping[str, Reach], q_db: Mapping[str, Score], spread: float | None, power: float
) -> Figure:
    """Influence of every input position, and how much of the given context is used."""
    names = list(data)
    fig = Figure(figsize=(16, 0.48 * len(names) + 2.4), layout="constrained")
    strip, total, reach, quality = fig.subplots(1, 4, width_ratios=[2.0, 0.6, 1.0, 0.55])
    y = np.arange(len(names))[::-1]
    peak = max(float(d.share[d.offset != 0].max()) for d in data.values())
    norm = LogNorm(peak * 1e-5, peak)
    mesh = None
    for height, name in zip(y, names, strict=True):
        d = data[name]
        edges = np.append(d.offset - 0.5, d.offset[-1] + 0.5)
        shown = np.ma.masked_where(d.offset == 0, np.maximum(d.share, peak * 1e-5))
        mesh = strip.pcolormesh(
            edges, [height - 0.38, height + 0.38], shown[None], cmap=DENSITY, norm=norm
        )
    assert mesh is not None
    strip.set_xscale("symlog", linthresh=8, linscale=1.2)
    ticks = [0, *(s * k for k in (4, 8, 16, 32, 64, 128) for s in (-1, 1))]
    limit = max(int(np.abs(d.offset).max()) for d in data.values())
    ticks = [k for k in ticks if abs(k) <= limit]
    strip.set_xticks(ticks, [f"{k:+d}" if k else "0" for k in ticks], fontsize=9)
    strip.minorticks_off()
    strip.set_xlabel(
        "補正するシンボルから見た位置 [シンボル]（中央は自分自身で、色を付けない）", color=TEXT
    )
    strip.set_title("1. 前後のシンボルが出力を動かす強さ", fontsize=11, color=TEXT)
    fig.colorbar(
        mesh, ax=strip, location="bottom", shrink=0.6, aspect=45, label="影響の割合（全体を 1）"
    )

    for height, name in zip(y, names, strict=True):
        percent = 100 * (1 - data[name].own)
        total.plot([0, percent], [height] * 2, color=COLORS[0], lw=3, solid_capstyle="butt")
        total.plot(percent, height, "o", ms=8, color=COLORS[0])
        text = f"{percent:.1f}" if percent >= 0.05 else "0.05 未満"
        total.annotate(
            text, (percent, height), (8, 0), textcoords="offset points", va="center", color=TEXT
        )
    total.set_xlim(0, 1.45 * max(100 * (1 - d.own) for d in data.values()))
    total.set_xlabel("前後のシンボルの割合 [%]", color=TEXT)
    total.set_title("2. 前後から受ける影響の合計", fontsize=11, color=TEXT)

    for height, name in zip(y, names, strict=True):
        d = data[name]
        given = max(int(-d.offset[0]), int(d.offset[-1]))
        reach.plot([1, given], [height] * 2, color="#dcdcdc", lw=9, solid_capstyle="butt")
        for part, face in ((0.5, "white"), (0.9, COLORS[0])):
            r = d.covering(part)
            reach.plot(r, height, "o", ms=8, mfc=face, mec=COLORS[0], mew=1.8)
    reach.plot([], [], color="#dcdcdc", lw=9, label="モデルに渡している範囲")
    reach.plot([], [], "o", ms=8, mfc="white", mec=COLORS[0], mew=1.8, label="影響の半分が入る範囲")
    reach.plot([], [], "o", ms=8, color=COLORS[0], label="影響の 90% が入る範囲")
    reach.set_xscale("log", base=2)
    reach.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    reach.set_xlabel("前後のシンボル数", color=TEXT)
    reach.set_title("3. 渡した範囲と、実際に使っている範囲", fontsize=11, color=TEXT)
    if spread is not None:
        reach.axvline(spread / 2, color=TEXT, lw=1, ls="--", label="分散による広がり（片側）")
    fig.legend(loc="outside lower right", ncols=4, frameon=False, fontsize=9.5)
    for height, name in zip(y, names, strict=True):
        quality.plot(q_db[name].q_db, height, "o", ms=8, color=TEXT)
    quality.set_xlabel("Q [dB]", color=TEXT)
    quality.set_title("4. 精度", fontsize=11, color=TEXT)
    for ax in (strip, total, reach, quality):
        _style(ax)
        ax.set_yticks(y, [short(n) for n in names] if ax is strip else [""] * len(names))
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.7, len(names) - 0.3)
    strip.grid(False)
    fig.suptitle(
        f"補正モデルは、前後のどのシンボルを使っているか（{_power(power)}、validation）",
        fontsize=13,
        color=TEXT,
    )
    return fig
