"""Figures of the forward models, drawn from the arrays computed in ``forward_models``.

A few chosen methods keep one colour through all four figures; the rest are grey
and named on the axis.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from matplotlib.figure import Figure

from optical_comm.reporting.styles import TEXT
from optical_comm.visualization.figures import DENSITY, _density, _power, _style, iq_limit
from optical_comm.visualization.forward_models import Agreement, Growth, label

COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac")
OTHER = "#9a9a9a"
REFERENCE = "#c4c4c4"


def method_colors(chosen: Sequence[str]) -> dict[str, str]:
    if not 1 <= len(chosen) <= len(COLORS) or len(set(chosen)) != len(chosen):
        raise ValueError(f"choose 1 to {len(COLORS)} different methods")
    return dict(zip(chosen, COLORS, strict=False))


def _rows(ax: Any, methods: Sequence[str], *, names: bool) -> np.ndarray:
    """One line per method, the first at the top."""
    y = np.arange(len(methods))[::-1]
    _style(ax)
    ax.set_yticks(y, [label(m) for m in methods] if names else [""] * len(methods))
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(-0.7, len(methods) - 0.3)
    return y


def _pairs(ax: Any, y: np.ndarray, hollow: Any, filled: Any, colors: Sequence[str]) -> None:
    for height, a, b, color in zip(y, hollow, filled, colors, strict=True):
        ax.plot([a, b], [height, height], color=REFERENCE, linewidth=1.6, zorder=1)
        ax.plot(a, height, "o", markersize=7, mfc="white", mec=color, mew=1.8, zorder=2)
        ax.plot(b, height, "o", markersize=7.5, color=color, zorder=3)


def _pair_legend(ax: Any, hollow: str, filled: str, **options: Any) -> None:
    ax.plot([], [], "o", markersize=7, mfc="white", mec=TEXT, mew=1.8, label=hollow)
    ax.plot([], [], "o", markersize=7.5, color=TEXT, label=filled)
    ax.legend(frameon=False, fontsize=9.5, **options)


def growth_figure(data: Mapping[str, Growth], chosen: Sequence[str], power: float) -> Figure:
    """Single-span error by span, and what chaining and ASE make of it."""
    colors = method_colors(chosen)
    methods = sorted(data, key=lambda m: data[m].chained[-1])
    dots = [colors.get(m, OTHER) for m in methods]
    fig = Figure(figsize=(16, 7.4), layout="constrained")
    lines, total, amplified, noisy = fig.subplots(1, 4, width_ratios=[1.35, 1.15, 0.8, 0.8])

    _style(lines)
    spans = np.arange(1, data[methods[0]].one_step.size + 1)
    for method in sorted(data, key=lambda m: m in colors):
        color = colors.get(method)
        lines.plot(
            spans,
            data[method].one_step,
            color=color or "#dcdcdc",
            linewidth=2 if color else 1.1,
            label=label(method) if color else None,
        )
    lines.set_yscale("log")
    lines.set_xticks([1, *range(5, spans[-1] + 1, 5)] if spans[-1] >= 5 else spans)
    lines.set_xlabel("スパンの番号（毎回、正しい電界を入力）", color=TEXT)
    lines.set_ylabel("1スパンの誤差 ÷ 信号の電力（NMSE）", color=TEXT)
    lines.set_title("1. スパンごとの誤差（灰色はほかの方式）", fontsize=11, color=TEXT)
    handles, labels = lines.get_legend_handles_labels()
    order = [labels.index(label(m)) for m in chosen]
    lines.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        frameon=False,
        fontsize=9.5,
        loc="upper left",
        bbox_to_anchor=(0, -0.1),
        ncols=2,
    )

    y = _rows(total, methods, names=True)
    mean = [data[m].one_step.mean() for m in methods]
    _pairs(total, y, mean, [data[m].chained[-1] for m in methods], dots)
    _pair_legend(
        total,
        "1スパンの平均",
        f"{spans[-1]}スパンつないだ後",
        loc="upper left",
        bbox_to_anchor=(0, -0.1),
        ncols=2,
    )
    total.set_xscale("log")
    total.set_title("2. つなぐ前と後の誤差", fontsize=11, color=TEXT)
    total.set_xlabel("誤差 ÷ 信号の電力（NMSE）", color=TEXT)

    for ax, values, marks in (
        (amplified, [data[m].amplification for m in methods], (1.0, float(spans[-1]))),
        (noisy, [data[m].noise_factor for m in methods], (1.0,)),
    ):
        y = _rows(ax, methods, names=False)
        ax.set_xscale("log")
        for mark in marks:
            ax.axvline(mark, color=TEXT, linewidth=1, linestyle="--")
        for height, value, color in zip(y, values, dots, strict=True):
            ax.plot(value, height, "o", markersize=7.5, color=color)
        low, high = min(*values, *marks) / 1.6, max(*values, *marks) * 2.6
        ax.set_xlim(low, high)
        for height, value in zip(y, values, strict=True):
            if value > 3:
                ax.annotate(
                    f"{value:.0f}倍" if value >= 10 else f"{value:.1f}倍",
                    (value, height),
                    xytext=(7, 0),
                    textcoords="offset points",
                    va="center",
                    fontsize=9,
                    color=TEXT,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
                )
    amplified.set_title("3. つないだときの増幅", fontsize=11, color=TEXT)
    amplified.set_xlabel(
        "つないだ後の誤差 ÷ 1スパンの誤差の合計\n"
        f"破線 1：ばらばらな向きに加算\n破線 {spans[-1]}：毎回同じ向きに加算",
        color=TEXT,
    )
    noisy.set_title("4. 雑音（ASE）の影響", fontsize=11, color=TEXT)
    noisy.set_xlabel("雑音ありの誤差 ÷ 雑音なしの誤差\n破線 1：雑音の影響なし", color=TEXT)
    fig.suptitle(
        f"順伝播モデルの誤差が増える原因は、つないだときの増幅か、雑音か（{_power(power)}）",
        fontsize=13,
        color=TEXT,
    )
    return fig


@dataclass(frozen=True)
class Waveforms:
    """Amplitude over time after some spans, in units of the RMS of the precise field."""

    time_symbols: np.ndarray
    reference: Mapping[int, np.ndarray]
    model: Mapping[str, Mapping[int, np.ndarray]]
    error: Mapping[str, Mapping[int, np.ndarray]]


def waveform_figure(
    waves: Waveforms,
    symbols: Mapping[str, np.ndarray],
    snr_db: Mapping[str, float],
    reference_snr_db: float,
    span_km: float,
    order: int,
    power: float,
) -> Figure:
    """Predicted over precise waveform after some spans, and the constellation at the end."""
    colors = method_colors(list(waves.model))
    spans = list(waves.reference)
    fig = Figure(figsize=(4.2 * len(spans) + 2.9, 2.35 * len(colors) + 0.9), layout="constrained")
    axes = fig.subplots(
        len(colors), len(spans) + 1, squeeze=False, width_ratios=[1.75] * len(spans) + [1]
    )
    for i, (method, color) in enumerate(colors.items()):
        row = axes[i]
        for ax, k in zip(row, spans, strict=False):
            _style(ax)
            t = waves.time_symbols
            ax.plot(t, waves.reference[k], color=REFERENCE, linewidth=5, label="精密 SSFM")
            ax.plot(t, waves.model[method][k], color=color, linewidth=1.7, label="モデル")
            ax.fill_between(t, waves.error[method][k], color=TEXT, alpha=0.55, lw=0, label="ずれ")
            ax.set(xlim=(t[0], t[-1]), ylim=(0, 3))
            if i == 0:
                ax.set_title(f"{k}スパン後（{k * span_km:g} km）", fontsize=11, color=TEXT)
            if i == len(colors) - 1:
                ax.set_xlabel("時間 [シンボル]", color=TEXT)
        row[0].set_ylabel(f"{label(method)}\n振幅", color=TEXT, fontsize=10.5)
        _density(row[-1], symbols[method], iq_limit(order))
        row[-1].set_title(f"SNR {snr_db[method]:.1f} dB", fontsize=10.5, color=TEXT)
    handles, labels = axes[0][0].get_legend_handles_labels()
    axes[0][0].legend(handles, labels, frameon=False, fontsize=9, ncols=3, loc="upper left")
    fig.suptitle(
        f"順伝播モデルの波形と精密 SSFM のずれ（{_power(power)}、X 偏波。右端は分散補償後の"
        f"星座図で、精密 SSFM の SNR は {reference_snr_db:.1f} dB）",
        fontsize=13,
        color=TEXT,
    )
    return fig


@dataclass(frozen=True)
class BandError:
    """Error of the received field, over the energy of the precise received field."""

    density: np.ndarray  # share per bin
    inside: float
    outside: float
    delta_snr_db: float  # model minus precise SSFM after the fixed DBP


def spectrum_figure(
    frequency_hz: np.ndarray,
    signal_density: np.ndarray,
    data: Mapping[str, BandError],
    rank: Mapping[str, float],
    chosen: Sequence[str],
    half_band_hz: float,
    power: float,
) -> Figure:
    """Error by frequency, inside and outside the band, and which part the receiver feels."""
    colors = method_colors(chosen)
    fig = Figure(figsize=(16, 9.4), layout="constrained")
    grid = fig.add_gridspec(2, 3, width_ratios=[1, 1, 1.25], height_ratios=[1.15, 1])
    curves, table = fig.add_subplot(grid[0, :2]), fig.add_subplot(grid[:, 2])

    def db(values: np.ndarray) -> np.ndarray:
        return 10 * np.log10(np.maximum(values / signal_density.max(), 1e-30))

    _style(curves)
    ghz = frequency_hz / 1e9
    floor = min(db(data[m].density).min() for m in colors) - 4
    curves.fill_between(ghz, db(signal_density), floor, color="#ececec", lw=0, label="信号")
    for edge in (-half_band_hz / 1e9, half_band_hz / 1e9):
        curves.axvline(edge, color=TEXT, linewidth=1, linestyle="--")
    for method, color in colors.items():
        curves.plot(ghz, db(data[method].density), color=color, linewidth=1.8, label=label(method))
    top = max(db(data[m].density).max() for m in colors)
    curves.set(xlim=(ghz[0], ghz[-1]), ylim=(floor, max(top, 0) + 4))
    curves.set_xlabel("中心からの周波数 [GHz]（破線の間が信号の帯域）", color=TEXT)
    curves.set_ylabel("誤差の電力密度 [dB]（信号の最大を 0）", color=TEXT)
    curves.set_title("1. 受信した電界の誤差のスペクトル", fontsize=11, color=TEXT)
    curves.legend(
        frameon=False, fontsize=9.5, ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.13)
    )

    methods = sorted(data, key=lambda m: data[m].inside)
    dots = [colors.get(m, OTHER) for m in methods]
    y = _rows(table, methods, names=True)
    inside, outside = ([getattr(data[m], side) for m in methods] for side in ("inside", "outside"))
    _pairs(table, y, outside, inside, dots)
    _pair_legend(
        table,
        "信号の帯域の外",
        "信号の帯域の中",
        loc="upper center",
        bbox_to_anchor=(0.4, -0.06),
        ncols=2,
    )
    table.set_xscale("log")
    table.set_xlabel("誤差 ÷ 信号の電力", color=TEXT)
    table.set_title("2. 帯域の中と外の誤差（中の誤差が小さい順）", fontsize=11, color=TEXT)

    names = {"total": "帯域を分けない誤差", "inside": "帯域の中だけの誤差"}
    first = None
    for c, (key, name) in enumerate(names.items()):
        ax = fig.add_subplot(grid[1, c], sharey=first)
        first = first or ax
        _style(ax)
        for method in sorted(data, key=lambda m: m in colors):
            row = data[method]
            x = row.inside + (row.outside if key == "total" else 0)
            color = colors.get(method, OTHER)
            ax.plot(x, abs(row.delta_snr_db), "o", markersize=8, color=color, mec="white")
        ax.set(xscale="log", yscale="log")
        ax.set_xlabel(f"{name} ÷ 信号の電力", color=TEXT)
        ax.set_title(f"{3 + c}. {name}：順位相関 {rank[key]:.2f}", fontsize=11, color=TEXT)
        if c == 0:
            ax.set_ylabel("DBP 後の SNR のずれ [dB]（絶対値）", color=TEXT)
    fig.suptitle(
        f"順伝播モデルの誤差は、信号の帯域の中か外か（{_power(power)}、つないだ後）",
        fontsize=13,
        color=TEXT,
    )
    return fig


def distortion_figure(
    true: np.ndarray,
    predicted: Mapping[str, np.ndarray],
    data: Mapping[str, Agreement],
    delta_snr_db: Mapping[str, float],
    power: float,
) -> Figure:
    """Kerr distortion of every symbol: model against precise SSFM, and all methods."""
    colors = method_colors(list(predicted))
    fig = Figure(figsize=(16, 7.4), layout="constrained")
    halves: Any = fig.subfigures(1, 2, width_ratios=[1.25, 1])
    left, right = halves
    axes = left.subplots(2, 3, sharex=True, sharey=True).ravel()
    scale, limit = float(np.sqrt(np.mean(np.abs(true) ** 2) / 2)), 3.6
    flat = np.concatenate([true.real.ravel(), true.imag.ravel()]) / scale
    for ax, method in zip(axes, predicted, strict=False):
        mine = predicted[method]
        values = np.concatenate([mine.real.ravel(), mine.imag.ravel()]) / scale
        density, *_ = np.histogram2d(flat, values, bins=90, range=[[-limit, limit]] * 2)
        ax.imshow(
            np.sqrt(density.T),
            origin="lower",
            extent=(-limit, limit, -limit, limit),
            cmap=DENSITY,
            interpolation="bilinear",
        )
        ax.plot([-limit, limit], [-limit, limit], color=TEXT, linewidth=1, linestyle="--")
        ax.set_title(
            f"{label(method)}\n相関 {data[method].correlation:.3f}", fontsize=10.5, color=TEXT
        )
    for ax in axes[len(predicted) :]:
        ax.set_visible(False)
    left.supxlabel("精密 SSFM の歪み（標準偏差を 1）", fontsize=10.5, color=TEXT)
    left.supylabel("モデルの歪み", fontsize=10.5, color=TEXT)

    share, snr = right.subplots(1, 2, width_ratios=[1.15, 1])
    methods = sorted(data, key=lambda m: data[m].missed)
    y = _rows(share, methods, names=True)
    _rows(snr, methods, names=False)
    for height, method in zip(y, methods, strict=True):
        style = {"marker": "o", "markersize": 7.5, "color": colors.get(method, OTHER)}
        share.plot(100 * data[method].missed, height, **style)
        snr.plot(delta_snr_db[method], height, **style)
    share.set_xscale("log")
    share.axvline(100, color=TEXT, linewidth=1, linestyle="--")
    share.set_xlabel("再現できなかった割合 [%]\n破線：非線形を計算しない場合", color=TEXT)
    share.set_title("歪みの食い違い", fontsize=11, color=TEXT)
    snr.axvline(0, color=TEXT, linewidth=1, linestyle="--")
    snr.set_xscale("symlog", linthresh=1)
    gaps = [delta_snr_db[m] for m in methods]
    snr.set_xlim(1.5 * min(*gaps, -1), 1.5 * max(*gaps, 1))
    snr.set_xlabel("モデル − 精密 SSFM [dB]\n±1 の外は対数目盛", color=TEXT)
    snr.set_title("分散補償後の SNR の差", fontsize=11, color=TEXT)
    fig.suptitle(
        f"非線形の歪みを、同じシンボルに同じ形で作れているか（{_power(power)}）",
        fontsize=13,
        color=TEXT,
    )
    return fig
