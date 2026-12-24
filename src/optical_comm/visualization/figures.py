"""The figures, drawn from the arrays computed in ``link``, ``signal`` and ``residual``.

Launch power and distance are ordered, so each is one blue ramp (light = low or
near); causes and error directions are categories with one fixed colour each, and
compensation methods keep their colours of the reports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_hex
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse
from matplotlib.ticker import StrMethodFormatter

from optical_comm.reporting.styles import GREY, GRID, OKABE_ITO, TEXT, Style
from optical_comm.simulation.transmitter.modulation import constellation
from optical_comm.visualization.link import CauseErrors
from optical_comm.visualization.patterns import Rates
from optical_comm.visualization.residual import PointErrors, RingErrors
from optical_comm.visualization.signal import STAGES, FibrePower, Spectra

RAMP = LinearSegmentedColormap.from_list("power", ["#6aabf1", "#257de0", "#0e3d7e"])
DENSITY = LinearSegmentedColormap.from_list("density", ["#ffffff", "#84b9f3", "#1b64be", "#0b2c5c"])
CAUSE_STYLE = {
    "ase": (OKABE_ITO["blue"], "ASE（雑音）のみ"),
    "kerr": (OKABE_ITO["vermillion"], "Kerr（非線形）のみ"),
    "both": (TEXT, "両方"),
}
DIRECTION_STYLE = {
    "tangential": (OKABE_ITO["vermillion"], "位相方向"),
    "radial": (OKABE_ITO["blue"], "振幅方向"),
}


def _style(ax: Any) -> None:
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=TEXT, labelsize=9)


def _power_colors(powers: Sequence[float]) -> list[str]:
    return (
        [to_hex(RAMP(x)) for x in np.linspace(0, 1, len(powers))]
        if len(powers) > 1
        else [to_hex(RAMP(0.5))]
    )


def _power(value: float) -> str:
    return f"{value:+g} dBm" if value else "0 dBm"


def _iq_axis(ax: Any, limit: float) -> None:
    ax.set(xlim=(-limit, limit), ylim=(-limit, limit), aspect="equal", xticks=[], yticks=[])
    for side in ax.spines.values():
        side.set_color(GRID)


def _density(ax: Any, symbols: np.ndarray, limit: float) -> None:
    """Square root of the point density in the I/Q plane."""
    points = symbols.ravel()
    density, *_ = np.histogram2d(points.real, points.imag, bins=120, range=[[-limit, limit]] * 2)
    ax.imshow(
        np.sqrt(density.T),
        origin="lower",
        extent=(-limit, limit, -limit, limit),
        cmap=DENSITY,
        interpolation="bilinear",
    )
    _iq_axis(ax, limit)


def iq_limit(order: int) -> float:
    """Half width of the drawn I/Q plane."""
    return 1.75 * float(np.abs(constellation(order).real).max())


def distance_figure(
    span_km: float,
    snr_db: Mapping[float, np.ndarray],
    shown: Sequence[int],
    symbols: Mapping[float, Mapping[int, np.ndarray]],
    order: int,
) -> Figure:
    """Constellation density by distance (rows: power) and SNR after every span."""
    powers = list(snr_db)
    rows, cols = len(powers), len(shown)
    fig = Figure(figsize=(2.05 * cols + 5.2, max(2.2 * rows, 4.2) + 0.5), layout="constrained")
    grid = fig.add_gridspec(rows, cols + 1, width_ratios=[1] * cols + [2.3])
    limit = iq_limit(order)
    for r, power in enumerate(powers):
        for c, k in enumerate(shown):
            ax = fig.add_subplot(grid[r, c])
            _density(ax, symbols[power][k], limit)
            head = f"{k * span_km:g} km\n" if r == 0 else ""
            ax.set_title(f"{head}SNR {snr_db[power][k - 1]:.1f} dB", fontsize=9.5, color=TEXT)
            if c == 0:
                ax.set_ylabel(_power(power), fontsize=11, color=TEXT)
    ax = fig.add_subplot(grid[:, cols])
    _style(ax)
    for power, color in zip(powers, _power_colors(powers), strict=True):
        distance = span_km * np.arange(1, snr_db[power].size + 1)
        ax.plot(distance, snr_db[power], color=color, linewidth=2, label=_power(power))
        ax.annotate(
            _power(power),
            (distance[-1], snr_db[power][-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=9.5,
            color=TEXT,
        )
    ax.set_xlim(0, distance[-1] * 1.2)
    ax.set_xticks([0, *(k * span_km for k in shown)])
    ax.set_xlabel("距離 [km]", color=TEXT)
    ax.set_ylabel("SNR [dB]（分散補償と共通 DSP の後）", color=TEXT)
    if rows > 1:
        ax.legend(title="送信電力", frameon=False, fontsize=9)
    fig.suptitle("距離とともに星座点が崩れる様子（濃いほど点が多い）", fontsize=13, color=TEXT)
    return fig


def causes_figure(results: Mapping[float, CauseErrors]) -> Figure:
    """SNR with each impairment alone and together, and each one's share of the error."""
    powers = np.array(sorted(results))
    fig = Figure(figsize=(11.5, 4.8), layout="constrained")
    left, right = fig.subplots(1, 2)
    for ax in (left, right):
        _style(ax)
        ax.set_xlabel("送信電力 [dBm]（両偏波の合計）", color=TEXT)
    for cause, (color, label) in CAUSE_STYLE.items():
        frames = np.array([results[p].frame_snr_db(cause) for p in powers])
        pooled = np.array([results[p].snr_db(cause) for p in powers])
        left.fill_between(powers, frames.min(1), frames.max(1), color=color, alpha=0.2, linewidth=0)
        left.plot(powers, pooled, color=color, linewidth=2, marker="o", markersize=5, label=label)
        if cause != "both":
            share = [100 * results[p].share(cause) for p in powers]
            end, align = (0, "left") if cause == "ase" else (-1, "right")
            right.plot(powers, share, color=color, linewidth=2, marker="o", markersize=5)
            right.annotate(
                label,
                (powers[end], share[end]),
                xytext=(0, 9),
                textcoords="offset points",
                ha=align,
                fontsize=10,
                color=TEXT,
            )
    left.set_ylabel("SNR [dB]", color=TEXT)
    left.set_title("原因を1つだけ残したときの SNR（帯はフレーム間の最小〜最大）", fontsize=10.5)
    left.legend(frameon=False, fontsize=10)
    right.set_ylim(0, 112)
    right.set_ylabel("両方あるときの誤差電力に対する割合 [%]", color=TEXT)
    right.set_title("歪みに占める割合", fontsize=10.5)
    fig.suptitle("歪みの原因は ASE か Kerr か", fontsize=13, color=TEXT)
    return fig


def error_vectors_figure(
    points: Mapping[float, PointErrors], rings: Mapping[float, RingErrors]
) -> Figure:
    """1-sigma error ellipse of every constellation point and the spread per ring."""
    powers = list(points)
    fig = Figure(figsize=(max(3.9 * len(powers), 5.5), 7.4), layout="constrained")
    axes = fig.subplots(2, len(powers), squeeze=False, height_ratios=[1.25, 1])
    limit = max(1.45 * float(np.abs(p.point.real).max()) for p in points.values())
    top = 1.15 * max(max(r.radial_std.max(), r.tangential_std.max()) for r in rings.values())
    for c, power in enumerate(powers):
        ax, stat = axes[0][c], points[power]
        _iq_axis(ax, limit)
        for point, mean, covariance in zip(stat.point, stat.mean, stat.covariance, strict=True):
            values, vectors = np.linalg.eigh(covariance)
            center = (point.real + mean[0], point.imag + mean[1])
            ax.add_patch(
                Ellipse(
                    center,
                    *(2 * np.sqrt(values)),
                    angle=float(np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))),
                    facecolor="#cce3fd",
                    edgecolor="#1b64be",
                    linewidth=1.4,
                )
            )
            ax.plot([0, point.real], [0, point.imag], color=GRID, linewidth=0.6, zorder=0)
        ax.plot(stat.point.real, stat.point.imag, "+", color=TEXT, markersize=6)
        ax.set_title(_power(power), fontsize=11.5, color=TEXT)

        ax, ring = axes[1][c], rings[power]
        _style(ax)
        for direction, (color, label) in DIRECTION_STYLE.items():
            spread = getattr(ring, f"{direction}_std")
            ax.plot(ring.radius, spread, color=color, linewidth=2, marker="o", label=label)
        ax.set(ylim=(0, top), xlim=(0, 1.1 * ring.radius.max()))
        ax.set_xlabel("原点からの距離 |tx|", color=TEXT)
    axes[1][0].set_ylabel("誤差の標準偏差", color=TEXT)
    axes[1][0].legend(frameon=False, fontsize=10)
    fig.suptitle("星座点ごとの誤差の広がり（楕円は 1σ、＋は正しい位置）", fontsize=13, color=TEXT)
    return fig


def error_correlation_figure(
    phase: Mapping[float, np.ndarray],
    amplitude: Mapping[float, np.ndarray],
    cross: Mapping[float, np.ndarray],
    white_level: float,
    memory_symbols: float | None,
) -> Figure:
    """Mean autocorrelation of phase and amplitude errors, and X/Y phase correlation.

    Arrays are ``[series, 2 max_lag + 1]``; bands span the minimum to maximum over
    series. ``white_level`` is the 95 % range of one series of white noise.
    """
    powers = list(phase)
    fig = Figure(figsize=(14.5, 4.7), layout="constrained")
    axes = fig.subplots(1, 3, sharey=True)
    titles = ("位相誤差の自己相関", "振幅誤差の自己相関", "位相誤差の X/Y 偏波間の相関")
    for ax, title, data in zip(axes, titles, (phase, amplitude, cross), strict=True):
        _style(ax)
        ax.set_title(title, fontsize=11, color=TEXT)
        ax.axhspan(-white_level, white_level, color=GREY, alpha=0.18, linewidth=0)
        for power, color in zip(powers, _power_colors(powers), strict=True):
            values = data[power]
            half = values.shape[-1] // 2
            lags = np.arange(-half, half + 1)
            keep = np.abs(lags) <= 60 if data is cross else lags >= 1
            chosen = values[:, keep]
            ax.fill_between(
                lags[keep], chosen.min(0), chosen.max(0), color=color, alpha=0.18, linewidth=0
            )
            ax.plot(lags[keep], chosen.mean(0), color=color, linewidth=2, label=_power(power))
        if data is cross:
            ax.set_xlabel("ずれ [シンボル]（Y が後なら正）", color=TEXT)
            continue
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.set_xlim(1, half)
        ax.set_xlabel("ずれ [シンボル]", color=TEXT)
        if memory_symbols is not None and memory_symbols < half:
            ax.axvline(memory_symbols, color=GREY, linewidth=1.2, linestyle="--")
            ax.annotate(
                f"分散の広がり\n{memory_symbols:.0f} シンボル",
                (memory_symbols, 0.97),
                xycoords=("data", "axes fraction"),
                xytext=(-5, 0),
                textcoords="offset points",
                ha="right",
                va="top",
                fontsize=8.5,
                color=TEXT,
            )
    axes[0].set_ylabel("相関係数", color=TEXT)
    axes[2].legend(title="送信電力", frameon=False, fontsize=9.5)
    fig.suptitle(
        "誤差は何シンボル先まで似ているか（灰色は無相関なら 95% が入る範囲）",
        fontsize=13,
        color=TEXT,
    )
    return fig


@dataclass(frozen=True)
class MethodView:
    """What the compensation figure shows of one method."""

    label: str
    style: Style
    symbols: np.ndarray
    snr_db: float
    q_db: float
    q_is_lower_bound: bool  # no bit error was counted
    exceedance: np.ndarray  # over the levels passed to the figure
    share: Mapping[str, float]  # error direction -> energy relative to DSP only
    covariance: np.ndarray  # phase error at lag 1, 2, ..., DSP-only variance = 1

    @property
    def q_text(self) -> str:
        return f"Q {'≥ ' if self.q_is_lower_bound else ''}{self.q_db:.1f} dB"


def compensation_figure(
    views: Sequence[MethodView], levels: np.ndarray, power: float, order: int
) -> Figure:
    """Output constellations, error tails, error energy by direction and error memory."""
    cols = len(views)
    fig = Figure(figsize=(max(2.75 * cols, 11), 8.4), layout="constrained")
    halves: Any = fig.subfigures(2, 1, height_ratios=[1, 1.35])
    top, bottom = halves
    limit = 0.8 * iq_limit(order)
    for ax, view in zip(np.atleast_1d(top.subplots(1, cols)), views, strict=True):
        _density(ax, view.symbols, limit)
        ax.set_title(
            f"{view.label}\n{view.q_text} / SNR {view.snr_db:.1f} dB",
            fontsize=10,
            color=TEXT,
        )
    tail, split, memory = bottom.subplots(1, 3, width_ratios=[1.25, 1, 1.1])
    for ax in (tail, split, memory):
        _style(ax)
    lags = np.arange(1, views[0].covariance.size + 1)
    for view in views:
        look = {"color": view.style.color, "linestyle": view.style.linestyle, "linewidth": 2}
        shown = np.where(view.exceedance > 0, view.exceedance, np.nan)
        tail.plot(levels, shown, label=view.label, **look)
        memory.plot(lags, view.covariance, **look)
    tail.axvline(1, color=GREY, linewidth=1.2, linestyle="--")
    tail.annotate(
        "判定の境界",
        (1, 1),
        xycoords=("data", "axes fraction"),
        xytext=(4, -4),
        textcoords="offset points",
        va="top",
        fontsize=9,
        color=TEXT,
    )
    tail.set(yscale="log", xlim=(0, levels[-1]), ylim=(1e-6, 1.5))
    tail.set_xlabel("正しい点からのずれ（1 = 判定の境界、2 = 隣の点）", color=TEXT)
    tail.set_ylabel("これより大きくずれた割合", color=TEXT)
    tail.set_title("大きなずれがどれだけ残るか", fontsize=11, color=TEXT)
    tail.legend(frameon=False, fontsize=9, loc="upper right")

    rows = np.arange(cols)
    start = np.zeros(cols)
    for direction, (color, label) in DIRECTION_STYLE.items():
        width = np.array([100 * v.share[direction] for v in views])
        split.barh(rows, width, 0.6, left=start, color=color, edgecolor="white", label=label)
        start += width
    # A small error energy alone misleads: outputs pulled onto wrong points have one too.
    for row, total, view in zip(rows, start, views, strict=True):
        split.annotate(
            f"{total:.0f}%（{view.q_text}）",
            (total, row),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=9.5,
            color=TEXT,
        )
    split.set_yticks(rows, [v.label.replace(", ", "\n") for v in views])
    split.invert_yaxis()
    split.grid(False, axis="y")
    split.set_xlim(0, 1.5 * start.max())
    split.set_xticks(range(0, 101, 20))
    split.set_xlabel("DSP only の誤差電力に対する割合 [%]", color=TEXT)
    split.set_title("残った誤差電力", fontsize=11, color=TEXT)
    split.legend(frameon=False, fontsize=9, loc="lower right")

    memory.set_xscale("log")
    memory.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    memory.set_xlim(1, lags[-1])
    memory.axhline(0, color=GREY, linewidth=0.8)
    memory.set_xlabel("ずれ [シンボル]", color=TEXT)
    memory.set_ylabel("位相誤差の共分散（DSP only の分散 = 1）", color=TEXT)
    memory.set_title("前後と似た位相誤差が残る長さ", fontsize=11, color=TEXT)
    fig.suptitle(f"補償の前後で残る歪み（{_power(power)}、validation）", fontsize=13, color=TEXT)
    return fig


RINGS = ("内側", "中間", "外側")  # of 16QAM
FATE_STYLE = {
    "kept": (GREY, "DSP only でも誤り"),
    "new": (OKABE_ITO["orange"], "新しくできた誤り"),
}
MIN_COUNT = 30  # fewer symbols give no useful rate
MIN_WRONG = 10  # fewer wrong decisions show no trend over the groups


@dataclass(frozen=True)
class PatternView:
    """Wrong symbol decisions of one method."""

    label: str
    style: Style
    wrong: int
    by_neighbours: Rates
    by_approach: Rates
    fates: Mapping[str, int]


def _rate_line(
    ax: Any, x: np.ndarray, rates: Rates, style: Style, label: str, zeros: bool = True
) -> None:
    """Rate in percent with its 95 % range, where it has enough symbols (and one wrong)."""
    keep = (rates.count >= MIN_COUNT) & (zeros | (rates.wrong > 0))
    rate, (low, high) = rates.rate[keep], rates.interval()[:, keep]
    ax.errorbar(
        x[keep],
        100 * rate,
        100 * np.array([rate - low, high - rate]),
        color=style.color,
        linestyle=style.linestyle,
        marker=style.marker,
        markersize=5,
        linewidth=2,
        elinewidth=1,
        label=label,
    )


def patterns_figure(
    views: Sequence[PatternView],
    by_ring: Rates,
    pairs: Sequence[tuple[int, int]],
    around: Mapping[str, np.ndarray],
    white_level: float,
    neighbour_energy: np.ndarray,
    approach_step: float,
    power: float,
) -> Figure:
    """Where DSP only decides wrongly (top) and what each method changes (bottom).

    ``views`` starts with DSP only, which ``by_ring`` and ``around`` describe.
    """
    fig = Figure(figsize=(15, 9.4), layout="constrained")
    halves: Any = fig.subfigures(2, 1, height_ratios=[1, 1.2])
    table, offsets = halves[0].subplots(1, 2, width_ratios=[1.15, 1])
    level, response, fate = halves[1].subplots(1, 3, width_ratios=[1, 1, 0.95])

    rate = 100 * by_ring.rate.reshape(len(RINGS), len(pairs))
    table.imshow(rate, cmap=DENSITY, vmin=0, vmax=np.nanmax(rate), aspect="auto")
    for (r, c), value in np.ndenumerate(rate):
        dark = value > 0.55 * np.nanmax(rate)
        table.text(
            c, r, f"{value:.1f}%", ha="center", va="center", fontsize=11,
            color="white" if dark else TEXT,
        )  # fmt: skip
    table.set_xticks(range(len(pairs)), [f"{RINGS[i]}\n{RINGS[j]}" for i, j in pairs])
    table.set_yticks(range(len(RINGS)), RINGS)
    table.tick_params(colors=TEXT, labelsize=10, length=0)
    table.spines[:].set_visible(False)
    table.set_xlabel("両隣のシンボルの振幅（右ほど電力の和が大きい、順序は問わない）", color=TEXT)
    table.set_ylabel("判定するシンボルの振幅", color=TEXT)
    table.set_title("DSP only: 振幅の並びごとの判定誤り率", fontsize=11, color=TEXT)

    _style(offsets)
    half = around["same"].size // 2
    lags = np.arange(-half, half + 1)
    offsets.axhspan(-white_level, white_level, color=GREY, alpha=0.18, linewidth=0)
    offsets.plot(lags, around["same"], color=TEXT, linewidth=2, marker="o", markersize=3.5,
                 label="同じ偏波")  # fmt: skip
    offsets.plot(lags, around["other"], color="#257de0", linewidth=2, marker="o", markersize=3.5,
                 label="もう一方の偏波")  # fmt: skip
    offsets.set_xlim(-half, half)
    offsets.set_xlabel("誤ったシンボルからの位置 [シンボル]（正は後）", color=TEXT)
    offsets.set_ylabel("電力の平均からの差（全体の平均 = 1）", color=TEXT)
    offsets.set_title(
        "DSP only: 誤りの周りにあるシンボルの電力（灰色は無関係なら 95% が入る範囲）",
        fontsize=11,
        color=TEXT,
    )
    offsets.legend(frameon=False, fontsize=10)

    for ax in (level, response, fate):
        _style(ax)
    centres = approach_step * (np.arange(views[0].by_approach.count.size) + 0.5)
    for view in views:
        label = f"{view.label}（{view.wrong:,} 個）"
        few = view.wrong < MIN_WRONG  # named with its count, but no trend to draw
        x = np.full_like(neighbour_energy, np.nan) if few else neighbour_energy
        _rate_line(level, x, view.by_neighbours, view.style, label, zeros=False)
        if view is not views[0]:
            _rate_line(response, centres, view.by_approach, view.style, view.label)
    level.set_yscale("log")
    level.yaxis.set_major_formatter(StrMethodFormatter("{x:g}%"))
    low, high = level.get_ylim()
    level.set_ylim(low, high * 12)  # room for the legend
    level.set_xlabel("前後2シンボルと他偏波の平均電力（全体の平均 = 1）", color=TEXT)
    level.set_ylabel("判定誤り率", color=TEXT)
    level.set_title("周りの電力と判定誤り率（10 個未満は線なし）", fontsize=11, color=TEXT)
    level.legend(frameon=False, fontsize=9, loc="upper left")

    response.axvline(1, color=GREY, linewidth=1.2, linestyle="--")
    response.annotate(
        "判定の境界\n右側は DSP only では\nすべて誤り",
        (1, 0.97),
        xycoords=("data", "axes fraction"),
        xytext=(-6, 0),
        textcoords="offset points",
        ha="right",
        va="top",
        fontsize=9,
        color=TEXT,
    )
    response.set(xlim=(0, centres[-1] + approach_step / 2), ylim=(-2, 105))
    response.yaxis.set_major_formatter(StrMethodFormatter("{x:g}%"))
    response.set_xlabel("DSP only の出力が境界へ寄った量（1 = 判定の境界）", color=TEXT)
    response.set_ylabel("各手法で誤る割合", color=TEXT)
    response.set_title("DSP only で大きくずれたシンボルを直せるか", fontsize=11, color=TEXT)
    response.legend(frameon=False, fontsize=9, loc="center left")

    rows = np.arange(len(views) - 1)
    start = np.zeros(rows.size)
    for name, (color, label) in FATE_STYLE.items():
        width = np.array([100 * v.fates[name] / max(views[0].wrong, 1) for v in views[1:]])
        fate.barh(rows, width, 0.6, left=start, color=color, edgecolor="white", label=label)
        start += width
    for row, total, view in zip(rows, start, views[1:], strict=True):
        fate.annotate(
            f"{total:.3g}%（{view.wrong:,} 個）",
            (total, row),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=9.5,
            color=TEXT,
        )
    fate.set_yticks(rows, [v.label.replace(", ", "\n") for v in views[1:]])
    fate.invert_yaxis()
    fate.grid(False, axis="y")
    fate.set_xlim(0, max(1.5 * start.max(), 1))
    fate.set_xlabel(f"DSP only の誤り {views[0].wrong:,} 個に対する割合 [%]", color=TEXT)
    fate.set_title("残った誤りの内訳", fontsize=11, color=TEXT)
    fate.legend(frameon=False, fontsize=9.5, loc="upper right")
    fig.suptitle(
        f"どんな並びで判定を誤るか（{_power(power)}、validation）", fontsize=13, color=TEXT
    )
    return fig


def fibre_power_figure(data: FibrePower, power: float) -> Figure:
    """Instantaneous power over time and distance, with the mean and high power beside it."""
    km = data.distance_m / 1e3
    middle = (km[1:] + km[:-1]) / 2
    rows = np.concatenate(([km[0]], middle, [km[-1]]))
    half = (data.time_symbols[1] - data.time_symbols[0]) / 2
    columns = np.append(data.time_symbols - half, data.time_symbols[-1] + half)
    fig = Figure(figsize=(12.5, 6.4), layout="constrained")
    left, right = fig.subplots(1, 2, sharey=True, width_ratios=[2.7, 1])
    relative = data.power_w / data.mean_w[:, None]
    mesh = left.pcolormesh(
        columns, rows, relative, cmap=DENSITY, vmin=0, vmax=np.quantile(relative, 0.995)
    )
    mesh.set_rasterized(True)
    left.set_xlabel("時間 [シンボル]", color=TEXT)
    left.set_ylabel("距離 [km]（上が送信側）", color=TEXT)
    left.set_title("瞬時電力（その距離の平均電力 = 1）", fontsize=11, color=TEXT)
    left.tick_params(colors=TEXT, labelsize=9)
    bar = fig.colorbar(mesh, ax=left, pad=0.01, extend="max")
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=TEXT, labelsize=9)
    _style(right)
    right.plot(1e3 * data.high_w, km, color="#6aabf1", linewidth=2, label="上位 1% の境目")
    right.plot(1e3 * data.mean_w, km, color="#0e3d7e", linewidth=2, label="平均")
    right.set_xlim(left=0)
    right.set_xlabel("電力 [mW]（両偏波の合計）", color=TEXT)
    right.set_title("Kerr 効果の強さを決める電力", fontsize=11, color=TEXT)
    right.legend(frameon=False, fontsize=9.5, loc="lower right")
    left.set_ylim(km[-1], 0)
    fig.suptitle(
        f"ファイバの中で波形が崩れる様子（送信電力 {_power(power)}）", fontsize=13, color=TEXT
    )
    return fig


def spectrum_figure(
    spectra: Mapping[str, Spectra],
    shown: Sequence[int],
    span_km: float,
    half_band_hz: float,
    ase_psd: float,
    power: float,
) -> Figure:
    """Spectra along the link with and without ASE, and the power outside the signal band.

    ``ase_psd`` is the density one amplifier adds, summed over polarizations [W/Hz].
    """

    def dbm(watt: Any) -> np.ndarray:
        return 10 * np.log10(np.maximum(1e3 * np.asarray(watt), 1e-30))

    fig = Figure(figsize=(15, 5), layout="constrained")
    both, kerr, outside = fig.subplots(1, 3, width_ratios=[1, 1, 0.95])
    kerr.sharey(both)
    names = {"both": "ASE と Kerr の両方", "kerr": "Kerr のみ（ASE なし）"}
    colors = _power_colors(shown)
    last = max(shown)
    for ax, (cause, name) in zip((both, kerr), names.items(), strict=True):
        _style(ax)
        data = spectra[cause]
        for k, color in reversed(list(zip(shown, colors, strict=True))):
            label = f"{k * span_km:g} km" if k else "送信直後"
            ax.plot(
                data.frequency_hz / 1e9, dbm(1e9 * data.psd[k]), color=color, lw=1.5, label=label
            )
        ax.set_xlabel("中心からの周波数 [GHz]", color=TEXT)
        ax.set_title(name, fontsize=11, color=TEXT)
    peak = float(dbm(1e9 * spectra["both"].psd[0]).max())
    floor = float(dbm(1e9 * ase_psd))
    both.set_ylim(min(floor, peak - 50) - 5, peak + 4)
    level = float(dbm(1e9 * ase_psd * last))
    both.axhline(level, color=TEXT, linewidth=1.2, linestyle="--")
    both.annotate(
        "ASE の理論値",
        (0, level),
        xycoords=("axes fraction", "data"),
        xytext=(4, 7),
        textcoords="offset points",
        fontsize=8.5,
        color=TEXT,
    )
    both.set_ylabel("電力スペクトル密度 [dBm/GHz]（両偏波の合計）", color=TEXT)
    both.legend(frameon=False, fontsize=8.5, loc="upper right")  # far to near, as the curves lie

    _style(outside)
    edges = spectra["both"].frequency_hz
    width = float((np.abs(edges) > half_band_hz).sum() * (edges[1] - edges[0]))
    spans = np.array([k for k in spectra["both"].psd if k])
    lines = {
        "both": [spectra["both"].power_outside(half_band_hz)[k] for k in spans],
        "ase": ase_psd * width * spans,
        "kerr": [spectra["kerr"].power_outside(half_band_hz)[k] for k in spans],
    }
    for cause, values in lines.items():
        color, label = CAUSE_STYLE[cause]
        theory = cause == "ase"
        outside.plot(
            span_km * spans,
            dbm(values),
            color=color,
            linewidth=2,
            linestyle="--" if theory else "-",
            label=f"{label}の理論値" if theory else label,
        )
    outside.set_xlim(0, span_km * spans[-1])
    outside.set_xlabel("距離 [km]", color=TEXT)
    outside.set_ylabel(f"電力 [dBm]（中心から {half_band_hz / 1e9:.1f} GHz より外）", color=TEXT)
    outside.set_title("信号の帯域の外に出た電力", fontsize=11, color=TEXT)
    outside.legend(frameon=False, fontsize=9.5)
    fig.suptitle(
        f"距離とともにスペクトルが広がる様子（送信電力 {_power(power)}）", fontsize=13, color=TEXT
    )
    return fig


STAGE_LABELS = {
    "frontend": "1. 受信した波形",
    "cdc": "2. 分散補償の後",
    "matched": "3. 整合フィルタの後",
    "output": "4. 位相と振幅をそろえた後",
}


def receiver_figure(
    symbols: Mapping[str, np.ndarray],
    snr_db: Mapping[str, float],
    time_symbols: np.ndarray,
    envelope: Mapping[str, np.ndarray],
    sent: np.ndarray,
    power: float,
    order: int,
) -> Figure:
    """Constellation at the symbol times and the waveform amplitude after every DSP stage."""
    fig = Figure(figsize=(14, 6.9), layout="constrained")
    axes = fig.subplots(2, len(STAGES), height_ratios=[1.6, 1])
    limit = iq_limit(order)
    for c, stage in enumerate(STAGES):
        _density(axes[0][c], symbols[stage], limit)
        axes[0][c].set_title(
            f"{STAGE_LABELS[stage]}\nSNR {snr_db[stage]:.1f} dB",
            fontsize=10.5,
            color=TEXT,
        )
        ax = axes[1][c]
        _style(ax)
        ax.plot(time_symbols, envelope[stage], color="#257de0", linewidth=1.8, label="波形の振幅")
        ax.plot(np.arange(sent.size), sent, "o", color=TEXT, markersize=4.5, label="送信シンボル")
        ax.set(xlim=(-0.5, sent.size - 0.5), ylim=(0, 2.6))
        ax.set_xlabel("時間 [シンボル]", color=TEXT)
    axes[1][0].set_ylabel("振幅（X 偏波、平均電力 = 1）", color=TEXT)
    handles, labels = axes[1][0].get_legend_handles_labels()
    axes[1][0].legend(handles, labels, frameon=False, fontsize=9, ncols=2, loc="upper center")
    fig.suptitle(
        f"受信処理の各段で信号が戻る様子（{_power(power)}、validation の1フレーム、"
        "SNR は位相と大きさの差を除いて計算）",
        fontsize=13,
        color=TEXT,
    )
    return fig
