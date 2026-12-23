"""The four figures, drawn from the arrays computed in ``link`` and ``residual``.

Launch power is ordered, so it is one blue ramp (light = low); causes and error
directions are categories with one fixed colour each.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_hex
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse
from matplotlib.ticker import StrMethodFormatter

from optical_comm.reporting.styles import GREY, GRID, OKABE_ITO, TEXT
from optical_comm.simulation.transmitter.modulation import constellation
from optical_comm.visualization.link import CauseErrors
from optical_comm.visualization.residual import PointErrors, RingErrors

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
    ideal = constellation(order)
    limit = 1.75 * float(np.abs(ideal.real).max())
    for r, power in enumerate(powers):
        for c, k in enumerate(shown):
            ax = fig.add_subplot(grid[r, c])
            points = symbols[power][k].ravel()
            density, *_ = np.histogram2d(
                points.real, points.imag, bins=120, range=[[-limit, limit]] * 2
            )
            ax.imshow(
                np.sqrt(density.T),
                origin="lower",
                extent=(-limit, limit, -limit, limit),
                cmap=DENSITY,
                interpolation="bilinear",
            )
            _iq_axis(ax, limit)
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
