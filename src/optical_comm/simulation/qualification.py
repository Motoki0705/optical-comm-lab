"""Numerical qualification of a channel: convergence checks, SNR-vs-power sweep and timing.

Run (GPU, about 8 minutes for the common channel)::

    python -m optical_comm.simulation.qualification --channel sc_dp16qam_32gbd_20x80km \\
        --device cuda --out outputs/qualification/sc_dp16qam_32gbd_20x80km

Declared before running (also in ``docs/physics/README.md``):

* Effective SNR ``10 log10(sum|x|^2 / sum|y - x|^2)`` after the common DSP over the
  evaluation positions ``[guard, N - guard)`` (guard 1024), pooled over frames.
* Same-seed numerical variants (half/double nonlinear-phase step, half step cap,
  doubled ``sps_sim``, other precision) pass when ``|dSNR| < 0.05 dB`` and the
  difference power ``sum|y_v - y_b|^2`` is at least 20 dB below the baseline
  distortion power ``sum|y_b - x|^2``. Checked with and without ASE.
* Frame length (independent data, ``N/4``-symbol frames, four times as many):
  ``|dSNR| < max(0.05 dB, 3 sigma)`` with ``sigma`` from the short-frame scatter.
* Edge positions ``[0, guard) U [N - guard, N)`` vs interior (periodic boundary):
  ``|dSNR| < 3 sigma`` (delta-method standard errors of both regions).

Seeds: ``SeedSequence(20261219, spawn_key=(role, 1000 + round(10 P), index))`` with
roles 0 convergence, 1 sweep validation, 2 sweep test, 3 timing/noise-free checks.
Filtered-DBP parameters are selected on the validation frame of each power only;
the reported sweep numbers come from separate test frames.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from optical_comm.baselines.dbp import DbpConfig, dbp_equalize, select_dbp_parameters
from optical_comm.simulation.config import CHANNEL_CONFIG_DIR, ChannelConfig, load_channel_config
from optical_comm.simulation.pipeline import FrameResult, simulate_frame

Simulator = Callable[..., FrameResult]

ROOT_ENTROPY = 20261219
ROLE_CONVERGENCE, ROLE_SWEEP_VALIDATION, ROLE_SWEEP_TEST, ROLE_CHECK = 0, 1, 2, 3
GUARD = 1024
SNR_TOLERANCE_DB = 0.05
DIFFERENCE_LIMIT_DB = -20.0
FRAME_LENGTH_FLOOR_DB = 0.05
SIGMAS = 3.0
IDEAL_DBP = DbpConfig(steps_per_span=32, xi=1.0, sps=4)
ONE_STEP_DBP = DbpConfig(steps_per_span=1)
XI_GRID = tuple(float(x) for x in np.round(np.arange(0.30, 1.5001, 0.05), 2))
BANDWIDTH_GRID_GHZ: tuple[float, ...] = (2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0)
QUICK_XI_GRID = (0.6, 0.9)
QUICK_BANDWIDTH_GRID_GHZ = (8.0, 16.0)


def frame_seed(role: int, power_dbm: float, index: int) -> np.random.SeedSequence:
    """Seed of qualification frame ``index`` for a role and power."""
    return np.random.SeedSequence(
        ROOT_ENTROPY, spawn_key=(role, 1000 + round(10 * power_dbm), index)
    )


def _region(n_symbols: int, guard: int, edges: bool = False) -> np.ndarray:
    mask = np.zeros(n_symbols, dtype=bool)
    mask[guard : n_symbols - guard] = True
    return ~mask if edges else mask


def pooled_snr_db(
    outputs: Sequence[np.ndarray], references: Sequence[np.ndarray], mask: np.ndarray
) -> float:
    """``10 log10(sum |x|^2 / sum |y - x|^2)`` over frames, polarizations and masked positions."""
    signal = sum(float(np.sum(np.abs(x[:, mask]) ** 2)) for x in references)
    error = sum(
        float(np.sum(np.abs(y[:, mask] - x[:, mask]) ** 2))
        for y, x in zip(outputs, references, strict=True)
    )
    return 10.0 * math.log10(signal / error)


def snr_standard_error_db(
    outputs: Sequence[np.ndarray], references: Sequence[np.ndarray], mask: np.ndarray
) -> float:
    """Delta-method standard error of :func:`pooled_snr_db` (independent symbol errors)."""
    errors = np.concatenate(
        [
            np.abs(y[:, mask] - x[:, mask]).ravel() ** 2
            for y, x in zip(outputs, references, strict=True)
        ]
    )
    return float(
        10.0 / math.log(10.0) * errors.std(ddof=1) / (errors.mean() * math.sqrt(errors.size))
    )


def _numerical_variants(channel: ChannelConfig) -> dict[str, dict[str, dict[str, Any]]]:
    ssfm, signal = channel.ssfm, channel.signal
    phase = ssfm.max_nonlinear_phase_deg
    variants: dict[str, dict[str, dict[str, Any]]] = {
        f"phase_{phase / 2:g}deg": {"ssfm": {"max_nonlinear_phase_deg": phase / 2}},
        f"phase_{phase * 2:g}deg": {"ssfm": {"max_nonlinear_phase_deg": phase * 2}},
    }
    if ssfm.max_step_km is not None:
        variants[f"max_step_{ssfm.max_step_km / 2:g}km"] = {
            "ssfm": {"max_step_km": ssfm.max_step_km / 2}
        }
    variants[f"sps_sim_{2 * signal.sps_sim}"] = {"signal": {"sps_sim": 2 * signal.sps_sim}}
    other = "complex64" if ssfm.precision == "complex128" else "complex128"
    variants[other] = {"ssfm": {"precision": other}}
    return variants


def _frames(
    channel: Any,
    power: float,
    n_symbols: int,
    seeds: Sequence[np.random.SeedSequence],
    device: str,
    simulator: Simulator = simulate_frame,
) -> tuple[list[FrameResult], float]:
    start = time.perf_counter()
    frames = [simulator(channel, power, n_symbols, seed, device) for seed in seeds]
    return frames, (time.perf_counter() - start) / len(frames)


def run_convergence(
    channel: ChannelConfig,
    powers: Sequence[float],
    n_symbols: int,
    n_frames: int,
    guard: int,
    device: str,
    log: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """Same-seed numerical variants, frame-length and edge checks, with and without ASE."""
    rows: list[dict[str, Any]] = []
    mask = _region(n_symbols, guard)
    for power in powers:
        for ase in (True, False):
            base = channel.with_overrides({"amplifier": {"ase": ase}})
            seeds = [frame_seed(ROLE_CONVERGENCE, power, j) for j in range(n_frames)]
            reference, runtime = _frames(base, power, n_symbols, seeds, device)
            x = [f.tx_symbols for f in reference]
            y_base = [f.rx_dsp for f in reference]
            snr_base = pooled_snr_db(y_base, x, mask)
            distortion = sum(
                float(np.sum(np.abs(y[:, mask] - t[:, mask]) ** 2))
                for y, t in zip(y_base, x, strict=True)
            )
            common = {"power_dbm": power, "ase": ase, "n_symbols": n_symbols, "n_frames": n_frames}
            rows.append(
                {
                    **common,
                    "check": "baseline",
                    "variant": "baseline",
                    "snr_db": snr_base,
                    "steps_per_span": reference[0].meta["ssfm"]["steps_per_span"],
                    "runtime_s_per_frame": runtime,
                    "passed": None,
                }
            )
            log(f"P={power:+.1f} dBm ase={ase} baseline SNR={snr_base:.4f} dB")
            for name, override in _numerical_variants(base).items():
                frames, runtime = _frames(
                    base.with_overrides(override), power, n_symbols, seeds, device
                )
                y = [f.rx_dsp for f in frames]
                snr = pooled_snr_db(y, x, mask)
                difference = sum(
                    float(np.sum(np.abs(a[:, mask] - b[:, mask]) ** 2))
                    for a, b in zip(y, y_base, strict=True)
                )
                difference_db = (
                    10 * math.log10(difference / distortion) if difference > 0 else -math.inf
                )
                passed = (
                    abs(snr - snr_base) < SNR_TOLERANCE_DB and difference_db < DIFFERENCE_LIMIT_DB
                )
                rows.append(
                    {
                        **common,
                        "check": "numerical",
                        "variant": name,
                        "snr_db": snr,
                        "delta_db": snr - snr_base,
                        "tolerance_db": SNR_TOLERANCE_DB,
                        "difference_db": difference_db,
                        "difference_limit_db": DIFFERENCE_LIMIT_DB,
                        "steps_per_span": frames[0].meta["ssfm"]["steps_per_span"],
                        "runtime_s_per_frame": runtime,
                        "passed": passed,
                    }
                )
                log(
                    f"  {name}: dSNR={snr - snr_base:+.5f} dB "
                    f"diff={difference_db:.1f} dB pass={passed}"
                )

            short_n, short_count = n_symbols // 4, 4 * n_frames
            short_seeds = [frame_seed(ROLE_CONVERGENCE, power, 100 + j) for j in range(short_count)]
            short, runtime = _frames(base, power, short_n, short_seeds, device)
            short_mask = _region(short_n, guard)
            per_frame = [pooled_snr_db([f.rx_dsp], [f.tx_symbols], short_mask) for f in short]
            snr_short = pooled_snr_db(
                [f.rx_dsp for f in short], [f.tx_symbols for f in short], short_mask
            )
            sigma_frame = float(np.std(per_frame, ddof=1))
            sigma = sigma_frame * math.sqrt(1 / short_count + (short_n / n_symbols) / n_frames)
            tolerance = max(FRAME_LENGTH_FLOOR_DB, SIGMAS * sigma)
            rows.append(
                {
                    **common,
                    "check": "frame_length",
                    "variant": f"n_symbols_{short_n}",
                    "n_symbols": short_n,
                    "n_frames": short_count,
                    "snr_db": snr_short,
                    "delta_db": snr_short - snr_base,
                    "tolerance_db": tolerance,
                    "sigma_db": sigma,
                    "per_frame_snr_db": per_frame,
                    "runtime_s_per_frame": runtime,
                    "passed": abs(snr_short - snr_base) < tolerance,
                }
            )
            log(f"  frame {short_n}: dSNR={snr_short - snr_base:+.4f} dB tol={tolerance:.4f}")

            edges = _region(n_symbols, guard, edges=True)
            snr_edges = pooled_snr_db(y_base, x, edges)
            sigma = math.hypot(
                snr_standard_error_db(y_base, x, edges), snr_standard_error_db(y_base, x, mask)
            )
            rows.append(
                {
                    **common,
                    "check": "edges_vs_interior",
                    "variant": f"edges_{guard}",
                    "snr_db": snr_edges,
                    "delta_db": snr_edges - snr_base,
                    "tolerance_db": SIGMAS * sigma,
                    "sigma_db": sigma,
                    "passed": abs(snr_edges - snr_base) < SIGMAS * sigma,
                }
            )
            log(f"  edges: dSNR={snr_edges - snr_base:+.4f} dB tol={SIGMAS * sigma:.4f}")
            rows.append({**common, **edge_block_diagnostic(y_base, x, guard)})
            row = rows[-1]
            log(f"  edge block (post hoc): rank {row['edge_rank']} z={row['z_score']:+.2f}")
    return rows


def edge_block_diagnostic(
    outputs: Sequence[np.ndarray], references: Sequence[np.ndarray], guard: int
) -> dict[str, Any]:
    """Post-hoc check (added after the first run, not a pass criterion).

    Splits every frame cyclically into blocks of ``2 guard`` positions, the first
    being the edge region ``[N - guard, N) U [0, guard)``, and compares the edge
    block's SNR with the empirical spread of the other blocks. Unlike the
    delta-method sigma, this spread includes the correlation of Kerr distortion
    between neighbouring symbols.
    """
    n_symbols = references[0].shape[-1]
    snrs = []
    for start in range(-guard, n_symbols - guard, 2 * guard):
        mask = np.zeros(n_symbols, dtype=bool)
        mask[np.arange(start, start + 2 * guard) % n_symbols] = True
        snrs.append(pooled_snr_db(outputs, references, mask))
    others = np.array(snrs[1:])
    return {
        "check": "edges_block_post_hoc",
        "variant": f"blocks_{2 * guard}",
        "snr_db": snrs[0],
        "block_snr_mean_db": float(others.mean()),
        "sigma_db": float(others.std(ddof=1)),
        "z_score": float((snrs[0] - others.mean()) / others.std(ddof=1)),
        "edge_rank": int(1 + np.sum(others < snrs[0])),  # 1 = lowest SNR of all blocks
        "n_blocks": len(snrs),
        "passed": None,
    }


def run_sweep(
    channel: Any,
    powers: Sequence[float],
    n_symbols: int,
    n_test_frames: int,
    guard: int,
    device: str,
    xi_grid: Sequence[float] = XI_GRID,
    bandwidth_grid: Sequence[float] = BANDWIDTH_GRID_GHZ,
    log: Callable[[str], None] = print,
    simulator: Simulator = simulate_frame,
    mask: np.ndarray | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Effective SNR vs launch power: DSP-only, ideal DBP, filtered and unfiltered 1-step DBP.

    ``simulator`` and ``mask`` (default ``[guard, N - guard)``) serve OFDM channels
    (``simulate_ofdm_frame`` with an ``[S, K]`` mask).
    """
    mask = _region(n_symbols, guard) if mask is None else mask
    rows: list[dict[str, Any]] = []
    selections: list[dict[str, Any]] = []
    for power in powers:
        validation = simulator(
            channel, power, n_symbols, frame_seed(ROLE_SWEEP_VALIDATION, power, 0), device
        )
        val_frames = [(validation.rx_predsp, validation.tx_symbols)]
        filtered = select_dbp_parameters(
            val_frames, channel, ONE_STEP_DBP, xi_grid, bandwidth_grid, "val", mask, device
        )
        unfiltered = select_dbp_parameters(
            val_frames, channel, ONE_STEP_DBP, xi_grid, (None,), "val", mask, device
        )
        selections.append(
            {"power_dbm": power, "filtered": filtered.to_dict(), "unfiltered": unfiltered.to_dict()}
        )
        seeds = [frame_seed(ROLE_SWEEP_TEST, power, j) for j in range(n_test_frames)]
        tests, sim_runtime = _frames(channel, power, n_symbols, seeds, device, simulator)
        x = [f.tx_symbols for f in tests]
        methods: dict[str, tuple[DbpConfig | None, list[np.ndarray], float]] = {
            "dsp_only": (None, [f.rx_dsp for f in tests], sim_runtime)
        }
        for name, config in (
            ("dbp_ideal", IDEAL_DBP),
            ("dbp_1step_filtered", filtered.best),
            ("dbp_1step_unfiltered", unfiltered.best),
        ):
            start = time.perf_counter()
            outputs = [
                dbp_equalize(f.rx_predsp, f.tx_symbols, channel, config, device).symbols
                for f in tests
            ]
            methods[name] = (config, outputs, (time.perf_counter() - start) / len(tests))
        theory = tests[0].meta["amplifier"]["snr_ase_theory_db"]
        for name, (method_config, outputs, runtime) in methods.items():
            rows.append(
                {
                    "power_dbm": power,
                    "method": name,
                    "snr_db": pooled_snr_db(outputs, x, mask),
                    "snr_standard_error_db": snr_standard_error_db(outputs, x, mask),
                    "per_frame_snr_db": [
                        pooled_snr_db([y], [t], mask) for y, t in zip(outputs, x, strict=True)
                    ],
                    "n_test_frames": n_test_frames,
                    "n_symbols": n_symbols,
                    "dbp": None if method_config is None else method_config.to_dict(),
                    "runtime_s_per_frame": runtime,
                    "snr_ase_theory_db": theory,
                }
            )
        log(
            f"P={power:+.1f} dBm "
            + " ".join(f"{r['method']}={r['snr_db']:.3f}" for r in rows[-len(methods) :])
            + f" | filtered xi={filtered.best.xi} B={filtered.best.intensity_bandwidth_ghz}"
        )
    return rows, selections


def summarize_sweep(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """DSP-only optimum (grid and parabolic vertex) and DBP gains at that power."""
    by_method: dict[str, dict[float, float]] = {}
    for row in rows:
        by_method.setdefault(row["method"], {})[row["power_dbm"]] = row["snr_db"]
    dsp = by_method["dsp_only"]
    powers = sorted(dsp)
    best = max(powers, key=lambda p: dsp[p])
    summary: dict[str, Any] = {
        "dsp_only_optimum_power_dbm_grid": best,
        "dsp_only_peak_snr_db": dsp[best],
    }
    index = powers.index(best)
    if 0 < index < len(powers) - 1:
        p3 = np.array(powers[index - 1 : index + 2])
        a, b, c = np.polyfit(p3, [dsp[p] for p in p3], 2)
        summary["dsp_only_optimum_power_dbm_parabolic"] = float(-b / (2 * a)) if a < 0 else None
        summary["dsp_only_peak_snr_db_parabolic"] = float(c - b * b / (4 * a)) if a < 0 else None
    summary["gain_at_dsp_optimum_db"] = {
        m: values[best] - dsp[best] for m, values in by_method.items() if m != "dsp_only"
    }
    summary["peak_snr_db"] = {m: max(v.values()) for m, v in by_method.items()}
    summary["peak_power_dbm"] = {m: max(v, key=v.__getitem__) for m, v in by_method.items()}
    summary["peak_gain_db"] = {
        m: summary["peak_snr_db"][m] - summary["dsp_only_peak_snr_db"]
        for m in by_method
        if m != "dsp_only"
    }
    return summary


def noise_free_check(
    channel: Any,
    power: float,
    n_symbols: int,
    guard: int,
    device: str,
    simulator: Simulator = simulate_frame,
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    """Deterministic Kerr distortion: NMSE of CDC vs ideal DBP without ASE."""
    clean = channel.with_overrides({"amplifier": {"ase": False}})
    frame = simulator(clean, power, n_symbols, frame_seed(ROLE_CHECK, power, 0), device)
    mask = _region(n_symbols, guard) if mask is None else mask
    dbp = dbp_equalize(frame.rx_predsp, frame.tx_symbols, clean, IDEAL_DBP, device).symbols
    return {
        "power_dbm": power,
        "nmse_cdc_db": -pooled_snr_db([frame.rx_dsp], [frame.tx_symbols], mask),
        "nmse_ideal_dbp_db": -pooled_snr_db([dbp], [frame.tx_symbols], mask),
        "dbp": IDEAL_DBP.to_dict(),
    }


def measure_runtime(
    channel: Any,
    powers: Sequence[float],
    n_symbols: int,
    repeats: int,
    device: str,
    simulator: Simulator = simulate_frame,
) -> list[dict[str, Any]]:
    """Wall time per frame of the simulator and of DBP after a warm-up run."""
    simulator(channel, powers[0], n_symbols, frame_seed(ROLE_CHECK, powers[0], 99), device)
    rows = []
    for power in powers:
        times: list[float] = []
        dbp_times: list[float] = []
        one_step_times: list[float] = []
        meta: dict[str, Any] = {}
        for j in range(repeats):
            start = time.perf_counter()
            frame = simulator(
                channel, power, n_symbols, frame_seed(ROLE_CHECK, power, 10 + j), device
            )
            times.append(time.perf_counter() - start)
            meta = frame.meta
            for config, sink in (
                (IDEAL_DBP, dbp_times),
                (replace(ONE_STEP_DBP, xi=0.8), one_step_times),
            ):
                start = time.perf_counter()
                dbp_equalize(frame.rx_predsp, frame.tx_symbols, channel, config, device)
                sink.append(time.perf_counter() - start)
        rows.append(
            {
                "power_dbm": power,
                "n_symbols": n_symbols,
                "repeats": repeats,
                "simulate_frame_s": float(np.mean(times)),
                "simulate_frame_s_all": times,
                "stage_s_last": meta["runtime_s"],
                "steps_per_span": meta["ssfm"]["steps_per_span"],
                "dbp_ideal_s": float(np.mean(dbp_times)),
                "dbp_1step_s": float(np.mean(one_step_times)),
                "device": meta["device"],
                "device_name": meta["device_name"],
            }
        )
    return rows


def plot_sweep(
    rows: Sequence[dict[str, Any]],
    path: Path,
    title: str,
    ylabel: str = "Effective SNR after common DSP [dB]",
    extra_lines: Sequence[tuple[str, dict[float, float]]] = (),
) -> None:
    """SNR-vs-power figure (static PNG, light surface, direct labels plus legend)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    styles = {
        "dsp_only": ("DSP only (CDC)", "#257de0", "o"),
        "dbp_ideal": (f"Ideal DBP ({IDEAL_DBP.steps_per_span} steps/span, ξ=1)", "#f47230", "s"),
        "dbp_1step_filtered": ("Filtered DBP (1 step/span, ξ,B from val)", "#00b894", "^"),
        "dbp_1step_unfiltered": ("Unfiltered DBP (1 step/span, ξ from val)", "#f2a600", "v"),
    }
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
    theory: dict[float, float] = {}
    for method, (label, color, marker) in styles.items():
        points = sorted((r["power_dbm"], r["snr_db"]) for r in rows if r["method"] == method)
        if not points:
            continue
        p, s = zip(*points, strict=True)
        ax.plot(p, s, color=color, marker=marker, markersize=5, linewidth=1.5, label=label)
        ax.annotate(
            f"{s[-1]:.1f}",
            (p[-1], s[-1]),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            fontsize=8,
            color="#191919",
        )
    for row in rows:
        theory[row["power_dbm"]] = row["snr_ase_theory_db"]
    theory_powers = sorted(theory)
    ax.plot(
        theory_powers,
        [theory[q] for q in theory_powers],
        color="#666666",
        linestyle="--",
        linewidth=1.0,
        label="ASE only (theory, no Kerr)",
    )
    ax.set_xlabel("Launch power per channel, both polarizations [dBm]")
    for label, values in extra_lines:
        q = sorted(values)
        ax.plot(
            q, [values[v] for v in q], color="#999999", linestyle=":", linewidth=1.0, label=label
        )
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    ax.grid(color="#e5e5e5", linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def source_digest(channel_path: Path) -> dict[str, str]:
    """SHA-256 of the simulation, DSP and DBP sources and the channel YAML.

    Identifies the code state even when the working tree is not committed.
    """
    package = Path(__file__).resolve().parents[1]
    files = sorted(
        [
            *package.glob("simulation/**/*.py"),
            *package.glob("dsp/**/*.py"),
            package / "baselines/dbp.py",
        ]
    )
    digests = {
        str(f.relative_to(package.parent)): hashlib.sha256(f.read_bytes()).hexdigest()
        for f in files
    }
    digests[f"configs/channel/{channel_path.name}"] = hashlib.sha256(
        channel_path.read_bytes()
    ).hexdigest()
    combined = hashlib.sha256("".join(f"{k}:{v}\n" for k, v in sorted(digests.items())).encode())
    return {"combined": combined.hexdigest(), **digests}


def _environment(device: str) -> dict[str, Any]:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).parent,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    cuda = torch.device(device).type == "cuda"
    return {
        "git_commit": commit,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": device,
        "device_name": torch.cuda.get_device_name(0) if cuda else platform.processor() or "cpu",
        "platform": platform.platform(),
    }


def _write_csv(path: Path, rows: Sequence[dict[str, Any]], columns: Sequence[str]) -> None:
    lines = [",".join(columns)]
    for row in rows:
        lines.append(",".join("" if row.get(c) is None else str(row.get(c)) for c in columns))
    path.write_text("\n".join(lines) + "\n")


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--channel", default="sc_dp16qam_32gbd_20x80km")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--part", choices=("convergence", "sweep", "timing", "all"), default="all")
    parser.add_argument("--n-symbols", type=int, default=2**16)
    parser.add_argument("--n-frames", type=int, default=2, help="frames per convergence/test point")
    parser.add_argument("--guard", type=int, default=GUARD)
    parser.add_argument("--convergence-powers", type=float, nargs="+", default=[2.0, 7.0])
    parser.add_argument(
        "--sweep-powers", type=float, nargs="+", default=[float(p) for p in range(-3, 8)]
    )
    parser.add_argument("--timing-repeats", type=int, default=3)
    parser.add_argument("--quick", action="store_true", help="tiny DBP grids (smoke tests only)")
    arguments = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(arguments)

    channel = load_channel_config(args.channel)
    channel_path = (
        Path(args.channel)
        if Path(args.channel).suffix
        else CHANNEL_CONFIG_DIR / f"{args.channel}.yaml"
    )
    out = args.out or Path("outputs/qualification") / channel.name
    out.mkdir(parents=True, exist_ok=True)
    xi_grid = QUICK_XI_GRID if args.quick else XI_GRID
    bandwidth_grid = QUICK_BANDWIDTH_GRID_GHZ if args.quick else BANDWIDTH_GRID_GHZ
    record: dict[str, Any] = {
        "channel": channel.to_dict(),
        "config_hash": channel.config_hash(),
        "command": ["python", "-m", "optical_comm.simulation.qualification", *arguments],
        "environment": _environment(args.device),
        "source_sha256": source_digest(channel_path),
        "declared": {
            "metric": "pooled effective SNR 10log10(sum|x|^2/sum|y-x|^2) after common DSP",
            "guard_symbols": args.guard,
            "numerical_snr_tolerance_db": SNR_TOLERANCE_DB,
            "numerical_difference_limit_db": DIFFERENCE_LIMIT_DB,
            "frame_length_tolerance": f"max({FRAME_LENGTH_FLOOR_DB} dB, {SIGMAS} sigma)",
            "edges_tolerance": f"{SIGMAS} sigma",
            "ideal_dbp": IDEAL_DBP.to_dict(),
            "one_step_dbp_grid": {"xi": list(xi_grid), "bandwidth_ghz": list(bandwidth_grid)},
            "quick": args.quick,
        },
        "post_hoc": (
            "edges_block_post_hoc rows were added after the first run (2026-12-19): the declared "
            "delta-method sigma assumes independent symbol errors, which Kerr distortion violates. "
            "They are diagnostics, not pass criteria; the declared rows were reproduced exactly."
        ),
        "cd_memory_symbols": channel.cd_memory_symbols(),
        "cd_memory_symbols_rs_bandwidth": channel.cd_memory_symbols(channel.symbol_rate),
    }
    started = time.perf_counter()
    if args.part in ("convergence", "all"):
        rows = run_convergence(
            channel, args.convergence_powers, args.n_symbols, args.n_frames, args.guard, args.device
        )
        record["convergence"] = rows
        record["convergence_all_passed"] = all(r["passed"] for r in rows if r["passed"] is not None)
        _write_csv(
            out / "convergence.csv",
            rows,
            [
                "power_dbm",
                "ase",
                "check",
                "variant",
                "n_symbols",
                "n_frames",
                "snr_db",
                "delta_db",
                "tolerance_db",
                "sigma_db",
                "difference_db",
                "difference_limit_db",
                "steps_per_span",
                "runtime_s_per_frame",
                "z_score",
                "edge_rank",
                "n_blocks",
                "passed",
            ],
        )
    if args.part in ("sweep", "all"):
        rows, selections = run_sweep(
            channel,
            args.sweep_powers,
            args.n_symbols,
            args.n_frames,
            args.guard,
            args.device,
            xi_grid,
            bandwidth_grid,
        )
        record["sweep"] = rows
        record["sweep_summary"] = summarize_sweep(rows)
        record["noise_free_check"] = noise_free_check(
            channel, max(args.sweep_powers), args.n_symbols, args.guard, args.device
        )
        _write_csv(
            out / "sweep.csv",
            [
                {
                    **r,
                    "xi": (r["dbp"] or {}).get("xi"),
                    "bandwidth_ghz": (r["dbp"] or {}).get("intensity_bandwidth_ghz"),
                }
                for r in rows
            ],
            [
                "power_dbm",
                "method",
                "snr_db",
                "snr_standard_error_db",
                "xi",
                "bandwidth_ghz",
                "n_test_frames",
                "n_symbols",
                "runtime_s_per_frame",
                "snr_ase_theory_db",
            ],
        )
        (out / "dbp_selection.json").write_text(json.dumps(selections, indent=1))
        plot_sweep(
            rows, out / "sweep.png", f"{channel.name}: effective SNR vs launch power (test frames)"
        )
    if args.part in ("timing", "all"):
        record["timing"] = measure_runtime(
            channel,
            [args.sweep_powers[0], args.convergence_powers[-1]],
            args.n_symbols,
            args.timing_repeats,
            args.device,
        )
    record["total_runtime_s"] = time.perf_counter() - started
    (out / f"qualification_{args.part}.json").write_text(json.dumps(record, indent=1, default=str))
    return record


if __name__ == "__main__":
    main()
