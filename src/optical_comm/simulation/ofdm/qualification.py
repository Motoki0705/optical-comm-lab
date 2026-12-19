"""Numerical qualification of an OFDM channel: checks, convergence, SNR-vs-power sweep, timing.

Run (GPU)::

    python -m optical_comm.simulation.ofdm.qualification --channel <name> --device cuda \\
        --out outputs/qualification/<name>

Declared before running (also in ``docs/physics/README.md``, OFDM section):

* Metric: pooled effective SNR ``10 log10(sum|x|^2 / sum|y - x|^2)`` over all
  ``[2, S, K]`` positions (OFDM rows have no guard), frames and polarizations.
* Checks: back-to-back (``alpha = D = gamma = 0``, no ASE) ``max|rx_dsp - tx| < 1e-5``;
  linear limit (``gamma = 0``, no ASE) NMSE ``< -90 dB`` (the NMSE of the same frame
  without CDC is reported only: when the CD memory is shorter than the cyclic prefix
  the per-subcarrier channel estimate absorbs most of the CD); noise only
  (``gamma = 0``, ASE, 2 frames) ``|SNR - predicted| < 0.05 dB`` with the first-order
  estimation penalty of ``receiver.predicted_awgn_snr_db``; same seed twice is
  bit-identical.
* Same-seed numerical variants (half/double nonlinear-phase step, half step cap,
  larger ``oversampling_sim``, other precision), with and without ASE:
  ``|dSNR| < 0.05 dB`` and difference power at least 20 dB below the baseline
  distortion power (the single-carrier criteria).
* Sweep: per power one validation frame selects the 1-step DBP parameters; the
  reported numbers come from separate test frames.

Seeds: ``qualification.frame_seed`` (roles 0 convergence, 1 sweep validation,
2 sweep test, 3 checks/timing), as for the single-carrier qualification.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from optical_comm.simulation.config import CHANNEL_CONFIG_DIR
from optical_comm.simulation.ofdm.config import OfdmChannelConfig, load_ofdm_channel_config
from optical_comm.simulation.ofdm.pipeline import simulate_ofdm_frame
from optical_comm.simulation.ofdm.receiver import ofdm_recover, predicted_awgn_snr_db
from optical_comm.simulation.qualification import (
    BANDWIDTH_GRID_GHZ,
    DIFFERENCE_LIMIT_DB,
    IDEAL_DBP,
    QUICK_BANDWIDTH_GRID_GHZ,
    QUICK_XI_GRID,
    ROLE_CHECK,
    ROLE_CONVERGENCE,
    SNR_TOLERANCE_DB,
    XI_GRID,
    _environment,
    _frames,
    _write_csv,
    frame_seed,
    measure_runtime,
    noise_free_check,
    plot_sweep,
    pooled_snr_db,
    run_sweep,
    source_digest,
    summarize_sweep,
)

B2B_MAX_ERROR = 1e-5
LINEAR_NMSE_LIMIT_DB = -90.0
NOISE_TOLERANCE_DB = 0.05
NOISE_FRAMES = 2
CHECK_POWER_DBM = 3.0


def default_n_symbols(channel: OfdmChannelConfig) -> int:
    """``S * K`` with the smallest ``S`` giving at least 2^16 data symbols per polarization."""
    k = channel.ofdm.n_data
    return math.ceil(2**16 / k) * k


def full_mask(channel: OfdmChannelConfig, n_symbols: int) -> np.ndarray:
    return np.ones((n_symbols // channel.ofdm.n_data, channel.ofdm.n_data), dtype=bool)


def _nmse_db(y: np.ndarray, x: np.ndarray) -> float:
    return float(10 * np.log10(np.sum(np.abs(y - x) ** 2) / np.sum(np.abs(x) ** 2)))


def run_checks(
    channel: OfdmChannelConfig,
    n_symbols: int,
    noise_power_dbm: float,
    device: str,
    log: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """Back-to-back, linear limit, noise only (vs theory) and determinism."""
    rows: list[dict[str, Any]] = []
    seed = frame_seed(ROLE_CHECK, CHECK_POWER_DBM, 0)

    lossless = {"alpha_db_per_km": 0.0, "dispersion_ps_per_nm_km": 0.0, "gamma_per_w_km": 0.0}
    b2b = channel.with_overrides({"fiber": lossless, "amplifier": {"ase": False}})
    frame = simulate_ofdm_frame(b2b, CHECK_POWER_DBM, n_symbols, seed, device)
    error = float(np.abs(frame.rx_dsp - frame.tx_symbols).max())
    rows.append(
        {
            "check": "back_to_back",
            "value": error,
            "limit": B2B_MAX_ERROR,
            "nmse_db": _nmse_db(frame.rx_dsp, frame.tx_symbols),
            "passed": error < B2B_MAX_ERROR,
        }
    )

    linear = channel.with_overrides({"fiber": {"gamma_per_w_km": 0.0}, "amplifier": {"ase": False}})
    frame = simulate_ofdm_frame(linear, CHECK_POWER_DBM, n_symbols, seed, device)
    nmse = _nmse_db(frame.rx_dsp, frame.tx_symbols)
    raw = ofdm_recover(np.asarray(frame.rx_predsp, dtype=np.complex128), linear).symbols
    nmse_raw = _nmse_db(raw, frame.tx_symbols)
    rows.append(
        {
            "check": "linear_limit",
            "value": nmse,
            "limit": LINEAR_NMSE_LIMIT_DB,
            "nmse_without_cdc_db": nmse_raw,
            "cd_memory_samples": channel.cd_memory_samples(),
            "cyclic_prefix": channel.ofdm.cyclic_prefix,
            "steps_per_span": frame.meta["ssfm"]["steps_per_span"],
            "passed": nmse < LINEAR_NMSE_LIMIT_DB,
        }
    )

    noisy = channel.with_overrides({"fiber": {"gamma_per_w_km": 0.0}})
    seeds = [frame_seed(ROLE_CHECK, noise_power_dbm, 1 + j) for j in range(NOISE_FRAMES)]
    frames, _ = _frames(noisy, noise_power_dbm, n_symbols, seeds, device, simulate_ofdm_frame)
    mask = full_mask(channel, n_symbols)
    snr = pooled_snr_db([f.rx_dsp for f in frames], [f.tx_symbols for f in frames], mask)
    amplifier = frames[0].meta["amplifier"]
    predicted = amplifier["snr_awgn_after_dsp_predicted_db"]
    rows.append(
        {
            "check": "noise_only",
            "power_dbm": noise_power_dbm,
            "value": snr,
            "snr_ase_theory_db": amplifier["snr_ase_theory_db"],
            "predicted_db": predicted,
            "delta_db": snr - predicted,
            "limit": NOISE_TOLERANCE_DB,
            "per_frame_snr_db": [pooled_snr_db([f.rx_dsp], [f.tx_symbols], mask) for f in frames],
            "n_frames": NOISE_FRAMES,
            "passed": abs(snr - predicted) < NOISE_TOLERANCE_DB,
        }
    )

    seed = frame_seed(ROLE_CHECK, noise_power_dbm, 9)
    first = simulate_ofdm_frame(channel, noise_power_dbm, n_symbols, seed, device)
    second = simulate_ofdm_frame(channel, noise_power_dbm, n_symbols, seed, device)
    identical = all(
        np.array_equal(getattr(first, name), getattr(second, name))
        for name in ("tx_bits", "tx_symbols", "rx_predsp", "rx_dsp")
    )
    rows.append(
        {
            "check": "determinism",
            "power_dbm": noise_power_dbm,
            "value": identical,
            "seed_children_spawned": seed.n_children_spawned,
            "passed": identical and seed.n_children_spawned == 0,
        }
    )
    for row in rows:
        log(f"check {row['check']}: value={row['value']} passed={row['passed']}")
    return rows


def ofdm_variants(channel: OfdmChannelConfig) -> dict[str, dict[str, dict[str, Any]]]:
    """Same-seed numerical variants; WDM widens the simulation band by 4/3, else doubles it."""
    ssfm, cfg = channel.ssfm, channel.ofdm
    phase = ssfm.max_nonlinear_phase_deg
    variants: dict[str, dict[str, dict[str, Any]]] = {
        f"phase_{phase / 2:g}deg": {"ssfm": {"max_nonlinear_phase_deg": phase / 2}},
        f"phase_{phase * 2:g}deg": {"ssfm": {"max_nonlinear_phase_deg": phase * 2}},
    }
    if ssfm.max_step_km is not None:
        variants[f"max_step_{ssfm.max_step_km / 2:g}km"] = {
            "ssfm": {"max_step_km": ssfm.max_step_km / 2}
        }
    wider = (4 * cfg.oversampling_sim) // 3 if cfg.n_channels > 1 else 2 * cfg.oversampling_sim
    variants[f"oversampling_sim_{wider}"] = {"ofdm": {"oversampling_sim": wider}}
    other = "complex64" if ssfm.precision == "complex128" else "complex128"
    variants[other] = {"ssfm": {"precision": other}}
    return variants


def run_ofdm_convergence(
    channel: OfdmChannelConfig,
    powers: Sequence[float],
    n_symbols: int,
    n_frames: int,
    device: str,
    log: Callable[[str], None] = print,
) -> list[dict[str, Any]]:
    """Same-seed numerical variants with and without ASE (single-carrier pass criteria)."""
    mask = full_mask(channel, n_symbols)
    rows: list[dict[str, Any]] = []
    for power in powers:
        for ase in (True, False):
            base = channel.with_overrides({"amplifier": {"ase": ase}})
            seeds = [frame_seed(ROLE_CONVERGENCE, power, j) for j in range(n_frames)]
            reference, runtime = _frames(base, power, n_symbols, seeds, device, simulate_ofdm_frame)
            x = [f.tx_symbols for f in reference]
            y_base = [f.rx_dsp for f in reference]
            snr_base = pooled_snr_db(y_base, x, mask)
            distortion = sum(
                float(np.sum(np.abs(y - t) ** 2)) for y, t in zip(y_base, x, strict=True)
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
            log(f"P={power:+.1f} dBm ase={ase} baseline SNR={snr_base:.4f} dB ({runtime:.1f} s)")
            for name, override in ofdm_variants(base).items():
                frames, runtime = _frames(
                    base.with_overrides(override), power, n_symbols, seeds, device,
                    simulate_ofdm_frame,
                )  # fmt: skip
                y = [f.rx_dsp for f in frames]
                snr = pooled_snr_db(y, x, mask)
                difference = sum(
                    float(np.sum(np.abs(a - b) ** 2)) for a, b in zip(y, y_base, strict=True)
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
                    f"  {name}: dSNR={snr - snr_base:+.5f} dB diff={difference_db:.1f} dB "
                    f"pass={passed} ({runtime:.1f} s)"
                )
    return rows


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--channel", required=True)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--part", choices=("checks", "convergence", "sweep", "timing", "all"), default="all"
    )
    parser.add_argument("--n-symbols", type=int, default=None, help="S*K (default >= 2^16)")
    parser.add_argument("--n-frames", type=int, default=2, help="test frames per sweep power")
    parser.add_argument("--convergence-frames", type=int, default=1)
    parser.add_argument("--convergence-powers", type=float, nargs="+", default=[2.0, 7.0])
    parser.add_argument("--sweep-powers", type=float, nargs="+", required=True)
    parser.add_argument("--noise-power", type=float, default=None, help="default: lowest sweep")
    parser.add_argument("--timing-repeats", type=int, default=1)
    parser.add_argument("--quick", action="store_true", help="tiny DBP grids (smoke tests only)")
    arguments = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(arguments)

    channel = load_ofdm_channel_config(args.channel)
    channel_path = Path(args.channel)
    if not channel_path.suffix:
        channel_path = CHANNEL_CONFIG_DIR / f"{args.channel}.yaml"
    n_symbols = args.n_symbols or default_n_symbols(channel)
    noise_power = min(args.sweep_powers) if args.noise_power is None else args.noise_power
    out = args.out or Path("outputs/qualification") / channel.name
    out.mkdir(parents=True, exist_ok=True)
    xi_grid = QUICK_XI_GRID if args.quick else XI_GRID
    bandwidth_grid = QUICK_BANDWIDTH_GRID_GHZ if args.quick else BANDWIDTH_GRID_GHZ
    cfg = channel.ofdm
    record: dict[str, Any] = {
        "channel": channel.to_dict(),
        "config_hash": channel.config_hash(),
        "command": ["python", "-m", "optical_comm.simulation.ofdm.qualification", *arguments],
        "environment": _environment(args.device),
        "source_sha256": source_digest(channel_path),
        "n_symbols": n_symbols,
        "ofdm_symbols": n_symbols // cfg.n_data,
        "data_subcarriers": cfg.n_data,
        "declared": {
            "metric": "pooled effective SNR over all [2, S, K] positions after the OFDM DSP",
            "back_to_back_max_error": B2B_MAX_ERROR,
            "linear_nmse_limit_db": LINEAR_NMSE_LIMIT_DB,
            "noise_only_tolerance_db": NOISE_TOLERANCE_DB,
            "noise_only_frames": NOISE_FRAMES,
            "numerical_snr_tolerance_db": SNR_TOLERANCE_DB,
            "numerical_difference_limit_db": DIFFERENCE_LIMIT_DB,
            "ideal_dbp": IDEAL_DBP.to_dict(),
            "one_step_dbp_grid": {"xi": list(xi_grid), "bandwidth_ghz": list(bandwidth_grid)},
            "quick": args.quick,
        },
        "cd_memory_samples": channel.cd_memory_samples(),
        "occupied_bandwidth_hz": cfg.occupied_bandwidth_hz,
    }
    started = time.perf_counter()
    if args.part in ("checks", "all"):
        rows = run_checks(channel, n_symbols, noise_power, args.device)
        record["checks"] = rows
        record["checks_all_passed"] = all(r["passed"] for r in rows)
        (out / "checks.json").write_text(json.dumps(rows, indent=1, default=str))
    if args.part in ("convergence", "all"):
        rows = run_ofdm_convergence(
            channel, args.convergence_powers, n_symbols, args.convergence_frames, args.device
        )
        record["convergence"] = rows
        record["convergence_all_passed"] = all(r["passed"] for r in rows if r["passed"] is not None)
        _write_csv(
            out / "convergence.csv",
            rows,
            [
                "power_dbm", "ase", "check", "variant", "n_symbols", "n_frames", "snr_db",
                "delta_db", "tolerance_db", "difference_db", "difference_limit_db",
                "steps_per_span", "runtime_s_per_frame", "passed",
            ],
        )  # fmt: skip
    if args.part in ("sweep", "all"):
        mask = full_mask(channel, n_symbols)
        rows, selections = run_sweep(
            channel, args.sweep_powers, n_symbols, args.n_frames, 0, args.device,
            xi_grid, bandwidth_grid, simulator=simulate_ofdm_frame, mask=mask,
        )  # fmt: skip
        for row in rows:
            row["snr_awgn_predicted_db"] = predicted_awgn_snr_db(row["snr_ase_theory_db"], cfg)
        record["sweep"] = rows
        record["sweep_summary"] = summarize_sweep(rows)
        record["noise_free_check"] = noise_free_check(
            channel, max(args.sweep_powers), n_symbols, 0, args.device,
            simulator=simulate_ofdm_frame, mask=mask,
        )  # fmt: skip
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
                "power_dbm", "method", "snr_db", "snr_standard_error_db", "xi", "bandwidth_ghz",
                "n_test_frames", "n_symbols", "runtime_s_per_frame", "snr_ase_theory_db",
                "snr_awgn_predicted_db",
            ],
        )  # fmt: skip
        (out / "dbp_selection.json").write_text(json.dumps(selections, indent=1))
        predicted = {r["power_dbm"]: r["snr_awgn_predicted_db"] for r in rows}
        plot_sweep(
            rows,
            out / "sweep.png",
            f"{channel.name}: effective SNR vs launch power (test frames)",
            ylabel="Effective SNR after OFDM DSP [dB]",
            extra_lines=[("ASE only after OFDM DSP (predicted)", predicted)],
        )
    if args.part in ("timing", "all"):
        record["timing"] = measure_runtime(
            channel,
            [min(args.sweep_powers), max(args.sweep_powers)],
            n_symbols,
            args.timing_repeats,
            args.device,
            simulator=simulate_ofdm_frame,
        )
    record["total_runtime_s"] = time.perf_counter() - started
    (out / f"qualification_{args.part}.json").write_text(json.dumps(record, indent=1, default=str))
    return record


if __name__ == "__main__":
    main()
