"""Compute, draw and save one figure with its numbers and conditions.

Every run writes ``<outputs>/visualization/<kind>-<name>-<digest>/`` with
``figure.png``, ``data.json`` (conditions, summary, provenance), optional
``arrays.npz`` and ``run_status.json``. The digest covers the conditions, so
equal conditions overwrite the same directory and different ones never do.

These are exploratory views: stored data may come from train or val only, and
simulated frames use their own root seed, apart from every fixed dataset.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure

from optical_comm.data.dataset import load_split
from optical_comm.data.generation import dataset_id_for, load_dataset_config
from optical_comm.data.schema import SequenceSplit
from optical_comm.data.storage import config_digest, repo_root
from optical_comm.dsp.filtering import resample
from optical_comm.experiments.runner import _git, environment, gpu_lock, resolve_device
from optical_comm.experiments.spec import outputs_root, power_tag
from optical_comm.forward import summary
from optical_comm.forward.link import ForwardLink
from optical_comm.reporting.records import read_record
from optical_comm.reporting.styles import label_for, style_for
from optical_comm.simulation.channels import load_channel
from optical_comm.simulation.config import ChannelConfig, load_channel_config
from optical_comm.visualization import figures, link, methods, residual, signal

ROOT_SEED = 20261223  # compensation data use 20261219, forward data 20261220
SPLITS = ("train", "val")
MAX_LAG = 300
SHOWN_DISTANCES = 5
TRACK = "common_comparison"
REFERENCE = "dsp_only"
LEVELS = np.linspace(0, 3, 121)  # error in units of the distance to the decision boundary
WAVEFORM_SYMBOLS = 24
WAVEFORM_SPS = 16


def _seeds(power_dbm: float, frames: int) -> list[np.random.SeedSequence]:
    """Independent frames; the key holds the power in mdB, offset to be non-negative."""
    key = round(1000 * power_dbm) + 1_000_000
    return [np.random.SeedSequence(ROOT_SEED, spawn_key=(key, i)) for i in range(frames)]


def _save(
    kind: str,
    name: str,
    conditions: Mapping[str, Any],
    results: Mapping[str, Any],
    draw: Any,
    arrays: dict[str, Any] | None = None,
    out: Path | None = None,
) -> Path:
    digest = config_digest({"kind": kind, **conditions}, 8)
    target = out or outputs_root() / "visualization" / f"{kind}-{name}-{digest}"
    with rc_context({"font.family": summary._font()}):
        figure: Figure = draw()
        target.mkdir(parents=True, exist_ok=True)
        figure.savefig(target / "figure.png", dpi=150, metadata={"Software": None})
    if arrays:
        np.savez_compressed(target / "arrays.npz", **arrays)
    record = {
        "kind": kind,
        "purpose": "exploratory",
        "conditions": conditions,
        "results": results,
        "provenance": {
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "command": " ".join(["nlc", *sys.argv[1:]]),
            "git_commit": _git("rev-parse", "HEAD"),
            "git_dirty_src": bool(_git("status", "--porcelain", "--", "src", "configs")),
            "checkout": str(repo_root()),
            "environment": environment(),
        },
    }
    (target / "data.json").write_text(json.dumps(record, ensure_ascii=False, indent=1) + "\n")
    (target / "run_status.json").write_text('{"status": "complete"}\n')
    return target


def _powers(powers: Sequence[float]) -> list[float]:
    values = sorted({float(p) + 0.0 for p in powers})
    if not values:
        raise ValueError("at least one launch power is required")
    return values


def _simulated(
    channel: ChannelConfig, powers: Sequence[float], frames: int, n_symbols: int, guard: int
) -> dict[str, Any]:
    if frames < 1 or not 0 <= 2 * guard < n_symbols:
        raise ValueError("need frames >= 1 and a guard shorter than half the frame")
    return {
        "channel": channel.name,
        "channel_hash": channel.config_hash(),
        "powers_dbm": list(powers),
        "frames": frames,
        "symbols_per_frame": n_symbols,
        "guard_symbols": guard,
        "root_seed": ROOT_SEED,
    }


def _device(name: str) -> tuple[str, Any]:
    device = resolve_device(name)
    return device, gpu_lock() if device.startswith("cuda") else nullcontext()


def run_distance(
    channel_name: str,
    powers: Sequence[float],
    *,
    frames: int = 2,
    n_symbols: int = 16384,
    guard: int = 1024,
    device: str = "auto",
    out: Path | None = None,
) -> Path:
    channel = load_channel_config(channel_name)
    powers = _powers(powers)
    conditions = _simulated(channel, powers, frames, n_symbols, guard)
    n_spans = channel.fiber.n_spans
    shown = sorted({max(1, round(x)) for x in np.linspace(0, n_spans, SHOWN_DISTANCES)})
    window = slice(guard, n_symbols - guard)
    snr: dict[float, np.ndarray] = {}
    symbols: dict[float, dict[int, np.ndarray]] = {}
    device, lock = _device(device)
    with lock:
        for power in powers:
            chain = ForwardLink.build(channel, power, n_symbols, device)
            error, signal = np.zeros(n_spans), 0.0
            kept: dict[int, list[np.ndarray]] = {k: [] for k in shown}
            for seed in _seeds(power, frames):
                tx, received = link.symbols_by_distance(chain, seed, range(1, n_spans + 1))
                signal += float(np.sum(np.abs(tx[:, window]) ** 2))
                for k, value in received.items():
                    error[k - 1] += np.sum(np.abs(value[:, window] - tx[:, window]) ** 2)
                    if k in kept:
                        kept[k].append(value[:, window].astype(np.complex64))
            snr[power] = 10 * np.log10(signal / error)
            symbols[power] = {k: np.stack(v) for k, v in kept.items()}
    span_km = channel.span_length / 1e3
    return _save(
        "distance",
        channel.name,
        conditions,
        {
            "distance_km": (span_km * np.arange(1, n_spans + 1)).tolist(),
            "snr_db": {f"{p:g}": v.tolist() for p, v in snr.items()},
        },
        lambda: figures.distance_figure(
            span_km, snr, shown, symbols, channel.signal.modulation_order
        ),
        {f"p{p:+g}dBm_span{k}": v for p, d in symbols.items() for k, v in d.items()},
        out,
    )


def run_causes(
    channel_name: str,
    powers: Sequence[float],
    *,
    frames: int = 4,
    n_symbols: int = 16384,
    guard: int = 1024,
    device: str = "auto",
    out: Path | None = None,
) -> Path:
    channel = load_channel_config(channel_name)
    if not channel.amplifier.ase or channel.gamma == 0:
        raise ValueError("the split needs a channel with both ASE and the Kerr effect")
    powers = _powers(powers)
    conditions = _simulated(channel, powers, frames, n_symbols, guard)
    device, lock = _device(device)
    with lock:
        results = {
            p: link.cause_errors(channel, p, n_symbols, _seeds(p, frames), device, guard)
            for p in powers
        }
    table = [
        {
            "power_dbm": p,
            **{f"snr_{c}_db": r.snr_db(c) for c in link.CAUSES},
            **{f"frame_snr_{c}_db": r.frame_snr_db(c).tolist() for c in link.CAUSES},
            "share_ase": r.share("ase"),
            "share_kerr": r.share("kerr"),
        }
        for p, r in results.items()
    ]
    return _save(
        "causes",
        channel.name,
        conditions,
        {"by_power": table},
        lambda: figures.causes_figure(results),
        out=out,
    )


def _stored(
    dataset: str,
    powers: Sequence[float],
    split: str,
    root: Path | None,
    load_rx_predsp: bool = False,
) -> tuple[dict[float, SequenceSplit], dict[str, Any], Any]:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}: test data are kept for final reports")
    cfg = load_dataset_config(dataset)
    channel = load_channel(cfg.channel)
    dataset_id = dataset_id_for(cfg, channel)
    data = {
        p: load_split(dataset_id, p, split, root=root, load_rx_predsp=load_rx_predsp)
        for p in _powers(powers)
    }
    return data, {"dataset_id": dataset_id, "split": split, "powers_dbm": list(data)}, channel


def _window(split: SequenceSplit) -> slice:
    """The evaluated run of positions, the same in every row."""
    mask = split.eval_mask
    if not np.array_equal(mask, np.broadcast_to(mask[0], mask.shape)):
        raise ValueError("eval_mask must be the same in every row")
    positions = np.flatnonzero(mask[0])
    if positions.size < 2 or not np.all(np.diff(positions) == 1):
        raise ValueError("eval_mask must be one contiguous run")
    return slice(int(positions[0]), int(positions[-1]) + 1)


def _evaluated(split: SequenceSplit) -> tuple[np.ndarray, np.ndarray]:
    """``rx, tx`` as complex128 ``[R, 2, n]`` over the evaluated positions."""
    window = _window(split)
    return (
        split.rx[:, :, window].astype(np.complex128),
        split.tx[:, :, window].astype(np.complex128),
    )


def run_error_vectors(
    dataset: str,
    powers: Sequence[float],
    *,
    split: str = "val",
    root: Path | None = None,
    out: Path | None = None,
) -> Path:
    data, conditions, _ = _stored(dataset, powers, split, root)
    pairs = {p: _evaluated(s) for p, s in data.items()}
    points = {p: residual.point_errors(*pair) for p, pair in pairs.items()}
    rings = {p: residual.ring_errors(*pair) for p, pair in pairs.items()}
    table = {
        f"{p:g}": {
            "radius": r.radius.tolist(),
            "count": r.count.tolist(),
            "radial_std": r.radial_std.tolist(),
            "tangential_std": r.tangential_std.tolist(),
            "points": [[z.real, z.imag] for z in points[p].point.tolist()],
            "point_mean": points[p].mean.tolist(),
            "point_covariance": points[p].covariance.tolist(),
        }
        for p, r in rings.items()
    }
    return _save(
        "error-vectors",
        dataset,
        conditions,
        table,
        lambda: figures.error_vectors_figure(points, rings),
        out=out,
    )


def run_error_correlation(
    dataset: str,
    powers: Sequence[float],
    *,
    split: str = "val",
    max_lag: int = MAX_LAG,
    root: Path | None = None,
    out: Path | None = None,
) -> Path:
    data, conditions, channel = _stored(dataset, powers, split, root)
    phase, amplitude, cross = {}, {}, {}
    n = 0
    for p, stored in data.items():
        rx, tx = _evaluated(stored)
        n = rx.shape[-1]
        amp, phi = residual.relative_errors(rx, tx)
        lag = min(max_lag, n - 1)
        phase[p] = residual.correlation(phi, phi, lag).reshape(-1, 2 * lag + 1)
        amplitude[p] = residual.correlation(amp, amp, lag).reshape(-1, 2 * lag + 1)
        cross[p] = residual.correlation(phi[:, 0], phi[:, 1], lag)
    white = 1.96 / np.sqrt(n)
    memory = channel.cd_memory_symbols() if isinstance(channel, ChannelConfig) else None
    return _save(
        "error-correlation",
        dataset,
        {**conditions, "max_lag": max_lag},
        {
            "lag": list(range(-lag, lag + 1)),
            "white_noise_95": white,
            "cd_memory_symbols": memory,
            "phase": {f"{p:g}": v.mean(0).tolist() for p, v in phase.items()},
            "amplitude": {f"{p:g}": v.mean(0).tolist() for p, v in amplitude.items()},
            "phase_xy": {f"{p:g}": v.mean(0).tolist() for p, v in cross.items()},
        },
        lambda: figures.error_correlation_figure(phase, amplitude, cross, white, memory),
        out=out,
    )


def run_compensation(
    runs: Sequence[str],
    power: float,
    *,
    max_lag: int = MAX_LAG,
    device: str = "auto",
    root: Path | None = None,
    out: Path | None = None,
) -> Path:
    """Residual errors of finished runs on validation data, relative to DSP only.

    ``runs`` are entry names of the common comparison, or ``<track>/<entry>`` of
    another track on the same dataset.
    """
    paths = [REFERENCE, *(r for r in runs if r != REFERENCE)]
    paths = list(dict.fromkeys(r if "/" in r else f"{TRACK}/{r}" for r in paths))
    records = []
    for path in paths:
        track, entry = path.split("/", 1)
        name = f"{entry}__{power_tag(power)}"
        record = read_record(track, name, outputs_root() / track / name, None, True)
        if record.status not in ("complete", "capped"):
            raise ValueError(f"{track}/{name} is not a finished run (status: {record.status})")
        records.append(record)
    dataset = records[0].config["run"]["dataset"]
    data, conditions, _ = _stored(dataset, [power], "val", root, load_rx_predsp=True)
    val = data[float(power) + 0.0]
    device, lock = _device(device)
    with lock:
        recovered = [methods.recover_validation(r.run_dir, val, device) for r in records]
    window, order = _window(val), val.modulation_order
    tx = val.tx[:, :, window].astype(np.complex128)
    lag = min(max_lag, tx.shape[-1] - 1)
    views: list[figures.MethodView] = []
    energy = variance = 1.0
    for record, (symbols, metrics) in zip(records, recovered, strict=True):
        rx = symbols[:, :, window].astype(np.complex128)
        radial, tangential = residual.error_components(rx, tx)
        _, phase = residual.relative_errors(rx, tx)
        if not views:  # the reference comes first
            energy, variance = float(np.mean(np.abs(rx - tx) ** 2)), float(phase.var())
        correlation = residual.correlation(phase, phase, lag)[..., lag + 1 :]
        covariance = correlation * phase.var(axis=-1, keepdims=True) / variance
        views.append(
            figures.MethodView(
                label=label_for(record),
                style=style_for(record),
                symbols=rx,
                snr_db=metrics["snr_db"]["total"],
                q_db=metrics["q_db"],
                q_is_lower_bound=metrics["q_is_lower_bound"],
                exceedance=residual.exceedance(residual.boundary_distance(rx - tx, order), LEVELS),
                share={
                    "tangential": float(np.mean(tangential**2)) / energy,
                    "radial": float(np.mean(radial**2)) / energy,
                },
                covariance=covariance.mean(axis=(0, 1)),
            )
        )
    table = {
        path: {
            "label": view.label,
            "snr_db": view.snr_db,
            "q_db": view.q_db,
            "q_is_lower_bound": view.q_is_lower_bound,
            "bit_errors": metrics["ber"]["total"]["errors"],
            "error_energy_share": view.share,
            "exceedance": view.exceedance.tolist(),
            "phase_covariance": view.covariance.tolist(),
        }
        for path, view, (_, metrics) in zip(paths, views, recovered, strict=True)
    }
    return _save(
        "compensation",
        f"{dataset}-{power_tag(power)}",
        {**conditions, "runs": paths, "max_lag": max_lag},
        {"levels": LEVELS.tolist(), "runs": table},
        lambda: figures.compensation_figure(views, LEVELS, power, order),
        out=out,
    )


def run_power_map(
    channel_name: str,
    power: float,
    *,
    spans: int = 2,
    shown_symbols: int = 40,
    n_symbols: int = 4096,
    device: str = "auto",
    out: Path | None = None,
) -> Path:
    """Power over time and distance inside the first spans, for one frame."""
    channel = load_channel_config(channel_name)
    conditions = _simulated(channel, [power], 1, n_symbols, 0)
    device, lock = _device(device)
    with lock:
        chain = ForwardLink.build(channel, power, n_symbols, device)
        data = signal.fibre_power(chain, _seeds(power, 1)[0], spans, shown_symbols)
    return _save(
        "power-map",
        f"{channel.name}-{power_tag(power)}",
        {**conditions, "spans": spans, "shown_symbols": shown_symbols},
        {
            "distance_km": (data.distance_m / 1e3).tolist(),
            "mean_mw": (1e3 * data.mean_w).tolist(),
            "exceeded_1_percent_mw": (1e3 * data.high_w).tolist(),
        },
        lambda: figures.fibre_power_figure(data, power),
        {"time_symbols": data.time_symbols, "power_w": data.power_w.astype(np.float32)},
        out,
    )


def run_spectrum(
    channel_name: str,
    power: float,
    *,
    frames: int = 2,
    n_symbols: int = 8192,
    bins: int = 512,
    device: str = "auto",
    out: Path | None = None,
) -> Path:
    """Spectrum after every span with ASE and Kerr, and with the Kerr effect alone."""
    channel = load_channel_config(channel_name)
    if not channel.amplifier.ase or channel.gamma == 0:
        raise ValueError("the split needs a channel with both ASE and the Kerr effect")
    conditions = _simulated(channel, [power], frames, n_symbols, 0)
    n_spans = channel.fiber.n_spans
    spectra: dict[str, signal.Spectra] = {}
    ase_psd = 0.0
    device, lock = _device(device)
    with lock:
        for cause in ("both", "kerr"):
            chain = ForwardLink.build(
                channel.with_overrides(link.CAUSES[cause]), power, n_symbols, device
            )
            ase_psd = 2 * chain.ase_psd
            spectra[cause] = signal.spectra_by_distance(
                chain, _seeds(power, frames), range(n_spans + 1), bins
            )
    half_band = (1 + channel.signal.rolloff) / 2 * channel.symbol_rate
    span_km = channel.span_length / 1e3
    shown = sorted({0, 1, round(n_spans / 4), round(n_spans / 2), n_spans})
    return _save(
        "spectrum",
        f"{channel.name}-{power_tag(power)}",
        {**conditions, "bins": bins},
        {
            "half_band_ghz": half_band / 1e9,
            "distance_km": [span_km * k for k in range(1, n_spans + 1)],
            "ase_theory_psd_w_per_hz_per_span": ase_psd,
            "power_outside_w": {
                cause: list(data.power_outside(half_band).values())[1:]
                for cause, data in spectra.items()
            },
        },
        lambda: figures.spectrum_figure(spectra, shown, span_km, half_band, ase_psd, power),
        {
            "frequency_hz": spectra["both"].frequency_hz,
            **{f"psd_{c}": np.stack(list(d.psd.values())) for c, d in spectra.items()},
        },
        out,
    )


def run_receiver(
    dataset: str,
    power: float,
    *,
    root: Path | None = None,
    out: Path | None = None,
) -> Path:
    """The first validation frame after every stage of the common DSP."""
    data, conditions, channel = _stored(dataset, [power], "val", root, load_rx_predsp=True)
    if not isinstance(channel, ChannelConfig):
        raise ValueError("the receiver view supports single-carrier channels only")
    val = data[float(power) + 0.0]
    if val.rx_predsp is None:
        raise ValueError(f"{dataset}: validation data have no waveform before the DSP")
    tx, window, sps = val.tx[0].astype(np.complex128), _window(val), channel.signal.sps_store
    stages = signal.receiver_stages(val.rx_predsp[0], tx, channel)
    symbols = {name: wave[:, ::sps][:, window] for name, wave in stages.items()}
    snr = {name: signal.matched_snr_db(s, tx[:, window]) for name, s in symbols.items()}
    # Drawn with unit mean power at the symbol times; the last stage already has its scale.
    rms = {
        name: 1.0 if name == "output" else np.sqrt(np.mean(np.abs(s) ** 2, axis=-1, keepdims=True))
        for name, s in symbols.items()
    }
    start = (window.start + window.stop) // 2
    part = slice(
        (start * WAVEFORM_SPS) - WAVEFORM_SPS // 2,
        (start + WAVEFORM_SYMBOLS) * WAVEFORM_SPS - WAVEFORM_SPS // 2,
    )
    envelope = {
        name: np.abs(resample(wave / rms[name], tx.shape[-1] * WAVEFORM_SPS)[0, part])
        for name, wave in stages.items()
    }
    return _save(
        "receiver",
        f"{dataset}-{power_tag(power)}",
        {**conditions, "row": 0, "first_shown_symbol": start},
        {"snr_db": snr},
        lambda: figures.receiver_figure(
            {name: s / rms[name] for name, s in symbols.items()},
            snr,
            np.arange(part.start, part.stop) / WAVEFORM_SPS - start,
            envelope,
            np.abs(tx[0, start : start + WAVEFORM_SYMBOLS]),
            power,
            val.modulation_order,
        ),
        out=out,
    )
