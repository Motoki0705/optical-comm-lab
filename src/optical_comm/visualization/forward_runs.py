"""Compute and save the views of the forward models (docs/forward)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import spearmanr

from optical_comm.dsp.filtering import resample
from optical_comm.evaluation.metrics import snr_db
from optical_comm.experiments.spec import power_tag
from optical_comm.forward import data, physics, runner, summary
from optical_comm.forward.evaluate import GUARD_SYMBOLS, eval_positions, recovered_symbols
from optical_comm.forward.link import ForwardLink
from optical_comm.simulation.config import load_channel_config
from optical_comm.visualization import forward_figures as figures
from optical_comm.visualization import forward_models as models
from optical_comm.visualization import signal
from optical_comm.visualization.runs import WAVEFORM_SPS, WAVEFORM_SYMBOLS, _device, _save

CHOSEN = ("ssfm8", "param_seq2seq", "bilstm", "co_lstm", "kno")  # drawn in colour
BINS = 512


def run_forward_growth(
    power: float, *, chosen: Sequence[str] = CHOSEN, out: Path | None = None
) -> Path:
    """What makes the error grow along the link, from the stored common evaluation."""
    figures.method_colors(chosen)
    records: dict[str, dict[str, Any]] = {}
    for method in models.CHAINED:
        track = "common/physics" if method in summary.PHYSICS else "common"
        path = runner.outputs_root() / track / method / data.power_dir(power) / "metrics.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        if (record["method"], record["dataset_id"], record["power_dbm"]) != (
            method,
            summary.WAVE,
            power,
        ):
            raise ValueError(f"{path} belongs to another evaluation")
        records[method] = record
    growth = {method: models.growth(record) for method, record in records.items()}
    return _save(
        "forward-growth",
        power_tag(power),
        {
            "dataset_id": summary.WAVE,
            "power_dbm": power,
            "chosen": list(chosen),
            "source": "stored evaluation of the common comparison (test), nothing recomputed",
        },
        {
            method: {
                "one_step": g.one_step.tolist(),
                "chained": g.chained.tolist(),
                "chained_without_ase": g.chained_without_ase,
                "amplification": g.amplification,
                "noise_factor": g.noise_factor,
                "git_commit": records[method]["provenance"]["git_commit"],
            }
            for method, g in growth.items()
        },
        lambda: figures.growth_figure(growth, chosen, power),
        out=out,
    )


def run_forward_models(
    power: float,
    *,
    methods: Sequence[str] = models.PAIRED,
    chosen: Sequence[str] = CHOSEN,
    guard: int = GUARD_SYMBOLS,
    device: str = "auto",
    root: Path | None = None,
    out: Path | None = None,
) -> list[Path]:
    """Waveform, spectrum and distortion views, all from one pass over the validation frames."""
    figures.method_colors(chosen)
    methods = list(dict.fromkeys((*methods, *chosen)))
    if not set(chosen) <= set(models.CHAINED):
        raise ValueError(f"the waveform inside the link needs one of {', '.join(models.CHAINED)}")
    split = data.load_span_split(summary.WAVE, power, "val", root=root)
    channel = load_channel_config(split.meta["channel"])
    if channel.config_hash() != split.meta["channel_hash"]:
        raise ValueError("the channel file changed after the data were generated")
    n_spans = channel.fiber.n_spans
    shown = sorted({1, round(n_spans / 2), n_spans})
    window = eval_positions(split.n_symbols, guard)
    start = split.n_symbols // 2
    part = slice(start * WAVEFORM_SPS, (start + WAVEFORM_SYMBOLS) * WAVEFORM_SPS)
    half_band = (1 + channel.signal.rolloff) / 2 * channel.symbol_rate
    tx = split.tx_symbols[:, :, window].astype(np.complex128)
    seeds = split.frame_seeds()

    def drawn(field: np.ndarray) -> np.ndarray:
        """X polarization of the first frame around ``start``, finely sampled."""
        return resample(field[0], split.n_symbols * WAVEFORM_SPS)[part]

    device, lock = _device(device)
    received, symbols, inside_link, weights = {}, {}, {}, {}
    with lock:
        link = ForwardLink.build(channel, power, split.n_symbols, device)
        for frame, seed in enumerate(seeds):
            if not np.array_equal(link.launch(seed)[1], split.tx_symbols[frame]):
                raise ValueError(f"frame {frame}: the seed does not reproduce the stored symbols")

        def detect(fields: np.ndarray, receiver: str) -> np.ndarray:
            rows = [
                recovered_symbols(f, split.tx_symbols[i], link, receiver)
                for i, f in enumerate(fields)
            ]
            return np.stack(rows)[:, :, window].astype(np.complex128)

        reference = split.x_rx.astype(np.complex128)
        precise = {rx: detect(reference, rx) for rx in runner.RECEIVERS}
        linear = [
            models.fields_after(physics.linear_span, link, seed, [n_spans])[n_spans]
            for seed in seeds
        ]
        without_kerr = detect(np.stack(linear), "cdc")
        for method in methods:
            model, weights[method] = models.load_model(method, device)
            wanted = shown if method in chosen else [n_spans]
            frames = [models.fields_after(model, link, seed, wanted) for seed in seeds]
            received[method] = np.stack([f[n_spans] for f in frames])
            symbols[method] = {rx: detect(received[method], rx) for rx in runner.RECEIVERS}
            if method in chosen:
                inside_link[method] = {k: drawn(frames[0][k]) for k in shown}
            del model
            if torch.device(device).type == "cuda":
                torch.cuda.empty_cache()

    snr = {m: {rx: snr_db(s[rx], tx) or np.inf for rx in s} for m, s in symbols.items()}
    base = {rx: snr_db(s, tx) or np.inf for rx, s in precise.items()}
    delta = {m: {rx: snr[m][rx] - base[rx] for rx in base} for m in methods}
    name = f"{channel.name}-{power_tag(power)}"
    conditions = {
        "dataset_id": summary.WAVE,
        "split": "val",
        "power_dbm": power,
        "guard_symbols": guard,
        "methods": methods,
        "chosen": list(chosen),
        "weights_sha256": weights,
    }
    table = {m: {"snr_db": snr[m], "delta_snr_db": delta[m]} for m in methods}

    def target(kind: str) -> Path | None:
        return out / kind if out else None

    true = {k: drawn(reference[0] if k == n_spans else split.x[0, k]) for k in shown}
    rms = {k: float(np.sqrt(np.mean(np.abs(v) ** 2))) for k, v in true.items()}
    waves = figures.Waveforms(
        np.arange(part.stop - part.start) / WAVEFORM_SPS,
        {k: np.abs(v) / rms[k] for k, v in true.items()},
        {m: {k: np.abs(v) / rms[k] for k, v in inside_link[m].items()} for m in chosen},
        {m: {k: abs(v - true[k]) / rms[k] for k, v in inside_link[m].items()} for m in chosen},
    )
    waveform = _save(
        "forward-waveform",
        name,
        conditions,
        {
            "precise_snr_db": base,
            "first_shown_symbol": start,
            "shown_spans": shown,
            "models": table,
        },
        lambda: figures.waveform_figure(
            waves,
            {m: symbols[m]["cdc"] for m in chosen},
            {m: snr[m]["cdc"] for m in chosen},
            base["cdc"],
            channel.span_length / 1e3,
            channel.signal.modulation_order,
            power,
        ),
        {
            "time_symbols": waves.time_symbols,
            **{f"precise_span{k}": v for k, v in waves.reference.items()},
            **{f"{m}_span{k}": v for m, w in waves.model.items() for k, v in w.items()},
        },
        target("forward-waveform"),
    )

    def density(fields: np.ndarray) -> np.ndarray:
        rows = [signal.power_density(torch.as_tensor(f), link.sample_rate, BINS) for f in fields]
        return np.mean(rows, axis=0)

    bands = {}
    for method, fields in received.items():
        inside, outside = models.band_errors(fields, reference, link.sample_rate, half_band)
        bands[method] = figures.BandError(
            density(fields - reference), inside, outside, delta[method]["dbp"]
        )
    gap = [abs(b.delta_snr_db) for b in bands.values()]
    rank = {
        "total": float(spearmanr([b.inside + b.outside for b in bands.values()], gap).statistic),
        "inside": float(spearmanr([b.inside for b in bands.values()], gap).statistic),
    }
    centres, signal_density = signal.bin_centres(link, BINS), density(reference)
    spectrum = _save(
        "forward-spectrum",
        name,
        {**conditions, "bins": BINS},
        {
            "half_band_ghz": half_band / 1e9,
            "rank_correlation_with_dbp_snr_gap": rank,
            "models": {
                m: {**table[m], "error_inside": b.inside, "error_outside": b.outside}
                for m, b in bands.items()
            },
        },
        lambda: figures.spectrum_figure(
            centres, signal_density, bands, rank, chosen, half_band, power
        ),
        {
            "frequency_hz": centres,
            "precise": signal_density,
            **{m: b.density for m, b in bands.items()},
        },
        target("forward-spectrum"),
    )

    agreement = {
        m: models.agreement(s["cdc"], precise["cdc"], without_kerr) for m, s in symbols.items()
    }
    distortion = _save(
        "forward-distortion",
        name,
        conditions,
        {
            "precise_snr_db": base,
            "kerr_distortion_energy": float(np.mean(np.abs(precise["cdc"] - without_kerr) ** 2)),
            "models": {
                m: {**table[m], "correlation": a.correlation, "missed": a.missed}
                for m, a in agreement.items()
            },
        },
        lambda: figures.distortion_figure(
            precise["cdc"] - without_kerr,
            {m: symbols[m]["cdc"] - without_kerr for m in chosen},
            agreement,
            {m: d["cdc"] for m, d in delta.items()},
            power,
        ),
        out=target("forward-distortion"),
    )
    return [waveform, spectrum, distortion]
