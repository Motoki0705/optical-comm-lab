"""One PDM CO-OFDM frame through the common fibre link.

OFDM transmitter (``ofdm.transmitter``) -> the same ``n_spans`` x (Manakov SSFM span
-> EDFA with ASE) as the single-carrier pipeline (``pipeline.propagate_link``) ->
ideal coherent front-end (``rx_predsp`` at ``oversampling_store`` samples per DAC
sample) -> OFDM receiver DSP (``rx_dsp``, ``ofdm.receiver``).

``n_symbols`` is the number of data symbols per polarization, ``S * K`` with
``K = n_data`` data subcarriers; ``tx_bits``, ``tx_symbols`` and ``rx_dsp`` are
``[2, S, K(, b)]`` so that the dataset stores one row per OFDM symbol. Random
streams are those of the single-carrier pipeline: ``(0, p)`` data bits, ``(1, i, p)``
ASE, ``(2, c, p)`` WDM neighbour bits.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import torch

from optical_comm.simulation.ofdm.config import OfdmChannelConfig
from optical_comm.simulation.ofdm.receiver import ofdm_dsp, predicted_awgn_snr_db
from optical_comm.simulation.ofdm.transmitter import (
    KNOWN_SEQUENCE_ENTROPY,
    data_symbols_per_frame,
    frame_samples,
    subcarrier_plan,
    transmit_ofdm,
)
from optical_comm.simulation.pipeline import (
    LAUNCH_POWER_DEFINITION,
    FrameResult,
    _seed_meta,
    amplifier_meta,
    check_request,
    device_meta,
    propagate_link,
    ssfm_meta,
)
from optical_comm.simulation.receiver.coherent import coherent_frontend, frontend_cutoff_hz

OFDM_SIMULATOR_VERSION = "1.0.0"
OFDM_POWER_DEFINITION = (
    f"{LAUNCH_POWER_DEFINITION}; expected mean over the whole OFDM frame "
    "(training symbols, pilots and cyclic prefixes included)"
)


def simulate_ofdm_frame(
    channel: OfdmChannelConfig,
    launch_power_dbm: float,
    n_symbols: int,
    seed: np.random.SeedSequence,
    device: str = "cuda",
) -> FrameResult:
    """Simulate one independent OFDM frame; deterministic given ``seed`` and the device type."""
    check_request(launch_power_dbm, device)
    if not isinstance(channel, OfdmChannelConfig):
        raise TypeError("simulate_ofdm_frame needs an OfdmChannelConfig")
    cfg, fiber = channel.ofdm, channel.fiber
    n_data_symbols = data_symbols_per_frame(cfg, n_symbols)
    n_frame = frame_samples(cfg, n_data_symbols)
    sample_rate = cfg.oversampling_sim * channel.symbol_rate
    timings: dict[str, float] = {}

    start = time.perf_counter()
    bits, symbols, field_tx = transmit_ofdm(channel, launch_power_dbm, n_symbols, seed)
    timings["transmitter"] = time.perf_counter() - start

    start = time.perf_counter()
    link = propagate_link(channel, field_tx, launch_power_dbm, seed, device)
    timings["fiber_and_amplifiers"] = time.perf_counter() - start
    timings["ase_generation"] = link.ase_time_s

    start = time.perf_counter()
    cutoff = frontend_cutoff_hz(
        channel.symbol_rate, cfg.oversampling_store, cfg.n_channels, cfg.channel_spacing_ghz * 1e9
    )
    rx_predsp = coherent_frontend(
        link.field, sample_rate, channel.symbol_rate, cfg.oversampling_store, cutoff
    ).astype(np.complex64)
    timings["receiver_frontend"] = time.perf_counter() - start

    start = time.perf_counter()
    dsp = ofdm_dsp(rx_predsp, channel)
    timings["ofdm_dsp"] = time.perf_counter() - start

    plan = subcarrier_plan(cfg)
    amplifier = amplifier_meta(link, channel, cfg.occupied_bandwidth_hz)
    theory = amplifier["snr_ase_theory_db"]
    amplifier["snr_ase_noise_bandwidth_hz"] = cfg.occupied_bandwidth_hz
    amplifier["snr_awgn_after_dsp_predicted_db"] = (
        None if theory is None else predicted_awgn_snr_db(theory, cfg)
    )
    meta: dict[str, Any] = {
        "simulator_version": OFDM_SIMULATOR_VERSION,
        "waveform": "pdm_co_ofdm",
        "config_name": channel.name,
        "config_hash": channel.config_hash(),
        "channel": channel.to_dict(),
        "launch_power_dbm": float(launch_power_dbm),
        "launch_power_definition": OFDM_POWER_DEFINITION,
        "launch_power_w_per_channel": link.total_power_w / cfg.n_channels,
        "n_symbols": int(n_symbols),
        "ofdm_symbols": n_data_symbols,
        "data_subcarriers": cfg.n_data,
        "training_symbols": cfg.training_symbols,
        "frame_samples": n_frame,
        "frame_duration_s": n_frame / channel.symbol_rate,
        "modulation_order": cfg.modulation_order,
        "bits_per_symbol": cfg.bits_per_symbol,
        "plan": {
            "fft_size": cfg.fft_size,
            "cyclic_prefix": cfg.cyclic_prefix,
            "used_subcarriers": [int(plan.used[0]), int(plan.used[-1])],
            "pilot_subcarriers": [int(k) for k in plan.pilots],
            "data_subcarrier_order": "ascending frequency, pilot subcarriers skipped",
            "subcarrier_spacing_hz": cfg.subcarrier_spacing_hz,
            "occupied_bandwidth_hz": cfg.occupied_bandwidth_hz,
            "known_sequence_seed": f"SeedSequence({KNOWN_SEQUENCE_ENTROPY}, spawn_key=(0|1,))",
        },
        "sample_rate_hz": channel.symbol_rate,
        "oversampling_sim": cfg.oversampling_sim,
        "oversampling_store": cfg.oversampling_store,
        "sample_rate_sim_hz": sample_rate,
        "sample_rate_store_hz": cfg.oversampling_store * channel.symbol_rate,
        "seed": _seed_meta(seed),
        "ssfm": ssfm_meta(channel, link.steps),
        "amplifier": amplifier,
        "link": {
            "length_km": channel.link_length / 1e3,
            "accumulated_dispersion_ps_per_nm": channel.link_dispersion_ps_per_nm,
            "beta2_s2_per_m": channel.beta2,
            "gamma_per_w_km": fiber.gamma_per_w_km,
            "cd_memory_samples": channel.cd_memory_samples(),
            "cd_memory_ofdm_symbols": channel.cd_memory_samples() / cfg.symbol_samples,
        },
        "receiver": {
            "detection": "ideal coherent (no LO noise, no frequency offset)",
            "frontend_cutoff_hz": cutoff,
            "cdc_length_m": channel.link_length,
            "chain": "CDC -> decimate to DAC rate -> training timing -> CP removal, FFT -> "
            "2x2 training estimate (pair and subcarrier averaging), ZF -> pilot common phase",
        },
        "wdm": {
            "n_channels": cfg.n_channels,
            "channel_spacing_ghz": cfg.channel_spacing_ghz,
            "channel_of_interest": "centre",
            "frame_bins_per_spacing": cfg.channel_spacing_ghz * 1e9 * n_frame / channel.symbol_rate,
        },
        "dsp": dsp.to_meta(),
        **device_meta(link.device),
        "runtime_s": timings,
        "versions": {"numpy": np.__version__, "torch": torch.__version__},
    }
    if not math.isfinite(float(np.abs(dsp.symbols).max())):
        raise FloatingPointError("OFDM receiver produced non-finite symbols")
    return FrameResult(
        tx_bits=bits,
        tx_symbols=symbols,
        rx_predsp=rx_predsp,
        rx_dsp=dsp.symbols.astype(np.complex64),
        meta=meta,
    )
