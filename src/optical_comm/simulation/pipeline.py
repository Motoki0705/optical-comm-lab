"""One frame through the common testbed.

Transmitter (Gray M-QAM, RRC, optional WDM and CD pre-compensation) ->
``n_spans`` x (Manakov SSFM span -> EDFA with ASE) -> ideal coherent front-end
(``rx_predsp`` at ``sps_store``) -> common DSP (``rx_dsp``).

Random numbers come only from NumPy generators seeded by fixed children of the
frame's ``SeedSequence`` (``spawn_key + stream``):

* ``(0, p)``: transmitted bits of polarization ``p``;
* ``(1, i, p)``: ASE of amplifier ``i`` (0-based) and polarization ``p``;
* ``(2, c, p)``: bits of WDM channel slot ``c`` (centre slot unused).

The layout is independent of the number of spans, symbols or channels, and the
children are derived without mutating the given ``SeedSequence``.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from optical_comm.dsp.chain import common_dsp, residual_dispersion_length
from optical_comm.dsp.dispersion import compensate_dispersion
from optical_comm.simulation.amplifier.edfa import ase_noise, ase_psd_per_polarization, ase_snr_db
from optical_comm.simulation.config import ChannelConfig
from optical_comm.simulation.fiber.ssfm import FiberSpan, ManakovPropagator, nonlinear_phase_steps
from optical_comm.simulation.receiver.coherent import coherent_frontend, frontend_cutoff_hz
from optical_comm.simulation.transmitter.modulation import bits_to_symbols
from optical_comm.simulation.transmitter.pulse_shaping import shape_symbols

SIMULATOR_VERSION = "1.0.0"
STREAM_TX_BITS = 0
STREAM_ASE = 1
STREAM_WDM_BITS = 2
LAUNCH_POWER_DEFINITION = "mean optical power summed over both polarizations, per WDM channel"
STEP_POWER_MEASURE = (
    "nominal mean launch power summed over polarizations and channels, "
    "attenuated as exp(-alpha z) within each span"
)


@dataclass
class FrameResult:
    """Output of :func:`simulate_frame` (shapes in ``docs/architecture/README.md``)."""

    tx_bits: np.ndarray  # uint8 [2, N, b]
    tx_symbols: np.ndarray  # complex128 [2, N], unit mean energy per polarization
    rx_predsp: np.ndarray  # complex64 [2, N * sps_store], sqrt(W), after the last EDFA, before CDC
    rx_dsp: np.ndarray  # complex64 [2, N], common DSP output aligned to tx_symbols
    meta: dict[str, Any] = field(default_factory=dict)


def stream_seed(seed: np.random.SeedSequence, *keys: int) -> np.random.SeedSequence:
    """Child ``SeedSequence`` with ``spawn_key = seed.spawn_key + keys`` (no mutation)."""
    return np.random.SeedSequence(
        seed.entropy, spawn_key=(*seed.spawn_key, *keys), pool_size=seed.pool_size
    )


def _generator(seed: np.random.SeedSequence, *keys: int) -> np.random.Generator:
    return np.random.default_rng(stream_seed(seed, *keys))


def _draw_symbols(
    seed: np.random.SeedSequence, stream: tuple[int, ...], n_symbols: int, order: int
) -> tuple[np.ndarray, np.ndarray]:
    bits_per_symbol = order.bit_length() - 1
    bits = np.stack(
        [
            _generator(seed, *stream, pol).integers(
                0, 2, (n_symbols, bits_per_symbol), dtype=np.uint8
            )
            for pol in range(2)
        ]
    )
    return bits, bits_to_symbols(bits, order)


def _seed_meta(seed: np.random.SeedSequence) -> dict[str, Any]:
    entropy = seed.entropy
    return {
        "entropy": [str(e) for e in entropy]
        if isinstance(entropy, (list, tuple))
        else str(entropy),
        "spawn_key": [int(k) for k in seed.spawn_key],
        "pool_size": int(seed.pool_size),
        "streams": {
            "tx_bits": "spawn_key + (0, pol)",
            "ase": "spawn_key + (1, amplifier, pol)",
            "wdm_bits": "spawn_key + (2, channel_slot, pol)",
        },
    }


def transmit(
    channel: ChannelConfig, launch_power_dbm: float, n_symbols: int, seed: np.random.SeedSequence
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bits, symbols of the channel of interest and the launched field ``[2, N * sps_sim]``."""
    signal = channel.signal
    order, sps = signal.modulation_order, signal.sps_sim
    power_w = 1e-3 * 10.0 ** (launch_power_dbm / 10.0)
    amplitude = math.sqrt(power_w / 2.0)  # per polarization
    precomp = signal.precompensation_fraction * channel.link_length
    sample_rate = sps * channel.symbol_rate

    def waveform(symbols: np.ndarray) -> np.ndarray:
        shaped = amplitude * shape_symbols(symbols, sps, signal.rolloff, signal.rrc_span_symbols)
        if precomp:
            shaped = compensate_dispersion(
                shaped, sample_rate, precomp, channel.beta2, channel.beta3
            )
        return shaped

    bits, symbols = _draw_symbols(seed, (STREAM_TX_BITS,), n_symbols, order)
    field_tx = waveform(symbols)
    half = (signal.n_channels - 1) // 2
    n_samples = n_symbols * sps
    for slot in range(signal.n_channels):
        offset = slot - half
        if offset == 0:
            continue
        shift = offset * signal.channel_spacing_ghz * 1e9 * n_symbols / channel.symbol_rate
        if not math.isclose(shift, round(shift), abs_tol=1e-9):
            raise ValueError("WDM spacing must be an integer number of frequency bins of the frame")
        _, neighbour = _draw_symbols(seed, (STREAM_WDM_BITS, slot), n_symbols, order)
        carrier = np.exp(2j * np.pi * round(shift) * np.arange(n_samples) / n_samples)
        field_tx = field_tx + waveform(neighbour) * carrier
    return bits, symbols, field_tx


def simulate_frame(
    channel: ChannelConfig,
    launch_power_dbm: float,
    n_symbols: int,
    seed: np.random.SeedSequence,
    device: str = "cuda",
) -> FrameResult:
    """Simulate one independent frame; deterministic given ``seed`` and the device type."""
    if not math.isfinite(launch_power_dbm):
        raise ValueError("launch_power_dbm must be finite")
    if n_symbols < 16:
        raise ValueError("n_symbols must be >= 16")
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available; pass device='cpu'")
    signal, fiber, amp = channel.signal, channel.fiber, channel.amplifier
    sample_rate = signal.sps_sim * channel.symbol_rate
    n_samples = n_symbols * signal.sps_sim
    timings: dict[str, float] = {}

    start = time.perf_counter()
    bits, symbols, field_tx = transmit(channel, launch_power_dbm, n_symbols, seed)
    timings["transmitter"] = time.perf_counter() - start

    span = FiberSpan.from_channel(channel)
    total_power_w = signal.n_channels * 1e-3 * 10.0 ** (launch_power_dbm / 10.0)
    steps = nonlinear_phase_steps(
        span,
        total_power_w,
        math.radians(channel.ssfm.max_nonlinear_phase_deg),
        None if channel.ssfm.max_step_km is None else channel.ssfm.max_step_km * 1e3,
    )
    gain = channel.span_gain
    psd = ase_psd_per_polarization(amp.noise_figure_db, gain, channel.carrier_frequency)

    start = time.perf_counter()
    propagator = ManakovPropagator(n_samples, sample_rate, span, device, channel.ssfm.precision)
    field_t = propagator.to_tensor(field_tx)
    ase_time = 0.0
    for amplifier in range(fiber.n_spans):
        field_t = propagator.forward(field_t, steps) * math.sqrt(gain)
        if amp.ase:
            tic = time.perf_counter()
            generators = [_generator(seed, STREAM_ASE, amplifier, pol) for pol in range(2)]
            noise = ase_noise(n_samples, sample_rate, psd, generators)
            field_t = field_t + propagator.to_tensor(noise)
            ase_time += time.perf_counter() - tic
    field_rx = field_t.cpu().numpy().astype(np.complex128)  # .cpu() synchronises the device
    timings["fiber_and_amplifiers"] = time.perf_counter() - start
    timings["ase_generation"] = ase_time

    start = time.perf_counter()
    cutoff = frontend_cutoff_hz(
        channel.symbol_rate, signal.sps_store, signal.n_channels, signal.channel_spacing_ghz * 1e9
    )
    rx_predsp = coherent_frontend(
        field_rx, sample_rate, channel.symbol_rate, signal.sps_store, cutoff
    ).astype(np.complex64)
    timings["receiver_frontend"] = time.perf_counter() - start

    start = time.perf_counter()
    dsp = common_dsp(rx_predsp, symbols, channel)
    timings["common_dsp"] = time.perf_counter() - start

    meta: dict[str, Any] = {
        "simulator_version": SIMULATOR_VERSION,
        "config_name": channel.name,
        "config_hash": channel.config_hash(),
        "channel": channel.to_dict(),
        "launch_power_dbm": float(launch_power_dbm),
        "launch_power_definition": LAUNCH_POWER_DEFINITION,
        "launch_power_w_per_channel": total_power_w / signal.n_channels,
        "n_symbols": int(n_symbols),
        "modulation_order": signal.modulation_order,
        "bits_per_symbol": signal.bits_per_symbol,
        "sps_sim": signal.sps_sim,
        "sps_store": signal.sps_store,
        "sample_rate_sim_hz": sample_rate,
        "sample_rate_store_hz": signal.sps_store * channel.symbol_rate,
        "seed": _seed_meta(seed),
        "ssfm": {
            "scheme": "symmetric split-step, Manakov (8/9) gamma, periodic boundary",
            "precision": channel.ssfm.precision,
            "max_nonlinear_phase_deg": channel.ssfm.max_nonlinear_phase_deg,
            "max_step_km": channel.ssfm.max_step_km,
            "step_power_measure": STEP_POWER_MEASURE,
            "steps_per_span": int(steps.size),
            "total_steps": int(steps.size * fiber.n_spans),
            "min_step_m": float(steps.min()),
            "max_step_m": float(steps.max()),
        },
        "amplifier": {
            "gain_db": 10.0 * math.log10(gain),
            "noise_figure_db": amp.noise_figure_db,
            "ase": amp.ase,
            "ase_psd_w_per_hz_per_pol": psd,
            "snr_ase_theory_db": ase_snr_db(
                total_power_w / signal.n_channels, psd, fiber.n_spans, channel.symbol_rate
            )
            if amp.ase
            else None,
        },
        "link": {
            "length_km": channel.link_length / 1e3,
            "accumulated_dispersion_ps_per_nm": channel.link_dispersion_ps_per_nm,
            "beta2_s2_per_m": channel.beta2,
            "cd_memory_symbols": channel.cd_memory_symbols(),
            "cd_memory_symbols_rs_bandwidth": channel.cd_memory_symbols(channel.symbol_rate),
        },
        "receiver": {
            "detection": "ideal coherent (no LO noise, no frequency offset)",
            "frontend_cutoff_hz": cutoff,
            "cdc_length_m": residual_dispersion_length(channel),
            "precompensation_length_m": signal.precompensation_fraction * channel.link_length,
        },
        "wdm": {
            "n_channels": signal.n_channels,
            "channel_spacing_ghz": signal.channel_spacing_ghz,
            "channel_of_interest": "centre",
        },
        "dsp": dsp.to_meta(),
        "device": str(propagator.device),
        "device_name": torch.cuda.get_device_name(propagator.device)
        if propagator.device.type == "cuda"
        else "cpu",
        "runtime_s": timings,
        "versions": {"numpy": np.__version__, "torch": torch.__version__},
    }
    return FrameResult(
        tx_bits=bits,
        tx_symbols=symbols,
        rx_predsp=rx_predsp,
        rx_dsp=dsp.symbols.astype(np.complex64),
        meta=meta,
    )
