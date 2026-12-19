"""Physics-free synthetic channel for qualifying the data/training/evaluation pipeline.

It has the call signature of ``optical_comm.simulation.pipeline.simulate_frame``
and a known distortion, so tests can check that the pipeline learns what it
should without running the fiber simulation::

    rx = ISI(tx * exp(j * kappa * P_mW * |tx|^2)) + cross_pol * (other pol) + AWGN

It is **not** a model of fiber propagation and is never used for research results.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from optical_comm.data.dataset import DatasetHandle
from optical_comm.data.generation import DatasetConfig, generate_dataset
from optical_comm.data.storage import config_digest
from optical_comm.simulation.transmitter.modulation import bits_per_symbol, bits_to_symbols


@dataclass(frozen=True)
class SyntheticChannel:
    """Parameters of the synthetic distortion (all enter ``config_hash``)."""

    order: int = 16
    kappa_rad_per_mw: float = 0.3
    isi_taps: tuple[float, ...] = (0.0, 1.0, 0.0)
    cross_pol: float = 0.0
    snr_db: float = 30.0
    predsp_sps: int = 2

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "synthetic", **asdict(self), "isi_taps": list(self.isi_taps)}

    def config_hash(self) -> str:
        return config_digest(self.to_dict(), length=64)


@dataclass(frozen=True)
class SyntheticFrame:
    tx_bits: np.ndarray
    tx_symbols: np.ndarray
    rx_predsp: np.ndarray
    rx_dsp: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)


def simulate_synthetic_frame(
    channel: SyntheticChannel,
    launch_power_dbm: float,
    n_symbols: int,
    seed: np.random.SeedSequence,
    device: str = "cpu",
) -> SyntheticFrame:
    """One synthetic frame; bits and noise come from independent children of ``seed``."""
    bit_seed, noise_seed = seed.spawn(2)
    bits = np.random.default_rng(bit_seed).integers(
        0, 2, size=(2, n_symbols, bits_per_symbol(channel.order)), dtype=np.uint8
    )
    tx = bits_to_symbols(bits, channel.order)
    phase = channel.kappa_rad_per_mw * 10 ** (launch_power_dbm / 10) * np.abs(tx) ** 2
    distorted = tx * np.exp(1j * phase)
    taps = np.asarray(channel.isi_taps, dtype=np.float64)
    distorted = np.stack([np.convolve(d, taps, mode="same") for d in distorted])
    mixed = distorted + channel.cross_pol * distorted[::-1]
    noise_var = float(np.mean(np.abs(mixed) ** 2)) / 10 ** (channel.snr_db / 10)
    rng = np.random.default_rng(noise_seed)
    noise = np.sqrt(noise_var / 2) * (
        rng.standard_normal(mixed.shape) + 1j * rng.standard_normal(mixed.shape)
    )
    rx = (mixed + noise).astype(np.complex64)
    return SyntheticFrame(
        tx_bits=bits,
        tx_symbols=tx,
        rx_predsp=np.repeat(rx, channel.predsp_sps, axis=1),
        rx_dsp=rx,
        meta={"channel": "synthetic", "noise_variance": noise_var, "device": device},
    )


def generate_synthetic_dataset(
    root: Path | str,
    channel: SyntheticChannel | None = None,
    *,
    name: str = "synthetic",
    launch_powers_dbm: Sequence[float] = (0.0,),
    frames: Mapping[str, int] | None = None,
    symbols_per_frame: int = 2048,
    guard_symbols: int = 64,
    root_seed: int = 0,
    store_rx_predsp: Sequence[str] = ("val", "test"),
) -> DatasetHandle:
    """Generate a small fixed dataset with the synthetic channel (pipeline checks only)."""
    synthetic = channel or SyntheticChannel()
    cfg = DatasetConfig(
        name=name,
        channel="synthetic",
        launch_powers_dbm=tuple(launch_powers_dbm),
        frames=dict(frames or {"train": 2, "val": 1, "test": 1}),
        symbols_per_frame=symbols_per_frame,
        guard_symbols=guard_symbols,
        root_seed=root_seed,
        store_rx_predsp=tuple(store_rx_predsp),
    )
    return generate_dataset(
        cfg,
        root=root,
        device="cpu",
        simulator=simulate_synthetic_frame,
        channel_loader=lambda _name: synthetic,
        log=lambda _message: None,
    )
