"""Digital back-propagation (DBP) baselines.

``rx_predsp`` (after the last EDFA, sqrt(W)) is optionally upsampled, propagated
backwards span by span (undo the EDFA gain, then the inverse Manakov split-step
with Kerr phase scaled by ``xi``), any transmitter CD pre-compensation is undone,
and the field is resampled to ``sps_store`` and passed to the same
``dsp.chain.recover_symbols`` as the DSP-only path.

* Multi-step DBP: ``steps_per_span`` steps of equal nonlinear phase, ``xi = 1``.
* Filtered DBP (after Du & Lowery, Opt. Express 18, 17075 (2010)): one step per
  span whose nonlinear phase uses the intensity low-pass filtered by a Gaussian
  filter of -3 dB (power) bandwidth ``intensity_bandwidth_ghz``.

In every step the nonlinear operator sits at the step's power-weighted centroid
(about 0.25 of an 80 km span for one step per span). ``xi`` and the filter
bandwidth are chosen with :func:`select_dbp_parameters` on validation frames only.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from optical_comm.dsp.chain import DspOutput, recover_symbols
from optical_comm.dsp.dispersion import propagate_dispersion
from optical_comm.dsp.filtering import resample
from optical_comm.simulation.config import ChannelConfig, Precision
from optical_comm.simulation.fiber.ssfm import FiberSpan, ManakovPropagator, equal_phase_steps

SELECTION_SPLITS = ("train", "val", "validation")


@dataclass(frozen=True)
class DbpConfig:
    """Back-propagation settings."""

    steps_per_span: int
    xi: float = 1.0
    intensity_bandwidth_ghz: float | None = None  # None: unfiltered intensity
    sps: int | None = None  # processing samples per symbol; None: channel sps_store
    precision: Precision = "complex128"

    def __post_init__(self) -> None:
        if self.steps_per_span < 1:
            raise ValueError("steps_per_span must be >= 1")
        if self.intensity_bandwidth_ghz is not None and self.intensity_bandwidth_ghz <= 0:
            raise ValueError("intensity_bandwidth_ghz must be positive or None")
        if self.sps is not None and self.sps < 2:
            raise ValueError("sps must be >= 2 or None")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def backpropagate(
    rx_predsp: np.ndarray, channel: ChannelConfig, config: DbpConfig, device: str = "cuda"
) -> np.ndarray:
    """Back-propagated field ``complex128 [2, N * sps_store]`` (input to ``recover_symbols``)."""
    signal = channel.signal
    n_symbols, remainder = divmod(rx_predsp.shape[-1], signal.sps_store)
    if rx_predsp.ndim != 2 or rx_predsp.shape[0] != 2 or remainder:
        raise ValueError("rx_predsp must be [2, N * sps_store]")
    sps = signal.sps_store if config.sps is None else config.sps
    if sps < signal.sps_store:
        raise ValueError("DbpConfig.sps must be >= the stored sps_store")
    sample_rate = sps * channel.symbol_rate
    field = resample(np.asarray(rx_predsp, dtype=np.complex128), n_symbols * sps)

    span = FiberSpan.from_channel(channel)
    steps = equal_phase_steps(span, config.steps_per_span)
    propagator = ManakovPropagator(field.shape[-1], sample_rate, span, device, config.precision)
    intensity_filter = (
        None
        if config.intensity_bandwidth_ghz is None
        else propagator.gaussian_intensity_filter(config.intensity_bandwidth_ghz * 1e9)
    )
    field_t = propagator.to_tensor(field)
    amplitude_gain = math.sqrt(channel.span_gain)
    for _ in range(channel.fiber.n_spans):
        field_t = propagator.backward(field_t / amplitude_gain, steps, config.xi, intensity_filter)
    field = field_t.cpu().numpy().astype(np.complex128)
    precomp = signal.precompensation_fraction * channel.link_length
    if precomp:
        field = propagate_dispersion(field, sample_rate, precomp, channel.beta2, channel.beta3)
    return resample(field, n_symbols * signal.sps_store)


def dbp_equalize(
    rx_predsp: np.ndarray,
    tx_symbols: np.ndarray,
    channel: ChannelConfig,
    config: DbpConfig,
    device: str = "cuda",
) -> DspOutput:
    """DBP followed by the common downstream DSP (matched filter ... normalization)."""
    return recover_symbols(backpropagate(rx_predsp, channel, config, device), tx_symbols, channel)


@dataclass(frozen=True)
class DbpSelection:
    """Grid search result: every candidate's MSE and the minimum-MSE configuration."""

    best: DbpConfig
    best_mse: float
    grid: list[dict[str, Any]]
    split: str
    n_frames: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "best": self.best.to_dict(),
            "best_mse": self.best_mse,
            "criterion": "minimum mean |y - x|^2 over frames, polarizations and masked positions",
            "split": self.split,
            "n_frames": self.n_frames,
            "grid": self.grid,
        }


def select_dbp_parameters(
    frames: Sequence[tuple[np.ndarray, np.ndarray]],
    channel: ChannelConfig,
    base: DbpConfig,
    xi_grid: Sequence[float],
    bandwidth_grid: Sequence[float | None] = (None,),
    split: str = "val",
    mask: np.ndarray | None = None,
    device: str = "cuda",
) -> DbpSelection:
    """Choose ``xi`` (and the intensity-filter bandwidth) by minimum MSE on validation frames.

    ``frames`` are ``(rx_predsp, tx_symbols)`` pairs of a training or validation
    split; ``split='test'`` (or any other name) is refused so that held-out data
    never enters the selection. ``mask`` (bool ``[N]``) restricts the MSE to the
    evaluation positions.
    """
    if split not in SELECTION_SPLITS:
        raise ValueError(
            f"DBP parameters may only be selected on {SELECTION_SPLITS}, got {split!r}"
        )
    if len(frames) == 0 or len(xi_grid) == 0 or len(bandwidth_grid) == 0:
        raise ValueError("frames, xi_grid and bandwidth_grid must be non-empty")
    grid: list[dict[str, Any]] = []
    best: tuple[float, DbpConfig] | None = None
    for bandwidth in bandwidth_grid:
        for xi in xi_grid:
            candidate = replace(base, xi=float(xi), intensity_bandwidth_ghz=bandwidth)
            errors = []
            for rx_predsp, tx_symbols in frames:
                tx = np.asarray(tx_symbols, dtype=np.complex128)
                out = dbp_equalize(rx_predsp, tx, channel, candidate, device).symbols
                diff = np.abs(out - tx) ** 2
                errors.append(np.mean(diff if mask is None else diff[:, mask]))
            mse = float(np.mean(errors))
            grid.append({"xi": float(xi), "intensity_bandwidth_ghz": bandwidth, "mse": mse})
            if best is None or mse < best[0]:
                best = (mse, candidate)
    assert best is not None
    return DbpSelection(
        best=best[1], best_mse=best[0], grid=grid, split=split, n_frames=len(frames)
    )
