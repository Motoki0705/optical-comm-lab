"""Digital back-propagation (DBP) baselines.

``rx_predsp`` (after the last EDFA, sqrt(W)) is optionally upsampled, propagated
backwards span by span (undo the EDFA gain, then the inverse Manakov split-step
with Kerr phase scaled by ``xi``), any transmitter CD pre-compensation is undone,
and the field is resampled to ``sps_store`` and passed to the same
``dsp.chain.recover_symbols`` as the DSP-only path. For an OFDM channel
(``simulation.ofdm``) the same back-propagation runs on the OFDM frame (one DAC
sample plays the role of a symbol, ``sps`` = samples per DAC sample) and the
result goes through ``simulation.ofdm.receiver.ofdm_recover``, the OFDM chain
after CDC; ``dbp_equalize`` then returns ``symbols [2, S, K]``.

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
from typing import Any, overload

import numpy as np

from optical_comm.dsp.chain import DspOutput, recover_symbols
from optical_comm.dsp.dispersion import propagate_dispersion
from optical_comm.dsp.filtering import resample
from optical_comm.simulation.config import ChannelConfig, Precision
from optical_comm.simulation.fiber.ssfm import FiberSpan, ManakovPropagator, equal_phase_steps
from optical_comm.simulation.ofdm.config import OfdmChannelConfig
from optical_comm.simulation.ofdm.receiver import OfdmDspOutput, ofdm_recover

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
    rx_predsp: np.ndarray,
    channel: ChannelConfig | OfdmChannelConfig,
    config: DbpConfig,
    device: str = "cuda",
) -> np.ndarray:
    """Back-propagated field ``complex128 [2, N * sps_store]`` (input to ``recover_symbols``).

    ``N`` counts symbols, or DAC samples of an OFDM frame.
    """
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


@overload
def dbp_equalize(
    rx_predsp: np.ndarray,
    tx_symbols: np.ndarray,
    channel: ChannelConfig,
    config: DbpConfig,
    device: str = "cuda",
) -> DspOutput: ...


@overload
def dbp_equalize(
    rx_predsp: np.ndarray,
    tx_symbols: np.ndarray,
    channel: OfdmChannelConfig,
    config: DbpConfig,
    device: str = "cuda",
) -> OfdmDspOutput: ...


def dbp_equalize(
    rx_predsp: np.ndarray,
    tx_symbols: np.ndarray,
    channel: ChannelConfig | OfdmChannelConfig,
    config: DbpConfig,
    device: str = "cuda",
) -> DspOutput | OfdmDspOutput:
    """DBP followed by the downstream DSP of the channel's receiver.

    Single carrier: the common DSP after CDC (matched filter ... normalization),
    ``symbols [2, N]``. OFDM: ``ofdm_recover`` (decimation ... pilot phase),
    ``symbols [2, S, K]``; it uses only known training and pilot symbols, so
    ``tx_symbols`` (``[2, S, K]``) is only checked for its shape.
    """
    field = backpropagate(rx_predsp, channel, config, device)
    if isinstance(channel, OfdmChannelConfig):
        out = ofdm_recover(field, channel)
        if np.shape(tx_symbols) != out.symbols.shape:
            shape = np.shape(tx_symbols)
            raise ValueError(f"tx_symbols {shape} != OFDM output {out.symbols.shape}")
        return out
    return recover_symbols(field, tx_symbols, channel)


def frame_pairs(
    rx_predsp: np.ndarray,
    tx_rows: np.ndarray,
    row_frame: np.ndarray,
    channel: ChannelConfig | OfdmChannelConfig,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """``(rx_predsp[f], tx of frame f)`` from dataset rows, for DBP and its selection.

    ``rx_predsp`` is ``[F, 2, M]`` and ``tx_rows`` ``[R, 2, N]`` with ``row_frame [R]``.
    A single-carrier frame is exactly one row (``tx [2, N]``); an OFDM frame is its
    rows in order, returned as ``tx [2, S, K]``.
    """
    ofdm = isinstance(channel, OfdmChannelConfig)
    pairs = []
    for f, rows in enumerate(_rows_by_frame(row_frame, rx_predsp.shape[0])):
        if not ofdm and rows.size != 1:
            raise ValueError("single-carrier DBP needs one row per frame")
        tx = tx_rows[rows]
        pairs.append((rx_predsp[f], np.moveaxis(tx, 0, 1) if ofdm else tx[0]))
    return pairs


def dbp_rows(
    rx_predsp: np.ndarray,
    tx_rows: np.ndarray,
    row_frame: np.ndarray,
    channel: ChannelConfig | OfdmChannelConfig,
    config: DbpConfig,
    device: str = "cuda",
) -> np.ndarray:
    """DBP output in the dataset row layout ``complex128 [R, 2, N]`` (OFDM: N = K).

    Each frame ``f`` is back-propagated once from ``rx_predsp[f]``; single-carrier
    frames fill their row, OFDM frames their ``S`` rows in order.
    """
    out = np.empty(tx_rows.shape, dtype=np.complex128)
    rows_of = _rows_by_frame(row_frame, rx_predsp.shape[0])
    pairs = frame_pairs(rx_predsp, tx_rows, row_frame, channel)
    for (field, tx), rows in zip(pairs, rows_of, strict=True):
        symbols = dbp_equalize(field, tx, channel, config, device).symbols
        out[rows] = symbols[None] if symbols.ndim == 2 else np.moveaxis(symbols, 1, 0)
    return out


def _rows_by_frame(row_frame: np.ndarray, n_frames: int) -> list[np.ndarray]:
    row_frame = np.asarray(row_frame)
    if not np.all(np.diff(row_frame) >= 0) or set(row_frame.tolist()) != set(range(n_frames)):
        raise ValueError("row_frame must list frames 0..F-1 in order, one block of rows each")
    return [np.flatnonzero(row_frame == f) for f in range(n_frames)]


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
    channel: ChannelConfig | OfdmChannelConfig,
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
    never enters the selection. ``mask`` (bool ``[N]``, or ``[S, K]`` for OFDM
    frames with ``tx_symbols [2, S, K]``) restricts the MSE to the evaluation
    positions.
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
