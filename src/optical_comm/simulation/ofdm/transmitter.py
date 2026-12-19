"""PDM CO-OFDM transmitter: subcarrier plan, known sequences, modulation and WDM.

Per polarization and OFDM symbol, the ``fft_size`` subcarriers (signed indices
``-fft_size/2 ... fft_size/2 - 1``, spacing ``sample_rate / fft_size``) are:

* ``guard_subcarriers_low`` / ``guard_subcarriers_high`` zero subcarriers at the
  negative / positive band edges (oversampling guard band), no DC null;
* ``pilot_subcarriers`` pilots evenly spread over the used subcarriers
  (position ``floor((j + 1/2) n_used / n_pilots)`` within the used band);
* the remaining ``K = n_data`` data subcarriers, ordered by ascending frequency.
  Position ``k`` of a dataset row is the ``k``-th data subcarrier (pilots skipped).

A frame is ``training_symbols`` training OFDM symbols followed by ``S`` data
symbols, each preceded by a ``cyclic_prefix``-sample copy of its tail. Training
pair ``i`` sends ``(T_x, T_y)`` and then ``(T_x, -T_y)`` on all used subcarriers,
so both polarizations carry power in every symbol and the two columns of the 2x2
channel separate as ``(R_a + R_b) / 2 T_x`` and ``(R_a - R_b) / 2 T_y``.

Training and pilot symbols are unit-modulus QPSK drawn once from the fixed
``SeedSequence(KNOWN_SEQUENCE_ENTROPY, spawn_key=(stream,))``: transmitter
constants known to the receiver, identical in every frame and every WDM channel.
Pilots change from one OFDM symbol to the next (no spectral lines).

Each symbol's time samples are ``x[n] = sum_k X_k exp(2 pi i k n / N) / sqrt(n_used)``,
so unit-energy subcarrier symbols give unit expected power per sample; the frame
is scaled to the launch power and ideally interpolated (periodic, band-limited)
to ``sps_sim`` samples per DAC sample.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache

import numpy as np

from optical_comm.dsp.filtering import resample
from optical_comm.simulation.ofdm.config import OfdmChannelConfig, OfdmSignalConfig
from optical_comm.simulation.pipeline import STREAM_TX_BITS, STREAM_WDM_BITS, _draw_symbols

KNOWN_SEQUENCE_ENTROPY = 20261219
STREAM_TRAINING = 0
STREAM_PILOTS = 1


@dataclass(frozen=True)
class SubcarrierPlan:
    """Signed subcarrier indices and the pilot/data positions within the used band."""

    fft_size: int
    used: np.ndarray  # int64 [n_used], ascending signed subcarrier index
    pilot_pos: np.ndarray  # int64 [n_pilots], positions within ``used``
    data_pos: np.ndarray  # int64 [K], positions within ``used``

    @property
    def used_bins(self) -> np.ndarray:
        """FFT bin of every used subcarrier."""
        return np.mod(self.used, self.fft_size)

    @property
    def pilots(self) -> np.ndarray:
        return self.used[self.pilot_pos]

    @property
    def data(self) -> np.ndarray:
        return self.used[self.data_pos]


@cache
def subcarrier_plan(cfg: OfdmSignalConfig) -> SubcarrierPlan:
    lowest = -(cfg.fft_size // 2) + cfg.guard_subcarriers_low
    used = np.arange(lowest, lowest + cfg.n_used, dtype=np.int64)
    pilot_pos = np.floor(
        (np.arange(cfg.pilot_subcarriers) + 0.5) * cfg.n_used / cfg.pilot_subcarriers
    ).astype(np.int64)
    data_pos = np.setdiff1d(np.arange(cfg.n_used, dtype=np.int64), pilot_pos)
    for array in (used, pilot_pos, data_pos):
        array.setflags(write=False)
    return SubcarrierPlan(cfg.fft_size, used, pilot_pos, data_pos)


def _known_qpsk(stream: int, shape: tuple[int, ...]) -> np.ndarray:
    generator = np.random.default_rng(
        np.random.SeedSequence(KNOWN_SEQUENCE_ENTROPY, spawn_key=(stream,))
    )
    labels = generator.integers(0, 4, shape)
    return np.exp(1j * np.pi / 4 * (2 * labels + 1))


@cache
def training_sequences(cfg: OfdmSignalConfig) -> np.ndarray:
    """``complex128 [n_pairs, 2, n_used]`` unit-modulus training symbols ``(T_x, T_y)``."""
    sequences = _known_qpsk(STREAM_TRAINING, (cfg.training_symbols // 2, 2, cfg.n_used))
    sequences.setflags(write=False)
    return sequences


def pilot_symbols(cfg: OfdmSignalConfig, n_symbols: int) -> np.ndarray:
    """``complex128 [2, S, n_pilots]`` pilots of the first ``S`` data symbols (prefix-stable)."""
    drawn = _known_qpsk(STREAM_PILOTS, (n_symbols, 2, cfg.pilot_subcarriers))
    return np.ascontiguousarray(np.moveaxis(drawn, 1, 0))


def training_grid(cfg: OfdmSignalConfig) -> np.ndarray:
    """``complex128 [2, training_symbols, n_used]`` training symbols on the used subcarriers."""
    sequences = training_sequences(cfg)
    grid = np.empty((2, cfg.training_symbols, cfg.n_used), dtype=np.complex128)
    grid[0, 0::2] = grid[0, 1::2] = sequences[:, 0]
    grid[1, 0::2] = sequences[:, 1]
    grid[1, 1::2] = -sequences[:, 1]
    return grid


def frame_grid(cfg: OfdmSignalConfig, data: np.ndarray) -> np.ndarray:
    """``complex128 [2, N_T + S, n_used]``: training, then pilots and ``data [2, S, K]``."""
    if data.ndim != 3 or data.shape[0] != 2 or data.shape[2] != cfg.n_data:
        raise ValueError(f"data must be [2, S, {cfg.n_data}], got {data.shape}")
    plan = subcarrier_plan(cfg)
    n_data_symbols = data.shape[1]
    payload = np.empty((2, n_data_symbols, cfg.n_used), dtype=np.complex128)
    payload[..., plan.pilot_pos] = pilot_symbols(cfg, n_data_symbols)
    payload[..., plan.data_pos] = data
    return np.concatenate([training_grid(cfg), payload], axis=1)


def ofdm_modulate(cfg: OfdmSignalConfig, grid: np.ndarray) -> np.ndarray:
    """IFFT and cyclic prefix: ``[2, M, n_used]`` -> ``complex128 [2, M (N + CP)]`` (DAC rate)."""
    plan = subcarrier_plan(cfg)
    n, cp = cfg.fft_size, cfg.cyclic_prefix
    full = np.zeros(grid.shape[:-1] + (n,), dtype=np.complex128)
    full[..., plan.used_bins] = grid
    samples = np.fft.ifft(full, axis=-1) * (n / math.sqrt(cfg.n_used))
    with_cp = np.concatenate([samples[..., n - cp :], samples], axis=-1)
    return with_cp.reshape(grid.shape[0], -1)


def ofdm_demodulate(cfg: OfdmSignalConfig, samples: np.ndarray) -> np.ndarray:
    """CP removal and FFT: ``[2, M * (N + CP)]`` at the DAC rate -> ``[2, M, n_used]``."""
    n, cp = cfg.fft_size, cfg.cyclic_prefix
    n_symbols, remainder = divmod(samples.shape[-1], cfg.symbol_samples)
    if remainder:
        raise ValueError(f"frame length {samples.shape[-1]} is not a multiple of {n + cp}")
    blocks = samples.reshape(samples.shape[0], n_symbols, cfg.symbol_samples)[..., cp:]
    spectrum = np.fft.fft(blocks, axis=-1) * (math.sqrt(cfg.n_used) / n)
    return spectrum[..., subcarrier_plan(cfg).used_bins]


def preamble_waveform(cfg: OfdmSignalConfig) -> np.ndarray:
    """Unit-power training symbols in time, ``complex128 [2, N_T * (N + CP)]``."""
    return ofdm_modulate(cfg, training_grid(cfg))


def frame_samples(cfg: OfdmSignalConfig, n_data_symbols: int) -> int:
    """DAC samples of a frame with ``n_data_symbols`` data OFDM symbols."""
    return (cfg.training_symbols + n_data_symbols) * cfg.symbol_samples


def data_symbols_per_frame(cfg: OfdmSignalConfig, n_symbols: int) -> int:
    """``S`` for ``n_symbols = S * K`` data symbols per polarization (else ValueError)."""
    count, remainder = divmod(n_symbols, cfg.n_data)
    if remainder or count < 1:
        raise ValueError(
            f"n_symbols={n_symbols} must be a positive multiple of the {cfg.n_data} data "
            "subcarriers (S OFDM symbols x K data subcarriers)"
        )
    return count


def transmit_ofdm(
    channel: OfdmChannelConfig,
    launch_power_dbm: float,
    n_symbols: int,
    seed: np.random.SeedSequence,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bits ``[2, S, K, b]``, symbols ``[2, S, K]`` and the launched field ``[2, n * sps_sim]``.

    WDM neighbours (slot ``c`` of ``n_channels``, centre = channel of interest) carry
    independent data from the stream ``(2, c, p)``, the same plan and known
    sequences, and are shifted by an integer number of frame frequency bins.
    """
    cfg = channel.ofdm
    n_data_symbols = data_symbols_per_frame(cfg, n_symbols)
    shape = (2, n_data_symbols, cfg.n_data)
    order, sps = cfg.modulation_order, cfg.oversampling_sim
    amplitude = math.sqrt(1e-3 * 10.0 ** (launch_power_dbm / 10.0) / 2.0)  # per polarization
    n_frame = frame_samples(cfg, n_data_symbols)
    n_samples = n_frame * sps

    def waveform(symbols: np.ndarray) -> np.ndarray:
        baseband = amplitude * ofdm_modulate(cfg, frame_grid(cfg, symbols))
        return resample(baseband, n_samples)

    bits, symbols = _draw_symbols(seed, (STREAM_TX_BITS,), n_symbols, order)
    bits = bits.reshape(*shape, cfg.bits_per_symbol)
    symbols = symbols.reshape(shape)
    field_tx = waveform(symbols)
    half = (cfg.n_channels - 1) // 2
    for slot in range(cfg.n_channels):
        offset = slot - half
        if offset == 0:
            continue
        shift = offset * cfg.channel_spacing_ghz * 1e9 * n_frame / cfg.sample_rate_hz
        if not math.isclose(shift, round(shift), abs_tol=1e-9):
            raise ValueError("WDM spacing must be an integer number of frequency bins of the frame")
        _, neighbour = _draw_symbols(seed, (STREAM_WDM_BITS, slot), n_symbols, order)
        carrier = np.exp(2j * np.pi * round(shift) * np.arange(n_samples) / n_samples)
        field_tx = field_tx + waveform(neighbour.reshape(shape)) * carrier
    return bits, symbols, field_tx
