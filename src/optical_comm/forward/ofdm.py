"""CO-OFDM frames on the forward link (study 5): shared transmitter, data-aided receiver.

As in ``simulation.ofdm.config``, one "symbol" of the link is one DAC sample. A frame of ``N``
of them holds ``N / (fft_size + cyclic_prefix)`` OFDM symbols. The first ``training_symbols``
and the pilot subcarriers are overhead of the shared transmitter. The field carries them like
the payload, but bits, symbols and SNR leave them out. The ``S`` data symbols x ``K`` data
subcarriers form one row ``[..., S K]``, OFDM symbol by OFDM symbol in ascending frequency.
"""

from __future__ import annotations

import numpy as np

from optical_comm.dsp.filtering import resample
from optical_comm.simulation.ofdm.config import OfdmChannelConfig, OfdmSignalConfig
from optical_comm.simulation.ofdm.transmitter import (
    ofdm_demodulate,
    subcarrier_plan,
    transmit_ofdm,
)

RECEIVER = (
    "Fixed DBP, ideal decimation to the DAC rate, CP removal, FFT and one complex factor per "
    "frame, the same rule for both systems. The factor is a least-squares fit of the recovered "
    "symbols against the sent data, so a uniform error of their amplitude or phase is removed and "
    "does not appear in the SNR difference. The shared OFDM receiver differs: it uses no payload "
    "labels and estimates timing and one channel matrix per subcarrier from its training symbols "
    "and one phase per OFDM symbol from its pilots. None of these is applied here"
)


def data_symbols(cfg: OfdmSignalConfig, n_samples: int) -> int:
    """Data symbols ``S K`` per polarization in a frame of ``n_samples`` DAC samples."""
    count, remainder = divmod(n_samples, cfg.symbol_samples)
    if remainder or count <= cfg.training_symbols:
        raise ValueError(
            f"{n_samples} DAC samples are not {cfg.training_symbols} training symbols and at least "
            f"one data symbol of {cfg.symbol_samples} samples each"
        )
    return (count - cfg.training_symbols) * cfg.n_data


def transmit(
    channel: OfdmChannelConfig, power_dbm: float, n_samples: int, seed: np.random.SeedSequence
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``transmit_ofdm`` for a frame length in DAC samples, with labels ``[2, S K(, b)]``."""
    bits, symbols, field = transmit_ofdm(
        channel, power_dbm, data_symbols(channel.ofdm, n_samples), seed
    )
    return bits.reshape(2, -1, bits.shape[-1]), symbols.reshape(2, -1), field


def recover(field: np.ndarray, tx_symbols: np.ndarray, channel: OfdmChannelConfig) -> np.ndarray:
    """Data symbols ``[P, S K]`` of a field ``[P, N sps_store]`` without residual dispersion."""
    cfg = channel.ofdm
    samples = resample(field, field.shape[-1] // cfg.oversampling_store)
    grid = ofdm_demodulate(cfg, samples)[:, cfg.training_symbols :]
    received = grid[..., subcarrier_plan(cfg).data_pos].reshape(tx_symbols.shape)
    return received * (np.vdot(tx_symbols, tx_symbols) / np.vdot(tx_symbols, received))
