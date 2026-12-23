"""Signal along the link and the ASE / Kerr split, from the reference simulation.

Nothing here models the fibre: frames come from :class:`ForwardLink`, which
reproduces ``simulate_frame`` exactly, and every symbol passes the common DSP.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch

from optical_comm.dsp.chain import recover_symbols
from optical_comm.dsp.dispersion import compensate_dispersion
from optical_comm.forward.link import ForwardLink
from optical_comm.simulation.config import ChannelConfig

CAUSES: dict[str, dict[str, dict[str, object]]] = {
    "both": {},
    "ase": {"fiber": {"gamma_per_w_km": 0.0}},
    "kerr": {"amplifier": {"ase": False}},
}


def recover_at(
    link: ForwardLink, field: torch.Tensor, tx_symbols: np.ndarray, spans: int
) -> np.ndarray:
    """Symbols ``[2, N]`` of the field after ``spans`` spans (post-EDFA).

    CDC removes the dispersion accumulated so far: ``spans`` span lengths minus
    what the transmitter pre-compensated for the whole link.
    """
    channel = link.channel
    precompensated = channel.signal.precompensation_fraction * channel.link_length
    compensated = compensate_dispersion(
        link.receive(field).astype(np.complex128),
        channel.signal.sps_store * channel.symbol_rate,
        spans * channel.span_length - precompensated,
        channel.beta2,
        channel.beta3,
    )
    return recover_symbols(compensated, tx_symbols, channel).symbols


def symbols_by_distance(
    link: ForwardLink, seed: np.random.SeedSequence, spans: Sequence[int]
) -> tuple[np.ndarray, dict[int, np.ndarray]]:
    """Transmitted symbols and the recovered symbols after each of ``spans`` spans."""
    wanted = set(spans)
    if not wanted or min(wanted) < 1 or max(wanted) > link.n_spans:
        raise ValueError(f"spans must lie in 1..{link.n_spans}, got {sorted(wanted)}")
    _, tx, launched = link.launch(seed)
    out: dict[int, np.ndarray] = {}

    def keep(index: int, field: torch.Tensor, _: torch.Tensor) -> None:
        if index in wanted:  # the input of span ``index`` has travelled ``index`` spans
            out[index] = recover_at(link, field, tx, index)

    last = max(wanted)
    out[last] = recover_at(
        link, link.propagate(launched, seed, n_spans=last, on_span=keep), tx, last
    )
    return tx, dict(sorted(out.items()))


@dataclass(frozen=True)
class CauseErrors:
    """Error energy per frame with both impairments, ASE only and Kerr only."""

    signal: np.ndarray  # [F], sum |tx|^2 over the evaluated positions
    error: Mapping[str, np.ndarray]  # cause -> [F], sum |rx - tx|^2

    def snr_db(self, cause: str) -> float:
        """SNR of the energies pooled over frames."""
        return float(10 * np.log10(self.signal.sum() / self.error[cause].sum()))

    def frame_snr_db(self, cause: str) -> np.ndarray:
        return 10 * np.log10(self.signal / self.error[cause])

    def share(self, cause: str) -> float:
        """Error energy of one cause alone relative to the error with both."""
        return float(self.error[cause].sum() / self.error["both"].sum())


def cause_errors(
    channel: ChannelConfig,
    launch_power_dbm: float,
    n_symbols: int,
    seeds: Sequence[np.random.SeedSequence],
    device: str | torch.device,
    guard: int,
) -> CauseErrors:
    """Propagate the same bits and ASE draws with each impairment switched off in turn."""
    if not 0 <= 2 * guard < n_symbols:
        raise ValueError("guard too large for the frame")
    window = slice(guard, n_symbols - guard)
    signal = np.zeros(len(seeds))
    error = {cause: np.zeros(len(seeds)) for cause in CAUSES}
    for cause, overrides in CAUSES.items():
        link = ForwardLink.build(
            channel.with_overrides(overrides), launch_power_dbm, n_symbols, device
        )
        for i, seed in enumerate(seeds):
            tx, symbols = symbols_by_distance(link, seed, [link.n_spans])
            sent = tx[:, window]
            signal[i] = np.sum(np.abs(sent) ** 2)
            error[cause][i] = np.sum(np.abs(symbols[link.n_spans][:, window] - sent) ** 2)
    return CauseErrors(signal, error)
