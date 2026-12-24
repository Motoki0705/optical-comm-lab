"""Whole frames for fitting every span at once against the output of the last span.

With u_k = x_k / s and v_k = sqrt(G) y_k / s the EDFA gain cancels the span loss
and the link becomes v_k = span_k(u_k), u_{k+1} = v_k + n_k / s. The ASE n_k is
replayed from the teacher's frame seeds, so it is a known constant of the loss.
Only the last v_k is compared with the teacher, before its EDFA. Frames are
periodic, so no crop boundary has to absorb the dispersion of the whole link.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from optical_comm.forward import data
from optical_comm.forward.link import ForwardLink
from optical_comm.forward.models.base import SpanSurrogate
from optical_comm.simulation.config import ChannelConfig


def _energy(x: Tensor) -> Tensor:
    return x.real.square().sum() + x.imag.square().sum()


@dataclass(frozen=True)
class TerminalFrames:
    """Rows are (power, frame) in that order. All fields are in units of the fixed scale."""

    inputs: Tensor  # [rows, 2, n]        u_0
    noise: Tensor  # [rows, S - 1, 2, n]  n_k / s of every EDFA before the last span
    targets: Tensor  # [rows, 2, n]       v_{S-1} of the teacher
    powers: Sequence[float]
    sps: int

    @classmethod
    def load(
        cls,
        dataset_id: str,
        split: str,
        powers: Sequence[float],
        scale: float,
        channel: ChannelConfig,
        device: str,
        root: Path | None = None,
    ) -> TerminalFrames:
        if split not in ("train", "val"):
            raise ValueError("only train and val are available for fitting")
        inputs, noise, targets = [], [], []
        for power in powers:
            teacher = data.load_span_split(dataset_id, power, split, root=root, arrays=("x", "y"))
            if teacher.meta["channel_hash"] != channel.config_hash():
                raise ValueError("channel config changed since the dataset was generated")
            sps = channel.signal.sps_sim
            link = ForwardLink.build(channel, power, teacher.x.shape[-1] // sps, device)
            for frame, seed in enumerate(teacher.frame_seeds()):
                x, y = (
                    link.propagator.to_tensor(field.astype(np.complex128)) / scale
                    for field in (teacher.x[frame, 0], teacher.y[frame, -1])
                )
                draws = [link.ase(seed, k) / scale for k in range(link.n_spans - 1)]
                inputs.append(x)
                noise.append(torch.stack(draws) if draws else x.new_empty((0, *x.shape)))
                targets.append(y * link.amplitude_gain)
        return cls(torch.stack(inputs), torch.stack(noise), torch.stack(targets), powers, sps)

    @property
    def n_symbols(self) -> int:
        return self.inputs.shape[-1] // self.sps

    @property
    def positions(self) -> int:
        return len(self.inputs) * self.n_symbols

    def terminal(self, model: SpanSurrogate, rows: Tensor) -> Tensor:
        """Output of the last span for whole frames, differentiable through every span."""
        later = self.noise.shape[1]
        rule = model.span_rules(self.n_symbols, later + 1)
        v = rule(0)(self.inputs[rows])
        for k in range(later):
            v = rule(k + 1)(v + self.noise[rows, k])
        return v

    def loss(self, model: SpanSurrogate, positions: int, generator: torch.Generator) -> Tensor:
        """Terminal squared error over the teacher energy of the sampled frames."""
        if positions % self.n_symbols:
            raise ValueError("batch_positions must hold whole frames")
        size = (positions // self.n_symbols,)
        rows = torch.randint(len(self.inputs), size, device=self.inputs.device, generator=generator)
        targets = self.targets[rows]
        return _energy(self.terminal(model, rows) - targets) / _energy(targets)

    @torch.no_grad()
    def nmse(self, model: SpanSurrogate) -> list[float]:
        """The same terminal ratio per power, pooled over its frames before division."""
        ratios = []
        for rows in torch.arange(len(self.inputs), device=self.inputs.device).chunk(
            len(self.powers)
        ):
            error = signal = 0.0
            for row in rows.split(1):  # one frame at a time bounds the memory
                error += float(_energy(self.terminal(model, row) - self.targets[row]))
                signal += float(_energy(self.targets[row]))
            ratios.append(error / signal)
        return ratios
