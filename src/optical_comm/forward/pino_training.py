"""Training inputs for the physics-only operator. No field files are opened here."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from optical_comm.data.generation import frame_seed
from optical_comm.forward.data import ForwardDatasetConfig
from optical_comm.forward.link import ForwardLink
from optical_comm.forward.models.base import cyclic_windows, field_to_steps
from optical_comm.forward.models.pino import PINOSpan
from optical_comm.forward.surrogate import surrogate_factory
from optical_comm.simulation.config import ChannelConfig


@dataclass
class Launches:
    inputs: Tensor
    fields: Tensor
    links: list[ForwardLink]
    seed: int
    scale: float

    @classmethod
    def build(
        cls,
        dataset: ForwardDatasetConfig,
        channel: ChannelConfig,
        powers: Sequence[float],
        scale: float,
        device: str,
    ) -> Launches:
        split = dataset.splits["train"]
        if not set(powers).issubset(split.powers_dbm):
            raise ValueError("PINO needs training seeds at all requested powers")
        links = [ForwardLink.build(channel, p, split.symbols, device) for p in powers]
        return cls.launch(links, dataset.root_seed, split.frames, scale)

    @classmethod
    def launch(
        cls, links: list[ForwardLink], root_seed: int, frames: int, scale: float
    ) -> Launches:
        """Launch fields of the training seeds, ``frames`` for each link in turn."""
        fields = []
        for link in links:
            for i in range(frames):
                seed = frame_seed(root_seed, "train", link.launch_power_dbm, i)
                fields.append(link.launch(seed)[2])
        return cls.of(torch.stack(fields), links, root_seed, scale)

    @classmethod
    def of(cls, x0: Tensor, links: list[ForwardLink], root_seed: int, scale: float) -> Launches:
        signal = (x0[:, : links[0].polarizations] / scale).to(torch.complex64)
        inputs = field_to_steps(signal, links[0].channel.signal.sps_sim)
        return cls(inputs, x0, links, root_seed, scale)

    @torch.no_grad()
    def advance(self, model: PINOSpan, batch_positions: int, amplifier: int) -> Launches:
        """The next span's launches: this model's output with the gain and ASE of its EDFA."""
        frames = len(self.fields) // len(self.links)
        factory = surrogate_factory(model, self.scale, batch_positions)
        fields = []
        for row, x in enumerate(self.fields):
            link = self.links[row // frames]
            seed = frame_seed(self.seed, "train", link.launch_power_dbm, row % frames)
            fields.append(link.amplify(factory(link)(x, 0), seed, amplifier))
        return self.of(torch.stack(fields), self.links, self.seed, self.scale)

    @property
    def positions(self) -> int:
        return len(self.inputs) * self.links[0].n_symbols * self.links[0].n_spans

    @torch.no_grad()
    def rollout(self, model: PINOSpan, batch_positions: int, cycle: int) -> Tensor:
        """Regenerate x1..x(S-1) from a single frozen snapshot and fixed EDFA seeds."""
        frames = len(self.inputs) // len(self.links)
        i = cycle % frames
        factory = surrogate_factory(model, self.scale, batch_positions)
        later = []
        for j, link in enumerate(self.links):
            seed = frame_seed(self.seed, "train", link.launch_power_dbm, i)
            span = factory(link)
            x = self.fields[j * frames + i]
            for k in range(link.n_spans - 1):
                x = link.amplify(span(x, k), seed, k)
                later.append(field_to_steps((x / self.scale).to(torch.complex64), model.sps))
        model.train()
        return torch.stack(later)

    def sample(
        self,
        model: PINOSpan,
        later: Tensor | None,
        positions: int,
        generator: torch.Generator,
    ) -> Tensor:
        ctx = model.context()
        if positions % ctx.out:
            raise ValueError("batch_positions must be divisible by the output block length")
        size = positions // ctx.out

        def windows(rows: Tensor, count: int) -> Tensor:
            indices = [
                torch.randint(n, (count,), device=rows.device, generator=generator)
                for n in rows.shape[:2]
            ]
            return cyclic_windows(rows, torch.stack(indices, dim=1), ctx)

        if later is None:
            return windows(self.inputs, size)
        return torch.cat((windows(self.inputs, size - size // 2), windows(later, size // 2)))
