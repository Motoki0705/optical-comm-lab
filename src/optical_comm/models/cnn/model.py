"""CNN alone: Conv1d(4 -> 224, k = 10, valid) + LeakyReLU(0.2) -> flatten -> dense.

The convolution stem of the CNN+biLSTM of Freire et al. (OFC 2022, via their
ref. [11]) followed directly by the dense output layer.
"""

from __future__ import annotations

from torch import Tensor, nn

from optical_comm.models.base import ContextSpec
from optical_comm.models.cnn.config import CnnConfig
from optical_comm.models.mlp.window import Tally, WindowEqualizer, init_dense
from optical_comm.models.registry import register_model


class ConvStem(nn.Module):
    """``[B, L, 4] -> [B, L - kernel + 1, filters]`` (valid, stride 1, LeakyReLU)."""

    def __init__(self, filters: int, kernel: int, leaky_slope: float) -> None:
        super().__init__()
        self.conv = nn.Conv1d(4, filters, kernel)
        self.activation = nn.LeakyReLU(leaky_slope)

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.activation(self.conv(x.transpose(1, 2))).transpose(1, 2)
        return out

    def steps(self, length: int) -> int:
        return length - self.conv.kernel_size[0] + 1

    def count(self, tally: Tally, length: int) -> None:
        n_out, n_k = self.conv.out_channels, self.conv.kernel_size[0]
        positions = self.steps(length)
        mults = 4 * n_out * n_k * positions
        tally.add("conv", mults, flops=2 * mults + 2 * positions * n_out)  # bias + LeakyReLU


@register_model("cnn", CnnConfig)
class CnnEqualizer(WindowEqualizer):
    """Convolution stem and a dense layer on the flattened feature map."""

    def __init__(self, config: CnnConfig) -> None:
        super().__init__(
            config,
            ContextSpec(config.left, 1, config.right),
            config.polarization,
            config.output_mode,
        )
        self.stem = ConvStem(config.filters, config.kernel, config.leaky_slope)
        self.dense = nn.Linear(self.stem.steps(self._spec.length) * config.filters, self.n_outputs)
        init_dense(self)

    def network(self, x: Tensor) -> Tensor:
        out: Tensor = self.dense(self.stem(x).flatten(1))
        return out

    def count(self, tally: Tally) -> None:
        self.stem.count(tally, self._spec.length)
        tally.linear("dense", 1, self.dense.in_features, self.dense.out_features)

    def op_notes(self) -> list[str]:
        return ["LeakyReLU counted as an activation (no multiplication)"]
