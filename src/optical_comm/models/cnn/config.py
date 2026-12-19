"""Configuration of the CNN-alone window equalizer."""

from __future__ import annotations

from dataclasses import dataclass

from optical_comm.models.base import OutputMode
from optical_comm.models.mlp.window import Polarization, check_context, check_fields


@dataclass(frozen=True)
class CnnConfig:
    """Common-track defaults; paper-3 settings in ``configs/model/cnn_freire.yaml``.

    ``Conv1d(4 -> filters, kernel, valid, stride 1) -> LeakyReLU -> flatten ->
    dense``. The window must be at least ``kernel`` positions long.
    """

    left: int = 64
    right: int = 64
    filters: int = 224
    kernel: int = 10
    leaky_slope: float = 0.2
    output_mode: OutputMode = "distortion"
    polarization: Polarization = "joint"

    def __post_init__(self) -> None:
        check_context(self.left, self.right)
        check_fields(
            self,
            {"output_mode": ("symbol", "distortion"), "polarization": ("joint", "swap")},
            ("filters", "kernel"),
        )
        if self.left + 1 + self.right < self.kernel:
            raise ValueError("the window must be at least one kernel long")
        if not 0.0 <= float(self.leaky_slope) < 1.0:
            raise ValueError("leaky_slope must be in [0, 1)")
