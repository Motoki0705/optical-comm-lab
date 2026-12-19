"""Configuration of the CNN+biLSTM window equalizer."""

from __future__ import annotations

from dataclasses import dataclass

from optical_comm.models.base import OutputMode
from optical_comm.models.mlp.window import Polarization, check_context, check_fields


@dataclass(frozen=True)
class CnnBiLstmConfig:
    """Common-track defaults; paper-3 settings in ``configs/model/cnn_bilstm_freire.yaml``.

    ``Conv1d(4 -> filters, kernel, valid) -> LeakyReLU -> biLSTM(hidden) over the
    L_in - kernel + 1 feature positions -> flatten -> dense``.
    """

    left: int = 64
    right: int = 64
    filters: int = 224
    kernel: int = 10
    leaky_slope: float = 0.2
    hidden: int = 226
    output_mode: OutputMode = "distortion"
    polarization: Polarization = "joint"

    def __post_init__(self) -> None:
        check_context(self.left, self.right)
        check_fields(
            self,
            {"output_mode": ("symbol", "distortion"), "polarization": ("joint", "swap")},
            ("filters", "kernel", "hidden"),
        )
        if self.left + 1 + self.right < self.kernel:
            raise ValueError("the window must be at least one kernel long")
        if not 0.0 <= float(self.leaky_slope) < 1.0:
            raise ValueError("leaky_slope must be in [0, 1)")
