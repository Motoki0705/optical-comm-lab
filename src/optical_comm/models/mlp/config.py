"""Configuration of the direct-window MLP."""

from __future__ import annotations

from dataclasses import dataclass

from optical_comm.models.base import OutputMode
from optical_comm.models.mlp.window import Polarization, check_context, check_fields


@dataclass(frozen=True)
class MlpConfig:
    """Common-track defaults; paper 2 settings in ``configs/model/mlp_freire.yaml``.

    Window ``[left, 1, right]`` flattened to ``L_in * 4`` inputs -> three tanh
    hidden layers -> 2 (swap) or 4 (joint) outputs.
    """

    left: int = 64
    right: int = 64
    hidden1: int = 481
    hidden2: int = 31
    hidden3: int = 263
    output_mode: OutputMode = "distortion"
    polarization: Polarization = "joint"

    def __post_init__(self) -> None:
        check_context(self.left, self.right)
        check_fields(
            self,
            {"output_mode": ("symbol", "distortion"), "polarization": ("joint", "swap")},
            ("hidden1", "hidden2", "hidden3"),
        )
