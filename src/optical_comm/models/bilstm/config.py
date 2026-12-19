"""Configuration of the recurrent (biLSTM / GRU) window equalizer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from optical_comm.models.base import OutputMode
from optical_comm.models.mlp.window import Polarization, check_context, check_fields

Cell = Literal["lstm", "gru"]
Head = Literal["flatten", "centre", "last"]


@dataclass(frozen=True)
class BiLstmConfig:
    """Common-track defaults; paper settings in ``configs/model/{bilstm,gru}_*.yaml``.

    One recurrent layer over the ``L_in`` window positions (4 input features).
    Heads: ``flatten`` = all time steps -> dense (Freire et al. Fig. 2);
    ``centre`` = outputs at the recovered position (index ``left``) -> dense;
    ``last`` = final states (forward at the last step, backward at the first),
    the many-to-one output of Keras-style layers (Shi et al. baselines).
    """

    left: int = 64
    right: int = 64
    hidden: int = 226
    cell: Cell = "lstm"
    bidirectional: bool = True
    head: Head = "flatten"
    output_mode: OutputMode = "distortion"
    polarization: Polarization = "joint"

    def __post_init__(self) -> None:
        check_context(self.left, self.right)
        check_fields(
            self,
            {
                "cell": ("lstm", "gru"),
                "head": ("flatten", "centre", "last"),
                "output_mode": ("symbol", "distortion"),
                "polarization": ("joint", "swap"),
            },
            ("hidden",),
        )
        if not isinstance(self.bidirectional, bool):
            raise TypeError("bidirectional must be bool")
