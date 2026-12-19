"""CNN+biLSTM: convolution stem -> biLSTM -> flatten -> dense (Freire et al., OFC 2022, ref. [11]).

Operation count per pass (ref. [11]): ``C = n_i n_f n_k (n_s - n_k + 1) +
(n_s - n_k + 1) 2 n_h [4 n_f + 4 n_h + 3 + n_o]``.
"""

from __future__ import annotations

from torch import Tensor, nn

from optical_comm.models.base import ContextSpec
from optical_comm.models.bilstm.model import Recurrent
from optical_comm.models.cnn.model import ConvStem
from optical_comm.models.cnn_bilstm.config import CnnBiLstmConfig
from optical_comm.models.mlp.window import Tally, WindowEqualizer, init_dense
from optical_comm.models.registry import register_model


@register_model("cnn_bilstm", CnnBiLstmConfig)
class CnnBiLstmEqualizer(WindowEqualizer):
    """Convolution features feed a bidirectional LSTM whose outputs are flattened."""

    def __init__(self, config: CnnBiLstmConfig) -> None:
        super().__init__(
            config,
            ContextSpec(config.left, 1, config.right),
            config.polarization,
            config.output_mode,
        )
        self.stem = ConvStem(config.filters, config.kernel, config.leaky_slope)
        self.steps = self.stem.steps(self._spec.length)
        self.recurrent = Recurrent(config.filters, config.hidden, "lstm", bidirectional=True)
        self.dense = nn.Linear(self.steps * self.recurrent.width, self.n_outputs)
        init_dense(self)

    def network(self, x: Tensor) -> Tensor:
        out: Tensor = self.dense(self.recurrent(self.stem(x)).flatten(1))
        return out

    def count(self, tally: Tally) -> None:
        self.stem.count(tally, self._spec.length)
        self.recurrent.count(tally, self.steps)
        tally.linear("dense", 1, self.dense.in_features, self.dense.out_features)

    def op_notes(self) -> list[str]:
        return [
            f"biLSTM over {self.steps} convolution positions; ref. [11] formula "
            "C = n_i n_f n_k (n_s-n_k+1) + (n_s-n_k+1) 2 n_h [4 n_f + 4 n_h + 3 + n_o] per pass"
        ]
