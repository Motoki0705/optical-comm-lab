"""Direct-window MLP: flattened window -> 481 -> 31 -> 263 (tanh) -> output (Freire et al.)."""

from __future__ import annotations

from torch import Tensor, nn

from optical_comm.models.base import ContextSpec
from optical_comm.models.mlp.config import MlpConfig
from optical_comm.models.mlp.window import Tally, WindowEqualizer, init_dense
from optical_comm.models.registry import register_model


@register_model("mlp", MlpConfig)
class MlpEqualizer(WindowEqualizer):
    """Three tanh hidden layers on the flattened ``L_in x 4`` window."""

    def __init__(self, config: MlpConfig) -> None:
        super().__init__(
            config,
            ContextSpec(config.left, 1, config.right),
            config.polarization,
            config.output_mode,
        )
        self.widths = (
            4 * self._spec.length,
            config.hidden1,
            config.hidden2,
            config.hidden3,
            self.n_outputs,
        )
        layers: list[nn.Module] = [nn.Flatten()]
        for i, (n_in, n_out) in enumerate(zip(self.widths[:-1], self.widths[1:], strict=True)):
            layers.append(nn.Linear(n_in, n_out))
            if i < 3:
                layers.append(nn.Tanh())
        self.mlp = nn.Sequential(*layers)
        init_dense(self)

    def network(self, x: Tensor) -> Tensor:
        out: Tensor = self.mlp(x)
        return out

    def count(self, tally: Tally) -> None:
        for i, (n_in, n_out) in enumerate(zip(self.widths[:-1], self.widths[1:], strict=True)):
            tally.linear(f"dense{i + 1}", 1, n_in, n_out)
            if i < 3:
                tally.add(f"tanh{i + 1}", 0, flops=n_out)

    def op_notes(self) -> list[str]:
        return ["Freire et al. Eq. 10: C_MLP = n_s n_i n1 + n1 n2 + n2 n3 + n3 n_o per pass"]
