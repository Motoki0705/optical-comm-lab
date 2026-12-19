"""Recurrent window equalizer: (bi)LSTM or GRU over the window -> dense (Freire et al. Fig. 2).

The recurrent layer and its operation count are shared with ``cnn_bilstm``.
Per time step and direction (``i`` inputs, ``h`` hidden units):

- LSTM: ``4h(i + h)`` gate products + ``3h`` state products (``f*c``, ``i*g``,
  ``o*tanh(c)``), as in Freire et al. Eq. 10.
- GRU: ``3h(i + h)`` gate products + ``3h`` state products (``r*(W h + b)``,
  ``(1 - z)*n``, ``z*h``).

PyTorch keeps two bias vectors per gate (``b_ih`` and ``b_hh``); Keras keeps one
for the LSTM and two for the GRU (``reset_after``), so a PyTorch LSTM has
``4h`` more parameters per direction than its Keras counterpart.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from optical_comm.models.base import ContextSpec
from optical_comm.models.bilstm.config import BiLstmConfig, Cell
from optical_comm.models.mlp.window import Tally, WindowEqualizer, init_dense
from optical_comm.models.registry import register_model

GATES = {"lstm": 4, "gru": 3}


class Recurrent(nn.Module):
    """One (bi)directional LSTM/GRU layer, batch first: ``[B, T, i] -> [B, T, dirs * h]``."""

    def __init__(self, input_size: int, hidden: int, cell: Cell, bidirectional: bool) -> None:
        super().__init__()
        layer = nn.LSTM if cell == "lstm" else nn.GRU
        self.rnn = layer(input_size, hidden, batch_first=True, bidirectional=bidirectional)
        self.input_size, self.hidden, self.cell = input_size, hidden, cell
        self.directions = 2 if bidirectional else 1

    def forward(self, x: Tensor) -> Tensor:
        out: Tensor = self.rnn(x)[0]
        return out

    @property
    def width(self) -> int:
        return self.directions * self.hidden

    def count(self, tally: Tally, steps: int) -> None:
        i, h, g = self.input_size, self.hidden, GATES[self.cell]
        runs = steps * self.directions
        gate_mults = g * h * (i + h)
        # FLOPs besides the MACs: sum of the input and recurrent products, two bias vectors,
        # activations (LSTM 3 sigmoid + 2 tanh, GRU 2 sigmoid + 1 tanh), then the LSTM cell
        # add or the GRU (1 - z) and final add
        gate_ops = g * h + 2 * g * h + (5 * h if self.cell == "lstm" else 3 * h)
        state_adds = h if self.cell == "lstm" else 2 * h
        tally.add(f"{self.cell}_gates", runs * gate_mults, flops=runs * (2 * gate_mults + gate_ops))
        tally.add(f"{self.cell}_state", runs * 3 * h, flops=runs * (3 * h + state_adds))


def recurrent_parameters(
    cell: Cell, input_size: int, hidden: int, directions: int
) -> dict[str, int]:
    """Parameter count of one recurrent layer in PyTorch and in Keras conventions."""
    g = GATES[cell]
    weights = g * hidden * (input_size + hidden)
    keras_biases = g * hidden * (1 if cell == "lstm" else 2)  # GRU: reset_after=True
    return {
        "pytorch": directions * (weights + 2 * g * hidden),
        "keras": directions * (weights + keras_biases),
    }


@register_model("bilstm", BiLstmConfig)
class BiLstmEqualizer(WindowEqualizer):
    """Recurrent layer over the window positions, then a dense output head."""

    def __init__(self, config: BiLstmConfig) -> None:
        super().__init__(
            config,
            ContextSpec(config.left, 1, config.right),
            config.polarization,
            config.output_mode,
        )
        self.recurrent = Recurrent(4, config.hidden, config.cell, config.bidirectional)
        steps = self._spec.length if config.head == "flatten" else 1
        self.dense = nn.Linear(steps * self.recurrent.width, self.n_outputs)
        init_dense(self)

    def network(self, x: Tensor) -> Tensor:
        h = self.recurrent(x)
        head = self.config.head
        if head == "flatten":
            features = h.flatten(1)
        elif head == "centre":
            features = h[:, self.config.left]
        else:
            n = self.recurrent.hidden
            last = [h[:, -1, :n]] + ([h[:, 0, n:]] if self.recurrent.directions == 2 else [])
            features = torch.cat(last, dim=-1)
        out: Tensor = self.dense(features)
        return out

    def count(self, tally: Tally) -> None:
        self.recurrent.count(tally, self._spec.length)
        tally.linear("dense", 1, self.dense.in_features, self.dense.out_features)

    def op_notes(self) -> list[str]:
        cfg = self.config
        counts = recurrent_parameters(cfg.cell, 4, cfg.hidden, self.recurrent.directions)
        head = self.dense.in_features * self.dense.out_features + self.dense.out_features
        return [
            f"{self.recurrent.directions}-direction {cfg.cell} over {self._spec.length} steps, "
            f"head={cfg.head}",
            f"params PyTorch {counts['pytorch'] + head} vs Keras convention "
            f"{counts['keras'] + head}",
        ]
