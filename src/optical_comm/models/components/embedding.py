"""Token construction: per-position embeddings and the float32 bit expansion."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from optical_comm.models.components.ops import OpTally

_BIT_SHIFTS = tuple(range(31, -1, -1))


class TokenEmbedding(nn.Module):
    """Map ``[B, L, C]`` real features to ``[B, N, d_model]`` tokens.

    ``linear`` and ``conv1d`` with ``same`` padding keep ``N = L`` (token ``j``
    is centred on input position ``j``); ``conv1d`` with ``valid`` padding gives
    ``N = L - k + 1`` and token ``j`` is centred on input ``j + (k - 1) / 2``.
    ``none`` passes the features through unchanged.
    """

    def __init__(
        self,
        kind: str,
        in_features: int,
        d_model: int,
        *,
        kernel: int = 1,
        padding: str = "same",
        activation: str = "none",
    ) -> None:
        super().__init__()
        self.kind = kind
        self.in_features = in_features
        self.d_model = d_model
        self.kernel = kernel if kind == "conv1d" else 1
        self.padding = padding if kind == "conv1d" else "same"
        self.proj: nn.Module | None
        if kind == "linear":
            self.proj = nn.Linear(in_features, d_model)
        elif kind == "conv1d":
            pad = self.kernel // 2 if self.padding == "same" else 0
            self.proj = nn.Conv1d(in_features, d_model, self.kernel, padding=pad)
        elif kind == "none":
            if in_features != d_model:
                raise ValueError("embedding=none needs in_features == d_model")
            self.proj = None
        else:
            raise ValueError(f"unknown embedding {kind!r}")
        self.act: nn.Module = nn.LeakyReLU(0.2) if activation == "leaky_relu" else nn.Identity()
        self.activation = activation

    @property
    def offset(self) -> int:
        """Input positions lost on the left (token 0 is centred on input ``offset``)."""
        return (self.kernel - 1) // 2 if self.padding == "valid" else 0

    def n_tokens(self, length: int) -> int:
        return length - self.kernel + 1 if self.padding == "valid" else length

    def forward(self, x: Tensor) -> Tensor:
        if self.proj is None:
            return self.act(x)
        if self.kind == "conv1d":
            return self.act(self.proj(x.transpose(1, 2)).transpose(1, 2))
        return self.act(self.proj(x))

    def count(self, tally: OpTally, length: int) -> None:
        n = self.n_tokens(length)
        c, d = self.in_features, self.d_model
        if self.kind == "linear":
            tally.linear("embedding", n, c, d)
        elif self.kind == "conv1d":
            executed = n * c * d * self.kernel
            p = self.kernel // 2 if self.padding == "same" else 0
            # zero-padded taps are executed but not needed
            needed = c * d * (n * self.kernel - p * (p + 1))
            tally.add("embedding", needed, executed=executed, flops=2 * executed + n * d)
        if self.activation != "none":
            tally.elementwise("embedding_activation", n * d)


def float32_bit_tokens(values: Tensor) -> Tensor:
    """Expand each float32 scalar to its 32 IEEE-754 bits (sign bit first).

    ``values [B, L, 2]`` (I, Q of one polarization) become ``[B, 2L, 32]``
    tokens ordered ``I_0, Q_0, I_1, Q_1, ...`` (Gautam et al. Eq. 2). The
    expansion uses shifts and masks only: no multiplication.
    """
    scalars = values.float().contiguous().reshape(values.shape[0], -1)
    ints = scalars.view(torch.int32)
    shifts = torch.tensor(_BIT_SHIFTS, dtype=torch.int32, device=values.device)
    bits = torch.bitwise_and(torch.bitwise_right_shift(ints.unsqueeze(-1), shifts), 1)
    return bits.to(torch.float32)
