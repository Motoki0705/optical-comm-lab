"""Position-wise feed-forward blocks: the standard FFN and the gated FFN (NLEformer)."""

from __future__ import annotations

from typing import ClassVar

from torch import Tensor, nn

from optical_comm.models.components.ops import OpTally


def activation_module(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "leaky_relu":
        return nn.LeakyReLU(0.2)
    raise ValueError(f"unknown activation {name!r}")


class FeedForwardBlock(nn.Module):
    """Interface of the position-wise blocks: ``[B, N, d] -> [B, N, d]`` plus ``count``."""

    kind: ClassVar[str] = "abstract"

    def count(self, tally: OpTally, n_tokens: int) -> None:
        raise NotImplementedError


class FeedForward(FeedForwardBlock):
    """``Linear(d, d_ff) -> act -> dropout -> Linear(d_ff, d)``."""

    kind: ClassVar[str] = "standard"

    def __init__(self, d_model: int, d_ff: int, activation: str, dropout: float) -> None:
        super().__init__()
        self.d_model, self.d_ff = d_model, d_ff
        self.lin1 = nn.Linear(d_model, d_ff)
        self.act = activation_module(activation)
        self.drop = nn.Dropout(dropout)
        self.lin2 = nn.Linear(d_ff, d_model)

    def forward(self, x: Tensor) -> Tensor:
        return self.lin2(self.drop(self.act(self.lin1(x))))

    def count(self, tally: OpTally, n_tokens: int) -> None:
        tally.linear("ffn", n_tokens, self.d_model, self.d_ff)
        tally.elementwise("ffn_activation", n_tokens * self.d_ff)
        tally.linear("ffn", n_tokens, self.d_ff, self.d_model)


class GatedFeedForward(FeedForwardBlock):
    """Gated FFN of NLEformer (Shi et al., Opt. Express 34, 35272, Eqs. 11-14).

    ``U = H W_u + b_u`` with ``W_u`` of size ``d x 2M``; ``U = [A, G]``;
    ``F = A * GELU(G)``; output ``Dropout(F) W_d + b_d`` with ``W_d`` of size
    ``M x d``. NLEformer uses ``M = 2d``; its conventional-Transformer baseline
    uses the same form with ``M = 4d`` (Table 3 parameter difference).
    """

    kind: ClassVar[str] = "gated"

    def __init__(self, d_model: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.d_model, self.hidden = d_model, hidden
        self.up = nn.Linear(d_model, 2 * hidden)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.down = nn.Linear(hidden, d_model)

    def forward(self, x: Tensor) -> Tensor:
        a, g = self.up(x).chunk(2, dim=-1)
        return self.down(self.drop(a * self.act(g)))

    def count(self, tally: OpTally, n_tokens: int) -> None:
        tally.linear("ffn", n_tokens, self.d_model, 2 * self.hidden)
        tally.elementwise("ffn_activation", n_tokens * self.hidden)
        tally.elementwise("ffn_gate", n_tokens * self.hidden, mults=1)
        tally.linear("ffn", n_tokens, self.hidden, self.d_model)
