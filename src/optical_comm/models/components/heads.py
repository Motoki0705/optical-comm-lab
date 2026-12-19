"""Output heads mapping encoder tokens to the ``out`` recovered positions."""

from __future__ import annotations

from torch import Tensor, nn

from optical_comm.models.components.ops import OpTally


class PositionHead(nn.Module):
    """Per-position ``Linear(d_model, n_out)`` on tokens ``c0 ... c0 + out - 1``.

    With ``out = 1`` this is the centre-token head (LTNE).
    """

    def __init__(self, d_model: int, n_out: int, *, center0: int, out: int, n_tokens: int) -> None:
        super().__init__()
        if center0 < 0 or center0 + out > n_tokens:
            raise ValueError(
                f"output tokens [{center0}, {center0 + out}) fall outside {n_tokens} tokens"
            )
        self.center0, self.out, self.d_model, self.n_out = center0, out, d_model, n_out
        self.proj = nn.Linear(d_model, n_out)

    def forward(self, tokens: Tensor) -> Tensor:
        return self.proj(tokens[:, self.center0 : self.center0 + self.out])

    def count(self, tally: OpTally) -> None:
        tally.linear("head", self.out, self.d_model, self.n_out)


class WindowHead(nn.Module):
    """Hamgini et al. head: concatenate ``W = 2w + 1`` tokens around each output.

    ``W * d_model -> hidden1 -> hidden2 -> n_out`` with LeakyReLU(0.2) between
    layers (paper: ``W d_model -> 2 -> 10 -> 2``).
    """

    def __init__(
        self,
        d_model: int,
        n_out: int,
        *,
        window: int,
        hidden1: int,
        hidden2: int,
        center0: int,
        out: int,
        n_tokens: int,
    ) -> None:
        super().__init__()
        half = window // 2
        if center0 - half < 0 or center0 + out - 1 + half > n_tokens - 1:
            raise ValueError(
                f"window head W={window} around tokens [{center0}, {center0 + out}) needs "
                f"tokens outside [0, {n_tokens}); enlarge left/right"
            )
        self.window, self.center0, self.out = window, center0, out
        self.d_model, self.hidden1, self.hidden2, self.n_out = d_model, hidden1, hidden2, n_out
        self.mlp = nn.Sequential(
            nn.Linear(window * d_model, hidden1),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden1, hidden2),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden2, n_out),
        )

    def forward(self, tokens: Tensor) -> Tensor:
        start = self.center0 - self.window // 2
        windows = tokens.unfold(1, self.window, 1)[:, start : start + self.out]  # [B,out,d,W]
        flat = windows.transpose(2, 3).reshape(tokens.shape[0], self.out, -1)
        return self.mlp(flat)

    def count(self, tally: OpTally) -> None:
        tally.linear("head", self.out, self.window * self.d_model, self.hidden1)
        tally.linear("head", self.out, self.hidden1, self.hidden2)
        tally.linear("head", self.out, self.hidden2, self.n_out)
        tally.elementwise("head_activation", self.out * (self.hidden1 + self.hidden2))


class FlattenHead(nn.Module):
    """Flatten all tokens and map them to ``out * n_out`` values (Gautam et al.)."""

    def __init__(self, d_model: int, n_out: int, *, out: int, n_tokens: int) -> None:
        super().__init__()
        self.d_model, self.n_out, self.out, self.n_tokens = d_model, n_out, out, n_tokens
        self.proj = nn.Linear(n_tokens * d_model, out * n_out)

    def forward(self, tokens: Tensor) -> Tensor:
        y = self.proj(tokens.reshape(tokens.shape[0], -1))
        return y.reshape(tokens.shape[0], self.out, self.n_out)

    def count(self, tally: OpTally) -> None:
        tally.linear("head", 1, self.n_tokens * self.d_model, self.out * self.n_out)


class ClsHead(nn.Module):
    """``Linear(d_model, n_out)`` on the prepended CLS token (NLEformer Eq. 16)."""

    def __init__(self, d_model: int, n_out: int) -> None:
        super().__init__()
        self.d_model, self.n_out = d_model, n_out
        self.proj = nn.Linear(d_model, n_out)

    def forward(self, tokens: Tensor) -> Tensor:
        return self.proj(tokens[:, :1])

    def count(self, tally: OpTally) -> None:
        tally.linear("head", 1, self.d_model, self.n_out)
