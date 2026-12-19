"""FAVOR+ bidirectional attention (Choromanski et al., ICLR 2021).

Positive orthogonal random features approximate the softmax kernel
``exp(q^T k / sqrt(d))``; the ``1/sqrt(d)`` is absorbed by scaling ``q`` and
``k`` with ``d^{-1/4}`` (official code: ``data_normalizer``)::

    phi(x) = m^{-1/2} (exp(w_i^T x - |x|^2 / 2 - max) + eps),  i = 1 ... m
    Att = D^{-1} Q'((K')^T V),  D = diag(Q'((K')^T 1))

The stabilizer follows google-research/performer ``fast_attention``: the
maximum is subtracted inside the exponential (per token for queries, over
tokens and features for keys; it cancels in the normalization) and
``eps = 1e-6`` is added. The maximum is detached (it is a numerical shift).

The projection ``[m, d]`` is a persistent buffer, so the features used at
evaluation are saved with the weights and test results are reproducible. In
training mode it is redrawn every ``redraw_interval`` forward calls (0 = never)
from the global CPU generator; the call counter is a persistent buffer, so an
exact resume continues the same schedule.
"""

from __future__ import annotations

from typing import Any, ClassVar

import torch
from torch import Tensor, nn

from optical_comm.models.components.attention.base import SelfAttention
from optical_comm.models.components.ops import OpTally


def gaussian_orthogonal_random_matrix(
    n_features: int, dim: int, *, orthogonal: bool = True
) -> Tensor:
    """``[m, d]`` projection: orthogonal ``d x d`` blocks, rows rescaled to Gaussian norms."""
    if not orthogonal:
        return torch.randn(n_features, dim)
    blocks: list[Tensor] = []
    remaining = n_features
    while remaining > 0:
        q, _ = torch.linalg.qr(torch.randn(dim, dim))
        rows = q.T
        blocks.append(rows[: min(dim, remaining)])
        remaining -= dim
    matrix = torch.cat(blocks)
    multiplier = torch.randn(n_features, dim).norm(dim=1)
    return multiplier[:, None] * matrix


def positive_random_features(
    x: Tensor, projection: Tensor, *, is_query: bool, eps: float = 1e-6
) -> Tensor:
    """``phi+(x)`` for ``x [..., N, d]`` and ``projection [m, d]`` -> ``[..., N, m]``."""
    d = x.shape[-1]
    m = projection.shape[0]
    normalizer = d**-0.25
    ratio = m**-0.5
    xd = (normalizer * x) @ projection.T.to(x.dtype)
    diag = (x * x).sum(dim=-1, keepdim=True) * (0.5 * normalizer**2)
    if is_query:
        shift = xd.amax(dim=-1, keepdim=True)
    else:
        shift = xd.amax(dim=(-2, -1), keepdim=True)
    return ratio * (torch.exp(xd - diag - shift.detach()) + eps)


class FavorAttention(SelfAttention):
    """Bidirectional FAVOR+ attention replacing exact softmax attention."""

    kind: ClassVar[str] = "favor"

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        head_dim: int,
        *,
        n_features: int,
        redraw_interval: int = 1000,
        orthogonal: bool = True,
        stabilizer: float = 1e-6,
        bias: bool = True,
    ) -> None:
        super().__init__(d_model, n_heads, head_dim, bias=bias)
        if n_features < 1 or redraw_interval < 0 or stabilizer < 0:
            raise ValueError("need n_features >= 1, redraw_interval >= 0, stabilizer >= 0")
        self.n_features = n_features
        self.redraw_interval = redraw_interval
        self.orthogonal = orthogonal
        self.stabilizer = stabilizer
        self.projection: Tensor
        self.calls: Tensor
        self.register_buffer(
            "projection",
            gaussian_orthogonal_random_matrix(n_features, head_dim, orthogonal=orthogonal),
        )
        self.register_buffer("calls", torch.zeros((), dtype=torch.int64))
        self._calls_cache: int | None = None
        self.register_load_state_dict_post_hook(_forget_call_cache)

    @torch.no_grad()
    def redraw(self) -> None:
        fresh = gaussian_orthogonal_random_matrix(
            self.n_features, self.head_dim, orthogonal=self.orthogonal
        )
        self.projection.copy_(fresh.to(self.projection.device))

    def _tick(self) -> None:
        if self._calls_cache is None:
            self._calls_cache = int(self.calls)
        if self._calls_cache > 0 and self._calls_cache % self.redraw_interval == 0:
            self.redraw()
        self._calls_cache += 1
        self.calls.add_(1)

    def forward(self, x: Tensor) -> Tensor:
        if self.training and self.redraw_interval > 0:
            self._tick()
        q, k, v = self.project(x)
        qp = positive_random_features(q, self.projection, is_query=True, eps=self.stabilizer)
        kp = positive_random_features(k, self.projection, is_query=False, eps=self.stabilizer)
        kv = kp.transpose(-2, -1) @ v  # [B, h, m, dh]
        numerator = qp @ kv  # [B, h, N, dh]
        denominator = qp @ kp.sum(dim=-2).unsqueeze(-1)  # [B, h, N, 1]
        return self.merge(numerator / denominator)

    def count(self, tally: OpTally, n_tokens: int) -> None:
        """Per head: ``4 N m d + 3 N m + 3 N d`` theoretical (ledger No. 8 plus the norms).

        ``2 N m d`` feature projections, ``2 N d`` squared norms, ``2 N m``
        exponentials, ``N m d`` for ``K'^T V`` and for ``Q'(K'^T V)``, ``N m``
        for the denominator, ``N d`` divisions. Executed adds the ``d^{-1/4}``
        scaling (``2 N d``) and the ``m^{-1/2}`` ratio (``2 N m``), which cancel
        or fold into the projection in theory.
        """
        self.count_projections(tally, n_tokens)
        n, m, d, h = n_tokens, self.n_features, self.head_dim, self.n_heads
        theoretical = 4 * n * m * d + 3 * n * m + 3 * n * d
        executed = theoretical + 2 * n * d + 2 * n * m
        # MACs (4 N m d + N m) x 2; exp, shifts, eps, ratio 10 N m; norms, scaling, division 7 N d
        flops = 2 * (4 * n * m * d + n * m) + 10 * n * m + 7 * n * d
        tally.add("attention_core", h * theoretical, executed=h * executed, flops=h * flops)


def _forget_call_cache(module: nn.Module, incompatible_keys: Any) -> None:
    if isinstance(module, FavorAttention):
        module._calls_cache = None
