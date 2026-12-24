"""Where a finished equalizer helps, where it does not, and which symbols it reads.

Calculations only. ``before`` is the DSP-only output of the same symbols, so
``tx - before`` is the correction a method would have to apply.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from optical_comm.models.base import ContextSpec
from optical_comm.visualization.residual import boundary_distance

SIZE_QUANTILES = (0.0, 0.25, 0.5, 0.75, 0.9, 0.97, 0.99, 0.999, 1.0)


@dataclass(frozen=True)
class Score:
    """Q of one evaluation with the 95 % range that counts bit errors as independent."""

    q_db: float
    is_lower_bound: bool  # no bit error was counted
    low: float
    high: float | None

    @classmethod
    def read(cls, metrics: Mapping[str, Any]) -> Score:
        total = metrics["ber"]["total"]
        return cls(
            metrics["q_db"],
            metrics["q_is_lower_bound"],
            total["q_db_ci_low"],
            total["q_db_ci_high"],
        )

    @property
    def text(self) -> str:
        return f"{'≥' if self.is_lower_bound else ''}{self.q_db:.1f}"

    def record(self) -> dict[str, Any]:
        return {
            "q_db": self.q_db,
            "q_is_lower_bound": self.is_lower_bound,
            "q_db_ci": [self.low, self.high],
        }


@dataclass(frozen=True)
class Correction:
    """Needed and applied correction, grouped by the size of the needed one.

    Sizes are in units of the distance to the decision boundary.
    """

    size: np.ndarray  # RMS of the needed correction
    count: np.ndarray
    applied: np.ndarray  # component along the needed one, 1 = exactly enough
    remaining: np.ndarray  # RMS of the error that is left
    worse: np.ndarray  # share of symbols that ended farther from the sent point


def correction(
    output: np.ndarray,
    before: np.ndarray,
    tx: np.ndarray,
    order: int,
    quantiles: Sequence[float] = SIZE_QUANTILES,
) -> Correction:
    unit = 1 / float(boundary_distance(np.ones(1, complex), order)[0, 0])
    needed, done = (tx - before).ravel() / unit, (output - before).ravel() / unit
    size, left = np.abs(needed), np.abs(needed - done)
    edges = np.quantile(size, quantiles[1:-1])
    group, n = np.searchsorted(edges, size, side="left"), len(quantiles) - 1

    def total(values: np.ndarray) -> np.ndarray:
        return np.bincount(group, values, minlength=n)

    count, energy = np.bincount(group, minlength=n), total(size**2)
    if not count.all():
        raise ValueError("too few symbols for these groups")
    return Correction(
        np.sqrt(energy / count),
        count,
        total((done * needed.conj()).real) / energy,
        np.sqrt(total(left**2) / count),
        total((left > size).astype(float)) / count,
    )


def influence(model: torch.nn.Module, windows: torch.Tensor, output: int) -> np.ndarray:
    """How far small independent noise on each input position moves one output symbol.

    ``windows`` is ``[B, W, 4]`` in the model's own scale, ``output`` a position of the
    recovered block. Returns the squared gradient per input position, averaged over
    the windows, as shares that add up to 1.
    """
    x = windows.detach().clone().requires_grad_()
    was_training = model.training
    model.eval()
    energy = torch.zeros(x.shape[1], dtype=torch.float64)
    try:
        # cuDNN has no backward pass for recurrent layers in evaluation mode.
        with torch.backends.cudnn.flags(enabled=False):
            y = model(x)[:, output]
            for k in range(y.shape[-1]):
                (grad,) = torch.autograd.grad(y[:, k].sum(), x, retain_graph=k + 1 < y.shape[-1])
                energy += grad.double().square().sum(-1).mean(0).cpu()
    finally:
        model.train(was_training)
    if not float(energy.sum()) > 0:
        raise ValueError("the output does not depend on the input")
    return (energy / energy.sum()).numpy()


@dataclass(frozen=True)
class Reach:
    """Influence of the neighbours by distance from the recovered symbol."""

    offset: np.ndarray  # input position minus recovered position
    share: np.ndarray  # adds up to 1, the symbol itself included

    @classmethod
    def of(cls, share: np.ndarray, context: ContextSpec, output: int) -> Reach:
        if share.size != context.left + context.out + context.right:
            raise ValueError("one share per input position is required")
        return cls(np.arange(share.size) - context.left - output, share)

    @property
    def own(self) -> float:
        return float(self.share[self.offset == 0].sum())

    def within(self, reach: int) -> float:
        """Share of the neighbours' influence that comes from ``|offset| <= reach``."""
        near = (np.abs(self.offset) <= reach) & (self.offset != 0)
        return float(self.share[near].sum() / self.share[self.offset != 0].sum())

    def covering(self, part: float) -> int:
        """Smallest reach that holds ``part`` of the neighbours' influence."""
        return next(r for r in range(1, self.share.size + 1) if self.within(r) >= part - 1e-12)
