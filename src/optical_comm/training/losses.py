"""Training loss on the real ``[..., 4]`` layout ``(Re X, Im X, Re Y, Im Y)``."""

from __future__ import annotations

from torch import Tensor


def complex_mse(pred: Tensor, target: Tensor) -> Tensor:
    """``E|y - x|^2`` averaged over positions and both polarizations.

    Summing the 4 real channels gives ``|dX|^2 + |dY|^2`` per position; halving
    the mean averages over the two polarizations, matching
    :func:`optical_comm.evaluation.metrics.mse` on complex symbols.
    """
    if pred.shape != target.shape or pred.shape[-1] != 4:
        raise ValueError(f"expected matching [..., 4] tensors, got {pred.shape} and {target.shape}")
    return (pred - target).pow(2).sum(-1).mean() / 2
