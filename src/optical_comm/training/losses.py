"""Training losses on the real ``[..., 4]`` layout ``(Re X, Im X, Re Y, Im Y)``.

- :func:`complex_mse` (default, every common-track run).
- :func:`gmi_loss`, the bit-wise GMI loss of Shi et al. (Opt. Express 34,
  35272, Eq. 25) used by the NLEformer paper-condition run: the mean over bits
  of ``log2(1 + exp((2b - 1) LLR))`` with exact log-sum-exp Gaussian LLRs over
  the M-QAM constellation. Choices recorded here (not stated in the paper):
  the noise variance is the batch residual MSE ``E|y - x|^2`` per complex
  symbol (both polarizations), detached from the graph so the loss cannot
  lower itself by inflating ``sigma^2``; the transmitted bits are the Gray
  labels of the targets (targets are exact constellation points).
  ``1 - gmi_loss`` is the GMI per bit with the evaluator's convention
  (:func:`optical_comm.evaluation.metrics.gmi_bitwise`).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import Tensor

from optical_comm.simulation.transmitter.modulation import constellation, labels_to_bits


def complex_mse(pred: Tensor, target: Tensor) -> Tensor:
    """``E|y - x|^2`` averaged over positions and both polarizations.

    Summing the 4 real channels gives ``|dX|^2 + |dY|^2`` per position; halving
    the mean averages over the two polarizations, matching
    :func:`optical_comm.evaluation.metrics.mse` on complex symbols.
    """
    if pred.shape != target.shape or pred.shape[-1] != 4:
        raise ValueError(f"expected matching [..., 4] tensors, got {pred.shape} and {target.shape}")
    return (pred - target).pow(2).sum(-1).mean() / 2


class GMILoss:
    """Bit-wise GMI loss for one M-QAM order; constellation tensors live on ``device``."""

    def __init__(self, order: int, device: torch.device | str = "cpu") -> None:
        points = constellation(order)
        self.order = order
        self.points = torch.tensor(
            np.stack([points.real, points.imag], axis=-1), dtype=torch.float32, device=device
        )  # [M, 2]
        self.point_bits = torch.from_numpy(
            labels_to_bits(np.arange(order), order).astype(np.bool_)
        ).to(device)  # [M, m]

    def __call__(self, pred: Tensor, target: Tensor) -> Tensor:
        if pred.shape != target.shape or pred.shape[-1] != 4:
            raise ValueError(f"expected matching [..., 4] tensors, got {pred.shape}/{target.shape}")
        y = pred.float().reshape(-1, 2)  # one row per (position, polarization)
        x = target.float().reshape(-1, 2)
        sigma2 = (y - x).pow(2).sum(-1).mean().detach().clamp_min(torch.finfo(torch.float32).tiny)
        labels = torch.cdist(x, self.points).argmin(dim=-1)
        bits = self.point_bits[labels]  # [K, m]
        metric = -torch.cdist(y, self.points).pow(2) / sigma2  # [K, M]
        ones = self.point_bits.T[None]  # [1, m, M]
        expanded = metric[:, None, :]
        neg_inf = torch.tensor(float("-inf"), device=metric.device)
        lse_one = torch.logsumexp(torch.where(ones, expanded, neg_inf), dim=-1)
        lse_zero = torch.logsumexp(torch.where(ones, neg_inf, expanded), dim=-1)
        llr = lse_zero - lse_one  # log P(b=0 | y) / P(b=1 | y)
        sign = bits.float() * 2 - 1
        return torch.nn.functional.softplus(sign * llr).mean() / float(np.log(2.0))


def gmi_loss(pred: Tensor, target: Tensor, order: int) -> Tensor:
    """Functional form of :class:`GMILoss` (builds the constellation each call)."""
    return GMILoss(order, pred.device)(pred, target)
