"""Configuration of the triplet-feature NN."""

from __future__ import annotations

import math
from dataclasses import dataclass

from optical_comm.models.mlp.window import check_fields


@dataclass(frozen=True)
class TripletNnConfig:
    """Paper-1 architecture (Fig. 4); the same values serve the common track.

    Triplet indices ``(m, n)`` follow Eq. 4: ``|m| <= L/2`` and
    ``|n| <= min(rho * ceil(L/2) / |m|, L/2)`` with no hyperbolic bound for
    ``m = 0`` (the limit ``|m| -> 0``), so ``m = 0`` and ``n = 0`` rows are
    both kept in full. ``L = 150``, ``rho = 1.27`` give ``Nt = 1929``.
    """

    triplet_length: int = 150
    rho: float = 1.27
    hidden1: int = 2
    hidden2: int = 10
    leaky_slope: float = 0.01
    dropout: float = 0.5

    def __post_init__(self) -> None:
        check_fields(self, {}, ("triplet_length", "hidden1", "hidden2"))
        if not (isinstance(self.rho, int | float) and math.isfinite(self.rho) and self.rho > 0):
            raise ValueError("rho must be a positive number")
        if not 0.0 <= float(self.leaky_slope) < 1.0:
            raise ValueError("leaky_slope must be in [0, 1)")
        if not 0.0 <= float(self.dropout) < 1.0:
            raise ValueError("dropout must be in [0, 1)")
