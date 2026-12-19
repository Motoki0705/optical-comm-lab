"""Receiver-side triplet-feature NN (Zhang et al., Nat. Commun. 10:3033, 2019).

For the X polarization at position ``k`` (Eq. 2)::

    T_mn = H_{n+k} H*_{m+n+k} H_{m+k} + V_{n+k} V*_{m+n+k} H_{m+k}
         = (H_{n+k} H*_{m+n+k} + V_{n+k} V*_{m+n+k}) H_{m+k}

over the index set of Eq. 4 (see :class:`TripletNnConfig`). The real and
imaginary parts (``2 Nt`` inputs) feed ``2 -> 10`` Leaky-ReLU hidden layers,
dropout 0.5 after the second, and 2 outputs: the distortion of the X symbol
(Fig. 4). Y uses the same weights on the XY-swapped window (the paper's
convention). Features are built with gathered complex tensors on the model's
device, no loop over positions.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import Tensor, nn

from optical_comm.models.base import ContextSpec
from optical_comm.models.mlp.window import Tally, WindowEqualizer, init_dense
from optical_comm.models.registry import register_model
from optical_comm.models.triplet_nn.config import TripletNnConfig


def triplet_indices(length: int, rho: float) -> np.ndarray:
    """``(m, n)`` pairs ``[Nt, 2]`` of Eq. 4, ordered by ``m`` then ``n``."""
    half, ceil_half = length // 2, math.ceil(length / 2)
    pairs: list[tuple[int, int]] = []
    for m in range(-half, half + 1):
        n_max = half if m == 0 else min(math.floor(rho * ceil_half / abs(m)), half)
        pairs.extend((m, n) for n in range(-n_max, n_max + 1))
    return np.asarray(pairs, dtype=np.int64)


def triplet_features(x: Tensor, idx_n: Tensor, idx_mn: Tensor, idx_m: Tensor) -> Tensor:
    """X-polarization triplets of windows ``[B, L_in, 4]`` -> ``[B, 2 Nt]`` (real, then imag).

    Index tensors are absolute window positions of ``n + k``, ``m + n + k`` and ``m + k``.
    """
    h = torch.complex(x[..., 0], x[..., 1])
    v = torch.complex(x[..., 2], x[..., 3])
    t = (h[:, idx_n] * h[:, idx_mn].conj() + v[:, idx_n] * v[:, idx_mn].conj()) * h[:, idx_m]
    return torch.cat([t.real, t.imag], dim=-1)


@register_model("triplet_nn", TripletNnConfig)
class TripletNnEqualizer(WindowEqualizer):
    """Triplet features of the recovered position -> small Leaky-ReLU network -> distortion."""

    idx_n: Tensor
    idx_mn: Tensor
    idx_m: Tensor

    def __init__(self, config: TripletNnConfig) -> None:
        pairs = triplet_indices(config.triplet_length, config.rho)
        m, n = pairs[:, 0], pairs[:, 1]
        reach = int(np.max(np.abs(np.concatenate([m, n, m + n]))))
        super().__init__(config, ContextSpec(reach, 1, reach), "swap", "distortion")
        self.n_triplets = len(pairs)
        for name, offsets in (("idx_n", n), ("idx_mn", m + n), ("idx_m", m)):
            self.register_buffer(name, torch.as_tensor(reach + offsets), persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(2 * self.n_triplets, config.hidden1),
            nn.LeakyReLU(config.leaky_slope),
            nn.Linear(config.hidden1, config.hidden2),
            nn.LeakyReLU(config.leaky_slope),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden2, 2),
        )
        init_dense(self)

    def features(self, x: Tensor) -> Tensor:
        return triplet_features(x, self.idx_n, self.idx_mn, self.idx_m)

    def network(self, x: Tensor) -> Tensor:
        out: Tensor = self.mlp(self.features(x))
        return out

    def count(self, tally: Tally) -> None:
        nt, cfg = self.n_triplets, self.config
        # 3 complex products per triplet in the factored form (4 real mults, 2 adds each)
        # plus the complex sum of the two polarization terms
        tally.add("triplet_generation", 12 * nt, flops=3 * 6 * nt + 2 * nt)
        tally.linear("dense1", 1, 2 * nt, cfg.hidden1)
        tally.linear("dense2", 1, cfg.hidden1, cfg.hidden2)
        tally.linear("dense3", 1, cfg.hidden2, 2)
        tally.add("leaky_relu", 0, flops=cfg.hidden1 + cfg.hidden2)

    def op_notes(self) -> list[str]:
        nt = self.n_triplets
        return [
            f"Nt={nt} (L={self.config.triplet_length}, rho={self.config.rho}); "
            f"paper Eq. 6 RMPS = 4Nt + 42 = {4 * nt + 42} per symbol excludes triplet generation "
            "(treated as LUT) and adds 2 beyond the dense layers (4Nt + 40)",
            "triplet generation counted as 12 real mults per triplet per window, no reuse across "
            "windows",
        ]
