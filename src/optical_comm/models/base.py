"""Common equalizer contract shared by every learned model.

Every model receives a window of received dual-polarization symbols as real
tensors ``[batch, L_in, 4]`` with channels ``(Re X, Im X, Re Y, Im Y)`` and
returns recovered symbols ``[batch, out, 4]`` for the ``out`` positions that
follow ``left`` context positions. See ``docs/architecture/README.md``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import torch
from torch import Tensor, nn

OutputMode = Literal["symbol", "distortion"]


@dataclass(frozen=True)
class ContextSpec:
    """Positions a model needs around the block it recovers."""

    left: int
    out: int
    right: int

    def __post_init__(self) -> None:
        for name in ("left", "out", "right"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"ContextSpec.{name} must be int, got {type(value).__name__}")
        if self.left < 0 or self.right < 0:
            raise ValueError("ContextSpec.left/right must be non-negative")
        if self.out < 1:
            raise ValueError("ContextSpec.out must be at least 1")

    @property
    def length(self) -> int:
        """Input window length ``L_in = left + out + right``."""
        return self.left + self.out + self.right

    @property
    def lookahead(self) -> int:
        """Future positions needed beyond the last recovered position."""
        return self.right


@dataclass(frozen=True)
class OpCount:
    """Operation counts for one input window (feature extraction included).

    ``real_mults_theoretical`` follows the papers' RMPS convention (a complex
    multiplication counts as 4 real multiplications unless documented
    otherwise); ``real_mults_executed`` is what the implementation performs,
    e.g. a dense attention matrix that is masked afterwards.
    """

    real_mults_theoretical: float
    real_mults_executed: float
    flops: float
    params: int
    out: int
    notes: str = ""

    def per_symbol(self) -> dict[str, float]:
        return {
            "rmps_theoretical": self.real_mults_theoretical / self.out,
            "rmps_executed": self.real_mults_executed / self.out,
            "flops_per_symbol": self.flops / self.out,
        }

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), **self.per_symbol()}


class Equalizer(nn.Module):
    """Base class: validates shapes and applies the output mode."""

    # Class default; a model may set its own per instance (e.g. from its config).
    output_mode: OutputMode = "symbol"

    def context_spec(self) -> ContextSpec:
        raise NotImplementedError

    def forward_raw(self, x: Tensor) -> Tensor:
        """Model-specific computation: ``[B, L_in, 4] -> [B, out, 4]``.

        In ``distortion`` mode this returns the estimated distortion that is
        subtracted from the received symbols of the output block.
        """
        raise NotImplementedError

    def op_count(self) -> OpCount:
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        spec = self.context_spec()
        if x.ndim != 3 or x.shape[1] != spec.length or x.shape[2] != 4:
            raise ValueError(
                f"{type(self).__name__} expects input [B, {spec.length}, 4], got {tuple(x.shape)}"
            )
        y = self.forward_raw(x)
        expected = (x.shape[0], spec.out, 4)
        if tuple(y.shape) != expected:
            raise ValueError(
                f"{type(self).__name__} returned {tuple(y.shape)}, expected {expected}"
            )
        if self.output_mode == "distortion":
            return x[:, spec.left : spec.left + spec.out, :] - y
        if self.output_mode != "symbol":
            raise ValueError(f"unknown output_mode {self.output_mode!r}")
        return y

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @torch.no_grad()
    def describe(self) -> dict[str, Any]:
        spec = self.context_spec()
        return {
            "class": f"{type(self).__module__}.{type(self).__qualname__}",
            "output_mode": self.output_mode,
            "context": asdict(spec),
            "input_length": spec.length,
            "lookahead": spec.lookahead,
            "params": self.num_parameters(),
        }
