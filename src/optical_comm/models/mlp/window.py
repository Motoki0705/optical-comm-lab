"""Shared base of the single-output window equalizers (mlp, triplet_nn, bilstm, cnn, cnn_bilstm).

A window ``[B, L_in, 4]`` (channels ``Re X, Im X, Re Y, Im Y``) around one
recovered dual-polarization position goes through :meth:`WindowEqualizer.network`:

- ``joint``: 4 outputs, both polarizations of the recovered position at once.
- ``swap``: 2 outputs for the own (first) polarization. X is recovered from
  ``(X, Y)`` and Y from the XY-swapped window ``(Y, X)`` with the same weights
  (papers 1, 2, 3 and 7 recover one polarization). Both passes run as one batch.

Operation counts (one window = one recovered DP position, both passes):
``theoretical`` follows the papers' RMPS convention (dense products exactly,
feature generation included, activation functions excluded as in Freire et al.
Eq. 10); ``executed`` is what this implementation performs; FLOPs count a
multiply-accumulate as 2 and every elementwise operation as 1.

Weights are initialised from the global torch RNG: Xavier-uniform for linear
and convolution layers with zero biases (the convention of the Transformer
family), recurrent layers keep the PyTorch default.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Literal

import torch
from torch import Tensor, nn

from optical_comm.models.base import ContextSpec, Equalizer, OpCount, OutputMode

Polarization = Literal["joint", "swap"]

CONVENTION = (
    "per window of one recovered DP position; dense products counted exactly; complex mult = "
    "4 real mults; activation functions excluded from mults (Freire et al. Eq. 10); "
    "FLOPs = 2 per MAC + 1 per elementwise op"
)


def check_fields(config: Any, choices: dict[str, tuple[str, ...]], positive: Iterable[str]) -> None:
    """Validate choice fields and positive integer fields of a config dataclass."""
    for name, allowed in choices.items():
        if getattr(config, name) not in allowed:
            raise ValueError(f"{name}={getattr(config, name)!r} is not one of {allowed}")
    for name in positive:
        value = getattr(config, name)
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{name} must be int, got {type(value).__name__}")
        if value < 1:
            raise ValueError(f"{name} must be positive")


def check_context(left: Any, right: Any) -> None:
    for name, value in (("left", left), ("right", right)):
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"{name} must be int, got {type(value).__name__}")
        if value < 0:
            raise ValueError(f"{name} must be non-negative")


@dataclass
class Tally:
    """Operation totals of one network pass with a per-component breakdown."""

    theoretical: float = 0.0
    executed: float = 0.0
    flops: float = 0.0
    parts: dict[str, float] = field(default_factory=dict)

    def add(self, name: str, mults: float, *, flops: float, executed: float | None = None) -> None:
        self.theoretical += mults
        self.executed += mults if executed is None else executed
        self.flops += flops
        self.parts[name] = self.parts.get(name, 0.0) + mults

    def linear(self, name: str, rows: int, n_in: int, n_out: int) -> None:
        """Dense layer with bias applied to ``rows`` vectors."""
        mults = rows * n_in * n_out
        self.add(name, mults, flops=2 * mults + rows * n_out)

    def summary(self) -> str:
        items = sorted(self.parts.items(), key=lambda kv: -kv[1])
        return "theoretical mults per pass: " + ", ".join(f"{k}={v:.6g}" for k, v in items)


def swap_polarizations(x: Tensor) -> Tensor:
    """``(Re X, Im X, Re Y, Im Y) -> (Re Y, Im Y, Re X, Im X)``."""
    return torch.cat([x[..., 2:], x[..., :2]], dim=-1)


class WindowEqualizer(Equalizer):
    """One recovered position per window; ``self.config`` is the only config attribute."""

    def __init__(
        self,
        config: Any,
        spec: ContextSpec,
        polarization: Polarization,
        output_mode: OutputMode,
    ) -> None:
        super().__init__()
        if spec.out != 1:
            raise ValueError("window equalizers recover one position per window")
        self.config = config
        # the contract's output_mode is a ClassVar; these models choose it per config
        setattr(self, "output_mode", output_mode)  # noqa: B010
        self.polarization = polarization
        self.n_outputs = 2 if polarization == "swap" else 4
        self._spec = spec

    # ------------------------------------------------------------ subclass
    def network(self, x: Tensor) -> Tensor:
        """One pass: ``[B, L_in, 4] -> [B, n_outputs]`` (own polarization first)."""
        raise NotImplementedError

    def count(self, tally: Tally) -> None:
        """Add the operations of one network pass on one window."""
        raise NotImplementedError

    def op_notes(self) -> list[str]:
        return []

    # ------------------------------------------------------------ contract
    def context_spec(self) -> ContextSpec:
        return self._spec

    def forward_raw(self, x: Tensor) -> Tensor:
        if self.polarization == "joint":
            return self.network(x).unsqueeze(1)
        y = self.network(torch.cat([x, swap_polarizations(x)], dim=0))
        y_x, y_y = y.chunk(2, dim=0)
        return torch.cat([y_x, y_y], dim=-1).unsqueeze(1)

    def op_count(self) -> OpCount:
        tally = Tally()
        self.count(tally)
        passes = 2 if self.polarization == "swap" else 1
        notes = [
            CONVENTION,
            f"{passes} network pass(es) per window ({self.polarization})"
            + ("; per single-polarization symbol divide by 2" if passes == 2 else ""),
            *self.op_notes(),
            tally.summary(),
        ]
        return OpCount(
            real_mults_theoretical=passes * tally.theoretical,
            real_mults_executed=passes * tally.executed,
            flops=passes * tally.flops,
            params=self.num_parameters(),
            out=1,
            notes="; ".join(notes),
        )

    @torch.no_grad()
    def describe(self) -> dict[str, Any]:
        info = super().describe()
        info.update(
            registry_name=getattr(type(self), "registry_name", None),
            config=dataclasses.asdict(self.config),
            polarization=self.polarization,
            op_count=self.op_count().to_dict(),
        )
        return info


@torch.no_grad()
def init_dense(module: nn.Module) -> None:
    """Xavier-uniform weights and zero biases for every linear and convolution layer."""
    for layer in module.modules():
        if isinstance(layer, nn.Linear | nn.Conv1d):
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
