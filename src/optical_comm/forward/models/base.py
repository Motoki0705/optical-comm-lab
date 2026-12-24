"""Contract of learned span surrogates (docs/forward/README.md §4).

A *windowed* surrogate sees ``left + out + right`` symbol time steps of the span
input and returns the ``out`` central symbol time steps of its target. One time
step is one symbol: ``sps`` samples x (Re X, Im X, Re Y, Im Y) = ``4 sps`` real
features (Shi et al., arXiv:2501.07830v3, Eq. (11)). Windows are cyclic within a
frame (the reference is periodic) and never cross frames or splits. For
``requires_power`` models only, append one nominal launch power in mW per
time step to the input. Outputs always contain only the waveform.

Classes with ``polarizations = 1`` see and return X only: ``[1, n]`` fields and
``2 sps`` real features per symbol. The wrappers in ``forward.surrogate`` drop and
restore the empty Y of the link.

Coordinates (both in units of the fixed scale ``s = sqrt(P̄/2)``):

* ``fdd = False`` (pure data-driven): target ``sqrt(G) y_k / s``;
* ``fdd = True``: target ``L⁻¹(y_k) / s`` for the lossy linear operator in
  ``ForwardLink``. Equivalently, invert dispersion on ``sqrt(G) y_k``. The
  physical output is ``L(s target)`` (one linear step), computed by
  :mod:`optical_comm.forward.surrogate`.

A ``kind = "link"`` window model maps launch to reception, with linear ASE
restored externally for the direct BiLSTM and generated internally for CGAN.

A *field* surrogate (``kind = "field"``, e.g. Learned SSFM) maps the whole
normalized frame ``[2, n]`` (complex) to the target instead of windows.

``op_count()`` returns the real multiplications of **one window or frame** of the
network itself under the rules of :mod:`optical_comm.forward.complexity`; the
FDD linear step, scaling and gain are added by the surrogate wrapper.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any, ClassVar, Literal

import torch
from torch import Tensor, nn

Kind = Literal["window", "field", "link"]


@dataclass(frozen=True)
class SpanContext:
    """Symbol time steps a windowed surrogate needs around the block it outputs."""

    left: int
    out: int
    right: int

    def __post_init__(self) -> None:
        if min(self.left, self.right) < 0 or self.out < 1:
            raise ValueError("need left, right >= 0 and out >= 1")

    @property
    def length(self) -> int:
        return self.left + self.out + self.right


@dataclass(frozen=True)
class WindowOps:
    """Operation counts of one window or one full frame (network only)."""

    real_mults: float  # counted multiplications (matmul MACs + element-wise products)
    nonlinear_evals: float  # sigmoid/tanh/GELU/exp evaluations (not multiplications)
    params: int
    out: int
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SpanSurrogate(nn.Module):
    """Base class of learned span maps; subclasses set ``config`` and implement the maps."""

    kind: ClassVar[Kind] = "window"
    name: ClassVar[str] = ""
    requires_power: ClassVar[bool] = False
    input_dtype: ClassVar[torch.dtype] = torch.complex64
    polarizations: ClassVar[int] = 2

    def __init__(self, config: Any, sps: int) -> None:
        super().__init__()
        self.config = config
        self.sps = sps

    @property
    def features(self) -> int:
        return 2 * self.polarizations * self.sps

    @property
    def fdd(self) -> bool:
        return bool(getattr(self.config, "fdd", False))

    def context(self) -> SpanContext:  # windowed surrogates
        raise NotImplementedError

    def forward(self, x: Tensor) -> Tensor:
        """Window: [B, L, features + requires_power] -> [B, out, features]. Field: [2, n]."""
        raise NotImplementedError

    def loss(self, predicted: Tensor, target: Tensor) -> Tensor:
        """Training loss of normalized waveforms."""
        return nn.functional.mse_loss(predicted, target)

    def op_count(self) -> WindowOps:
        raise NotImplementedError

    def inference_map(self, n_symbols: int) -> Callable[[Tensor], Tensor]:
        """Freeze any input-independent factors before propagation and timing."""
        return self

    def span_rules(
        self, n_symbols: int, n_spans: int
    ) -> Callable[[int], Callable[[Tensor], Tensor]]:
        """Look up the frozen map of a span. By default one rule serves every index."""
        rule = self.inference_map(n_symbols)
        return lambda index: rule

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


@dataclass(frozen=True)
class FieldConfig:
    """Train on padded pieces. Evaluation always uses one full, periodic frame."""

    fdd: bool = False
    block: int = 512
    pad: int = 64


class FieldSpan(SpanSurrogate):
    kind: ClassVar[Kind] = "field"

    def context(self) -> SpanContext:
        """Training crop. The inference length comes from the actual input field."""
        return SpanContext(self.config.pad, self.config.block, self.config.pad)

    def op_count(self, n_symbols: int = 65_536) -> WindowOps:
        """Count one inference frame, defaulting to the common test length (§3).

        The padded training crops need not be radix-2. The link always passes
        the actual inference length here, independently of the training crop.
        """
        return self._frame_ops(n_symbols)

    def _frame_ops(self, n_symbols: int) -> WindowOps:
        raise NotImplementedError


# ----------------------------------------------------------------------- features
def field_to_steps(field: Tensor, sps: int) -> Tensor:
    """Complex ``[..., 2, N sps]`` -> real ``[..., N, 4 sps]``.

    Per symbol: ``sps`` samples x (Re X, Im X, Re Y, Im Y), sample-major. A field with
    one row (X only) gives ``[..., N, 2 sps]``.
    """
    *lead, pols, n = field.shape
    if pols not in (1, 2) or n % sps:
        raise ValueError("field must be [..., 2, N * sps], or [..., 1, N * sps] for X only")
    rows = [part for p in range(pols) for part in (field[..., p, :].real, field[..., p, :].imag)]
    parts = torch.stack(rows, dim=-1)  # [..., N sps, 2 pols]
    return parts.reshape(*lead, n // sps, 2 * pols * sps)


def steps_to_field(steps: Tensor, sps: int) -> Tensor:
    """Inverse of :func:`field_to_steps` (complex64 for float32 input)."""
    *lead, n_sym, feat = steps.shape
    if feat not in (2 * sps, 4 * sps):
        raise ValueError("last dimension must be 4 * sps, or 2 * sps for X only")
    parts = steps.reshape(*lead, n_sym * sps, feat // sps)
    rows = [torch.complex(parts[..., i], parts[..., i + 1]) for i in range(0, parts.shape[-1], 2)]
    return torch.stack(rows, dim=-2)


def cyclic_windows(
    steps: Tensor, starts: Tensor, ctx: SpanContext, power_mw: Tensor | None = None
) -> Tensor:
    """Windows ``[B, L, F]`` of ``steps`` ``[S, N, F]`` at ``starts`` ``[B, 2]`` (sequence, start).

    ``starts[:, 1]`` is the first *output* time step; the window begins ``ctx.left``
    earlier and wraps around within the same sequence (frame and span).
    If supplied, append one nominal power per sequence as a constant feature.
    """
    n = steps.shape[1]
    offsets = torch.arange(-ctx.left, ctx.out + ctx.right, device=steps.device)
    index = (starts[:, 1:2] + offsets) % n
    windows = steps[starts[:, 0:1], index]
    if power_mw is None:
        return windows
    if power_mw.shape != (steps.shape[0],):
        raise ValueError("expected one launch power per sequence")
    power = power_mw[starts[:, 0], None, None]
    return torch.cat((windows, power.expand(-1, ctx.length, -1)), dim=-1)


# ----------------------------------------------------------------------- op counting
def lstm_ops(
    length: int, inputs: int, hidden: int, layers: int, bidirectional: bool
) -> tuple[float, float]:
    """(multiplications, nonlinear evaluations) of a stacked LSTM over ``length`` steps.

    Per step and direction: gates ``4h (in + h)`` MACs, ``c = f c + i g`` and
    ``h = o tanh(c)`` (3h products); 3h sigmoid and 2h tanh evaluations.
    """
    directions = 2 if bidirectional else 1
    mults = evals = 0.0
    size = inputs
    for _ in range(layers):
        mults += directions * length * (4 * hidden * (size + hidden) + 3 * hidden)
        evals += directions * length * 5 * hidden
        size = directions * hidden
    return mults, evals


def linear_ops(rows: int, inputs: int, outputs: int) -> float:
    """MACs of a dense layer applied to ``rows`` vectors."""
    return float(rows * inputs * outputs)
