"""Operation tally shared by the encoder components.

Conventions (one input window, one pass of the network):

- ``theoretical`` follows the papers' RMPS convention: real multiplications
  of every dense product, feature construction included; a softmax costs
  3 per score (scale, exp, normalization; Hamgini et al. Eq. 6); activation
  functions are not counted (Freire et al., Hamgini et al.); LayerNorm costs
  3 per element (square, normalization, gain).
- ``executed`` is what the implementation performs, e.g. the dense score
  matrix that is masked afterwards, or scalings folded away in theory.
- ``flops`` counts a multiply-accumulate as 2 and every elementwise
  operation (bias, residual, activation, softmax step) as 1.
"""

from __future__ import annotations

from dataclasses import dataclass, field

CONVENTION = (
    "per window; complex mult = 4 real mults; dense products counted exactly; "
    "softmax 3 mults/score (Eq. 6 convention); activations excluded from mults; "
    "LayerNorm 3 mults/element; FLOPs = 2 per MAC + 1 per elementwise op"
)


@dataclass
class OpTally:
    """Running totals with a per-component breakdown."""

    theoretical: float = 0.0
    executed: float = 0.0
    flops: float = 0.0
    breakdown: dict[str, list[float]] = field(default_factory=dict)

    def add(self, name: str, mults: float, *, flops: float, executed: float | None = None) -> None:
        run = mults if executed is None else executed
        self.theoretical += mults
        self.executed += run
        self.flops += flops
        entry = self.breakdown.setdefault(name, [0.0, 0.0, 0.0])
        entry[0] += mults
        entry[1] += run
        entry[2] += flops

    def linear(
        self, name: str, rows: int, in_features: int, out_features: int, *, bias: bool = True
    ) -> None:
        """Dense layer applied to ``rows`` vectors."""
        mults = rows * in_features * out_features
        self.add(name, mults, flops=2 * mults + (rows * out_features if bias else 0))

    def elementwise(self, name: str, count: int, *, mults: int = 0, flops: int = 1) -> None:
        self.add(name, count * mults, flops=count * flops)

    def layer_norm(self, name: str, rows: int, width: int) -> None:
        self.add(name, 3 * rows * width, flops=8 * rows * width)

    def scaled(self, factor: int) -> OpTally:
        return OpTally(
            theoretical=self.theoretical * factor,
            executed=self.executed * factor,
            flops=self.flops * factor,
            breakdown={k: [v * factor for v in vals] for k, vals in self.breakdown.items()},
        )

    def summary(self, top: int = 8) -> str:
        """Short breakdown of the theoretical multiplications for ``OpCount.notes``."""
        items = sorted(self.breakdown.items(), key=lambda kv: -kv[1][0])
        shown = ", ".join(f"{k}={v[0]:.4g}" for k, v in items[:top] if v[0] > 0)
        return f"theoretical mults by component: {shown}"
