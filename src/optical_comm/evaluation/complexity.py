"""Theoretical complexity of an equalizer from its declared ``OpCount``.

Conventions (see ``docs/evaluation/README.md``): counts are per recovered
*position*, i.e. one dual-polarization symbol pair, including feature extraction;
a complex multiplication counts as 4 real multiplications. The per
single-polarization symbol figure (half the per-position value) is reported for
comparison with papers that count that way.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from optical_comm.data.windowing import method_name
from optical_comm.models.base import Equalizer


def summarize(model: Equalizer) -> dict[str, Any]:
    spec = model.context_spec()
    ops = model.op_count()
    if ops.out != spec.out:
        raise ValueError(f"OpCount.out={ops.out} differs from ContextSpec.out={spec.out}")
    per_position = ops.per_symbol()
    counted = sum(p.numel() for p in model.parameters())
    return {
        "method": method_name(model),
        "class": f"{type(model).__module__}.{type(model).__qualname__}",
        "context": asdict(spec),
        "input_length": spec.length,
        "lookahead_positions": spec.lookahead,
        "op_count_per_window": asdict(ops),
        **per_position,
        "rmps_theoretical_per_pol_symbol": per_position["rmps_theoretical"] / 2,
        "rmps_executed_per_pol_symbol": per_position["rmps_executed"] / 2,
        "params": ops.params,
        "params_counted": counted,
        "params_consistent": counted == ops.params,
        "notes": ops.notes,
    }
