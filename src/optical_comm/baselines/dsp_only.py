"""Common-DSP-only reference: the recovered symbols are the receiver DSP output.

Every ΔQ is measured against this method on the same data and positions.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from optical_comm.data.schema import InputView, RecoveredSymbols

METHOD = "dsp_only"


def recover(inputs: InputView) -> RecoveredSymbols:
    """Return ``rx`` unchanged at every eval position (NaN elsewhere)."""
    if not isinstance(inputs, InputView):
        raise TypeError("dsp_only.recover needs a label-free InputView; pass split.inputs()")
    symbols = np.where(inputs.eval_mask[:, None, :], inputs.rx, np.nan).astype(np.complex64)
    return RecoveredSymbols(
        symbols=symbols,
        coverage=inputs.eval_mask.copy(),
        meta={
            "dataset_id": inputs.dataset_id,
            "split": inputs.split,
            "power_dbm": inputs.power_dbm,
            "method": METHOD,
        },
    )


def complexity() -> dict[str, Any]:
    """No operations beyond the common receiver DSP shared by all methods."""
    return {
        "method": METHOD,
        "rmps_theoretical": 0.0,
        "rmps_executed": 0.0,
        "flops_per_symbol": 0.0,
        "params": 0,
        "lookahead_positions": 0,
        "notes": "common receiver DSP only; its cost is shared by every method and not counted",
    }
