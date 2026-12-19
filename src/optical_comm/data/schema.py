"""Domain-agnostic containers for fixed datasets, model inputs and recovered symbols.

A *row* is one sequence a model processes (one single-carrier frame, or one OFDM
symbol in later work) and a *position* indexes symbols inside a row. Arrays use
the layout ``[rows, polarization, position]`` documented in
``docs/architecture/README.md`` section 2 and ``docs/dataset/README.md``.

Labels (``tx``, ``tx_bits``) live only in :class:`SequenceSplit`. Prediction code
receives an :class:`InputView`, which has no label fields at all.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np

SPLITS: tuple[str, ...] = ("train", "val", "test")
SCHEMA_VERSION = 1


def power_key(power_dbm: float) -> str:
    """Unambiguous directory name for a launch power, e.g. ``p+3.0dBm``.

    The shortest representation with 1 to 3 decimals that round-trips exactly is
    used; ``-0.0`` is written as ``+0.0``.
    """
    value = float(power_dbm) + 0.0
    for decimals in (1, 2, 3):
        text = f"{value:+.{decimals}f}"
        if float(text) == value:
            return f"p{text}dBm"
    raise ValueError(f"launch power {power_dbm!r} needs more than 3 decimals")


def _readonly(array: np.ndarray) -> np.ndarray:
    array = np.ascontiguousarray(array)
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class InputView:
    """Label-free view of a split: everything a model may see at inference."""

    rx: np.ndarray
    eval_mask: np.ndarray
    meta: Mapping[str, Any]
    rx_predsp: np.ndarray | None = None

    def __post_init__(self) -> None:
        if self.rx.ndim != 3 or self.rx.shape[1] != 2 or not np.iscomplexobj(self.rx):
            raise ValueError(f"rx must be complex [R, 2, N], got {self.rx.dtype} {self.rx.shape}")
        if self.eval_mask.dtype != np.bool_ or self.eval_mask.shape != (
            self.rx.shape[0],
            self.rx.shape[2],
        ):
            raise ValueError("eval_mask must be bool [R, N] matching rx")

    @property
    def dataset_id(self) -> str:
        return str(self.meta["dataset_id"])

    @property
    def split(self) -> str:
        return str(self.meta["split"])

    @property
    def power_dbm(self) -> float:
        return float(self.meta["power_dbm"])


@dataclass(frozen=True)
class SequenceSplit:
    """One split at one launch power, with labels for training and evaluation."""

    rx: np.ndarray
    tx: np.ndarray
    tx_bits: np.ndarray
    eval_mask: np.ndarray
    meta: Mapping[str, Any]
    rx_predsp: np.ndarray | None = None

    def __post_init__(self) -> None:
        rows, pols, n = self.rx.shape if self.rx.ndim == 3 else (None, None, None)
        if pols != 2 or not np.iscomplexobj(self.rx):
            raise ValueError(f"rx must be complex [R, 2, N], got {self.rx.dtype} {self.rx.shape}")
        if self.tx.shape != self.rx.shape or not np.iscomplexobj(self.tx):
            raise ValueError("tx must be complex with the shape of rx")
        if self.tx_bits.dtype != np.uint8 or self.tx_bits.shape[:3] != (rows, 2, n):
            raise ValueError("tx_bits must be uint8 [R, 2, N, b]")
        if self.eval_mask.dtype != np.bool_ or self.eval_mask.shape != (rows, n):
            raise ValueError("eval_mask must be bool [R, N]")
        if self.meta.get("split") not in SPLITS:
            raise ValueError(f"meta['split'] must be one of {SPLITS}")
        for name in ("rx", "tx", "tx_bits", "eval_mask", "rx_predsp"):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _readonly(value))
        object.__setattr__(self, "meta", copy.deepcopy(dict(self.meta)))

    @property
    def dataset_id(self) -> str:
        return str(self.meta["dataset_id"])

    @property
    def split(self) -> str:
        return str(self.meta["split"])

    @property
    def power_dbm(self) -> float:
        return float(self.meta["power_dbm"])

    @property
    def bits_per_symbol(self) -> int:
        return int(self.tx_bits.shape[3])

    @property
    def modulation_order(self) -> int:
        return 2**self.bits_per_symbol

    def inputs(self) -> InputView:
        """Return the label-free view used for every prediction."""
        return InputView(
            rx=self.rx,
            eval_mask=self.eval_mask,
            meta=copy.deepcopy(dict(self.meta)),
            rx_predsp=self.rx_predsp,
        )


@dataclass(frozen=True)
class RecoveredSymbols:
    """Recovered symbols of one split; ``coverage`` marks recovered positions.

    ``symbols`` is complex64 ``[R, 2, N]``; positions outside ``coverage`` are NaN
    so that accidental use is loud.
    """

    symbols: np.ndarray
    coverage: np.ndarray
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.symbols.ndim != 3 or self.symbols.shape[1] != 2:
            raise ValueError("symbols must be [R, 2, N]")
        if self.coverage.dtype != np.bool_ or self.coverage.shape != (
            self.symbols.shape[0],
            self.symbols.shape[2],
        ):
            raise ValueError("coverage must be bool [R, N] matching symbols")
        for key in ("dataset_id", "split", "power_dbm", "method"):
            if key not in self.meta:
                raise ValueError(f"RecoveredSymbols.meta needs {key!r}")
