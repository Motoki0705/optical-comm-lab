"""Error profile of a block model against the segment and block position.

Given symbols recovered by :func:`optical_comm.data.windowing.predict_split`
and the split with labels, every recovered position is located in its block
(the same tiling ``predict_split`` used) and in the input window, and the
squared error and symbol errors are averaged:

- by offset within the output block (``0 ... out - 1``);
- by position within the segment of length ``segment_length`` that contains
  the corresponding token, and by the distance to the nearest segment
  boundary (``0`` = first or last token of a segment).

Token ``u`` of the window is input position ``u + token_offset`` (``0`` for
``same``/``linear`` embeddings; ``(k - 1) / 2`` for a ``valid`` convolution).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from optical_comm.data.schema import RecoveredSymbols, SequenceSplit
from optical_comm.data.windowing import tile_blocks
from optical_comm.models.base import Equalizer
from optical_comm.simulation.transmitter.modulation import demodulate


def _grouped(keys: np.ndarray, values: dict[str, np.ndarray], size: int) -> dict[str, Any]:
    count = np.bincount(keys, minlength=size)
    out: dict[str, Any] = {"index": np.arange(size), "count": count}
    for name, v in values.items():
        total = np.bincount(keys, weights=v, minlength=size)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[name] = np.where(count > 0, total / np.maximum(count, 1), np.nan)
    return out


def segment_error_profile(
    recovered: RecoveredSymbols,
    split: SequenceSplit,
    *,
    segment_length: int,
    token_offset: int = 0,
) -> dict[str, Any]:
    """Mean squared error and SER by block offset, segment position and boundary distance.

    Errors are per polarization symbol (both polarizations pooled):
    ``mse = E|y - x|^2`` and ``ser`` = fraction of wrong hard decisions.
    """
    meta = recovered.meta
    if meta.get("dataset_id") != split.dataset_id or meta.get("split") != split.split:
        raise ValueError("recovered symbols and split differ in dataset_id or split")
    context = meta.get("context")
    if not isinstance(context, dict):
        raise ValueError("recovered.meta has no 'context' (use predict_split output)")
    left, out = int(context["left"]), int(context["out"])
    if segment_length < 1:
        raise ValueError("segment_length must be positive")
    layout = tile_blocks(split.eval_mask, out, remainder=meta.get("remainder", "error"))
    offsets = np.arange(out)
    keep = offsets[None, :] >= layout.write_from[:, None]
    rows = np.broadcast_to(layout.rows[:, None], keep.shape)[keep]
    positions = (layout.starts[:, None] + offsets[None, :])[keep]
    block_offset = np.broadcast_to(offsets[None, :], keep.shape)[keep]
    if not np.all(recovered.coverage[rows, positions]):
        raise ValueError("a tiled position was not recovered; was another layout used?")

    y = recovered.symbols[rows, :, positions]  # [K, 2]
    x = split.tx[rows, :, positions]
    order = split.modulation_order
    squared = np.abs(y - x) ** 2
    wrong = demodulate(y.ravel(), order) != demodulate(x.ravel(), order)
    se = squared.mean(axis=1)
    ser = wrong.reshape(-1, 2).mean(axis=1)

    token = left + block_offset - token_offset
    if np.any(token < 0):
        raise ValueError("token_offset larger than the left context")
    seg_pos = token % segment_length
    distance = np.minimum(seg_pos, segment_length - 1 - seg_pos)
    values = {"mse": se, "ser": ser}
    return {
        "segment_length": segment_length,
        "token_offset": token_offset,
        "context": dict(context),
        "positions": int(se.size),
        "mse": float(se.mean()),
        "ser": float(ser.mean()),
        "by_block_offset": _grouped(block_offset, values, out),
        "by_segment_position": _grouped(seg_pos, values, segment_length),
        "by_boundary_distance": _grouped(distance, values, (segment_length + 1) // 2),
    }


def model_error_profile(
    model: Equalizer,
    recovered: RecoveredSymbols,
    split: SequenceSplit,
    *,
    segment_length: int | None = None,
) -> dict[str, Any]:
    """:func:`segment_error_profile` with ``L0`` and the token offset read from ``model``."""
    config = getattr(model, "config", None)
    embedding = getattr(model, "embedding", None)
    length = segment_length or getattr(config, "segment_base", None)
    if length is None:
        raise ValueError("pass segment_length for a model without segment_base")
    offset = int(getattr(embedding, "offset", 0)) if embedding is not None else 0
    return segment_error_profile(recovered, split, segment_length=int(length), token_offset=offset)
