"""Model windows from a :class:`~optical_comm.models.base.ContextSpec`.

Training batches and predictions are gathered on the fly from device-resident
row tensors ``[R, N, 4]`` (channels ``Re X, Im X, Re Y, Im Y``); windows are
never materialised for a whole split. A *block* is ``out`` contiguous recovered
positions; its window spans ``[start - left, start + out + right)`` inside one
row, so windows cannot cross rows or splits.

* Training: every epoch draws a fresh block offset per row and a fresh order;
  single-block runs stay aligned. Only positions inside ``eval_mask`` are targets.
* Prediction (:func:`predict_split`): ``eval_mask`` is tiled so every position is
  recovered exactly once, from a label-free :class:`~optical_comm.data.schema.InputView`.
* Normalisation: one scalar scale estimated on the train ``rx`` only; model
  inputs are ``rx / scale`` and outputs are multiplied back by ``scale``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from optical_comm.data.schema import InputView, RecoveredSymbols, SequenceSplit
from optical_comm.models.base import ContextSpec, Equalizer

PadMode = Literal["valid", "zero"]
Remainder = Literal["error", "tail", "drop"]


def complex_to_real(z: np.ndarray) -> np.ndarray:
    """``[R, 2, N]`` complex -> ``[R, N, 4]`` float32 ``(Re X, Im X, Re Y, Im Y)``."""
    return np.stack([z[:, 0].real, z[:, 0].imag, z[:, 1].real, z[:, 1].imag], axis=-1).astype(
        np.float32
    )


def real_to_complex(x: np.ndarray) -> np.ndarray:
    """``[R, N, 4]`` float -> ``[R, 2, N]`` complex64."""
    z = x[..., 0::2] + 1j * x[..., 1::2]
    return np.ascontiguousarray(np.moveaxis(z, -1, 1), dtype=np.complex64)


@dataclass(frozen=True)
class ScalarNormalization:
    """Scalar input scale ``sqrt(E|rx|^2)`` over train eval positions (both polarizations)."""

    scale: float
    dataset_id: str
    power_dbm: float
    n_positions: int
    estimated_on: str = "train"

    @classmethod
    def estimate(cls, split: SequenceSplit) -> ScalarNormalization:
        if split.split != "train":
            raise ValueError(f"normalization must be estimated on train, not {split.split!r}")
        rx = np.moveaxis(split.rx, 1, 2)[split.eval_mask]
        power = float(np.mean(np.abs(rx.astype(np.complex128)) ** 2))
        if not np.isfinite(power) or power <= 0:
            raise ValueError("train rx has no usable power for normalization")
        return cls(
            scale=float(np.sqrt(power)),
            dataset_id=split.dataset_id,
            power_dbm=split.power_dbm,
            n_positions=int(rx.shape[0]),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> ScalarNormalization:
        return cls(**dict(values))


@dataclass(frozen=True)
class BlockLayout:
    """Blocks of ``out`` positions; positions ``start + write_from .. start + out`` are kept."""

    rows: np.ndarray
    starts: np.ndarray
    write_from: np.ndarray
    out: int

    @property
    def n_blocks(self) -> int:
        return int(self.rows.size)

    @property
    def n_positions(self) -> int:
        return int(np.sum(self.out - self.write_from))


def eval_runs(eval_mask: np.ndarray) -> list[tuple[int, int, int]]:
    """Contiguous ``True`` runs as ``(row, start, stop)``."""
    runs: list[tuple[int, int, int]] = []
    for row, mask in enumerate(eval_mask):
        edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
        starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
        runs.extend((row, int(a), int(b)) for a, b in zip(starts, stops, strict=True))
    return runs


def tile_blocks(
    eval_mask: np.ndarray,
    out: int,
    *,
    offsets: np.ndarray | None = None,
    remainder: Remainder = "error",
) -> BlockLayout:
    """Tile each contiguous eval run with blocks of length ``out``.

    ``offsets[row]`` shifts the first block of each run in that row (training).
    A run exactly one block long (e.g. one OFDM symbol) has only one legal
    start, so it stays aligned regardless of the offset.
    A run whose length (after the offset) is not a multiple of ``out`` is handled
    by ``remainder``: ``"error"`` raises, ``"drop"`` skips the leftover positions
    (training only), ``"tail"`` adds a final block aligned to the run end and
    keeps only its last, not yet covered positions.
    """
    rows: list[np.ndarray] = []
    starts: list[np.ndarray] = []
    write_from: list[np.ndarray] = []
    for row, a, b in eval_runs(eval_mask):
        shift = int(offsets[row]) if offsets is not None and b - a > out else 0
        n_full = max(b - a - shift, 0) // out
        block_starts = a + shift + out * np.arange(n_full)
        tail = b - a - shift - n_full * out
        rows.append(np.full(n_full, row))
        starts.append(block_starts)
        write_from.append(np.zeros(n_full, dtype=np.int64))
        if tail and remainder != "drop":
            if remainder == "error":
                raise ValueError(
                    f"row {row}: eval run [{a}, {b}) of length {b - a} is not a multiple of "
                    f"out={out}; choose the guard so every block length divides it, or pass "
                    "remainder='tail'"
                )
            if b - a < out:
                raise ValueError(f"row {row}: eval run [{a}, {b}) is shorter than out={out}")
            rows.append(np.array([row]))
            starts.append(np.array([b - out]))
            write_from.append(np.array([out - tail]))
    if not rows:
        raise ValueError("eval_mask selects no positions")
    return BlockLayout(
        rows=np.concatenate(rows).astype(np.int64),
        starts=np.concatenate(starts).astype(np.int64),
        write_from=np.concatenate(write_from).astype(np.int64),
        out=out,
    )


def check_window_bounds(
    layout: BlockLayout, spec: ContextSpec, n_positions: int, pad_mode: PadMode
) -> None:
    """In ``valid`` mode every window must lie inside its row (guard design)."""
    if pad_mode == "zero":
        return
    if pad_mode != "valid":
        raise ValueError(f"unknown pad_mode {pad_mode!r}")
    low = layout.starts - spec.left
    high = layout.starts + spec.out + spec.right
    bad = (low < 0) | (high > n_positions)
    if bad.any():
        raise ValueError(
            f"{int(bad.sum())} windows of ContextSpec{(spec.left, spec.out, spec.right)} leave "
            f"their row of {n_positions} positions: the guard is too small for this model "
            "(pad_mode='zero' is meant for rows without guard, e.g. OFDM)"
        )


class WindowGatherer:
    """Gather ``[nb, L_in, C]`` windows from a device tensor ``[R, N, C]``."""

    def __init__(self, x: Tensor, spec: ContextSpec, pad_mode: PadMode) -> None:
        if pad_mode == "zero":
            self._x = F.pad(x, (0, 0, spec.left, spec.right))
            shift = 0
        elif pad_mode == "valid":
            self._x = x
            shift = -spec.left
        else:
            raise ValueError(f"unknown pad_mode {pad_mode!r}")
        self._offsets = torch.arange(spec.length, device=x.device) + shift

    def __call__(self, rows: Tensor, starts: Tensor) -> Tensor:
        return self._x[rows[:, None], starts[:, None] + self._offsets[None, :]]


def _blocks_per_batch(batch_positions: int, out: int) -> int:
    if batch_positions < out or batch_positions % out:
        raise ValueError(f"batch_positions={batch_positions} must be a multiple of out={out}")
    return batch_positions // out


class TrainingBatches:
    """Shuffled training batches, each recovering ``batch_positions`` positions.

    Inputs are normalised by ``normalization.scale``; targets stay in the original
    symbol scale. Randomness comes only from ``generator`` (saved for resume).
    """

    def __init__(
        self,
        split: SequenceSplit,
        spec: ContextSpec,
        normalization: ScalarNormalization,
        *,
        generator: torch.Generator,
        batch_positions: int = 4096,
        device: torch.device | str = "cpu",
        pad_mode: PadMode = "valid",
    ) -> None:
        if normalization.dataset_id != split.dataset_id:
            raise ValueError("normalization belongs to a different dataset_id")
        self.spec = spec
        self.blocks_per_batch = _blocks_per_batch(batch_positions, spec.out)
        self.pad_mode = pad_mode
        self.generator = generator
        self.device = torch.device(device)
        self._mask = split.eval_mask
        self.n_positions = int(self._mask.sum())
        x = complex_to_real(split.rx / np.float32(normalization.scale))
        self._windows = WindowGatherer(torch.from_numpy(x).to(self.device), spec, pad_mode)
        self._targets = torch.from_numpy(complex_to_real(split.tx)).to(self.device)
        self._block = torch.arange(spec.out, device=self.device)
        check_window_bounds(
            tile_blocks(self._mask, spec.out, remainder="tail"), spec, self._mask.shape[1], pad_mode
        )

    def epoch(self, *, expected_steps: int | None = None) -> Iterator[tuple[Tensor, Tensor]]:
        """Yield ``(windows [nb, L_in, 4], targets [nb, out, 4])`` for one epoch."""
        rows_n = self._mask.shape[0]
        offsets = torch.randint(0, self.spec.out, (rows_n,), generator=self.generator).numpy()
        layout = tile_blocks(self._mask, self.spec.out, offsets=offsets, remainder="drop")
        batches = range(0, layout.n_blocks, self.blocks_per_batch)
        # Check the actual draw before yielding any update. Long rows can lose
        # partial blocks at their edges when the training offset changes.
        positions = layout.n_blocks * self.spec.out
        total = self.n_positions
        if positions < 0.95 * total:
            raise ValueError(
                f"training coverage too low: {positions}/{total} positions (minimum 95%, "
                f"out={self.spec.out}); check eval runs and block offsets"
            )
        if expected_steps is not None and len(batches) != expected_steps:
            raise ValueError(
                f"schedule steps_per_epoch={expected_steps} but training yields "
                f"{len(batches)} batches ({positions}/{total} positions, out={self.spec.out})"
            )
        order = torch.randperm(layout.n_blocks, generator=self.generator)
        rows = torch.from_numpy(layout.rows)[order].to(self.device)
        starts = torch.from_numpy(layout.starts)[order].to(self.device)
        for i in batches:
            r = rows[i : i + self.blocks_per_batch]
            s = starts[i : i + self.blocks_per_batch]
            yield self._windows(r, s), self._targets[r[:, None], s[:, None] + self._block]


def _model_device(model: torch.nn.Module) -> torch.device:
    for tensor in [*model.parameters(), *model.buffers()]:
        return tensor.device
    return torch.device("cpu")


def method_name(model: torch.nn.Module) -> str:
    return str(getattr(model, "registry_name", type(model).__name__))


@torch.no_grad()
def predict_split(
    model: Equalizer,
    inputs: InputView,
    batch_positions: int = 4096,
    *,
    normalization: ScalarNormalization,
    device: torch.device | str | None = None,
    pad_mode: PadMode = "valid",
    remainder: Remainder = "error",
) -> RecoveredSymbols:
    """Recover every ``eval_mask`` position exactly once from a label-free view.

    Raises ``TypeError`` for anything but an :class:`InputView` and ``ValueError``
    for a dataset_id mismatch or any missing, duplicated or misplaced position.
    """
    if not isinstance(inputs, InputView):
        raise TypeError("predict_split needs a label-free InputView; pass split.inputs()")
    if normalization.dataset_id != inputs.dataset_id:
        raise ValueError(
            f"dataset_id mismatch: normalization from {normalization.dataset_id!r}, "
            f"inputs from {inputs.dataset_id!r}"
        )
    if remainder == "drop":
        raise ValueError("remainder='drop' would leave eval positions unrecovered")
    spec = model.context_spec()
    per_batch = _blocks_per_batch(batch_positions, spec.out)
    rows_n, _, n = inputs.rx.shape
    layout = tile_blocks(inputs.eval_mask, spec.out, remainder=remainder)
    check_window_bounds(layout, spec, n, pad_mode)
    dev = torch.device(device) if device is not None else _model_device(model)
    x = torch.from_numpy(complex_to_real(inputs.rx / np.float32(normalization.scale))).to(dev)
    gather = WindowGatherer(x, spec, pad_mode)
    recovered = torch.full((rows_n, n, 4), float("nan"), device=dev)
    count = torch.zeros((rows_n, n), dtype=torch.int32, device=dev)
    rows = torch.from_numpy(layout.rows).to(dev)
    starts = torch.from_numpy(layout.starts).to(dev)
    write_from = torch.from_numpy(layout.write_from).to(dev)
    block = torch.arange(spec.out, device=dev)
    was_training = model.training
    model.eval()
    try:
        for i in range(0, layout.n_blocks, per_batch):
            r, s, w = (t[i : i + per_batch] for t in (rows, starts, write_from))
            y = model(gather(r, s)).float() * normalization.scale
            keep = block[None, :] >= w[:, None]
            rr = r[:, None].expand(-1, spec.out)[keep]
            pp = (s[:, None] + block[None, :])[keep]
            recovered[rr, pp] = y[keep]
            count.index_put_((rr, pp), torch.ones_like(rr, dtype=torch.int32), accumulate=True)
    finally:
        model.train(was_training)
    counts = count.cpu().numpy()
    mask = inputs.eval_mask
    missing = int(np.sum(mask & (counts == 0)))
    duplicated = int(np.sum(counts > 1))
    stray = int(np.sum(~mask & (counts > 0)))
    if missing or duplicated or stray:
        raise ValueError(
            f"coverage error: {missing} eval positions missing, {duplicated} recovered more "
            f"than once, {stray} recovered outside eval_mask"
        )
    meta = {
        "dataset_id": inputs.dataset_id,
        "split": inputs.split,
        "power_dbm": inputs.power_dbm,
        "method": method_name(model),
        "context": asdict(spec),
        "normalization": normalization.to_dict(),
        "pad_mode": pad_mode,
        "remainder": remainder,
        "tail_blocks": int(np.sum(layout.write_from > 0)),
    }
    return RecoveredSymbols(
        symbols=real_to_complex(recovered.cpu().numpy()), coverage=counts == 1, meta=meta
    )
