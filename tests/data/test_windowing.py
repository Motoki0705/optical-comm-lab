"""Windowing: rows are never crossed, batches are position-balanced, prediction covers
``eval_mask`` exactly once from label-free inputs, normalisation comes from train only."""

import dataclasses
from dataclasses import dataclass

import numpy as np
import pytest
import torch

from optical_comm.data import windowing
from optical_comm.data.schema import SequenceSplit
from optical_comm.data.windowing import (
    BlockLayout,
    ScalarNormalization,
    TrainingBatches,
    predict_split,
    tile_blocks,
)
from optical_comm.models.base import ContextSpec, Equalizer, OpCount
from optical_comm.models.registry import register_model

ROWS, N, GUARD = 3, 200, 12
UNIT = ScalarNormalization(scale=1.0, dataset_id="ds-0", power_dbm=0.0, n_positions=1)


def _split(split="train", rx=None, tx=None, dataset_id="ds-0", guard=GUARD, n=N):
    positions = np.arange(n)
    code = (np.arange(ROWS)[:, None] * 1000 + positions[None, :]).astype(np.float32)
    coded = np.stack([code, code + 0.5]).transpose(1, 0, 2).astype(np.complex64)
    mask = np.zeros((ROWS, n), bool)
    mask[:, guard : n - guard] = True
    return SequenceSplit(
        rx=coded if rx is None else rx,
        tx=coded if tx is None else tx,
        tx_bits=np.zeros((ROWS, 2, n, 4), np.uint8),
        eval_mask=mask,
        meta={"dataset_id": dataset_id, "split": split, "power_dbm": 0.0},
    )


@dataclass(frozen=True)
class _BlockConfig:
    left: int = 3
    out: int = 4
    right: int = 2


@register_model("_test_window_block", _BlockConfig)
class _CentreBlock(Equalizer):
    """Returns the received block itself (times a unit gain)."""

    def __init__(self, config: _BlockConfig) -> None:
        super().__init__()
        self.config = config
        self.gain = torch.nn.Parameter(torch.ones(()))

    def context_spec(self) -> ContextSpec:
        return ContextSpec(self.config.left, self.config.out, self.config.right)

    def forward_raw(self, x):
        c = self.config
        return x[:, c.left : c.left + c.out] * self.gain

    def op_count(self) -> OpCount:
        return OpCount(0.0, 0.0, 0.0, 1, self.config.out)


class _Constant(Equalizer):
    """Outputs 1+0j in the normalised domain, so the recovered value reveals the scale."""

    def context_spec(self) -> ContextSpec:
        return ContextSpec(0, 1, 0)

    def forward_raw(self, x):
        out = torch.zeros(x.shape[0], 1, 4)
        out[..., 0] = 1.0
        return out


def _decode(windows):
    code = windows[..., 0].numpy()
    return (code // 1000).astype(int), (code % 1000).astype(int)


@pytest.mark.parametrize("spec", [ContextSpec(5, 1, 7), ContextSpec(3, 4, 2)])
def test_training_windows_stay_inside_one_row(spec):
    batches = TrainingBatches(
        _split(), spec, UNIT, generator=torch.Generator().manual_seed(0), batch_positions=64
    )
    seen = []
    for windows, targets in batches.epoch():
        rows, pos = _decode(windows)
        assert (rows == rows[:, :1]).all(), "a window crosses rows"
        assert (np.diff(pos, axis=1) == 1).all() and pos.min() >= 0 and pos.max() < N
        t_rows, t_pos = _decode(targets)
        assert (t_rows == rows[:, :1]).all()
        assert (t_pos == pos[:, spec.left : spec.left + spec.out]).all()
        assert ((t_pos >= GUARD) & (t_pos < N - GUARD)).all(), "target outside eval_mask"
        seen.extend(zip(t_rows.ravel(), t_pos.ravel(), strict=True))
    assert len(seen) == len(set(seen))
    if spec.out == 1:
        assert len(seen) == ROWS * (N - 2 * GUARD)


def test_batches_hold_a_fixed_number_of_positions():
    split = _split(n=N)
    for out, expected_windows in ((1, 64), (4, 16), (8, 8)):
        spec = ContextSpec(2, out, 2)
        batches = TrainingBatches(
            split, spec, UNIT, generator=torch.Generator().manual_seed(1), batch_positions=64
        )
        windows, targets = next(batches.epoch())
        assert windows.shape == (expected_windows, spec.length, 4)
        assert targets.shape == (expected_windows, out, 4)
    with pytest.raises(ValueError, match="multiple of out"):
        TrainingBatches(
            split, ContextSpec(1, 3, 1), UNIT, generator=torch.Generator(), batch_positions=64
        )


def test_block_offsets_change_between_epochs():
    batches = TrainingBatches(
        _split(),
        ContextSpec(1, 8, 1),
        UNIT,
        generator=torch.Generator().manual_seed(3),
        batch_positions=4096,
    )
    starts = []
    for _ in range(6):
        _, targets = next(batches.epoch())
        rows, pos = _decode(targets)
        starts.append(frozenset((pos[rows[:, 0] == 0, 0] - GUARD) % 8))
    assert len(set(starts)) > 1


def test_guard_too_small_and_zero_padding():
    split = _split(guard=2)
    with pytest.raises(ValueError, match="guard is too small"):
        TrainingBatches(split, ContextSpec(5, 1, 5), UNIT, generator=torch.Generator())
    batches = TrainingBatches(
        split,
        ContextSpec(5, 1, 5),
        UNIT,
        generator=torch.Generator(),
        pad_mode="zero",
        batch_positions=4096,
    )
    windows, targets = next(batches.epoch())
    edge = _decode(targets)[1][:, 0] == 2
    assert (windows[edge][:, :3] == 0).all()


@pytest.mark.parametrize("out", [1, 4, 8])
def test_prediction_covers_eval_mask_exactly_once(out):
    split = _split()
    model = _CentreBlock(_BlockConfig(left=3, out=out, right=2))
    rec = predict_split(model, split.inputs(), batch_positions=32, normalization=UNIT)
    assert np.array_equal(rec.coverage, split.eval_mask)
    mask3 = np.repeat(split.eval_mask[:, None], 2, axis=1)
    assert np.array_equal(rec.symbols[mask3], split.rx[mask3])
    assert np.isnan(rec.symbols[~mask3]).all()
    assert rec.meta["dataset_id"] == "ds-0" and rec.meta["method"] == "_test_window_block"


def test_prediction_remainder_is_explicit():
    split = _split()  # eval run length 176 is not a multiple of 7
    model = _CentreBlock(_BlockConfig(left=3, out=7, right=2))
    with pytest.raises(ValueError, match="not a multiple"):
        predict_split(model, split.inputs(), batch_positions=7, normalization=UNIT)
    rec = predict_split(
        model, split.inputs(), batch_positions=7, normalization=UNIT, remainder="tail"
    )
    assert np.array_equal(rec.coverage, split.eval_mask) and rec.meta["tail_blocks"] == ROWS
    mask3 = np.repeat(split.eval_mask[:, None], 2, axis=1)
    assert np.array_equal(rec.symbols[mask3], split.rx[mask3])


def test_prediction_rejects_bad_coverage(monkeypatch):
    split = _split()
    model = _CentreBlock(_BlockConfig(out=4))
    good = tile_blocks(split.eval_mask, 4)
    for rows, starts in (
        (good.rows[:-1], good.starts[:-1]),  # missing block
        (np.append(good.rows, good.rows[0]), np.append(good.starts, good.starts[0])),  # duplicate
        (good.rows, good.starts + 1),  # shifted by one position
    ):
        layout = BlockLayout(rows, starts, np.zeros_like(rows), 4)
        monkeypatch.setattr(windowing, "tile_blocks", lambda *a, _l=layout, **k: _l)
        with pytest.raises(ValueError, match="coverage error"):
            predict_split(model, split.inputs(), batch_positions=16, normalization=UNIT)


def test_labels_cannot_influence_predictions():
    split = _split()
    poisoned = dataclasses.replace(
        split,
        tx=np.full(split.tx.shape, np.nan, np.complex64),
        tx_bits=np.ones_like(split.tx_bits),
    )
    model = _CentreBlock(_BlockConfig(out=1))
    clean = predict_split(model, split.inputs(), normalization=UNIT)
    dirty = predict_split(model, poisoned.inputs(), normalization=UNIT)
    assert np.array_equal(clean.symbols, dirty.symbols, equal_nan=True)
    view = split.inputs()
    assert not hasattr(view, "tx") and not hasattr(view, "tx_bits")
    with pytest.raises(TypeError, match="InputView"):
        predict_split(model, split, normalization=UNIT)


def test_normalization_is_estimated_on_train_and_reused():
    rng = np.random.default_rng(0)
    rx = (rng.standard_normal((ROWS, 2, N)) + 1j * rng.standard_normal((ROWS, 2, N))) * 0.7
    train = _split("train", rx=rx.astype(np.complex64))
    norm = ScalarNormalization.estimate(train)
    inside = np.moveaxis(rx, 1, 2)[train.eval_mask]
    assert norm.scale == pytest.approx(np.sqrt(np.mean(np.abs(inside) ** 2)), rel=1e-6)
    assert norm.n_positions == ROWS * (N - 2 * GUARD)
    with pytest.raises(ValueError, match="estimated on train"):
        ScalarNormalization.estimate(_split("val"))
    val = _split("val", rx=(rx * 10).astype(np.complex64))
    rec = predict_split(_Constant(), val.inputs(), normalization=norm)
    assert np.allclose(rec.symbols[:, 0][val.eval_mask], norm.scale, rtol=1e-6)
    assert ScalarNormalization.from_dict(norm.to_dict()) == norm


def test_dataset_id_mismatch_is_refused():
    other = _split("val", dataset_id="ds-1")
    with pytest.raises(ValueError, match="dataset_id mismatch"):
        predict_split(_Constant(), other.inputs(), normalization=UNIT)
    with pytest.raises(ValueError, match="different dataset_id"):
        TrainingBatches(
            _split(dataset_id="ds-1"), ContextSpec(0, 1, 0), UNIT, generator=torch.Generator()
        )
