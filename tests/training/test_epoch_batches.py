"""Epoch coverage and optimizer step counts on the fixed training layouts."""

import numpy as np
import pytest
import torch

from optical_comm.data import ScalarNormalization, SequenceSplit, TrainingBatches
from optical_comm.experiments.spec import load_model_file
from optical_comm.models.registry import build_model
from optical_comm.training import Trainer, TrainingConfig


def _indexed_split(rows, n, guard=0, split="train"):
    # A unique target per position lets us detect duplicates as well as omissions.
    ids = np.arange(rows * n, dtype=np.float32).reshape(rows, 1, n)
    symbols = np.repeat(ids, 2, axis=1).astype(np.complex64)
    mask = np.zeros((rows, n), bool)
    mask[:, guard : n - guard] = True
    return SequenceSplit(
        rx=symbols + 0.5j,
        tx=symbols,
        tx_bits=np.zeros((rows, 2, n, 4), np.uint8),
        eval_mask=mask,
        meta={"dataset_id": "indexed", "split": split, "power_dbm": 0.0},
    )


def _model(name, **overrides):
    cfg = load_model_file(name)
    return build_model(cfg["model"], {**cfg["config"], **overrides})


@pytest.mark.parametrize("name", ["transformer_ofdm", "performer"])
def test_whole_ofdm_symbols_cover_every_position_once(name, tmp_path):
    model = _model(name, left=0, out=196, right=0, output_mode="symbol")
    train = _indexed_split(2680, 196)
    val = _indexed_split(1, 196, split="val")
    cfg = TrainingConfig(batch_positions=4116, pad_mode="zero", device="cpu")
    trainer = Trainer(model, train, val, cfg, tmp_path)
    assert trainer.schedule.warmup_steps == 128
    assert trainer.schedule.total_steps == 128 * cfg.schedule_epochs
    for _ in range(2):
        blocks = [t[..., 0] for _, t in trainer.batches.epoch()]
        assert [len(b) for b in blocks] == [21] * 127 + [13]
        ids = torch.cat(blocks).numpy()
        np.testing.assert_array_equal(np.sort(ids.ravel()), np.arange(525280))
        assert (ids[:, 0] % 196 == 0).all() and (np.diff(ids, axis=1) == 1).all()


@pytest.mark.parametrize(
    "name, ofdm, steps, positions",
    [
        ("transformer", False, 124, 506880),
        ("performer", False, 124, 506880),
        ("cnn", True, 129, 525280),
        ("bilstm", True, 129, 525280),
        ("ltne_fang", True, 129, 525280),
    ],
)
def test_existing_epoch_counts(name, ofdm, steps, positions):
    # Seed 0, first epoch. Single-carrier rows still drop partial edge blocks.
    train = _indexed_split(2680, 196) if ofdm else _indexed_split(8, 65536, guard=1024)
    batches = TrainingBatches(
        train,
        _model(name).context_spec(),
        ScalarNormalization.estimate(train),
        generator=torch.Generator().manual_seed(0),
        pad_mode="zero" if ofdm else "valid",
    )
    sizes = [t.shape[0] * t.shape[1] for _, t in batches.epoch(expected_steps=steps)]
    assert (len(sizes), sum(sizes)) == (steps, positions)


@pytest.mark.parametrize(
    "blocks, error",
    [(2, "training coverage too low"), (33, "steps_per_epoch=3 but training yields 2")],
)
def test_bad_epoch_refused_before_first_update(blocks, error, tmp_path):
    # The seeded shift loses one block. With two blocks the step count still
    # matches, with 33 the coverage is >95% but the last update disappears.
    train = _indexed_split(1, blocks * 196)
    val = _indexed_split(1, 196, split="val")
    cfg = TrainingConfig(batch_positions=16 * 196, device="cpu", seed=0)
    trainer = Trainer(_model("transformer_ofdm"), train, val, cfg, tmp_path)
    with pytest.raises(ValueError, match=error):
        trainer.fit()
    assert trainer.step == 0 and not trainer.optimizer.state


def test_resume_rejects_old_step_count(tmp_path):
    train = _indexed_split(3, 196)
    val = _indexed_split(1, 196, split="val")
    cfg = TrainingConfig(batch_positions=392, device="cpu", max_epochs=1)
    model = _model("transformer_ofdm")
    trainer = Trainer(model, train, val, cfg, tmp_path)
    assert trainer.fit().optimizer_steps == 2
    state = torch.load(trainer.last_path, weights_only=True)
    state["step"] = 1
    torch.save(state, trainer.last_path)
    with pytest.raises(ValueError, match="cannot resume.*expected 2 steps per epoch"):
        Trainer(model, train, val, cfg, tmp_path, resume=True)
