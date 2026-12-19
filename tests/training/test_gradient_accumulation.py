"""Gradient accumulation: micro-batched updates equal the full protocol batch."""

import json

import pytest
import torch

from optical_comm.data.synthetic import generate_synthetic_dataset
from optical_comm.models.registry import build_model
from optical_comm.training import Trainer, TrainingConfig

LTNE_SMALL = dict(left=4, right=4, d_model=16, n_heads=2, head_dim=8, n_layers=1, d_ff=32)


@pytest.fixture(scope="module")
def splits(tmp_path_factory):
    # one train frame with exactly 4096 eval positions: one epoch = one 4096-position update
    handle = generate_synthetic_dataset(
        tmp_path_factory.mktemp("acc"),
        frames={"train": 1, "val": 1, "test": 1},
        symbols_per_frame=4096 + 2 * 16,
        guard_symbols=16,
    )
    return handle.load(0.0, "train"), handle.load(0.0, "val")


def _one_update(splits, tmp_path, micro, loss="mse"):
    torch.manual_seed(0)
    model = build_model("ltne", LTNE_SMALL)
    cfg = TrainingConfig(
        lr=1e-3,
        max_epochs=1,
        batch_positions=4096,
        micro_batch_positions=micro,
        warmup_epochs=0.0,
        device="cpu",
        loss=loss,
    )
    result = Trainer(model, *splits, cfg, tmp_path / f"run_{micro}_{loss}").fit()
    log = json.loads((tmp_path / f"run_{micro}_{loss}" / "train_log.jsonl").read_text())
    return model, result, log


def test_four_micro_batches_equal_one_full_update(splits, tmp_path):
    full, _, log_full = _one_update(splits, tmp_path, None)
    acc, _, log_acc = _one_update(splits, tmp_path, 1024)
    assert log_full["optimizer_steps"] == log_acc["optimizer_steps"] == 1
    assert log_full["train_positions"] == log_acc["train_positions"] == 4096
    assert log_acc["train_mse"] == pytest.approx(log_full["train_mse"], rel=1e-6)
    assert log_acc["grad_norm_max"] == pytest.approx(log_full["grad_norm_max"], rel=1e-5)
    _assert_same_update(full, acc)


def _assert_same_update(full, acc):
    """Accumulated gradient (left in ``.grad`` after the single update) equals the full one.

    The tolerance is relative to the largest gradient element: some gradients are
    analytically zero (e.g. the key bias, to which softmax is invariant) and hold
    only float32 rounding noise.
    """
    assert all(p.grad is not None for p in full.parameters())
    scale = max(float(p.grad.abs().max()) for p in full.parameters())
    for (name, p), q in zip(full.named_parameters(), acc.parameters(), strict=True):
        assert q.grad is not None, name
        torch.testing.assert_close(q.grad, p.grad, rtol=1e-4, atol=1e-6 * scale)
        # Adam's first step is lr * g / (|g| + eps): elements with |g| ~ eps are ill-conditioned,
        # so the weights are compared to 1 % of lr only
        torch.testing.assert_close(q, p, rtol=0, atol=1e-5)


def test_uneven_micro_batches_are_weighted_by_positions(splits, tmp_path):
    full, _, log_full = _one_update(splits, tmp_path, None)
    acc, _, log_acc = _one_update(splits, tmp_path, 1500)  # 1500 + 1500 + 1096
    assert log_acc["grad_norm_max"] == pytest.approx(log_full["grad_norm_max"], rel=1e-5)
    _assert_same_update(full, acc)


def test_micro_batch_validation(splits, tmp_path):
    with pytest.raises(ValueError, match="micro_batch_positions"):
        TrainingConfig(batch_positions=1024, micro_batch_positions=2048)
    model = build_model(
        "masked_transformer",
        dict(left=8, out=16, right=8, d_model=16, n_heads=2, head_dim=8, n_layers=1, d_ff=32),
    )
    cfg = TrainingConfig(batch_positions=4096, micro_batch_positions=1000, device="cpu")
    with pytest.raises(ValueError, match="multiple of out"):
        Trainer(model, *splits, cfg, tmp_path / "bad")
    assert TrainingConfig(micro_batch_positions=1024).prediction_batch_positions == 1024
    assert (
        TrainingConfig(
            micro_batch_positions=1024, eval_batch_positions=512
        ).prediction_batch_positions
        == 512
    )


def test_resume_accepts_a_checkpoint_from_before_the_new_fields(splits, tmp_path):
    torch.manual_seed(0)
    model = build_model("ltne", LTNE_SMALL)
    cfg = TrainingConfig(max_epochs=1, batch_positions=4096, device="cpu", warmup_epochs=0.0)
    Trainer(model, *splits, cfg, tmp_path / "old").fit()
    last = tmp_path / "old" / "checkpoints" / "last.pt"
    payload = torch.load(last, weights_only=True)
    for key in ("loss", "micro_batch_positions"):
        del payload["training_config"][key]
    torch.save(payload, last)
    resumed = Trainer(model, *splits, cfg, tmp_path / "old", resume=True)
    assert resumed.epoch == 1
    changed = TrainingConfig(
        max_epochs=1, batch_positions=4096, device="cpu", warmup_epochs=0.0, loss="gmi"
    )
    with pytest.raises(ValueError, match="training_config differs"):
        Trainer(model, *splits, changed, tmp_path / "old", resume=True)
