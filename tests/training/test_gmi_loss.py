"""Optional GMI training loss (Shi et al. Eq. 25) against the evaluator's GMI."""

import json

import numpy as np
import pytest
import torch

from optical_comm.data.synthetic import generate_synthetic_dataset
from optical_comm.evaluation.metrics import gmi_bitwise
from optical_comm.models.registry import build_model
from optical_comm.simulation.transmitter.modulation import constellation, labels_to_bits
from optical_comm.training import Trainer, TrainingConfig
from optical_comm.training.losses import GMILoss, gmi_loss


def _batch(order, n=512, noise=0.15, seed=0):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, order, size=(n, 2))
    x = constellation(order)[labels]
    y = x + noise * (rng.standard_normal(x.shape) + 1j * rng.standard_normal(x.shape))

    def as_real(z):
        return torch.tensor(np.stack([z.real, z.imag], -1).reshape(n, 1, 4), dtype=torch.float32)

    return as_real(y), as_real(x), y, labels


@pytest.mark.parametrize("order", [4, 16, 64])
def test_gmi_loss_equals_one_minus_evaluator_gmi_per_bit(order):
    pred, target, y, labels = _batch(order)
    loss = float(gmi_loss(pred, target, order))
    m = int(np.log2(order))
    sigma2 = float(np.mean(np.abs(y - constellation(order)[labels]) ** 2))
    bits = labels_to_bits(labels.ravel(), order)
    reference = gmi_bitwise(
        y.ravel(), bits, constellation(order), labels_to_bits(np.arange(order), order), sigma2
    )
    assert m * (1 - loss) == pytest.approx(reference, rel=1e-4, abs=1e-4)


def test_gmi_loss_has_gradients_and_prefers_cleaner_symbols():
    loss_fn = GMILoss(16)
    pred, target, _, _ = _batch(16, noise=0.2)
    pred.requires_grad_(True)
    loss = loss_fn(pred, target)
    loss.backward()
    assert torch.isfinite(pred.grad).all() and pred.grad.abs().sum() > 0
    clean, *_ = _batch(16, noise=0.05)
    assert float(loss_fn(clean, target)) < float(loss)


def test_trainer_with_gmi_loss_logs_loss_and_validation_gmi(tmp_path):
    handle = generate_synthetic_dataset(tmp_path / "d", symbols_per_frame=1088, guard_symbols=32)
    train, val = handle.load(0.0, "train"), handle.load(0.0, "val")
    torch.manual_seed(0)
    model = build_model(
        "ltne", dict(left=4, right=4, d_model=16, n_heads=2, head_dim=8, n_layers=1, d_ff=32)
    )
    cfg = TrainingConfig(
        loss="gmi", lr=3e-3, max_epochs=2, batch_positions=256, device="cpu", warmup_epochs=0.2
    )
    result = Trainer(model, train, val, cfg, tmp_path / "run").fit()
    log = [
        json.loads(line) for line in (tmp_path / "run" / "train_log.jsonl").read_text().splitlines()
    ]
    assert all(e["loss"] == "gmi" and np.isfinite(e["train_loss"]) for e in log)
    assert all(0 < e["val_gmi"] <= 4 for e in log)
    assert log[-1]["train_loss"] < log[0]["train_loss"]
    assert result.best_val_mse is not None  # selection stays validation MSE
    with pytest.raises(ValueError, match="loss"):
        TrainingConfig(loss="cross_entropy")
