"""LTNE (paper 6): Table 2 configuration, centre output, zero-padded band edges."""

import numpy as np
import pytest
import torch

from optical_comm.data.synthetic import generate_synthetic_dataset
from optical_comm.data.windowing import ScalarNormalization, predict_split
from optical_comm.models.registry import build_model


def test_defaults_follow_table2():
    model = build_model("ltne")
    cfg = model.config
    spec = model.context_spec()
    assert (spec.left, spec.out, spec.right) == (14, 1, 14)  # window w = 29, centre output
    assert (cfg.d_model, cfg.n_heads, cfg.d_ff, cfg.n_layers) == (64, 8, 256, 2)
    assert (cfg.tokenizer, cfg.polarization, cfg.output_mode) == ("own_pol", "swap", "symbol")
    assert cfg.pos_encoding == "learned" and not cfg.norm_first
    # linear 2->64, learned PE 29x64, 2 x (attention + FFN 256 + 2 LN), head 64->2
    layer = 4 * (64 * 64 + 64) + (64 * 256 + 256 + 256 * 64 + 64) + 4 * 64
    assert model.num_parameters() == (2 * 64 + 64) + 29 * 64 + 2 * layer + 130


def test_sinusoidal_and_no_positional_encoding_are_options():
    for pe in ("sinusoidal", "none"):
        model = build_model("ltne", dict(pos_encoding=pe))
        assert model(torch.randn(2, 29, 4)).shape == (2, 1, 4)
    assert build_model("ltne", dict(pos_encoding="none")).num_parameters() == (
        build_model("ltne").num_parameters() - 29 * 64
    )


def test_ltne_rejects_block_outputs():
    with pytest.raises(ValueError, match="centre"):
        build_model("ltne", dict(out=2))
    with pytest.raises(ValueError, match="centre"):
        build_model("ltne", dict(right=13))


def test_zero_padded_edges_are_recovered(tmp_path):
    handle = generate_synthetic_dataset(tmp_path, symbols_per_frame=256, guard_symbols=4)
    test = handle.load(0.0, "test")
    norm = ScalarNormalization.estimate(handle.load(0.0, "train"))
    torch.manual_seed(0)
    model = build_model(
        "ltne", dict(left=8, right=8, d_model=16, n_heads=2, head_dim=8, n_layers=1, d_ff=32)
    )
    with pytest.raises(ValueError):
        predict_split(model, test.inputs(), 256, normalization=norm, pad_mode="valid")
    rec = predict_split(model, test.inputs(), 256, normalization=norm, pad_mode="zero")
    assert np.array_equal(rec.coverage, test.eval_mask)
    assert np.all(np.isfinite(rec.symbols[:, :, 4]))


def test_training_with_zero_padding_uses_windows_beyond_the_row(tmp_path):
    from optical_comm.data.windowing import TrainingBatches
    from optical_comm.training import Trainer, TrainingConfig

    handle = generate_synthetic_dataset(tmp_path, symbols_per_frame=256, guard_symbols=0)
    train, val = handle.load(0.0, "train"), handle.load(0.0, "val")
    assert train.eval_mask[:, 0].all()  # guard 0: the first position is evaluated
    torch.manual_seed(0)
    small = dict(left=8, right=8, d_model=16, n_heads=2, head_dim=8, n_layers=1, d_ff=32)
    model = build_model("ltne", small)
    norm = ScalarNormalization.estimate(train)
    batches = TrainingBatches(
        train,
        model.context_spec(),
        norm,
        generator=torch.Generator().manual_seed(0),
        batch_positions=10_000,
        pad_mode="zero",
    )
    windows, _ = next(iter(batches.epoch()))
    assert windows.shape[0] == int(train.eval_mask.sum())
    assert int((windows.abs().sum(-1) == 0).sum()) == 2 * train.eval_mask.shape[0] * (8 * 9 // 2)
    cfg = TrainingConfig(max_epochs=1, batch_positions=256, device="cpu", pad_mode="zero")
    result = Trainer(model, train, val, cfg, tmp_path / "run").fit()
    assert result.reload_check is not None and result.reload_check["ok"]
