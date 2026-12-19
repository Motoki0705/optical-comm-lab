"""Preformer (MSSC, paper 9): segment geometry and the boundary error profile helper."""

import numpy as np
import pytest
import torch

from optical_comm.data.schema import RecoveredSymbols
from optical_comm.data.synthetic import generate_synthetic_dataset
from optical_comm.data.windowing import ScalarNormalization, predict_split
from optical_comm.models.preformer.analysis import model_error_profile, segment_error_profile
from optical_comm.models.registry import build_model

SMALL = dict(left=8, out=16, right=8, d_model=16, n_heads=2, head_dim=8, n_layers=1, d_ff=32)


def test_token_count_must_be_l0_times_power_of_two():
    assert build_model("preformer").segment_lengths() == [4, 8, 16, 32, 64, 128, 256]
    assert build_model("preformer", dict(segment_base=16)).segment_lengths() == [
        16,
        32,
        64,
        128,
        256,
    ]
    assert build_model("preformer", dict(SMALL, max_scales=2)).segment_lengths() == [4, 8]
    with pytest.raises(ValueError, match="L0"):
        build_model("preformer", dict(SMALL, right=4))
    with pytest.raises(ValueError, match="L0"):
        build_model("preformer", dict(SMALL, embed_padding="valid"))


def test_smaller_segments_cost_more():
    rmps = [
        build_model("preformer", dict(segment_base=l0)).op_count().real_mults_theoretical
        for l0 in (1, 4, 16)
    ]
    assert rmps[0] > rmps[1] > rmps[2]


@pytest.fixture(scope="module")
def split_and_prediction(tmp_path_factory):
    handle = generate_synthetic_dataset(
        tmp_path_factory.mktemp("pre"), symbols_per_frame=1088, guard_symbols=32
    )
    test = handle.load(0.0, "test")
    torch.manual_seed(0)
    model = build_model("preformer", SMALL)
    norm = ScalarNormalization.estimate(handle.load(0.0, "train"))
    return test, model, predict_split(model, test.inputs(), 512, normalization=norm)


def test_profile_accounts_for_every_position(split_and_prediction):
    test, model, rec = split_and_prediction
    profile = model_error_profile(model, rec, test)
    n = int(test.eval_mask.sum())
    assert profile["positions"] == n and profile["segment_length"] == 4
    for key in ("by_block_offset", "by_segment_position", "by_boundary_distance"):
        assert int(profile[key]["count"].sum()) == n
    assert np.all(profile["by_block_offset"]["count"] == n // 16)
    assert len(profile["by_boundary_distance"]["index"]) == 2


def test_profile_localizes_an_injected_boundary_error(split_and_prediction):
    test, _, rec = split_and_prediction
    symbols = np.array(test.tx, dtype=np.complex64)
    starts = np.flatnonzero(test.eval_mask[0])[0]
    offset = (np.arange(test.tx.shape[2]) - starts) % 16
    hit = test.eval_mask & (offset[None, :] == 3)  # block offset 3 -> token 8 + 3 = 11
    symbols[:, 0, :][hit] += 0.1
    fake = RecoveredSymbols(
        symbols=np.where(test.eval_mask[:, None, :], symbols, np.nan).astype(np.complex64),
        coverage=test.eval_mask.copy(),
        meta=dict(rec.meta),
    )
    profile = segment_error_profile(fake, test, segment_length=4)
    by_offset = profile["by_block_offset"]["mse"]
    assert by_offset[3] == pytest.approx(0.01 / 2, rel=1e-4)
    assert np.all(np.delete(by_offset, 3) < 1e-12)
    by_seg = profile["by_segment_position"]["mse"]
    assert np.argmax(by_seg) == 11 % 4
    assert profile["by_boundary_distance"]["mse"][0] > 0  # position 3 of 4 is a boundary
    assert profile["by_boundary_distance"]["mse"][1] < 1e-12


def test_profile_rejects_mismatched_inputs(split_and_prediction):
    test, _, rec = split_and_prediction
    meta = dict(rec.meta, split="val")
    bad = RecoveredSymbols(symbols=rec.symbols, coverage=rec.coverage, meta=meta)
    with pytest.raises(ValueError, match="differ"):
        segment_error_profile(bad, test, segment_length=4)
