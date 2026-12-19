"""DSP-only reference: identity on eval positions, label-free input."""

import numpy as np
import pytest

from optical_comm.baselines import dsp_only
from optical_comm.data.synthetic import generate_synthetic_dataset
from optical_comm.evaluation.evaluator import evaluate


def test_dsp_only_returns_rx_on_eval_positions(tmp_path):
    split = generate_synthetic_dataset(tmp_path, symbols_per_frame=512, guard_symbols=16).load(
        0.0, "test"
    )
    rec = dsp_only.recover(split.inputs())
    mask3 = np.repeat(split.eval_mask[:, None], 2, axis=1)
    assert np.array_equal(rec.symbols[mask3], split.rx[mask3])
    assert np.isnan(rec.symbols[~mask3]).all()
    assert np.array_equal(rec.coverage, split.eval_mask)
    metrics = evaluate(rec, split)
    assert metrics["method"] == "dsp_only" and metrics["mse_ratio"] == pytest.approx(1.0)
    assert dsp_only.complexity()["rmps_theoretical"] == 0.0
    with pytest.raises(TypeError, match="InputView"):
        dsp_only.recover(split)
