"""Evaluator: exact counts on constructed errors, identity checks, zero-compensation ratio."""

import dataclasses

import numpy as np
import pytest

from optical_comm.baselines import dsp_only
from optical_comm.data.schema import RecoveredSymbols
from optical_comm.data.synthetic import SyntheticChannel, generate_synthetic_dataset
from optical_comm.evaluation.evaluator import evaluate, load_evaluation_config
from optical_comm.simulation.transmitter.modulation import constellation, demodulate


@pytest.fixture(scope="module")
def splits(tmp_path_factory):
    handle = generate_synthetic_dataset(
        tmp_path_factory.mktemp("eval"),
        SyntheticChannel(snr_db=18.0, kappa_rad_per_mw=0.2),
        frames={"train": 1, "val": 1, "test": 3},
        symbols_per_frame=1024,
        guard_symbols=32,
    )
    return handle.load(0.0, "val"), handle.load(0.0, "test")


def _recovered(split, symbols, method="probe"):
    mask3 = np.repeat(split.eval_mask[:, None], 2, axis=1)
    return RecoveredSymbols(
        symbols=np.where(mask3, symbols, np.nan).astype(np.complex64),
        coverage=split.eval_mask.copy(),
        meta={
            "dataset_id": split.dataset_id,
            "split": split.split,
            "power_dbm": split.power_dbm,
            "method": method,
        },
    )


def test_perfect_recovery(splits):
    _, test = splits
    m = evaluate(_recovered(test, test.tx), test)
    total = m["ber"]["total"]
    assert total["errors"] == 0 and total["bits"] == 3 * 960 * 2 * 4
    assert m["q_is_lower_bound"] and m["q_db"] == total["q_db"] is not None
    assert m["gmi_bits_per_symbol"]["total"] == 4.0 and m["ngmi"] == 1.0
    assert m["mse"] == 0.0 and m["snr_db"]["total"] is None and m["ser"]["total"] == 0.0
    assert m["n_positions"] == 3 * 960 and m["n_symbols"] == 2 * 3 * 960


def test_known_errors_are_counted_exactly(splits):
    _, test = splits
    points = constellation(16)
    labels = demodulate(test.tx, 16)
    # Move chosen symbols to the nearest-neighbour on the I axis: one Gray bit flips.
    step = np.min(np.abs(np.diff(np.unique(points.real))))
    rng = np.random.default_rng(0)
    corrupted = test.tx.copy()
    chosen = []
    for _ in range(40):
        r, p, n = rng.integers(0, 3), rng.integers(0, 2), rng.integers(32, 1024 - 32)
        if (r, p, n) in chosen:
            continue
        sign = -1.0 if points[labels[r, p, n]].real > 0 else 1.0
        corrupted[r, p, n] += sign * step
        chosen.append((r, p, n))
    m = evaluate(_recovered(test, corrupted), test)
    assert m["ber"]["total"]["errors"] == len(chosen)
    assert m["symbol_errors"] == len(chosen)
    for p, name in enumerate(("X", "Y")):
        assert m["ber"][name]["errors"] == sum(1 for c in chosen if c[1] == p)
    per_frame = [sum(1 for c in chosen if c[0] == r) for r in range(3)]
    assert m["per_frame"]["errors"] == per_frame and m["per_frame"]["frames"] == [0, 1, 2]
    assert sum(m["per_frame"]["bits"]) == m["ber"]["total"]["bits"]


def test_dsp_only_has_unit_mse_ratio_and_finite_metrics(splits):
    val, _ = splits
    m = evaluate(dsp_only.recover(val.inputs()), val)
    assert m["method"] == "dsp_only" and m["mse_ratio"] == pytest.approx(1.0)
    assert m["ber"]["total"]["errors"] > 0 and not m["q_is_lower_bound"]
    lo, hi = m["ber"]["total"]["ber_ci_low"], m["ber"]["total"]["ber_ci_high"]
    assert lo < m["ber"]["total"]["ber"] < hi
    assert 0 < m["gmi_bits_per_symbol"]["total"] < 4


def test_alignment_and_identity_checks(splits):
    val, test = splits
    good = _recovered(test, test.tx)
    with pytest.raises(ValueError, match="split mismatch"):
        evaluate(good, dataclasses.replace(test, meta={**test.meta, "split": "val"}))
    with pytest.raises(ValueError, match="dataset_id mismatch"):
        evaluate(dataclasses.replace(good, meta={**good.meta, "dataset_id": "other"}), test)
    with pytest.raises(ValueError, match="power mismatch"):
        evaluate(dataclasses.replace(good, meta={**good.meta, "power_dbm": 1.0}), test)
    partial = good.coverage.copy()
    partial[0, 100] = False
    with pytest.raises(ValueError, match="coverage differs"):
        evaluate(dataclasses.replace(good, coverage=partial), test)
    bad = good.symbols.copy()
    bad[0, 0, 100] = np.nan
    with pytest.raises(ValueError, match="not finite"):
        evaluate(dataclasses.replace(good, symbols=bad), test)
    with pytest.raises(ValueError, match="shape mismatch"):
        evaluate(
            _recovered(val, val.tx), dataclasses.replace(test, meta={**test.meta, "split": "val"})
        )


def test_evaluation_config_file():
    cfg = load_evaluation_config()
    assert cfg.confidence == 0.95 and cfg.benchmark_batch_positions == 4096
