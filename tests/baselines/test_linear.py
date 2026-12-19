"""Ridge least-squares 2x2 MIMO FIR: closed form, validation-only selection, round trip."""

import numpy as np
import pytest

from optical_comm.baselines.linear import (
    LinearFitConfig,
    LinearMIMOFIR,
    fit_linear_equalizer,
    load_linear,
    save_linear,
)
from optical_comm.data.synthetic import SyntheticChannel, generate_synthetic_dataset
from optical_comm.data.windowing import predict_split
from optical_comm.evaluation.evaluator import evaluate


@pytest.fixture(scope="module")
def linear_channel(tmp_path_factory):
    channel = SyntheticChannel(
        kappa_rad_per_mw=0.0, isi_taps=(0.1, -0.2, 1.0, 0.25, -0.05), cross_pol=0.15, snr_db=25.0
    )
    handle = generate_synthetic_dataset(
        tmp_path_factory.mktemp("lin"), channel, symbols_per_frame=4096, guard_symbols=32
    )
    return handle.load(0.0, "train"), handle.load(0.0, "val"), handle.load(0.0, "test")


def test_ridge_fit_reaches_the_noise_floor_on_linear_distortion(linear_channel):
    train, val, test = linear_channel
    cfg = LinearFitConfig(taps=11, ridge_candidates=(0.0, 1e-3, 10.0))
    model, norm, report = fit_linear_equalizer(train, val, cfg)
    assert [c["ridge"] for c in report["candidates"]] == [0.0, 1e-3, 10.0]
    best = min(report["candidates"], key=lambda c: c["val_mse"])
    assert report["selected_ridge"] == best["ridge"] != 10.0
    rec = predict_split(model, test.inputs(), normalization=norm)
    metrics = evaluate(rec, test)
    noise_var = 10 ** (-25 / 10) * np.mean(np.abs(test.rx) ** 2)
    assert metrics["mse"] < 1.3 * noise_var and metrics["mse_ratio"] < 0.2


def test_closed_form_matches_lstsq_without_ridge(linear_channel):
    train, val, _ = linear_channel
    model, norm, _ = fit_linear_equalizer(
        train, val, LinearFitConfig(taps=3, ridge_candidates=(0.0,))
    )
    rx = np.moveaxis(train.rx, 1, 2).astype(np.complex128) / norm.scale  # [R, N, 2]
    tx = np.moveaxis(train.tx, 1, 2).astype(np.complex128) / norm.scale
    feats, targets = [], []
    for r, n in zip(*np.nonzero(train.eval_mask), strict=True):
        window = rx[r, n - 1 : n + 2]  # [3, 2]
        feats.append(np.concatenate([window[:, 0], window[:, 1]]))
        targets.append(tx[r, n])
    reference = np.linalg.lstsq(np.array(feats), np.array(targets), rcond=None)[0]
    assert np.allclose(model.complex_weights(), reference, atol=1e-5)


def test_selection_never_uses_test_and_round_trip(linear_channel, tmp_path):
    train, val, test = linear_channel
    with pytest.raises(ValueError, match="train and val"):
        fit_linear_equalizer(train, test)
    model, norm, report = fit_linear_equalizer(train, val, LinearFitConfig(taps=5))
    save_linear(tmp_path / "linear.npz", model, norm, report)
    loaded, norm2, report2 = load_linear(tmp_path / "linear.npz")
    assert np.allclose(loaded.complex_weights(), model.complex_weights())
    assert norm2 == norm and report2["selected_ridge"] == report["selected_ridge"]
    with pytest.raises(ValueError, match="odd"):
        LinearFitConfig(taps=4)
    with pytest.raises(ValueError, match="odd"):
        LinearMIMOFIR(np.zeros((8, 2), np.complex128))
