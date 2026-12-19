"""OFDM frames through the fixed-data path: S rows of K subcarriers, guard 0, DBP input kept."""

from __future__ import annotations

import numpy as np
import pytest

from optical_comm.data.dataset import load_split
from optical_comm.data.generation import (
    DatasetConfig,
    dataset_id_for,
    generate_dataset,
    load_dataset_config,
)
from optical_comm.simulation.channels import load_channel
from optical_comm.simulation.ofdm.transmitter import frame_samples

TINY = "ofdm_tiny"
K = 196


def _tiny(**overrides) -> DatasetConfig:
    cfg = load_dataset_config(TINY)
    values = {**cfg.content(), "symbols_per_frame": 8 * K, "launch_powers_dbm": [2.0]}
    values["frames"] = {"train": 1, "val": 1, "test": 1}
    values.update(overrides)
    return DatasetConfig.from_mapping(values)


def test_ofdm_dataset_rows_positions_and_reuse(tmp_path):
    cfg = _tiny()
    handle = generate_dataset(cfg, root=tmp_path, device="cpu", log=lambda _m: None)
    manifest = handle.manifest
    assert manifest["simulator"] == "optical_comm.simulation.ofdm.pipeline.simulate_ofdm_frame"
    assert manifest["channel"]["config_hash"] == load_channel(cfg.channel).config_hash()
    entry = manifest["files"]["p+2.0dBm/train.h5"]
    assert (entry["rows"], entry["positions"], entry["eval_positions"]) == (8, K, 8 * K)
    train = load_split(handle.dataset_id, 2.0, "train", root=tmp_path)
    assert train.rx.shape == (8, 2, K) and train.tx_bits.shape == (8, 2, K, 4)
    assert train.eval_mask.all() and train.meta["guard_symbols"] == 0
    assert list(train.meta["row_frame"]) == [0] * 8
    val = load_split(handle.dataset_id, 2.0, "val", root=tmp_path, load_rx_predsp=True)
    channel = load_channel(cfg.channel)
    n_store = frame_samples(channel.ofdm, 8) * channel.ofdm.oversampling_store
    assert val.rx_predsp is not None and val.rx_predsp.shape == (1, 2, n_store)
    again = generate_dataset(cfg, root=tmp_path, device="cpu", log=lambda _m: None)
    assert again.dataset_id == handle.dataset_id


def test_ofdm_frame_length_and_guard_are_checked(tmp_path):
    with pytest.raises(ValueError, match="multiple"):
        generate_dataset(_tiny(symbols_per_frame=1000), root=tmp_path, device="cpu")
    with pytest.raises(ValueError, match="guard_symbols"):
        generate_dataset(_tiny(guard_symbols=98), root=tmp_path, device="cpu")


def test_declared_ofdm_dataset_configs():
    for name, powers in (
        ("ofdm_ltne_16qam_20gsps_5x100km", [-6.0, -4.0, -2.0, 0.0, 2.0]),
        ("ofdm_dp16qam_32gsps_20x80km", [float(p) for p in range(-3, 8)]),
    ):
        cfg = load_dataset_config(name)
        channel = load_channel(cfg.channel)
        assert cfg.channel == name and list(cfg.launch_powers_dbm) == powers
        assert cfg.frames == {"train": 8, "val": 2, "test": 4}
        assert cfg.symbols_per_frame == 335 * channel.ofdm.n_data == 65660
        assert cfg.guard_symbols == 0 and cfg.store_rx_predsp == ("val", "test")
    tiny = load_dataset_config(TINY)
    assert tiny.symbols_per_frame % load_channel(tiny.channel).ofdm.n_data == 0


@pytest.mark.parametrize(
    "name, expected_hash",
    [
        ("ofdm_ltne_16qam_20gsps_5x100km", "46aeddbe910c"),
        ("ofdm_dp16qam_32gsps_20x80km", "848e685329cb"),
    ],
)
def test_ofdm_dataset_ids(name, expected_hash):
    cfg = load_dataset_config(name)
    assert dataset_id_for(cfg, load_channel(cfg.channel)) == f"{name}-{expected_hash}"


def test_ofdm_rows_keep_frame_order():
    cfg = _tiny(frames={"train": 2, "val": 1, "test": 1})
    channel = load_channel(cfg.channel)
    from optical_comm.data.generation import frame_rows, frame_seed
    from optical_comm.simulation.ofdm.pipeline import simulate_ofdm_frame

    frame = simulate_ofdm_frame(
        channel, 2.0, cfg.symbols_per_frame, frame_seed(1234, "train", 2.0, 0), "cpu"
    )
    rows = frame_rows(frame, 0)
    np.testing.assert_array_equal(rows["tx"][3], frame.tx_symbols[:, 3])
    np.testing.assert_array_equal(rows["rx"][5], frame.rx_dsp[:, 5])
