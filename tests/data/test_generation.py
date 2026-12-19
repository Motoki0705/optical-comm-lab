"""Fixed-data generation: layout, seeding independence, hash-verified reuse, identity checks."""

import dataclasses
import json
import shutil

import h5py
import numpy as np
import pytest

from optical_comm.data.dataset import load_split
from optical_comm.data.generation import (
    DatasetConfig,
    frame_rows,
    generate_dataset,
    load_dataset_config,
)
from optical_comm.data.schema import SPLITS, power_key
from optical_comm.data.storage import array_sha256
from optical_comm.data.synthetic import (
    SyntheticChannel,
    SyntheticFrame,
    generate_synthetic_dataset,
    simulate_synthetic_frame,
)
from optical_comm.simulation.transmitter.modulation import bits_to_labels

POWERS = (0.0, 3.0)


def _config(**overrides):
    values = dict(
        name="syn",
        channel="synthetic",
        launch_powers_dbm=POWERS,
        frames={"train": 2, "val": 1, "test": 2},
        symbols_per_frame=1024,
        guard_symbols=32,
        root_seed=11,
        store_rx_predsp=("val", "test"),
    )
    values.update(overrides)
    return DatasetConfig(**values)


def _generate(root, cfg=None, simulator=simulate_synthetic_frame, channel=None):
    channel = channel or SyntheticChannel()
    return generate_dataset(
        cfg or _config(),
        root=root,
        device="cpu",
        simulator=simulator,
        channel_loader=lambda _name: channel,
        log=lambda _m: None,
    )


def test_power_key_is_unambiguous():
    assert power_key(3) == "p+3.0dBm"
    assert power_key(-3.0) == "p-3.0dBm"
    assert power_key(-0.0) == "p+0.0dBm"
    assert power_key(0.25) == "p+0.25dBm"
    with pytest.raises(ValueError):
        power_key(0.12345)


def test_layout_manifest_and_hashes(tmp_path):
    handle = _generate(tmp_path)
    name, digest = handle.dataset_id.rsplit("-", 1)
    assert name == "syn" and len(digest) == 12 and int(digest, 16) >= 0
    manifest = json.loads((handle.path / "manifest.json").read_text())
    assert manifest["status"] == "complete" and manifest["dataset_id"] == handle.dataset_id
    assert manifest["channel"]["config_hash"] == SyntheticChannel().config_hash()
    assert manifest["generations"][0]["package_version"]
    assert "git_commit" in manifest["generations"][0]
    assert manifest["regeneration_command"].startswith("python -m optical_comm.data.generation")
    assert manifest["simulator"] == "optical_comm.data.synthetic.simulate_synthetic_frame"
    assert set(manifest["files"]) == {f"{power_key(p)}/{s}.h5" for p in POWERS for s in SPLITS}
    for rel, entry in manifest["files"].items():
        with h5py.File(handle.path / rel) as f:
            for array_name, info in entry["arrays"].items():
                assert array_sha256(f[array_name][()]) == info["sha256"]
            assert ("rx_predsp" in f) == (entry["split"] in ("val", "test"))
        assert len(entry["frames"]) == _config().frames[entry["split"]]


def test_splits_and_powers_never_share_symbol_sequences(tmp_path):
    handle = _generate(tmp_path)
    manifest = handle.manifest
    keys = [tuple(fr["spawn_key"]) for e in manifest["files"].values() for fr in e["frames"]]
    assert len(set(keys)) == len(keys)
    grams: dict[tuple[float, str], set[bytes]] = {}
    for power in POWERS:
        for split in SPLITS:
            labels = bits_to_labels(handle.load(power, split).tx_bits).astype(np.uint8)
            found = set()
            for row in labels:  # [2, N]
                for pol in row:
                    windows = np.lib.stride_tricks.sliding_window_view(pol, 32)
                    found.update(w.tobytes() for w in windows)
            grams[(power, split)] = found
    names = list(grams)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            assert not grams[a] & grams[b], f"{a} and {b} share a 32-symbol sequence"


def test_rerun_reuses_files_without_propagation(tmp_path):
    calls = []

    def counting(*args, **kwargs):
        calls.append(1)
        return simulate_synthetic_frame(*args, **kwargs)

    first = _generate(tmp_path, simulator=counting)
    n_frames = len(POWERS) * sum(_config().frames.values())
    assert len(calls) == n_frames
    before = (first.path / "manifest.json").read_bytes()
    second = _generate(tmp_path, simulator=counting)
    assert len(calls) == n_frames and second.dataset_id == first.dataset_id
    assert (first.path / "manifest.json").read_bytes() == before


def test_modified_content_is_refused(tmp_path):
    handle = _generate(tmp_path)
    path = handle.path / f"{power_key(0.0)}/train.h5"
    with h5py.File(path, "r+") as f:
        f["rx"][0, 0, 100] = f["rx"][0, 0, 100] + 1.0
    with pytest.raises(ValueError, match="hash mismatch"):
        load_split(handle.dataset_id, 0.0, "train", root=tmp_path)
    with pytest.raises(ValueError, match="hash mismatch"):
        _generate(tmp_path)


def test_missing_file_is_regenerated_and_must_match(tmp_path):
    handle = _generate(tmp_path)
    path = handle.path / f"{power_key(3.0)}/test.h5"
    recorded = handle.manifest["files"][f"{power_key(3.0)}/test.h5"]["arrays"]
    path.unlink()
    _generate(tmp_path)
    with h5py.File(path) as f:
        assert array_sha256(f["rx"][()]) == recorded["rx"]["sha256"]
    path.unlink()

    def different(*args, **kwargs):
        frame = simulate_synthetic_frame(*args, **kwargs)
        return dataclasses.replace(frame, rx_dsp=frame.rx_dsp * np.complex64(1.001))

    with pytest.raises(ValueError, match="was generated by"):
        _generate(tmp_path, simulator=different)
    # Same simulator identity, changed output (e.g. edited code): the hashes catch it.
    different.__module__ = simulate_synthetic_frame.__module__
    different.__qualname__ = simulate_synthetic_frame.__qualname__
    with pytest.raises(ValueError, match="regenerated content differs"):
        _generate(tmp_path, simulator=different)


def test_dataset_id_identity_checks(tmp_path):
    handle = _generate(tmp_path)
    shutil.copytree(handle.path, tmp_path / "syn-000000000000")
    with pytest.raises(ValueError, match="dataset_id mismatch"):
        load_split("syn-000000000000", 0.0, "train", root=tmp_path)
    changed = _generate(tmp_path, cfg=_config(root_seed=12))
    assert changed.dataset_id != handle.dataset_id
    other_channel = _generate(tmp_path, channel=SyntheticChannel(snr_db=20.0))
    assert other_channel.dataset_id != handle.dataset_id


def test_load_split_schema(tmp_path):
    handle = _generate(tmp_path)
    split = handle.load(3.0, "test", load_rx_predsp=True)
    rows, n, guard = 2, 1024, 32
    assert split.rx.shape == (rows, 2, n) and split.rx.dtype == np.complex64
    assert split.tx.dtype == np.complex64 and split.tx_bits.shape == (rows, 2, n, 4)
    assert split.rx_predsp.shape == (rows, 2, 2 * n)
    expected_mask = np.zeros((rows, n), bool)
    expected_mask[:, guard : n - guard] = True
    assert np.array_equal(split.eval_mask, expected_mask)
    assert split.meta["row_frame"] == [0, 1] and split.modulation_order == 16
    assert [f["channel"] for f in split.meta["frames"]] == ["synthetic", "synthetic"]
    assert split.meta["dataset_id"] == handle.dataset_id and split.power_dbm == 3.0
    assert not split.rx.flags.writeable and not split.tx.flags.writeable
    with pytest.raises(ValueError, match="without rx_predsp"):
        handle.load(3.0, "train", load_rx_predsp=True)
    with pytest.raises(FileNotFoundError):
        handle.load(1.0, "train")


def test_label_misalignment_is_rejected(tmp_path):
    def shifted(*args, **kwargs):
        frame = simulate_synthetic_frame(*args, **kwargs)
        return dataclasses.replace(frame, tx_symbols=np.roll(frame.tx_symbols, 1, axis=1))

    with pytest.raises(ValueError, match="label misalignment"):
        _generate(tmp_path, simulator=shifted)


def test_ofdm_shaped_frames_become_rows():
    bits = np.random.default_rng(0).integers(0, 2, (2, 3, 8, 4), dtype=np.uint8)
    tx = np.zeros((2, 3, 8), np.complex128)
    frame = SyntheticFrame(bits, tx, np.zeros((2, 16), np.complex64), tx.astype(np.complex64))
    rows = frame_rows(frame, guard=0)
    assert rows["rx"].shape == (3, 2, 8) and rows["tx_bits"].shape == (3, 2, 8, 4)
    assert rows["eval_mask"].all()


def test_declared_dataset_configs():
    cfg = load_dataset_config("sc_dp16qam_32gbd_20x80km")
    assert cfg.channel == "sc_dp16qam_32gbd_20x80km"
    assert cfg.launch_powers_dbm == tuple(float(p) for p in range(-3, 8))
    assert cfg.frames == {"train": 8, "val": 2, "test": 4}
    assert cfg.symbols_per_frame == 65536 and cfg.guard_symbols == 1024
    eval_length = cfg.symbols_per_frame - 2 * cfg.guard_symbols
    assert eval_length == 63488 == 124 * 512
    assert cfg.store_rx_predsp == ("val", "test")
    tiny = load_dataset_config("tiny")
    assert (tiny.symbols_per_frame - 2 * tiny.guard_symbols) % 512 == 0
    with pytest.raises(ValueError, match="unknown dataset config keys"):
        DatasetConfig.from_mapping({**cfg.content(), "extra": 1})
    with pytest.raises(ValueError):
        _config(frames={"train": 1, "val": 0, "test": 1})


def test_synthetic_helper_matches_generic_generation(tmp_path):
    handle = generate_synthetic_dataset(tmp_path, symbols_per_frame=512, guard_symbols=16)
    assert handle.load(0.0, "val").rx.shape == (1, 2, 512)
