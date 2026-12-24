"""Teacher data: span relations, frame-level splits, independence and hash checks."""

import json
import math
import shutil
from dataclasses import replace
from functools import partial

import numpy as np
import pytest

from optical_comm.data.generation import frame_seed
from optical_comm.forward import data, paper_metrics, physics, runner, train
from optical_comm.forward.data import (
    SplitSpec,
    generate,
    load_forward_dataset_config,
    load_span_split,
    power_dir,
)
from optical_comm.forward.link import ForwardLink
from optical_comm.forward.terminal_training import TerminalFrames
from optical_comm.simulation.config import load_channel_config

CFG = load_forward_dataset_config("tiny")
CHANNEL = load_channel_config(CFG.channel)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    root = tmp_path_factory.mktemp("datasets")
    dataset_id = generate(CFG, root=root, device="cpu", log=lambda _: None)
    return root, dataset_id


def test_power_directory_names():
    assert [power_dir(p) for p in (0.0, 3.0, -3.0, 1.5, 0.25)] == [
        "p+0.0dBm", "p+3.0dBm", "p-3.0dBm", "p+1.5dBm", "p+0.25dBm",
    ]  # fmt: skip


@pytest.mark.parametrize("symbols", [1024, 1029, 1344, 1536, 15000, 16384, 16800])
def test_frame_lengths_with_small_prime_factors(symbols):
    assert SplitSpec(1, symbols, (0.0,)).symbols == symbols


@pytest.mark.parametrize("symbols", [0, -1024, 960, 1023, 1025, 1100, 16384 * 11])
def test_other_frame_lengths_are_rejected(symbols):
    with pytest.raises(ValueError, match="symbols >= 1024"):
        SplitSpec(1, symbols, (0.0,))


def test_shapes_and_span_relation(tiny):
    root, dataset_id = tiny
    split = load_span_split(dataset_id, 4.0, "train", root=root)
    n = 1024 * CHANNEL.signal.sps_sim
    assert split.x.shape == split.y.shape == (2, 3, 2, n)
    assert split.x_rx.shape == (2, 2, n) and split.tx_bits.shape == (2, 2, 1024, 4)
    assert not split.x.flags.writeable
    gain = math.sqrt(CHANNEL.span_gain)
    link = ForwardLink.build(CHANNEL, 4.0, 1024, device="cpu")
    for frame in range(2):
        seed = frame_seed(CFG.root_seed, "train", 4.0, frame)
        _, _, x0 = link.launch(seed)
        assert np.allclose(split.x[frame, 0], x0.numpy(), rtol=1e-6, atol=0)  # complex64 storage
        for k in range(3):
            nxt = split.y[frame, k].astype(np.complex128) * gain + link.ase(seed, k).numpy()
            target = split.x[frame, k + 1] if k < 2 else split.x_rx[frame]
            scale = np.sqrt(np.mean(np.abs(target) ** 2))
            assert np.max(np.abs(nxt - target)) < 1e-6 * scale


def test_splits_are_independent(tiny):
    root, dataset_id = tiny
    manifest = json.loads((root / dataset_id / "manifest.json").read_text())
    # The descriptions in the manifests of all published dual-polarization teachers.
    assert manifest["teacher"] == (
        "precise SSFM of forward.link.ForwardLink (bit-identical to simulate_frame); "
        "y_k is the span output before its EDFA, without new ASE"
    )
    for file in manifest["files"].values():
        check = file["simulate_frame_check"]
        assert list(check) == [
            *("frame", "tx_bits_equal", "rx_predsp_max_abs_diff", "rx_predsp_rms", "note")
        ]
        assert check["note"] == (
            "x_rx is stored as complex64; simulate_frame keeps complex128 to the front-end"
        )
    keys = [tuple(f["seed"]["spawn_key"]) for v in manifest["files"].values() for f in v["frames"]]
    assert len(keys) == len(set(keys))
    symbols = {}
    for split, power in (("train", 0.0), ("train", 4.0), ("val", 4.0), ("test", 4.0)):
        loaded = load_span_split(dataset_id, power, split, root=root, arrays=("tx_symbols",))
        symbols[(split, power)] = loaded.tx_symbols
    seen: dict[bytes, tuple] = {}
    for key, tx in symbols.items():
        for row in tx.reshape(-1, tx.shape[-1]):
            for start in range(0, row.size - 32, 97):
                chunk = row[start : start + 32].tobytes()
                assert seen.setdefault(chunk, key) == key


def test_counting_only_split_has_no_spans(tiny):
    root, dataset_id = tiny
    split = load_span_split(dataset_id, 4.0, "test", root=root, arrays=("x_rx", "tx_symbols"))
    assert split.x.size == 0 and split.x_rx.shape == (1, 2, 2048 * 4)
    with pytest.raises(KeyError):
        load_span_split(dataset_id, 4.0, "test", root=root)


def test_files_of_some_spans_are_kept_from_readers_of_the_whole_link(tmp_path):
    """Two of three spans: training lacks the end of the link, the test its launch."""
    every = SplitSpec(1, 1024, (4.0,), store_spans=(0, 1, 2))
    splits = {
        "train": replace(every, store_spans=(0, 1)),
        "val": every,
        "test": SplitSpec(1, 2560, (4.0,), store_spans=(1, 2)),
    }
    cfg = replace(CFG, splits=splits)
    dataset_id = generate(cfg, root=tmp_path, device="cpu", log=lambda _: None)

    def load(split, **kwargs):
        return load_span_split(dataset_id, 4.0, split, root=tmp_path, **kwargs)

    for arrays in (data.ARRAYS, ("x", "tx_symbols"), ("y",)):
        with pytest.raises(ValueError, match="keeps only the zero-based spans"):
            load("train", arrays=arrays)
    # x_rx is the end of the whole link in every file, and the labels do not depend on spans.
    whole = load("train", arrays=("x_rx", "tx_symbols", "tx_bits"))
    assert whole.x.size == whole.y.size == 0 and whole.x_rx.shape == (1, 2, 4096)
    asked = load("train", partial_spans=True)
    assert asked.meta["stored_spans"] == (0, 1) and asked.x.shape[1] == asked.y.shape[1] == 2
    assert load("val").x.shape[1] == 3  # naming every span is not partial

    fit = replace(train.load_training_config(), powers_dbm=[4.0], scale_powers_mw=[10**0.4])
    args = (fit.powers_dbm, fit.scale, CHANNEL, "cpu", tmp_path)
    assert len(TerminalFrames.load(dataset_id, "val", *args).targets) == 1
    with pytest.raises(ValueError, match="keeps only the zero-based spans"):
        TerminalFrames.load(dataset_id, "train", *args)
    options = dict(channel=CHANNEL, device="cpu", root=tmp_path / "out", dataset_root=tmp_path)
    for evaluate in (
        paper_metrics.evaluate_seq2seq,  # reads the launch only
        partial(runner.evaluate_method, track="paper", count={}),  # reads every span
    ):
        with pytest.raises(ValueError, match="keeps only the zero-based spans"):
            evaluate("m", physics.linear_span, dataset_id, 4.0, measure_time=False, **options)
    assert not (tmp_path / "out").exists()

    rows = train.load_examples(
        dataset_id,
        "train",
        fit,
        CHANNEL,
        fdd=False,
        device="cpu",
        root=tmp_path,
        training_spans=[0, 1],
    )
    assert rows.spans == len(rows.inputs) == 2


@pytest.mark.parametrize("key", ["p+0.0dBm/val.h5", "p+4.0dBm/test.h5"])
def test_rerun_verifies_and_missing_file_reproduces_hashes(tiny, key):
    root, dataset_id = tiny
    path = root / dataset_id / key
    before = json.loads((root / dataset_id / "manifest.json").read_text())
    path.unlink()
    assert generate(CFG, root=root, device="cpu", log=lambda _: None) == dataset_id
    after = json.loads((root / dataset_id / "manifest.json").read_text())
    assert after["files"][key]["arrays"] == before["files"][key]["arrays"]
    check = after["files"][key]["simulate_frame_check"]
    assert (
        check["tx_bits_equal"] and check["rx_predsp_max_abs_diff"] < 1e-5 * check["rx_predsp_rms"]
    )


def test_cross_check_of_the_first_span_only(tmp_path, monkeypatch):
    short = replace(CFG, splits={"train": SplitSpec(1, 1024, (4.0,))})
    cfg = replace(short, check_spans=1)
    assert "check_spans" not in short.content() and cfg.content()["check_spans"] == 1
    assert data.dataset_id_for(short, CHANNEL) != data.dataset_id_for(cfg, CHANNEL)
    simulate, spans = data.simulate_frame, []

    def spy(channel, *args, **kwargs):
        spans.append(channel.fiber.n_spans)
        return simulate(channel, *args, **kwargs)

    monkeypatch.setattr(data, "simulate_frame", spy)
    dataset_id = generate(cfg, root=tmp_path, device="cpu", log=lambda _: None)
    manifest = json.loads((tmp_path / dataset_id / "manifest.json").read_text())
    check = manifest["files"]["p+4.0dBm/train.h5"]["simulate_frame_check"]
    assert spans == [1] and (check["spans_checked"], check["n_spans"]) == (1, 3)
    assert check["rx_predsp_max_abs_diff"] < 1e-6 * check["rx_predsp_rms"]
    # The manifest claims this comparison and no more.
    assert manifest["teacher"] == (
        "precise SSFM of forward.link.ForwardLink (frame 0 of each file compared with "
        "simulate_frame after span 1 of 3 only: equal bits, and received samples before the DSP "
        "within 1e-05 of their RMS); y_k is the span output before its EDFA, without new ASE"
    )
    assert check["note"].startswith("the compared field, x of span 2, is stored as complex64")
    # The stored config carries the choice, so reading the file finds the same id.
    split = load_span_split(dataset_id, 4.0, "train", root=tmp_path)

    link = ForwardLink.build(CHANNEL, 4.0, 1024, device="cpu")
    arrays = {k: getattr(split, k).copy() for k in ("x", "x_rx", "tx_bits")}
    seed = frame_seed(CFG.root_seed, "train", 4.0, 0)
    arrays["x"][0, 1] *= 1.001
    with pytest.raises(ValueError, match="does not match simulate_frame"):
        data._check_frame(link, seed, arrays, "train", 1)
    data._check_frame(link, seed, arrays, "train")  # the whole link compares x_rx
    for wrong in (3, 0, 1.0):
        with pytest.raises(ValueError, match="check_spans"):
            generate(replace(cfg, check_spans=wrong), root=tmp_path, device="cpu")
    with pytest.raises(ValueError, match="stored span fields"):
        replace(CFG, check_spans=1)  # its test split keeps no spans


def test_tampered_file_is_rejected(tiny, tmp_path):
    import h5py

    root, dataset_id = tiny
    copy = tmp_path / "copy"
    shutil.copytree(root / dataset_id, copy / dataset_id)
    with h5py.File(copy / dataset_id / "p+4.0dBm" / "train.h5", "r+") as handle:
        handle["y"][0, 0, 0, 0] += 1e-3
    with pytest.raises(ValueError, match="hash"):
        load_span_split(dataset_id, 4.0, "train", root=copy)
    with pytest.raises(ValueError, match="no file"):
        load_span_split(dataset_id, 3.0, "train", root=root)


@pytest.mark.parametrize("change", ["count", "number", "swap", "entropy", "spawn_key"])
def test_manifest_frame_seeds_checked_on_reuse_and_read(tiny, tmp_path, change):
    root, dataset_id = tiny
    directory = tmp_path / dataset_id
    shutil.copytree(root / dataset_id, directory)
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text())
    frames = manifest["files"]["p+0.0dBm/train.h5"]["frames"]
    if change == "count":
        frames.pop()
    elif change == "number":
        frames[1]["frame"] = 0
    elif change == "swap":
        frames[0]["seed"], frames[1]["seed"] = frames[1]["seed"], frames[0]["seed"]
    elif change == "entropy":
        frames[1]["seed"]["entropy"] = str(CFG.root_seed + 1)
    else:
        frames[1]["seed"]["spawn_key"][0] += 1
    path.write_text(json.dumps(manifest))

    with pytest.raises(ValueError, match="seed"):
        generate(CFG, root=tmp_path, device="cpu")
    # Disabling payload hashes must not disable seed validation.
    with pytest.raises(ValueError, match="seed"):
        load_span_split(dataset_id, 0.0, "train", root=tmp_path, verify=False)
