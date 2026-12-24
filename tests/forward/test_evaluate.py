"""Evaluation against the precise SSFM: limits, monotonicity, counting and the run record."""

import json
from dataclasses import replace

import numpy as np
import pytest

from optical_comm.experiments import runner as experiment_runner
from optical_comm.forward import complexity, physics, runner
from optical_comm.forward.data import ForwardDatasetConfig, SplitSpec, generate, load_span_split
from optical_comm.forward.evaluate import (
    chain,
    fixed_dbp,
    one_step_errors,
    paired_difference,
    symbol_metrics,
)
from optical_comm.forward.link import ForwardLink
from optical_comm.forward.runner import evaluate_method, physics_count
from optical_comm.simulation.config import load_channel_config

CFG = ForwardDatasetConfig(
    name="fwd_eval_test",
    channel="test_dp16qam_32gbd_3x80km",
    root_seed=3,
    splits={
        "train": SplitSpec(1, 1024, (4.0,)),
        "val": SplitSpec(1, 1024, (4.0,)),
        "test": SplitSpec(2, 2048, (6.0,)),
    },
)
CHANNEL = load_channel_config(CFG.channel)
GUARD = 128


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("datasets")
    dataset_id = generate(CFG, root=root, device="cpu", log=lambda _: None)
    split = load_span_split(dataset_id, 6.0, "test", root=root)
    link = ForwardLink.build(CHANNEL, 6.0, split.n_symbols, device="cpu")
    return root, dataset_id, split, link


def test_precise_reproduces_its_own_teacher(data):
    _, _, split, link = data
    steps = one_step_errors(physics.precise, split, link)
    assert max(s["nmse"] for s in steps) < 1e-12  # complex64 storage only
    per_span, received = chain(physics.precise, split, link)
    assert max(s["nmse"] for s in per_span) < 1e-11
    assert np.allclose(received[0], split.x_rx[0], rtol=0, atol=1e-6 * np.abs(split.x_rx[0]).max())


def test_linear_only_has_unit_nonlinear_residual(data):
    _, _, split, link = data
    for s in one_step_errors(physics.linear_span, split, link):
        assert s["nl_residual_nmse"] == pytest.approx(1.0, rel=1e-6)
        assert not s["nl_residual_withheld"]


def test_coarse_ssfm_converges_with_steps(data):
    _, _, split, link = data
    errors = [
        one_step_errors(physics.coarse_ssfm(k), split, link)[0]["nl_residual_nmse"]
        for k in (1, 2, 4, 8)
    ]
    assert errors == sorted(errors, reverse=True) and errors[-1] < 0.05 * errors[0]


def test_counting_rules():
    n = 4096
    assert complexity.fft_real_mults(n) == 4 * 2048 * 12
    linear = complexity.ssfm_link_count(1024, 4, 0, 20)
    # one linear operator per span and polarization plus the gain, per pol. symbol
    per = (2 * complexity.fft_real_mults(n) + 4 * n) / 1024 + 2 * 4
    assert linear["total"] == pytest.approx(20 * per)
    coarse = complexity.ssfm_link_count(1024, 4, 4, 20)["per_span"]
    assert coarse["kerr"] == pytest.approx(4 * 13 * 4 / 2)
    with pytest.raises(ValueError):
        complexity.fft_real_mults(1000)


def test_paired_difference_flags_bounds():
    measured = {"q_db": 9.0, "q_is_lower_bound": False, "snr_db": 15.0}
    bound = {"q_db": 13.0, "q_is_lower_bound": True, "snr_db": 20.0}
    assert paired_difference(measured, {**measured, "q_db": 9.5})[
        "abs_delta_q_db"
    ] == pytest.approx(0.5)
    flagged = paired_difference(measured, bound)
    assert flagged["delta_q_db"] is None and flagged["delta_q_status"] == "zero_errors_lower_bound"
    assert flagged["delta_snr_db"] == pytest.approx(-5.0)
    undefined = paired_difference({**measured, "q_db": None, "snr_db": -2.0}, measured)
    assert undefined["delta_q_db"] is None and undefined["delta_q_status"] == "undefined_q"
    assert undefined["delta_snr_db"] == pytest.approx(-17.0)


def test_fixed_dbp_depends_only_on_channel_and_power():
    a, b = fixed_dbp(CHANNEL, 6.0), fixed_dbp(CHANNEL, 6.0)
    assert a == b and a.xi == 1.0 and a.intensity_bandwidth_ghz is None and a.sps == 4


def test_physics_cli_preserves_existing_q64_results(tmp_path, monkeypatch):
    monkeypatch.setenv("NLC_OUTPUTS_ROOT", str(tmp_path))
    monkeypatch.setenv("NLC_DATASET_ROOT", str(tmp_path / "datasets"))
    method = tmp_path / "forward/common/physics/linear"
    saved = method / "p+6.0dBm/metrics.json"
    saved.parent.mkdir(parents=True)
    original = b'{"transmission_frames":{"n_frames":64}}'
    saved.write_bytes(original)

    # The default powers include 0 and 3 before the conflict at 6 dBm.
    with pytest.raises(FileExistsError, match="metrics.json"):
        runner.main(["--dataset", "waveform", "--methods", "linear", "--device", "cpu"])
    assert saved.read_bytes() == original
    assert list(method.iterdir()) == [saved.parent]


def test_physics_cli_refuses_uncountable_frames_before_the_gpu(tmp_path, monkeypatch):
    monkeypatch.setenv("NLC_OUTPUTS_ROOT", str(tmp_path / "outputs"))
    monkeypatch.setenv("NLC_DATASET_ROOT", str(tmp_path))
    monkeypatch.setattr(experiment_runner, "gpu_lock", lambda: pytest.fail("GPU lock"))
    cfg = replace(CFG, splits={"test": SplitSpec(1, 15360, (0.0,))})
    (tmp_path / "waveform").mkdir()
    manifest = {"dataset_id": "waveform", "config": cfg.content()}
    (tmp_path / "waveform/manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="15360 symbols .* power-of-two FFT length"):
        runner.main(["--dataset", "waveform", "--methods", "linear", "--device", "cuda"])
    assert not (tmp_path / "outputs").exists()


def test_evaluation_preserves_result_created_during_computation(data, tmp_path):
    root, dataset_id, _, link = data
    saved = tmp_path / "test/linear/p+6.0dBm/metrics.json"
    original = b'{"other_run":true}'

    def factory(link):
        if not saved.exists():
            saved.parent.mkdir(parents=True)
            saved.write_bytes(original)
        return physics.linear_span(link)

    with pytest.raises(FileExistsError):
        evaluate_method(
            "linear",
            factory,
            dataset_id,
            6.0,
            track="test",
            count=physics_count("linear", link),
            device="cpu",
            measure_time=False,
            root=tmp_path,
            dataset_root=root,
            guard=GUARD,
        )
    assert saved.read_bytes() == original


def test_run_record_of_precise_and_linear(data, tmp_path):
    root, dataset_id, split, link = data
    out = {}
    for method in ("precise", "linear"):
        out[method] = evaluate_method(
            method,
            physics.factory_for(method),
            dataset_id,
            6.0,
            track="test",
            count=physics_count(method, link),
            device="cpu",
            root=tmp_path,
            dataset_root=root,
            guard=GUARD,
        )
    for receiver in ("dbp", "cdc"):
        paired = out["precise"]["transmission"][receiver]["paired"]
        assert paired["delta_snr_db"] == pytest.approx(0.0, abs=1e-4)  # complex64 storage
        assert paired["delta_q_db"] in (None, 0.0)
    lin = out["linear"]["transmission"]["dbp"]
    # A linear surrogate under-models Kerr phase, so the exact-inverse DBP over-compensates.
    assert lin["paired"]["delta_snr_db"] < -0.5
    saved = json.loads((tmp_path / "test" / "linear" / "p+6.0dBm" / "metrics.json").read_text())
    assert saved["complexity"]["steps_per_span"] == 0 and saved["timing"]["repeats"] == 5
    assert out["precise"]["complexity"]["total"] > out["linear"]["complexity"]["total"]


def test_symbol_metrics_counts_only_eval_positions(data):
    _, _, split, _ = data
    perfect = [split.tx_symbols[f] for f in range(split.n_frames)]
    report = symbol_metrics(perfect, split, guard=GUARD)
    assert report["ber"]["errors"] == 0 and report["q_is_lower_bound"]
    assert sum(report["per_frame"]["bits"]) == split.n_frames * 2 * (2048 - 2 * GUARD) * 4


def test_counting_frames_extend_the_waveform_test_frames(data, tmp_path):
    root, dataset_id, split, link = data
    q_cfg = ForwardDatasetConfig(
        name="fwd_eval_qtest",
        channel=CFG.channel,
        root_seed=CFG.root_seed,
        splits={"test": SplitSpec(3, 2048, (6.0,), store_spans=False)},
    )
    q_id = generate(q_cfg, root=root, device="cpu", log=lambda _: None)
    q_split = load_span_split(
        q_id, 6.0, "test", root=root, arrays=("x_rx", "tx_symbols", "tx_bits")
    )
    assert np.array_equal(q_split.x_rx[:2], split.x_rx)  # same seeds -> superset
    rec = evaluate_method(
        "precise",
        physics.precise,
        dataset_id,
        6.0,
        track="test",
        count=physics_count("precise", link),
        device="cpu",
        measure_time=False,
        root=tmp_path,
        dataset_root=root,
        guard=GUARD,
        q_dataset_id=q_id,
    )
    assert rec["transmission_frames"] == {
        "dataset_id": q_id,
        "n_frames": 3,
        "n_symbols_per_frame": 2048,
    }
    assert rec["transmission"]["dbp"]["paired"]["delta_snr_db"] == pytest.approx(0.0, abs=1e-4)


@pytest.mark.parametrize(
    "track,method", [("a/run_status.json/b", "linear"), ("physics", "run_status.json")]
)
def test_physics_rejects_reserved_path_before_io(tmp_path, monkeypatch, track, method):
    monkeypatch.setenv("NLC_OUTPUTS_ROOT", str(tmp_path))
    with pytest.raises(ValueError, match="run_status.json"):
        runner.main(["--dataset", "unused", "--methods", "precise", method, "--track", track])
    with pytest.raises(ValueError, match="run_status.json"):
        evaluate_method(
            method, physics.linear_span, "unused", 0.0, track=track, count={}, root=tmp_path
        )
    assert not list(tmp_path.iterdir())


def test_chain_checks_all_seeds_before_first_ase(data, monkeypatch):
    root, dataset_id, _, link = data
    split = load_span_split(dataset_id, 6.0, "test", root=root)
    split.meta["frames"][1]["seed"]["spawn_key"][-1] = 0
    monkeypatch.setattr(link, "ase", lambda *args: pytest.fail("unexpected ASE draw"))
    with pytest.raises(ValueError, match="frame 1 .*seed"):
        chain(physics.precise, split, link)
