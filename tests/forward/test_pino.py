"""Analytic Manakov limits, physics-only training and terminal inference costs."""

import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from optical_comm.data.generation import frame_seed
from optical_comm.forward import data, timing, train
from optical_comm.forward.link import ForwardLink
from optical_comm.forward.models import build_model
from optical_comm.forward.models.base import SpanContext, steps_to_field
from optical_comm.forward.models.pino import PINOConfig, manakov_residual
from optical_comm.forward.models.ssfm import span_parameters
from optical_comm.forward.pino_training import Launches
from optical_comm.forward.surrogate import chain_count, surrogate_factory
from optical_comm.simulation.config import load_channel_config

CHANNEL = load_channel_config("test_dp16qam_32gbd_3x80km")
COMMON = train.load_training_config()


@pytest.mark.parametrize("case", ["dispersion", "kerr", "lossy_kerr"])
def test_analytic_manakov_solutions(case):
    physics = PINOConfig().physics
    if case == "dispersion":
        physics["gamma"] = 0
    else:
        physics["beta2"] = 0
    if case != "lossy_kerr":
        physics["alpha"] = 0
    z = torch.linspace(0, 1, 17, dtype=torch.double)
    t = torch.linspace(-3, 2, 17, dtype=torch.double)
    amplitudes = torch.tensor([1 + 0.2j, -0.7j], dtype=torch.cdouble)
    omega = torch.tensor([1.25, -0.8], dtype=torch.double)

    def field(z, t):
        distance = z[:, None] * physics["length"]
        loss = physics["alpha"]
        effective = -torch.expm1(-loss * distance) / loss if loss else distance
        phase = t[:, None] * omega
        phase = phase + distance * physics["beta2"] * (omega * physics["symbol_rate"]) ** 2 / 2
        power = amplitudes.abs().square().sum() * physics["scale"] ** 2
        phase = phase + (8 / 9) * physics["gamma"] * power * effective
        return amplitudes * torch.exp(-loss * distance / 2 + 1j * phase)

    residual = manakov_residual(field, z, t, physics)
    assert residual.shape == (17, 2) and residual.abs().max() < 1e-12
    wrong = dict(physics, alpha=physics["alpha"] + 1e-5)
    assert manakov_residual(field, z, t, wrong).abs().max() > 0.1


@pytest.mark.parametrize("effect", ["dispersion", "kerr"])
def test_lossy_tones_match_reference_span_and_pino(effect):
    channel = load_channel_config("sc_dp16qam_32gbd_20x80km")
    zero = "gamma_per_w_km" if effect == "dispersion" else "dispersion_ps_per_nm_km"
    channel = channel.with_overrides({"fiber": {zero: 0.0}})
    link = ForwardLink.build(channel, 3.0, 64, "cpu")
    physics = span_parameters(channel, COMMON.scale)
    # Integer FFT bins of opposite sign, one per polarization. The PINO
    # coordinates count symbols, while the reference samples four times faster.
    bins = torch.tensor([7, -13], dtype=torch.double)
    omega = 2 * torch.pi * bins / link.n_symbols
    t = torch.arange(link.n_samples, dtype=torch.double) / channel.signal.sps_sim
    amplitudes = torch.tensor([1 + 0.2j, -0.7j], dtype=torch.cdouble)
    x = COMMON.scale * amplitudes * torch.exp(1j * t[:, None] * omega)
    y = link.reference_span(x.T.contiguous(), 0).T
    # Derive attenuation and effective length directly in dB and km.
    fiber = channel.fiber
    loss_db = fiber.alpha_db_per_km * fiber.span_length_km
    torch.testing.assert_close(y.abs(), x.abs() * 10 ** (-loss_db / 20), rtol=1e-12, atol=1e-15)
    power_w = x[0].abs().square().sum()
    omega_si = omega * channel.signal.symbol_rate_gbaud * 1e9

    def field(z, t):
        km = z[:, None] * fiber.span_length_km
        gain = 10 ** (-fiber.alpha_db_per_km * km / 20)
        effective_km = (1 - gain.square()) / (fiber.alpha_db_per_km * np.log(10) / 10)
        phase = channel.beta2 * omega_si.square() * km * 1e3 / 2
        phase = phase + (8 / 9) * fiber.gamma_per_w_km * power_w * effective_km
        return amplitudes * gain * torch.exp(1j * (omega * t[:, None] + phase))

    z = torch.ones_like(t)
    torch.testing.assert_close(field(z, t), y / COMMON.scale, rtol=1e-12, atol=1e-14)
    assert manakov_residual(field, z, t, physics).abs().max() < 1e-12


@pytest.mark.parametrize("at_output", [False, True])
def test_teacher_endpoint_residual_discriminates_phase_signs(at_output):
    channel = load_channel_config("sc_dp16qam_32gbd_20x80km")
    link = ForwardLink.build(channel, 6.0, 256, "cpu")
    physics = span_parameters(channel, COMMON.scale)
    x = link.launch(np.random.SeedSequence(78))[2]
    y = link.reference_span(x, 0)
    # One-sided differences from inside the same span, before EDFA.
    h = -1e-5 if at_output else 1e-5
    steps = link.steps.copy() if at_output else np.zeros(1)
    steps[-1] += h * channel.span_length
    nearby = link.propagator.forward(x, steps)
    u = (y if at_output else x).T / COMMON.scale
    dz = (nearby.T / COMMON.scale - u) / h
    # Periodic spectral second derivative, in radians per symbol.
    dt = 1 / channel.signal.sps_sim
    omega = 2 * torch.pi * torch.fft.fftfreq(link.n_samples, d=dt, dtype=torch.double)
    dtt = torch.fft.ifft(-omega[:, None].square() * torch.fft.fft(u, dim=0), dim=0)

    def local_field(z, t):
        # At zero offsets this polynomial supplies exactly the three measured
        # quantities u, dz and dtt to the production residual via autodiff.
        return u + z[:, None] * dz + 0.5 * t[:, None].square() * dtt

    offsets = torch.zeros(link.n_samples, dtype=torch.double)

    def rms(params):
        r = manakov_residual(local_field, offsets, offsets, params)
        return r.abs().square().mean().sqrt().item()

    actual = rms(physics)
    assert actual < 1e-3
    for key in ("beta2", "gamma"):
        flipped = rms({**physics, key: -physics[key]})
        assert actual < 0.05 * flipped, (key, actual, flipped)


def test_losses_restore_span_attenuation_inside_autodiff():
    # With Kerr disabled, a constant compensated field v gives A/s = v exp(-αLz/2).
    physics = dict(PINOConfig().physics, gamma=0.0)
    model = build_model("pino", dict(width=4, layers=1, basis=1, physics=physics), 4).double()
    with torch.no_grad():
        for net in (*model.branches, model.trunk):
            net[-1].weight.zero_()
            net[-1].bias.fill_(1)
    x = torch.ones(1, model.context().length, 16, dtype=torch.double)
    residual, boundary = model.losses(x, torch.Generator().manual_seed(7))
    assert boundary == 0 and residual < 1e-24

    model.attenuation *= -1
    wrong, _ = model.losses(x, torch.Generator().manual_seed(7))
    assert wrong > 1


def test_boundary_and_physics_gradients():
    model = build_model("pino", dict(width=12, layers=2, basis=5), 4).double()
    x = torch.randn(3, 20, 16, dtype=torch.double)
    residual, boundary = model.losses(x, torch.Generator().manual_seed(1))
    times = torch.arange(80, dtype=torch.double) / 4 - 10
    basis = model.trunk(torch.stack((torch.zeros_like(times), times), dim=1))
    i, q = [branch(x.flatten(1)).reshape(3, 2, 5) @ basis.T for branch in model.branches]
    expected = torch.complex(i, q)
    error = expected - steps_to_field(x, 4)
    torch.testing.assert_close(boundary, error.abs().square().mean() / 2)
    residual.backward()
    for net in (*model.branches, model.trunk):
        assert net[0].weight.grad.norm() > 0
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    residual, boundary = model.losses(x, torch.Generator())
    assert residual == 0
    torch.testing.assert_close(boundary, x.square().mean())


def test_counts_and_frozen_terminal_queries():
    spec = train.load_model_spec("pino")
    for m, cfg in zip((6, 12), spec.candidates(), strict=True):
        model = build_model(spec.model, cfg, 4).eval()
        assert model.context() == SpanContext(m, 8, m)
        branch = 128 * ((2 * m + 8) * 16 + 3 * 128)
        trunk = 128 * (2 + 2 * 128 + 64)
        assert model.n_params() == 2 * (branch + 4 * 128) + trunk + 3 * 128 + 64
        macs = 2 * branch + 32 * 4 * 64
        assert chain_count(model, 65536, 4, 20)["total"] == 20 * (macs / 16 + 16 + 8)
        x = torch.randn(2, model.context().length, 16)
        with torch.no_grad():
            predict = model.inference_map(64)
            with FlopCounterMode(display=False) as counter:
                actual = predict(x)
            assert counter.get_total_flops() == 2 * len(x) * macs
            times = torch.arange(32) / 4 - 4
            basis = model.trunk(torch.stack((torch.ones_like(times), times), dim=1))
            expected = (model.coefficients(x) @ basis.T).transpose(1, 2).reshape(2, 8, 16)
            torch.testing.assert_close(actual, expected)
        link = ForwardLink.build(CHANNEL, 0, 64, "cpu")
        calls = []
        model.trunk.register_forward_hook(lambda *_, log=calls: log.append(1))
        rec = timing.measure(
            surrogate_factory(model, COMMON.scale),
            link,
            np.random.SeedSequence(7),
            warmup=0,
            repeats=1,
        )
        assert calls == [1]
        assert rec["precision"] == "torch.complex128"
        assert rec["network_precision"] == "torch.float32"


def test_detached_rollout_uses_correct_launch_gain_and_seed(monkeypatch):
    dataset = data.load_forward_dataset_config("tiny")
    launches = Launches.build(dataset, CHANNEL, [0.0, 4.0], COMMON.scale, "cpu")
    model = build_model("pino", dict(width=8, basis=4), 4)
    monkeypatch.setattr(ForwardLink, "reference_span", lambda *_: pytest.fail("SSFM"))
    for cycle in (0, 1):
        later = launches.rollout(model, 1024, cycle)
        assert model.training and not later.requires_grad
        for j, link in enumerate(launches.links):
            seed = frame_seed(dataset.root_seed, "train", link.launch_power_dbm, cycle)
            x = link.launch(seed)[2]
            torch.testing.assert_close(x, launches.fields[2 * j + cycle])
            span = surrogate_factory(model, COMMON.scale, 1024)(link)
            for k in range(2):
                x = span(x, k) * link.amplitude_gain + link.ase(seed, k)
                expected = (x / COMMON.scale).to(torch.complex64)
                torch.testing.assert_close(steps_to_field(later[2 * j + k], 4), expected)
    assert not torch.equal(later, launches.rollout(model, 1_024, 0))


@pytest.fixture
def pino_run(tmp_path):
    powers = tuple(COMMON.powers_dbm)
    dataset = replace(
        data.load_forward_dataset_config("tiny"),
        splits={
            "train": data.SplitSpec(1, 1024, powers),
            "val": data.SplitSpec(1, 1024, powers),
            "test": data.SplitSpec(1, 4096, powers),
        },
    )
    dataset_id = data.generate(dataset, root=tmp_path, device="cpu", log=lambda _: None)
    for p in powers:
        (tmp_path / dataset_id / data.power_dir(p) / "train.h5").unlink()
    cfg = replace(
        COMMON,
        candidate_updates=1,
        max_updates=2,
        batch_positions=256,
        learning_rates=(0.001,),
        validation_interval=1,
    )
    spec = train.load_model_spec("pino")
    spec = replace(spec, config=dict(spec.config, width=8, layers=1, basis=4, refresh=1))
    return spec, cfg, dataset_id


def test_divergence_records_partial_physics_time(tmp_path, pino_run, monkeypatch):
    # Fail the first candidate, then the second main update after one validation.
    now = 0.0
    norms = iter([float("inf"), 1.0, 1.0, float("nan")])
    validate = train.validate

    def clip(*args):
        nonlocal now
        now += 2
        return next(norms)

    def timed_validation(*args):
        nonlocal now
        now += 10
        return validate(*args)

    monkeypatch.setattr(train, "time", SimpleNamespace(perf_counter=lambda: now))
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", clip)
    monkeypatch.setattr(train, "validate", timed_validation)
    with pytest.raises(FloatingPointError, match="non-finite gradient norm"):
        train.run_training(*pino_run, device="cpu", root=tmp_path, dataset_root=tmp_path)

    out = tmp_path / "common" / "pino"
    summary = json.loads((out / "train_summary.json").read_text())
    failed = summary["candidates"][0]
    assert failed["stop_reason"] == "diverged" and "validation" not in failed
    assert failed["physics_training_s"] == 2 and "physics_gpu_s" not in failed
    assert json.loads((out / "train_log.jsonl").read_text().splitlines()[0]) == failed
    main = summary["stages"][0]
    assert main["updates"] == 1 and main["physics_training_s"] == 4


def test_selection_without_train_files(tmp_path, pino_run):
    spec, cfg, dataset_id = pino_run
    powers = tuple(cfg.powers_dbm)
    summary = train.run_training(
        spec,
        cfg,
        dataset_id,
        device="cpu",
        root=tmp_path,
        dataset_root=tmp_path,
        evaluate=True,
        measure_time=False,
    )
    assert summary["reload_check"]["matched"]
    assert len(summary["candidates"]) == 2 and summary["train_positions"] == 9 * 1024
    main = summary["stages"][0]
    assert main["residual_mse"] > 0 and main["boundary_mse"] > 0
    assert main["physics_training_s"] > 0 and "physics_gpu_s" not in main
    assert set(main["validation"]["nmse"]) == set(map(str, powers))
    for p in powers:
        path = tmp_path / "common" / "pino" / data.power_dir(p) / "metrics.json"
        record = json.loads(path.read_text())
        assert len(record["one_step"]) == 3 and record["split"] == "test"
        assert record["provenance"]["validation"] == summary["best"]["validation"]
