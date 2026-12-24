"""The scalar NLSE on the shared simulator: X carries everything and Y stays exactly zero."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from optical_comm.data.generation import frame_seed
from optical_comm.data.storage import read_manifest
from optical_comm.forward import complexity, data, evaluate, ofdm, physics, surrogate, train
from optical_comm.forward.link import ForwardLink
from optical_comm.forward.models.base import (
    SpanContext,
    SpanSurrogate,
    WindowOps,
    field_to_steps,
    steps_to_field,
)
from optical_comm.forward.single_polarization import (
    Y_SKIPPED,
    SinglePolarizationChannel,
    SinglePolarizationOfdmChannel,
    channel_from_dict,
)
from optical_comm.simulation.channels import load_channel
from optical_comm.simulation.config import load_channel_config
from optical_comm.simulation.ofdm.transmitter import pilot_symbols, training_grid, transmit_ofdm

SEED = np.random.SeedSequence(5)
C, H = 299_792_458.0, 6.62607015e-34


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def scalar_channel(*, ase=True, spans=2, step_km=0.5, **section):
    base = load_channel_config("sc_dp16qam_32gbd_20x80km").with_overrides(
        {
            "fiber": {"n_spans": spans, "beta3_ps3_per_km": 0.157},
            "amplifier": {"ase": ase},
            "ssfm": {"max_step_km": step_km},
        },
        "scalar",
    )
    return SinglePolarizationChannel.wrap(base, {"gamma_sp_per_w_km": 1.3, **section})


def ofdm_channel(*, ase=True, spans=2, step_km=0.5, fft=256):
    base = load_channel("ofdm_dp16qam_32gsps_20x80km").with_overrides(
        {
            "ofdm": {
                "sample_rate_gsps": 30.0,
                "fft_size": fft,
                "cyclic_prefix": fft // 4,
                "guard_subcarriers_low": 0,
                "guard_subcarriers_high": 0,
                "pilot_subcarriers": 1,
                "training_symbols": 2,
            },
            "fiber": {"n_spans": spans, "beta3_ps3_per_km": 0.157},
            "amplifier": {"ase": ase},
            "ssfm": {"max_step_km": step_km},
        },
        "ofdm",
    )
    return SinglePolarizationOfdmChannel.wrap(base, {"gamma_sp_per_w_km": 1.3})


def scalar_split_step(x, channel, gamma_per_w_km, noises, steps=800):
    """Written without the shared propagator: A_z = -a/2 A - i b2/2 A_tt + b3/6 A_ttt + i g|A|²A."""
    fibre, wavelength = channel.fiber, channel.wavelength_nm * 1e-9
    alpha = fibre.alpha_db_per_km / (10 * math.log10(math.e)) / 1e3
    beta2 = -fibre.dispersion_ps_per_nm_km * 1e-6 * wavelength**2 / (2 * math.pi * C)
    beta3 = fibre.beta3_ps3_per_km * 1e-39
    length = fibre.span_length_km * 1e3
    h = length / steps
    rate = channel.signal.sps_sim * channel.signal.symbol_rate_gbaud * 1e9
    w = 2 * math.pi * np.fft.fftfreq(x.size, 1 / rate)
    # exp(+i w t) basis: d/dt -> i w, so -i b2/2 (iw)² + b3/6 (iw)³ = i b2 w²/2 - i b3 w³/6.
    half = np.exp((-alpha / 2 + 1j * (beta2 * w**2 / 2 - beta3 * w**3 / 6)) * h / 2)
    # |A|² at the middle of a step times the mean of exp(-alpha z) around it.
    effective = 2 * math.sinh(alpha * h / 2) / alpha
    for noise in noises:
        for _ in range(steps):
            x = np.fft.ifft(np.fft.fft(x) * half)
            x = x * np.exp(1j * gamma_per_w_km * 1e-3 * np.abs(x) ** 2 * effective)
            x = np.fft.ifft(np.fft.fft(x) * half)
        x = x * math.exp(alpha * length / 2) + noise
    return x


def nmse(a, b):
    return float(np.sum(np.abs(a - b) ** 2) / np.sum(np.abs(b) ** 2))


def test_channel_carries_gamma_and_conversion():
    channel = scalar_channel()
    values = json.loads(json.dumps(channel.to_dict()))
    assert values["fiber"]["gamma_per_w_km"] == pytest.approx(1.3 * 9 / 8)
    section = values["single_polarization"]
    assert section["gamma_sp_per_w_km"] == 1.3 and "9/8" in section["conversion"]
    restored = channel_from_dict(values)
    assert restored == channel and restored.config_hash() == channel.config_hash()
    longer = channel.with_overrides({"fiber": {"n_spans": 9}}, "longer")
    assert isinstance(longer, SinglePolarizationChannel) and longer.fiber.n_spans == 9
    assert longer.name == "longer" and longer.gamma_sp_per_w_km == 1.3
    # The same fibre launched in both polarizations is another physical channel.
    dual = load_channel_config("sc_dp16qam_32gbd_20x80km")
    assert channel_from_dict(dual.to_dict()) == dual and "single_polarization" not in dual.to_dict()
    twin = {k: v for k, v in values.items() if k != "single_polarization"}
    assert channel_from_dict(twin).config_hash() != channel.config_hash()

    values["fiber"]["gamma_per_w_km"] = 1.3
    with pytest.raises(ValueError, match="9/8"):
        channel_from_dict(values)
    with pytest.raises(ValueError, match="derived"):
        channel.with_overrides({"fiber": {"gamma_per_w_km": 1.0}})
    with pytest.raises(ValueError, match="one carrier"):
        channel.with_overrides({"signal": {"n_channels": 3, "channel_spacing_ghz": 40.0}})
    with pytest.raises(ValueError, match="gamma_sp_per_w_km"):
        SinglePolarizationChannel.wrap(dual, {"gamma": 1.3})


def test_ofdm_channel_round_trip_and_unsupported_combinations():
    channel = ofdm_channel()
    values = json.loads(json.dumps(channel.to_dict()))
    assert values["fiber"]["gamma_per_w_km"] == pytest.approx(1.3 * 9 / 8)
    assert channel_from_dict(values) == channel and "ofdm" in values
    longer = channel.with_overrides({"fiber": {"n_spans": 9}, "ofdm": {"fft_size": 512}})
    assert isinstance(longer, SinglePolarizationOfdmChannel)
    assert (longer.fiber.n_spans, longer.ofdm.fft_size, longer.gamma_sp_per_w_km) == (9, 512, 1.3)
    dual = load_channel("ofdm_dp16qam_32gsps_20x80km")
    assert channel_from_dict(dual.to_dict()) == dual
    # Neither waveform is ever taken for the other one.
    with pytest.raises(ValueError, match="wraps ChannelConfig only"):
        SinglePolarizationChannel.wrap(dual, {"gamma_sp_per_w_km": 1.3})
    with pytest.raises(ValueError, match="wraps OfdmChannelConfig only"):
        SinglePolarizationOfdmChannel.wrap(scalar_channel(), {"gamma_sp_per_w_km": 1.3})
    with pytest.raises(ValueError, match="single polarization only"):
        ForwardLink.build(dual, 0.0, 960, "cpu")
    for samples in (640, 1000):  # no data symbol, and a broken OFDM symbol
        with pytest.raises(ValueError, match="DAC samples"):
            ForwardLink.build(channel, 0.0, samples, "cpu").launch(SEED)
    link = ForwardLink.build(channel, 0.0, 960, "cpu")
    _, tx, x = link.launch(SEED)
    with pytest.raises(ValueError, match="no CDC receiver"):
        evaluate.recovered_symbols(x.numpy(), tx, link, "cdc")


@pytest.mark.parametrize("fft", [256, 2048])
def test_ofdm_launch_is_the_shared_waveform(fft):
    channel = ofdm_channel(fft=fft)
    link = ForwardLink.build(channel, 4.0, 7680, "cpu")
    bits, symbols, x0 = link.launch(SEED)
    count = 7680 // (fft + fft // 4) - 2  # two training symbols
    assert symbols.shape == (1, count * (fft - 1)) and bits.shape == (*symbols.shape, 4)
    shared = transmit_ofdm(channel, 4.0, symbols.size, SEED)
    assert np.array_equal(symbols[0], shared[1][0].ravel())
    assert np.array_equal(x0[0].numpy(), math.sqrt(2) * shared[2][0]) and not x0[1].any()
    power = 1e-3 * 10**0.4
    assert float(x0[0].abs().square().mean()) == pytest.approx(power, rel=0.03)
    # Every subcarrier of every OFDM symbol, written out as the inverse transform.
    k = np.arange(-(fft // 2), fft // 2)
    grid = np.insert(
        symbols[0].reshape(count, -1), fft // 2, pilot_symbols(channel.ofdm, count)[0].T, 1
    )
    grid = np.concatenate((training_grid(channel.ofdm)[0], grid))
    n = np.arange(-(fft // 4), fft)
    row = np.exp(2j * np.pi * np.outer(n, k) / fft) @ grid[-1] / math.sqrt(fft)
    np.testing.assert_allclose(x0[0, ::4].numpy()[-n.size :], math.sqrt(power) * row, atol=1e-12)
    # The same seed gives the same leading symbols for every number of subcarriers.
    other = ForwardLink.build(ofdm_channel(), 4.0, 7680, "cpu").launch(SEED)[1]
    assert np.array_equal(symbols[0], other[0, : symbols.size])


@pytest.mark.parametrize("ase", [False, True])
def test_ofdm_link_solves_the_scalar_nlse(ase):
    link = ForwardLink.build(ofdm_channel(ase=ase, step_km=0.1), 8.0, 960, "cpu")
    x0 = link.launch(SEED)[2]
    out = link.propagate(x0, SEED)
    assert not out[1].any()
    noises = [link.ase(SEED, k)[0].numpy() for k in range(2)]
    assert all(n.any() for n in noises) is ase
    expected = scalar_split_step(x0[0].numpy(), link.channel, 1.3, noises, steps=400)
    assert nmse(out[0].numpy(), expected) < 1e-6


def test_ofdm_receiver_after_dbp():
    link = ForwardLink.build(ofdm_channel(ase=False, fft=512), 4.0, 6400, "cpu")
    _, tx, x0 = link.launch(SEED)
    # Without any fibre: exact symbols, whatever constant factor the field has.
    at_store = ofdm.resample((0.3 - 2j) * x0[:1].numpy(), 6400 * 2)
    assert nmse(ofdm.recover(at_store, tx, link.channel), tx) < 1e-20
    # One scale per frame: the error stays orthogonal to the sent symbols.
    generator = np.random.default_rng(0)
    noise = 0.01 * (generator.standard_normal((1, 12800)) + 1j * generator.standard_normal())
    received = ofdm.recover(at_store + noise, tx, link.channel)
    assert 0 < nmse(received, tx) < 0.1 and abs(np.vdot(tx, received - tx)) < 1e-9 * tx.size
    out = link.propagate(x0, SEED).numpy()
    snr = {
        name: evaluate.snr_db(evaluate.recovered_symbols(out, tx, link, name), tx)
        for name in ("dbp1", "dbp")
    }
    assert 15 < snr["dbp1"] < 35 < snr["dbp"]


@pytest.mark.parametrize("ase", [False, True])
def test_link_solves_the_scalar_nlse(ase):
    link = ForwardLink.build(scalar_channel(ase=ase, step_km=0.1), 8.0, 128, "cpu")
    bits, symbols, x0 = link.launch(SEED)
    assert bits.shape == (1, 128, 4) and symbols.shape == (1, 128)
    assert x0.shape == (2, 512) and not x0[1].any()
    inputs = []

    def keep(index, x, y):
        inputs.extend((x[1], y[1]))

    out = link.propagate(x0, SEED, on_span=keep)
    assert not out[1].any() and not any(row.any() for row in inputs)
    noises = [link.ase(SEED, k)[0].numpy() for k in range(2)]
    assert all(n.any() for n in noises) is ase
    expected = scalar_split_step(x0[0].numpy(), link.channel, 1.3, noises)
    assert nmse(out[0].numpy(), expected) < 1e-7
    # Without the conversion the Manakov coefficient would be visible at once.
    wrong = scalar_split_step(x0[0].numpy(), link.channel, 1.3 * 8 / 9, noises)
    assert nmse(out[0].numpy(), wrong) > 1e-3


def test_launch_power_and_noise_densities():
    link = ForwardLink.build(scalar_channel(), 3.0, 16384, "cpu")
    _, _, x0 = link.launch(SEED)
    power = 10**0.3 * 1e-3
    assert float(x0.abs().square().sum() / link.n_samples) == pytest.approx(power, rel=0.02)
    # The first polarization of the shared transmitter, at twice its power.
    dual = ForwardLink.build(load_channel_config("sc_dp16qam_32gbd_20x80km"), 3.0, 16384, "cpu")
    bits, symbols, field = dual.launch(SEED)
    assert torch.allclose(x0[0], math.sqrt(2) * field[0], rtol=1e-14, atol=0)
    assert np.array_equal(link.launch(SEED)[0], bits[:1])
    assert np.array_equal(link.launch(SEED)[1], symbols[:1])

    noise = link.ase(SEED, 1)
    density = (10**0.5 * 10**1.6 - 1) * H * C / 1550e-9 / 2
    measured = float(noise[0].abs().square().mean())
    assert measured == pytest.approx(density * 128e9, rel=0.02) and not noise[1].any()
    assert torch.equal(noise[0], dual.ase(SEED, 1)[0])

    # 30 dB in 0.1 nm, all of it in X, from a stream of its own.
    noisy = ForwardLink.build(scalar_channel(launch_osnr_db=30.0), 3.0, 16384, "cpu")
    added = (noisy.launch(SEED)[2] - x0)[0]
    reference_hz = C * 0.1e-9 / 1550e-9**2
    expected = power / 1000 * 128e9 / reference_hz
    assert float(added.abs().square().mean()) == pytest.approx(expected, rel=0.02)
    assert not noisy.launch(SEED)[2][1].any()
    assert torch.equal(noisy.ase(SEED, 1), noise)


def test_receivers_see_x_only():
    link = ForwardLink.build(scalar_channel(ase=False), 6.0, 4096, "cpu")
    _, tx, x0 = link.launch(SEED)
    out = link.propagate(x0, SEED).numpy()
    snr = {}
    for receiver in ("cdc", "dbp10", "dbp"):
        recovered = evaluate.recovered_symbols(out, tx, link, receiver)
        assert recovered.shape == tx.shape == (1, 4096) and np.isfinite(recovered).all()
        snr[receiver] = evaluate.snr_db(recovered, tx)
    # Inverting the scalar NLSE removes the nonlinear error that CDC leaves.
    assert snr["cdc"] < 25 < 35 < snr["dbp10"] < snr["dbp"]

    seed = frame_seed(1, "test", 6.0, 0)
    frames = [{"frame": 0, "seed": {"entropy": "1", "spawn_key": list(seed.spawn_key)}}]
    meta = dict(n_frames=1, frames=frames, root_seed=1, split="test", power_dbm=6.0)
    empty = np.empty(0, np.complex64)
    split = data.SpanSplit(
        x0.numpy()[None, None],
        empty,
        empty,
        tx[None],
        np.empty(0, np.uint8),
        dict(meta, shared_test_frames=False),
    )
    errors = evaluate.SpanErrors((1, 2))
    points = evaluate.cdc_by_distance(physics.precise, split, link, (1, 2), errors=errors)
    for point in points:
        assert set(point["polarizations"]) == {"X"} and point["y_skipped"] == Y_SKIPPED
        assert point["polarizations"]["X"]["delta_snr_db"] == 0
    assert [row["nmse"] for row in errors.report()["chained"]] == [0, 0]


class Rotate(SpanSurrogate):
    """Test double: the span output is the input turned by 90 degrees."""

    polarizations = 1

    def context(self):
        return SpanContext(1, 2, 1)

    def forward(self, x):
        assert x.shape[1:] == (4, 8)
        i, q = x[:, 1:3, ::2], x[:, 1:3, 1::2]
        return torch.stack((-q, i), dim=-1).flatten(2)

    def op_count(self):
        return WindowOps(100, 10, 0, 2)


def test_models_get_two_reals_per_sample_and_never_see_y():
    link = ForwardLink.build(scalar_channel(), 0.0, 64, "cpu")
    x = link.launch(SEED)[2]
    steps = field_to_steps(x[:1], 4)
    assert steps.shape == (64, 8) and torch.equal(steps_to_field(steps, 4), x[:1])
    assert torch.equal(steps[3, 2:4], torch.view_as_real(x[0, 13]))

    model = Rotate(None, 4)
    assert model.features == 8
    y = surrogate.surrogate_factory(model, 0.03, 16)(link)(x, 0)
    assert y.shape == x.shape and not y[1].any()
    assert torch.allclose(y[0], 1j * x[0] / link.amplitude_gain, rtol=1e-6, atol=0)
    dual = ForwardLink.build(load_channel_config("sc_dp16qam_32gbd_20x80km"), 0.0, 64, "cpu")
    with pytest.raises(ValueError, match="number of polarizations"):
        surrogate.surrogate_factory(model, 0.03, 16)(dual)

    # Per span and symbol: 32 windows, scale in and out, gain. One polarization, N symbols.
    count = surrogate.chain_count(model, 64, 4, 2)
    assert count["per_span"] == {
        "network": 50,
        "scaling": 16,
        "linear": 0,
        "gain": 8,
        "total": 74,
    }
    assert count["total"] == 148
    # SSFM with K steps: K+1 linear operators, |A|² (2), scaling (1) and the rotation (4).
    n, linear = 256, 2 * (2 * 256 * 8) + 4 * 256
    single = complexity.ssfm_link_count(64, 4, 3, 2, 1)["per_span"]
    assert single == {
        "linear": 4 * linear / 64,
        "kerr": 3 * 7 * n / 64,
        "gain": 8,
        "total": 4 * linear / 64 + 3 * 7 * 4 + 8,
    }


def test_teacher_files_and_unit_power_examples(tmp_path):
    channel = scalar_channel(step_km=20.0).with_overrides(
        {"ssfm": {"max_nonlinear_phase_deg": 5.0}}
    )
    cfg = data.ForwardDatasetConfig(
        "fwd_scalar", "scalar", 77, {s: data.SplitSpec(1, 1024, (0.0, 3.0)) for s in data.SPLITS}
    )
    dataset_id = data.generate(cfg, root=tmp_path, device="cpu", channel=channel, log=lambda _: 0)
    manifest = read_manifest(tmp_path / dataset_id)
    assert manifest["channel"]["single_polarization"]["gamma_sp_per_w_km"] == 1.3
    # This teacher is not compared with simulate_frame, and its description says what is.
    assert "bit-identical" not in manifest["teacher"]
    assert "not compared with simulate_frame" in manifest["teacher"]
    assert "independent scalar split step" in manifest["teacher"]
    for record in manifest["files"].values():
        assert record["simulate_frame_check"]["y_is_zero"]
        assert "both polarizations" in record["simulate_frame_check"]["skipped"]
    split = data.load_span_split(dataset_id, 3.0, "test", root=tmp_path)
    assert split.x.shape == split.y.shape == (1, 2, 2, 4096)
    assert split.tx_symbols.shape == (1, 1, 1024) and split.tx_bits.shape == (1, 1, 1024, 4)
    assert not split.x[:, :, 1].any() and not split.y[:, :, 1].any() and not split.x_rx[:, 1].any()

    common = vars(train.load_training_config())
    fit = train.ScalarTrainingConfig(
        **{**common, "powers_dbm": [0.0, 3.0], "scale_powers_mw": [1.0, 10**0.3]}
    )
    assert fit.scale == pytest.approx(math.sqrt(1e-3 * (1 + 10**0.3) / 2))
    examples = train.load_examples(
        dataset_id, "train", fit, channel, fdd=False, device="cpu", root=tmp_path
    )
    assert examples.inputs.shape == examples.targets.shape == (4, 1024, 8)
    # Two reals per sample: the mean square of a complex sample is 1 over both powers.
    assert float(2 * examples.inputs.square().mean()) == pytest.approx(1, rel=0.05)
    assert float(2 * examples.targets.square().mean()) == pytest.approx(1, rel=0.05)


def test_partial_ofdm_teachers_keep_the_named_spans(tmp_path):
    coarse = {"ssfm": {"max_nonlinear_phase_deg": 5.0}}
    channel = ofdm_channel(ase=False, spans=4, step_km=20.0).with_overrides(coarse)
    split = data.SplitSpec(2, 1280, (4.0,))
    kept = replace(split, store_spans=(1, 3))
    configs = [
        data.ForwardDatasetConfig("fwd_ofdm", "ofdm", 77, {"train": train_split, "val": split})
        for train_split in (split, kept)
    ]
    quiet = dict(root=tmp_path, device="cpu", channel=channel, log=lambda _: 0)
    ids = [data.generate(cfg, **quiet) for cfg in configs]
    assert ids[0] != ids[1] and ids[1] == data.generate(configs[1], **quiet)  # verified, reused
    manifest = data.read_manifest(tmp_path / ids[1])
    # The manifest names the scalar split step above, not the dual-polarization simulate_frame.
    assert "bit-identical" not in manifest["teacher"]
    assert f"({data.teacher_check(configs[1], channel)})" in manifest["teacher"]
    assert "independent scalar split step" in manifest["teacher"]
    checks = [entry["simulate_frame_check"] for entry in manifest["files"].values()]
    assert checks and all("both polarizations" in check["skipped"] for check in checks)
    full = data.load_span_split(ids[0], 4.0, "train", root=tmp_path)
    partial = data.load_span_split(ids[1], 4.0, "train", root=tmp_path, partial_spans=True)
    assert partial.meta["stored_spans"] == (1, 3) and full.meta["stored_spans"] == (0, 1, 2, 3)
    assert partial.x.shape == partial.y.shape == (2, 2, 2, 5120)
    # Labels are the 2 x 255 data subcarriers, the frame length is that of the link.
    assert partial.tx_symbols.shape == (2, 1, 510) and partial.n_symbols == 1280
    for name in ("x", "y"):
        assert np.array_equal(getattr(partial, name), getattr(full, name)[:, [1, 3]])
    assert np.array_equal(partial.x_rx, full.x_rx)

    common = vars(train.load_training_config())
    fit = train.ScalarTrainingConfig(
        **{**common, "powers_dbm": [4.0], "scale_powers_mw": [10**0.4]}
    )

    def load(dataset_id, split="train", spans=(1, 3)):
        return train.load_examples(
            dataset_id,
            split,
            fit,
            channel,
            fdd=True,
            device="cpu",
            root=tmp_path,
            training_spans=list(spans),
        )

    rows = load(ids[1])
    assert rows.inputs.shape == (4, 1280, 8)
    for name in ("inputs", "targets"):
        assert torch.equal(getattr(rows, name), getattr(load(ids[0]), name))
    # Without ASE every span starts at the launch power.
    assert float(2 * rows.inputs.square().mean()) == pytest.approx(1, rel=0.1)
    assert len(load(ids[1], "val").inputs) == 2 * 4  # validation keeps every span
    with pytest.raises(ValueError, match="across powers or spans"):
        load(ids[1], spans=(0, 1))
    with pytest.raises(ValueError, match="outside a link of 4 spans"):
        data.generate(
            replace(configs[1], splits={"train": replace(split, store_spans=(4,))}), **quiet
        )
    for wrong in ((), (3, 1), (1, 1), (-1, 0), (0.0, 1.0)):
        with pytest.raises(ValueError, match="store_spans needs"):
            replace(split, store_spans=wrong)
