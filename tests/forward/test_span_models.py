"""Inference arithmetic, fixed-step limits and contexts of the F4b span models."""

import math

import numpy as np
import pytest
import torch
from torch.utils.flop_counter import FlopCounterMode

from optical_comm.forward import complexity, physics, train
from optical_comm.forward.link import ForwardLink
from optical_comm.forward.models import build_model
from optical_comm.forward.models.base import SpanContext
from optical_comm.forward.models.operators import _Spectral
from optical_comm.forward.surrogate import chain_count, predict_steps, surrogate_factory
from optical_comm.simulation.config import load_channel_config


@pytest.mark.parametrize(
    "name, totals",
    [
        ("learned_ssfm", [13_840, 21_120]),
        ("ssfm_fno", [272_168.125]),
        ("kno", [510_432.5]),
        ("fno", [253_408.125]),
        ("deeponet", [294_320, 1_070_180]),
        ("co_lstm", [1_686_597.5, 1_699_472.5]),
    ],
)
def test_common_inference_counts(name, totals):
    # Only count the full 65,536-symbol frame analytically.
    spec = train.load_model_spec(name)
    assert spec.assumptions and spec.changes_from_paper
    for config, expected in zip(spec.candidates(), totals, strict=True):
        model = build_model(spec.model, config, 4)
        count = chain_count(model, 65_536, 4, 20)
        assert model.training
        assert count["total"] == expected
        assert count["fft_length"] == 262_144
        assert count["window"] == model.eval().op_count().to_dict()
        if model.kind == "field":
            assert model.context() == SpanContext(64, 512, 64)
            assert count["windows_per_span"] == 1 and count["window"]["out"] == 65_536
        if name == "learned_ssfm":
            k = config["steps"]
            fixed = complexity.ssfm_link_count(65_536, 4, k, 20)
            # The same linear and Kerr steps, plus two scales and the tap products.
            assert expected - fixed["total"] == 20 * (16 + 2 * k * 17)


@pytest.mark.parametrize("name,k", [("learned_ssfm", 1), ("learned_ssfm", 2), ("ssfm_fno", 1)])
def test_split_step_limit(name, k):
    channel = load_channel_config("test_dp16qam_32gbd_3x80km")
    link = ForwardLink.build(channel, 6.0, 256, "cpu")
    scale = train.load_training_config().scale
    config = {"steps": k} if name == "learned_ssfm" else {"width": 4}
    model = build_model(name, config, 4)
    with pytest.raises(ValueError, match="normalization"):
        surrogate_factory(model, scale * 2)(link)
    seed = np.random.SeedSequence(12)
    _, _, x = link.launch(seed)
    # Includes pre-EDFA coordinates, gain and the same ASE across the three spans.
    fixed = link.propagate(x, seed, physics.coarse_ssfm(k)(link))
    initial = link.propagate(x, seed, surrogate_factory(model, scale)(link))
    torch.testing.assert_close(initial, fixed, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("name", ["learned_ssfm", "ssfm_fno", "fno", "kno"])
def test_field_inference_ops(name, monkeypatch):
    # A short frame with a different length from the training period.
    symbols, n, width, layers = 64, 256, 3, 2
    config = {"steps": 2} if name == "learned_ssfm" else {"width": width, "layers": layers}
    model = build_model(name, config, 4).eval()
    x = torch.randn(2, n, dtype=model.input_dtype)
    transforms = []

    def trace(transform):
        def apply(field, dim=-1):
            assert field.is_complex() and field.shape[dim] == n
            transforms.append(field.numel() // n)
            return transform(field, dim=dim)

        return apply

    monkeypatch.setattr(torch.fft, "fft", trace(torch.fft.fft))
    monkeypatch.setattr(torch.fft, "ifft", trace(torch.fft.ifft))
    with torch.no_grad():
        predict = model.inference_map(symbols)
        with FlopCounterMode(display=False) as counter:
            assert predict(x).shape == x.shape

    kerr = {"learned_ssfm": 2, "ssfm_fno": 1}.get(name, 0)
    linear = kerr + 1 if kerr else 0
    spectral_layers = 0 if name == "learned_ssfm" else layers
    assert transforms == [2] * (2 * linear) + [width] * (2 * spectral_layers)
    fft = sum(transforms) * 4 * (n / 2) * math.log2(n)
    # FlopCounterMode counts a complex BMM as one MAC. Charge four real
    # products per complex MAC and verify the DC..0.55 Rs bin count separately.
    complex_macs = counter.get_flop_counts()["Global"].get(torch.ops.aten.bmm, 0) / 2
    assert complex_macs == spectral_layers * 36 * width**2
    real_macs = counter.get_total_flops() / 2 - complex_macs
    if name == "learned_ssfm":
        assert real_macs == kerr * n * 17
    else:
        local = 1 if name == "kno" else layers
        assert real_macs == n * (2 * 4 * width + local * width**2)
    # Per sample: two complex transfers, four squares, phase scale and two rotations.
    physical = n * (linear * 2 * 4 + kerr * (4 + 1 + 2 * 4))
    ops = model.op_count(symbols)
    assert ops.real_mults == real_macs + 4 * complex_macs + fft + physical
    gelu = spectral_layers + (2 if name == "kno" else 0)
    assert ops.nonlinear_evals == 2 * kerr * n + gelu * n * width
    counts = chain_count(model, symbols, 4, 3)
    assert counts["per_span"]["network"] == ops.real_mults / (2 * symbols)
    assert counts["per_span"]["linear"] == (4 * (4 * 8 + 4) if name == "ssfm_fno" else 0)


@pytest.mark.parametrize("name", ["deeponet", "co_lstm"])
def test_window_inference_ops(name):
    config = {"block": 8, "hidden": 4} if name == "co_lstm" else {"trunk_width": 8}
    model = build_model(name, config, 4).double().eval()
    x = torch.randn(2, model.context().length, 16, dtype=torch.double)
    with torch.no_grad():
        predict = model.inference_map(64)
        with FlopCounterMode(display=False) as counter:
            actual = predict(x)
        torch.testing.assert_close(actual, model(x))
    # Two directions, m+B states each, two layers. Trunk queries are fixed
    # before timing, so only branch and basis products appear in the counter.
    cells = 2 * (2 + 8) * 2 * 4 if name == "co_lstm" else 0
    ops = model.op_count()
    assert actual.shape == (len(x), ops.out, 16)
    assert ops.real_mults == counter.get_total_flops() / (2 * len(x)) + 3 * cells
    assert ops.nonlinear_evals == (5 * cells if cells else 104 + 52 + 26 + 16 + 16)


def test_spectral_weights_follow_physical_frequency_across_frames():
    # One channel keeps this small while exercising more than 2048 retained bins.
    kernel = _Spectral(20, 1)
    symbols, n = 4096, 4096 * 4
    x = torch.randn(1, n, 1)
    with torch.no_grad():
        actual = kernel(x, symbols)
        w = torch.view_as_complex(kernel.weights)[:, 0, 0]
        assert len(w) == 12
        bins = torch.fft.rfftfreq(n, d=0.25)
        nearest = (bins * 20 + 0.5).long().clamp_max(11)
        spectrum = torch.fft.rfft(x[0, :, 0]) * w[nearest]
        spectrum[bins > 0.55] = 0
        expected = torch.fft.irfft(spectrum, n=n)
        torch.testing.assert_close(actual[0, :, 0], expected)


def test_crops_train_only_the_center_and_inference_keeps_whole_frames_separate():
    model = build_model("learned_ssfm", {"block": 8, "pad": 2, "steps": 2}, 4)
    ctx = model.context()
    frames = torch.randn(2, 32, 16, generator=torch.Generator().manual_seed(3))
    data = train.Examples(frames, frames, [0])
    x, target = data.sample(ctx, 16, torch.Generator().manual_seed(2))
    assert torch.equal(x[:, 2:-2], target)
    result = train._training_output(model, x, ctx)
    assert result.shape == target.shape == (2, 8, 16)
    result[..., 0].sum().backward()
    for parameter in model.parameters():
        assert parameter.grad.isfinite().all() and parameter.grad.ne(0).all()

    model.eval()
    expected = predict_steps(model, frames[:1], 32)
    actual = predict_steps(model, frames, 1)
    torch.testing.assert_close(actual[:1], expected)
    assert actual.shape == frames.shape


def test_co_lstm_reused_states_match_explicit_left_and_right_contexts():
    model = build_model("co_lstm", {"hidden": 4, "half_window": 2, "block": 8}, 4).double()
    x = torch.randn(1, 12, 16, dtype=torch.double)

    def from_final_states(seq, center):
        _, (left, _) = model.left(seq[:, : center + 1])
        _, (right, _) = model.right(seq[:, center:].flip(1))
        return model.head(torch.cat((left[-1], right[-1]), dim=-1))

    assert model.context() == SpanContext(2, 1, 2)
    torch.testing.assert_close(model(x[:, :5])[:, 0], from_final_states(x[:, :5], 2))
    model.eval()
    assert model.context() == SpanContext(2, 8, 2)
    expected = torch.stack([from_final_states(x, i) for i in range(2, 10)], dim=1)
    torch.testing.assert_close(model(x), expected)
