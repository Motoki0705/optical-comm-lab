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
        w = torch.view_as_complex(kernel.weights)[:, 0, 0].clone()
        assert len(w) == 12
        # The training crop cannot train an imaginary part at DC, so no other bin may use it.
        assert w[0].imag != 0
        w.imag[0] = 0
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


@pytest.mark.parametrize(
    "name,params,totals",
    [
        ("ofdm_transformer", [617232, 641808], [6165960, 6411720]),
        ("param_seq2seq", [377624] * 2, [3787672.578125, 3845897.578125]),
        ("seno", [413616] * 4, [20040400, 68808400, 82978138.75, 294583307.5]),
        ("seq2seq_fdd", [375056] * 2, [3761872.5, 3819697.5]),
        ("fdd_transformer", [241296, 251536], [11853160, 31331880]),
    ],
)
def test_model_c_and_original_common_counts(name, params, totals):
    spec = train.load_model_spec(name)
    assert spec.assumptions and spec.changes_from_paper
    for config, size, total in zip(spec.candidates(), params, totals, strict=True):
        model = build_model(spec.model, config, 4)
        count = chain_count(model, 65536, 4, 20)
        assert count["window"]["params"] == size
        assert count["total"] == total


def test_attention_free_projection_and_cyclic_edges():
    model = build_model("ofdm_transformer", {}, 4).eval()
    assert model.context() == SpanContext(5, 1, 5) and model.fdd
    assert not any(isinstance(m, torch.nn.MultiheadAttention) for m in model.modules())
    ops = model.op_count()
    assert ops.real_mults == 176 * 256 + 256**2 + 2 * 256 * 1024 + 2 * (3 * 256 + 2) + 256 * 16
    assert ops.nonlinear_evals == 1024 + 2
    frames = torch.randn(2, 16, 16)
    actual = predict_steps(model, frames, 7)
    expected = model(torch.cat((frames[:, -5:], frames[:, :6]), dim=1))
    torch.testing.assert_close(actual[:, :1], expected)


def test_power_code_follows_sampled_rows_and_leaves_unconditioned_model_unchanged():
    values = torch.arange(6 * 16, dtype=torch.float32).view(6, 16, 1).expand(-1, -1, 16)
    examples = train.Examples(values, -values, [6.0, 0.0, 3.0])
    ctx = SpanContext(2, 4, 2)
    x, y = examples.sample(ctx, 512, torch.Generator().manual_seed(7))
    powers = examples.power_mw()
    conditioned, target = examples.sample(
        ctx, 512, torch.Generator().manual_seed(7), power_mw=powers
    )
    assert torch.equal(conditioned[..., :-1], x) and torch.equal(y, target)
    expected = torch.tensor([10**0.6, 1.0, 10**0.3])[(x[..., 0] // 32).long()]
    torch.testing.assert_close(conditioned[..., -1], expected)
    plain = build_model("seq2seq", {"block": 4}, 4).eval()
    assert torch.equal(
        predict_steps(plain, values, 12), predict_steps(plain, values, 12, power_mw=powers)
    )
    model = build_model("param_seq2seq", {"block": 4}, 4).eval()
    assert model.op_count().real_mults - plain.op_count().real_mults == 4 + 8 * 2 * 4 * 80 * 4
    with pytest.raises(ValueError, match="power"):
        model(x)
    assert model(conditioned).shape == target.shape
    # The same waveform receives different codes even with no labels available.
    steps = values[:1].expand(6, -1, -1)
    pred = predict_steps(model, steps, 13, power_mw=powers)
    torch.testing.assert_close(pred[0], pred[1])
    assert not torch.allclose(pred[0], pred[2])


def test_power_at_inference_comes_from_link_even_at_unseen_power():
    channel = load_channel_config("test_dp16qam_32gbd_3x80km")
    model = build_model("param_seq2seq", {"block": 8}, 4)
    seen = []
    model.encode.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
    factory = surrogate_factory(model, 0.034, batch_positions=24)
    field = torch.zeros(2, 128, dtype=torch.complex128)
    for power in (1.5, 6.0):
        span = factory(ForwardLink.build(channel, power, 32, "cpu"))
        assert span(field, 2).shape == field.shape
        torch.testing.assert_close(torch.cat(seen), torch.full((4, 1), 10 ** (power / 10)))
        seen.clear()


def test_seno_shared_unroll_matches_four_periodic_single_steps_and_gradients():
    cfg = dict(block=8, width=8, ffn=16, head_width=4)
    model = build_model("seno", dict(cfg, steps=4), 4)
    one = build_model("seno", dict(cfg, steps=1, block=1), 4).eval()
    one.load_state_dict(model.state_dict())
    assert model.context() == SpanContext(24, 8, 24) and not model.fdd
    frames = torch.randn(2, 32, 16)
    expected = frames
    for _ in range(4):
        expected = predict_steps(one, expected, 13)
    torch.testing.assert_close(predict_steps(model.eval(), frames, 24), expected)
    model.train()
    data = train.Examples(frames, frames, [0.0])
    x, target = data.sample(model.context(), 16, torch.Generator().manual_seed(7))
    torch.nn.functional.mse_loss(model(x), target).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_seno_hand_count_includes_intermediate_centres_and_shared_convolutions():
    model = build_model("seno", {"steps": 4}, 4)
    centres = 548 + 536 + 524 + 512
    cnn_rows = centres + 4 * 4
    # Five tokens after valid kernel 9. Per layer: projections, QK/AV, FFN,
    # two products per score and two LayerNorms; head only on the centre.
    per_layer = 5 * (4 * 128**2 + 2 * 5 * 128 + 2 * 128 * 512 + 2 * 4 * 5 + 2 * (3 * 128 + 2))
    head = 128 * 32 + 32 * 16
    ops = model.op_count()
    assert ops.real_mults == cnn_rows * 16 * 32 * 24 + centres * (2 * per_layer + head)
    assert ops.nonlinear_evals == cnn_rows * 128 + centres * (2 * 5 * (4 * 5 + 512 + 2) + 32)


@pytest.mark.parametrize(
    "name,params,totals",
    [
        ("bilstm", [405776, 436496], [48443680, 93160480]),
        ("fdd_bilstm", [385296, 405776], [18638560, 48449760]),
        ("transformer", [251536, 266896], [31325800, 61753480]),
    ],
)
def test_distributed_window_counts(name, params, totals):
    spec = train.load_model_spec(name)
    for config, size, total in zip(spec.candidates(), params, totals, strict=True):
        model = build_model(spec.model, config, 4)
        count = chain_count(model, 65536, 4, 20)
        assert count["windows_per_span"] == 65536
        assert count["window"]["params"] == size
        assert count["total"] == total
