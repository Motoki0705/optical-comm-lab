"""Physical coordinates, cyclic tiling and analytic counts for learned span maps."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.flop_counter import FlopCounterMode

from optical_comm.forward.link import ForwardLink
from optical_comm.forward.models import build_model
from optical_comm.forward.models.base import (
    SpanContext,
    SpanSurrogate,
    field_to_steps,
    steps_to_field,
)
from optical_comm.forward.surrogate import (
    chain_count,
    from_target,
    predict_steps,
    surrogate_factory,
    to_target,
)
from optical_comm.simulation.config import load_channel_config

CHANNEL = load_channel_config("test_dp16qam_32gbd_3x80km")


def test_step_order_and_round_trip():
    field = torch.tensor([[1 + 2j, 5 + 6j], [3 + 4j, 7 + 8j]])
    steps = field_to_steps(field, 2)
    assert steps.tolist() == [list(range(1, 9))]
    assert torch.equal(steps_to_field(steps, 2), field)


def test_cyclic_tiling_including_partial_batch_and_sequence_boundaries():
    seen = []

    class CentralBlock(SpanSurrogate):
        def context(self):
            return SpanContext(2, 3, 1)

        def forward(self, x):
            seen.extend(x[:, :, 0].tolist())
            return x[:, 2:5]

    model = CentralBlock(None, 1)
    frames = torch.arange(3 * 9).view(3, 9, 1).expand(-1, -1, 4)
    assert torch.equal(predict_steps(model, frames, 7), frames)
    assert seen == [
        [base + (start + offset) % 9 for offset in range(-2, 4)]
        for base in (0, 9, 18)
        for start in (0, 3, 6)
    ]
    with pytest.raises(ValueError, match="multiple"):
        predict_steps(model, frames[:, :-1], 7)


@pytest.mark.parametrize("fdd", [False, True])
def test_coordinates_and_precise_target_chain(fdd):
    link = ForwardLink.build(CHANNEL, 3.0, 1024, "cpu")
    seed = np.random.SeedSequence(11)
    _, _, x0 = link.launch(seed)
    lin = link.propagator.run(x0, [CHANNEL.span_length], [])
    t = to_target(link, lin, fdd)
    torch.testing.assert_close(t, x0 if fdd else lin * link.amplitude_gain, rtol=1e-12, atol=1e-15)
    torch.testing.assert_close(from_target(link, t, fdd), lin, rtol=1e-12, atol=1e-15)

    scale = 0.034

    class ExactTarget(SpanSurrogate):
        kind = "field"

        def forward(self, x):
            assert not self.training and not torch.is_grad_enabled()
            assert x.shape == x0.shape and x.dtype == torch.complex64
            y = link.reference_span(x.to(x0.dtype) * scale, 0)
            return (to_target(link, y, fdd) / scale).to(x.dtype)

    span = surrogate_factory(ExactTarget(SimpleNamespace(fdd=fdd), 4), scale)(link)
    ref = link.propagate(x0, seed)
    pred = link.propagate(x0, seed, span_fn=span)
    assert pred.dtype == x0.dtype
    assert (pred - ref).abs().square().sum() / ref.abs().square().sum() < 1e-12


@pytest.mark.parametrize(
    "name,config",
    [
        ("bilstm", {"layers": 2, "hidden": 8}),
        ("seq2seq", {"layers": 2, "hidden": 8, "block": 4, "pad": 1}),
        ("transformer", {"layers": 2, "width": 8, "ffn": 32, "heads": 2}),
    ],
)
def test_window_ops_against_torch_matrix_products(name, config):
    # Double precision and math attention expose native LSTM gates, QK^T and AV
    # to FlopCounterMode on CPU instead of opaque fused kernels.
    model = build_model(name, config, 4).double()
    length = model.context().length
    batch = 2
    x = torch.randn(batch, length, 16, dtype=torch.double)
    with sdpa_kernel(SDPBackend.MATH), FlopCounterMode(display=False) as counter:
        output = model(x)
    ops = model.op_count()
    assert output.shape == (batch, ops.out, 16)
    rows = config["layers"] * length
    if name == "transformer":
        scores = config["heads"] * length
        products = rows * (2 * scores + 2 * (2 + 3 * config["width"]))
        nonlinear = rows * (scores + config["ffn"] + 2)
    else:
        cells = 2 * rows * config["hidden"]
        products, nonlinear = 3 * cells, 5 * cells
    assert ops.real_mults - products == counter.get_total_flops() / (2 * batch)
    assert ops.nonlinear_evals == nonlinear
    assert ops.params == sum(p.numel() for p in model.parameters())


@pytest.mark.parametrize("fdd", [False, True])
def test_chain_count_units_and_breakdown(fdd):
    model = build_model("seq2seq", {"block": 512, "fdd": fdd}, 4)
    counts = chain_count(model, 65536, 4, 20)
    assert counts["windows_per_span"] == 128
    network = model.op_count().real_mults / (512 * 2)
    linear = 4 * (4 * 18 + 4) if fdd else 0
    assert counts["per_span"]["network"] == network
    assert counts["per_span"]["linear"] == linear
    assert counts["per_span"]["scaling"] == 16
    assert counts["per_span"]["gain"] == 8
    assert counts["total"] == 20 * (network + linear + 16 + 8)
    with pytest.raises(ValueError, match="multiple"):
        chain_count(model, 1025, 4, 20)
