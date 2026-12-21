"""Launch-to-reception contracts, validation and independent operation counts."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from optical_comm.forward import data, timing, train
from optical_comm.forward.evaluate import (
    received_fields,
    recovered_symbols,
    seed_of,
    symbol_metrics,
)
from optical_comm.forward.link import ForwardLink
from optical_comm.forward.models import build_model
from optical_comm.forward.models.base import steps_to_field
from optical_comm.forward.surrogate import LinkMap, chain_count, linear_ase, surrogate_factory
from optical_comm.simulation.config import load_channel_config

CFG = replace(
    train.load_training_config(),
    batch_positions=256,
    candidate_updates=1,
    max_updates=1,
    learning_rates=(0.001,),
)
POWERS = tuple(CFG.powers_dbm)


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def teachers(tmp_path_factory):
    root = tmp_path_factory.mktemp("link")
    cfg = replace(
        data.load_forward_dataset_config("tiny"),
        splits={
            "train": data.SplitSpec(1, 1024, POWERS),
            "val": data.SplitSpec(1, 4096, POWERS),
            "test": data.SplitSpec(1, 4096, POWERS),
        },
    )
    q = replace(cfg, splits={"test": data.SplitSpec(2, 4096, POWERS, store_spans=False)})
    ids = [data.generate(c, root=root, device="cpu", log=lambda _: None) for c in (cfg, q)]
    return root, *ids, load_channel_config(cfg.channel)


def test_ase_from_teacher_and_direct_target(teachers):
    root, dataset_id, _, channel = teachers
    examples, _ = train._link_examples(dataset_id, CFG, channel, "cpu", root, cgan=False)
    model = build_model("direct_bilstm", {"half_window": 1, "layers": 1, "hidden": 4}, 4)
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
    factory = LinkMap(model, CFG.scale, 256)
    for i, p in enumerate(POWERS):
        split = data.load_span_split(dataset_id, p, "train", root=root)
        link = ForwardLink.build(channel, p, split.n_symbols, "cpu")
        seed = seed_of(split.meta["frames"][0]["seed"])
        draws = factory.draw(link, seed)
        expected = torch.zeros_like(draws[0])
        for k, draw in enumerate(draws):
            after = split.x[0, k + 1] if k + 1 < link.n_spans else split.x_rx[0]
            observed = after - link.amplitude_gain * split.y[0, k]
            np.testing.assert_allclose(draw.numpy(), observed, rtol=0, atol=3e-8)
            # Propagate each source separately for the remaining distance.
            for _ in range(link.n_spans - 1 - k):
                draw = link.propagator.run(draw, [channel.span_length], []) * link.amplitude_gain
            expected += draw
        torch.testing.assert_close(linear_ase(link, draws), expected, rtol=1e-12, atol=1e-14)
        target = steps_to_field(examples.targets[i], 4) * CFG.scale
        np.testing.assert_allclose((target + expected).numpy(), split.x_rx[0], atol=3e-8)
        out = received_fields(factory, split, link)[0]
        np.testing.assert_allclose(out, expected.numpy(), atol=1e-14)
    with pytest.raises(ValueError, match="LinkMap"):
        surrogate_factory(model, CFG.scale)


def test_direct_counts():
    spec = train.load_model_spec("direct_bilstm")
    for w, config in zip((247, 309), spec.candidates(), strict=True):
        model = build_model(spec.model, config, 4)
        assert model.context().length == w and model.kind == "link" and not model.fdd
        assert model.n_params() == 2 * 320 * (98 + 2 * 242) + 16 * (160 * w + 1)
        count = chain_count(model, 65536, 4, 20)
        assert count["windows_per_link"] == 65536
        gates = 2 * 320 * (96 + 2 * 240)
        network = w * (gates + 2 * 3 * 3 * 80 + 160 * 16)
        assert count["total"] == network / 2 + 16 + 19 * (4 * (4 * 18 + 4) + 8)


def test_cgan_counts_and_conditioning():
    spec = train.load_model_spec("cgan")
    (config,) = spec.candidates()
    model = build_model(spec.model, config, 4).eval()
    assert model.context().length == 201
    x = torch.zeros(3, 201, 17)
    x[:, :, -1] = 2
    z = torch.zeros(3, 10)
    y = model(x, z)
    assert y.shape == (3, 1, 16) and not torch.equal(y, model(x, z + 1))
    x[:, :, -1] = 4
    assert not torch.equal(y, model(x, z))
    dense = 288 * (201 * 16 + 1 + 10 + 2 * 288 + 16)
    assert model.n_params() == dense + 9 * 288 + 16
    assert sum(p.numel() for p in model.discriminator().parameters()) == 1099873
    assert chain_count(model, 65536, 4, 20)["total"] == (dense + 6 * 288) / 2 + 16


@pytest.mark.parametrize("name", ["direct_bilstm", "cgan"])
def test_link_training_and_q_only_evaluation(teachers, tmp_path, name):
    root, dataset_id, q_id, channel = teachers
    spec = train.load_model_spec(name)
    cgan = name == "cgan"
    small = {"width": 12} if cgan else {"hidden": 4, "layers": 1}
    spec = replace(spec, windows=(5,) if cgan else (5, 9), config=dict(spec.config, **small))
    summary = train.run_training(
        spec,
        CFG,
        dataset_id,
        device="cpu",
        root=tmp_path,
        dataset_root=root,
        evaluate=True,
        q_dataset_id=q_id,
        measure_time=False,
    )
    assert summary["reload_check"]["matched"] and summary["updates"] == 1
    assert summary["train_positions"] == 3 * 1024
    assert len(summary["candidates"]) == (1 if cgan else 2)
    assert summary["selected"] == min(summary["candidates"], key=lambda c: c["validation"]["score"])
    out = tmp_path / "common" / name
    model, info = train.load_best(out / "best.pt")
    factory = LinkMap(model, CFG.scale, CFG.batch_positions)
    score = []
    for p in POWERS:
        val = data.load_span_split(dataset_id, p, "val", root=root)
        link = ForwardLink.build(channel, p, val.n_symbols, "cpu")
        fields = received_fields(factory, val, link)
        if cgan:

            def snr(rx, split=val, channel_link=link):
                result = recovered_symbols(rx, split.tx_symbols[0], channel_link, "dbp")
                return symbol_metrics([result], split)["snr_db"]

            score.append(abs(snr(fields[0]) - snr(val.x_rx[0])))
            assert "nmse" not in info["validation"]
            assert info["validation"]["abs_delta_snr_db"][str(p)] == pytest.approx(score[-1])
            assert math.isfinite(summary["stages"][0]["discriminator_loss"])
        else:
            score.append(
                math.log10(np.sum(np.abs(fields - val.x_rx) ** 2) / np.sum(np.abs(val.x_rx) ** 2))
            )
        rec = json.loads((out / data.power_dir(p) / "metrics.json").read_text())
        assert rec["transmission_frames"]["dataset_id"] == q_id
        assert rec["transmission_frames"]["n_frames"] == 2
        assert rec["n_frames"] == 1 and rec["received_nmse"] >= 0
        assert not {"one_step", "chained", "chained_without_ase"} & rec.keys()
        assert rec["comparison"] == ("unpaired" if cgan else "paired")
        if cgan:
            residuals = rec["linear_residual_quantiles"]
            assert len(residuals["model"]) == len(residuals["reference"]) == 4
        for receiver in ("dbp", "cdc"):
            metrics = rec["transmission"][receiver]
            assert "delta_q_db" in metrics["noise_loaded"]
            assert "delta_snr_db" in metrics[rec["comparison"]]
            assert ("paired" in metrics) != cgan
    assert info["validation"]["score"] == pytest.approx(sum(score) / 3, abs=1e-6)


@pytest.mark.parametrize("name", ["direct_bilstm", "cgan"])
def test_one_map_per_frame_timing_and_seed(teachers, name):
    _, _, _, channel = teachers
    link = ForwardLink.build(channel, 3.0, 128, "cpu")
    seed = np.random.SeedSequence(222)
    config = {"half_window": 2}
    if name == "direct_bilstm":
        config.update(hidden=3, layers=1)
    else:
        config.update(width=8)
    model = build_model(name, config, 4)
    factory = LinkMap(model, CFG.scale, 128)
    calls = []
    model.register_forward_hook(lambda m, args, out: calls.append(len(out)))
    measured = timing.measure(factory, link, seed, warmup=0, repeats=1)
    assert calls == [128, 128]
    assert measured["precision"] == "torch.complex128"
    assert measured["network_precision"] == "torch.float32"
    assert measured["chain_s"]["median"] > 0 and measured["propagation_s"]["median"] > 0
    _, _, x = link.launch(seed)
    output = factory.predict(link, x, factory.draw(link, seed))
    other = LinkMap(model, CFG.scale, 17)
    torch.testing.assert_close(
        output, other.predict(link, x, other.draw(link, seed)), rtol=1e-5, atol=1e-7
    )
    assert not torch.equal(
        output, other.predict(link, x, other.draw(link, np.random.SeedSequence(223)))
    )


def test_direct_accumulation_matches_full_batch():
    model = build_model("direct_bilstm", {"half_window": 2, "hidden": 3, "layers": 1}, 4)
    x = torch.randn(267, 5, 16)
    target = torch.randn(267, 1, 16)
    actual = train._direct_backward(model, x, target)
    grads = [p.grad.clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    full = torch.nn.functional.mse_loss(model(x), target)
    full.backward()
    torch.testing.assert_close(actual, full)
    for p, g in zip(model.parameters(), grads, strict=True):
        torch.testing.assert_close(p.grad, g)


def test_cgan_both_networks_update():
    model = build_model("cgan", {"half_window": 2, "width": 8}, 4)
    d = model.discriminator()
    g_opt = torch.optim.Adam(model.parameters(), lr=0.001)
    d_opt = torch.optim.Adam(d.parameters(), lr=model.config.discriminator_lr)
    before = [next(net.parameters()).detach().clone() for net in (model, d)]
    # Snapshot immediately after D.step(), before the G forward pass through D.
    frozen = {}
    d_opt.register_step_post_hook(
        lambda *_: frozen.update({k: v.clone() for k, v in d.state_dict().items()})
    )
    generated = []
    model.register_forward_hook(lambda m, args, out: generated.append(out))
    x = torch.randn(16, 5, 17)
    x[:, :, -1] = 2
    target = torch.randn(16, 1, 16)
    loss, d_loss = train._adversarial_loss(model, x, target, d, d_opt, 1.0)
    assert torch.isfinite(d_loss) and torch.isfinite(loss)
    l1 = (generated[0] - target).abs().sum(dim=-1).mean()
    adversarial = loss - model.config.l1_weight * l1
    gradients = torch.autograd.grad(adversarial, tuple(model.parameters()), retain_graph=True)
    assert any(g.abs().max() > 0 for g in gradients)
    loss.backward()
    g_opt.step()
    assert not d.training and not any(p.requires_grad for p in d.parameters())
    # Includes running means, variances and num_batches_tracked.
    assert frozen.keys() == d.state_dict().keys()
    for key, value in d.state_dict().items():
        assert torch.equal(value, frozen[key])
    for old, net in zip(before, (model, d), strict=True):
        assert not torch.equal(old, next(net.parameters()))


def test_cgan_takes_absolute_difference_before_power_mean(teachers, monkeypatch):
    root, dataset_id, _, channel = teachers
    refs = []
    for power in POWERS:
        split = data.load_span_split(dataset_id, power, "val", root=root)
        link = ForwardLink.build(channel, power, split.n_symbols, "cpu")
        refs.append((split, link, 10.0))
    model = build_model("cgan", {"half_window": 2, "width": 8}, 4)
    scores = iter([8.0, 13.0, 9.0])
    monkeypatch.setattr(train, "_dbp_snr", lambda *_: next(scores))
    result = train.validate(model, train.LinkValidation(CFG.scale, refs), 256)
    assert result == {"score": 2.0, "abs_delta_snr_db": {"0.0": 2.0, "3.0": 3.0, "6.0": 1.0}}
