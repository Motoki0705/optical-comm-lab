"""The span-replaceable link reproduces the reference frame simulation exactly."""

import math

import numpy as np
import pytest
import torch

from optical_comm.baselines.dbp import DbpConfig, dbp_equalize
from optical_comm.dsp.chain import common_dsp
from optical_comm.forward.link import ForwardLink, reference_steps
from optical_comm.simulation.config import load_channel_config
from optical_comm.simulation.pipeline import simulate_frame

TEST = load_channel_config("test_dp16qam_32gbd_3x80km")
COMMON = load_channel_config("sc_dp16qam_32gbd_20x80km")
N = 2048


@pytest.mark.parametrize("ase", [True, False])
def test_precise_chain_matches_simulate_frame(ase):
    channel = TEST.with_overrides({"amplifier": {"ase": ase}})
    seed = np.random.SeedSequence(20261219, spawn_key=(2, 7))
    reference = simulate_frame(channel, 4.0, N, seed, device="cpu")
    link = ForwardLink.build(channel, 4.0, N, device="cpu")
    bits, symbols, x0 = link.launch(seed)
    assert np.array_equal(bits, reference.tx_bits)
    assert np.array_equal(symbols, reference.tx_symbols)
    rx_predsp = link.receive(link.propagate(x0, seed))
    assert np.array_equal(rx_predsp, reference.rx_predsp)
    dsp = common_dsp(rx_predsp, symbols, channel)
    assert np.array_equal(dsp.symbols.astype(np.complex64), reference.rx_dsp)
    assert link.steps.size == reference.meta["ssfm"]["steps_per_span"]


def test_reference_step_counts_of_common_channel():
    """0.05 deg / 1 km rule: 81, 95 and 137 steps per span at 0, +3, +6 dBm."""
    counts = [reference_steps(COMMON, p).size for p in (0.0, 3.0, 6.0)]
    assert counts == [81, 95, 137]


def test_hook_sees_inputs_and_pre_amplifier_outputs_with_shared_ase():
    seed = np.random.SeedSequence(5)
    link = ForwardLink.build(TEST, 2.0, N, device="cpu")
    _, _, x0 = link.launch(seed)
    seen = []
    out = link.propagate(x0, seed, on_span=lambda k, x, y: seen.append((k, x.clone(), y.clone())))
    assert [k for k, _, _ in seen] == [0, 1, 2]
    assert torch.equal(seen[0][1], x0)
    for (k, _, y), (_, x_next, _) in zip(seen, seen[1:], strict=False):
        assert torch.equal(x_next, y * math.sqrt(link.gain) + link.ase(seed, k))
    assert torch.equal(out, seen[-1][2] * math.sqrt(link.gain) + link.ase(seed, 2))
    # The pre-EDFA output carries the span loss (16 dB over 80 km at 0.2 dB/km).
    ratio = torch.mean(seen[0][2].abs() ** 2) / torch.mean(seen[0][1].abs() ** 2)
    assert 10 * math.log10(float(ratio)) == pytest.approx(-16.0, abs=0.05)


def test_replaced_span_function_keeps_the_same_noise():
    """A surrogate chain differs from the reference only through its span outputs."""
    seed = np.random.SeedSequence(9)
    link = ForwardLink.build(TEST, 2.0, N, device="cpu")
    _, _, x0 = link.launch(seed)
    identity = link.propagate(x0, seed, span_fn=lambda x, k: x / link.amplitude_gain)
    expected = x0 + sum(link.ase(seed, k) for k in range(3))
    assert torch.allclose(identity, expected, rtol=0, atol=1e-15)


def test_partial_chain_and_errors():
    seed = np.random.SeedSequence(3)
    link = ForwardLink.build(TEST, 0.0, N, device="cpu")
    _, _, x0 = link.launch(seed)
    full = link.propagate(x0, seed)
    first = link.propagate(x0, seed, n_spans=1)
    rest = link.propagate(first, seed, first_span=1)
    assert torch.equal(full, rest)
    with pytest.raises(ValueError):
        link.propagate(x0, seed, first_span=2, n_spans=5)
    with pytest.raises(ValueError):
        link.propagate(x0, seed, span_fn=lambda x, k: x[:, :-1])


def test_precise_chain_matches_shared_propagate_link():
    from optical_comm.simulation.pipeline import propagate_link

    seed = np.random.SeedSequence(11, spawn_key=(0, 1))
    link = ForwardLink.build(TEST, 5.0, N, device="cpu")
    _, _, x0 = link.launch(seed)
    shared = propagate_link(TEST, x0.cpu().numpy(), 5.0, seed, "cpu")
    ours = link.propagate(x0, seed).cpu().numpy().astype(np.complex128)
    assert np.array_equal(ours, shared.field)


@pytest.mark.parametrize(
    ("rate", "spacing", "rolloff", "n_symbols", "too_short"),
    [(140.0, 150.0, 0.05, 1344, 1024), (30.0, 50.0, 0.1, 1536, 2048)],
)
def test_wdm_grids_on_lengths_that_are_not_powers_of_two(
    rate, spacing, rolloff, n_symbols, too_short
):
    signal = dict(
        symbol_rate_gbaud=rate, channel_spacing_ghz=spacing, rolloff=rolloff, n_channels=5
    )
    channel = TEST.with_overrides(
        {"signal": {**signal, "sps_sim": 20}, "fiber": {"n_spans": 2}, "amplifier": {"ase": False}}
    )
    seed = np.random.SeedSequence(8)
    with pytest.raises(ValueError, match="integer number of frequency bins"):
        ForwardLink.build(channel, 2.0, too_short, "cpu").launch(seed)
    # Transmitter, propagator, front end and DSP agree with the shared frame simulator.
    link = ForwardLink.build(channel, 2.0, n_symbols, "cpu")
    reference = simulate_frame(channel, 2.0, n_symbols, seed, device="cpu")
    _, symbols, x = link.launch(seed)
    received = link.propagate(x, seed)
    assert np.array_equal(link.receive(received), reference.rx_predsp)
    assert np.array_equal(symbols, reference.tx_symbols)
    # Without Kerr effect both receivers undo the link of the centre channel exactly.
    linear = channel.with_overrides({"fiber": {"gamma_per_w_km": 0.0}})
    link = ForwardLink.build(linear, 2.0, n_symbols, "cpu")
    rx = link.receive(link.propagate(x, seed))
    dbp = dbp_equalize(rx, symbols, linear, DbpConfig(steps_per_span=3, sps=20), "cpu")
    for recovered in (common_dsp(rx, symbols, linear), dbp):
        assert np.abs(recovered.symbols - symbols).max() < 1e-4
