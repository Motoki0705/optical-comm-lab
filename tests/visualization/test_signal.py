"""Waveform views against the pipeline, the common DSP and theory."""

import numpy as np
import pytest

from optical_comm.dsp.chain import common_dsp
from optical_comm.forward.link import ForwardLink
from optical_comm.simulation.config import load_channel_config
from optical_comm.simulation.pipeline import simulate_frame
from optical_comm.visualization.signal import (
    STAGES,
    fibre_power,
    matched_snr_db,
    receiver_stages,
    spectra_by_distance,
)

TEST = load_channel_config("test_dp16qam_32gbd_3x80km")
LINEAR = TEST.with_overrides({"fiber": {"gamma_per_w_km": 0.0}})
SEED = np.random.SeedSequence(7)
N = 1024


def test_fibre_power_follows_loss_and_gain_and_ends_at_the_reference_field():
    link = ForwardLink.build(TEST, 3.0, N, "cpu")
    seen = {}
    _, _, launched = link.launch(SEED)
    link.propagate(launched, SEED, n_spans=2, on_span=lambda k, x, y: seen.update({k: (x, y)}))
    data = fibre_power(link, SEED, 2, N, samples_per_symbol=4)
    steps = link.steps.size
    assert data.power_w.shape == (2 * (steps + 1), 4 * N)
    for span in range(2):
        for row, field in ((0, seen[span][0]), (steps, seen[span][1])):
            power = np.sum(np.abs(field.numpy()) ** 2, axis=0)
            assert np.allclose(data.power_w[span * (steps + 1) + row], power, rtol=1e-6)
    z = data.distance_m[: steps + 1]
    assert z[-1] == pytest.approx(TEST.span_length)
    assert np.allclose(data.mean_w[: steps + 1], data.mean_w[0] * np.exp(-TEST.alpha * z))
    assert np.all(data.high_w > data.mean_w)
    with pytest.raises(ValueError):
        fibre_power(link, SEED, 4, N)


def test_spectra_keep_the_power_and_the_ase_floor_grows_with_distance():
    link = ForwardLink.build(LINEAR, 0.0, 4 * N, "cpu")
    data = spectra_by_distance(link, [SEED], [0, 1, 3], 64)
    width = data.frequency_hz[1] - data.frequency_hz[0]
    _, _, launched = link.launch(SEED)
    power = float(np.mean(np.sum(np.abs(launched.numpy()) ** 2, axis=0)))
    assert data.psd[0].sum() * width == pytest.approx(power)
    assert width * 64 == pytest.approx(link.sample_rate)

    edge = (1 + LINEAR.signal.rolloff) / 2 * LINEAR.symbol_rate + width
    outside = data.power_outside(edge)
    band = np.sum(np.abs(data.frequency_hz) > edge) * width
    assert outside[0] < 1e-20
    for spans in (1, 3):
        assert outside[spans] == pytest.approx(2 * spans * link.ase_psd * band, rel=0.05)
    for spans, bins in (([4], 64), ([], 64), ([1], 100)):
        with pytest.raises(ValueError):
            spectra_by_distance(link, [SEED], spans, bins)


@pytest.mark.parametrize("fraction", [0.0, 0.5])
def test_receiver_stages_end_at_the_common_dsp(fraction):
    channel = TEST.with_overrides({"signal": {"precompensation_fraction": fraction}})
    frame = simulate_frame(channel, 3.0, N, SEED, device="cpu")
    sps, shift = channel.signal.sps_store, 5
    delayed = np.roll(frame.rx_predsp, shift * sps, axis=-1)
    stages = receiver_stages(delayed, frame.tx_symbols, channel)
    assert tuple(stages) == STAGES
    expected = common_dsp(delayed, frame.tx_symbols, channel)
    assert expected.delay_symbols == (shift, shift)
    assert np.allclose(stages["output"][:, ::sps], expected.symbols, atol=1e-9)
    assert np.allclose(stages["frontend"], frame.rx_predsp)
    snr = {k: matched_snr_db(v[:, ::sps], frame.tx_symbols) for k, v in stages.items()}
    assert snr["frontend"] < 3 < 10 < snr["cdc"] < snr["matched"]
    assert snr["output"] == pytest.approx(snr["matched"])


def test_matched_snr_ignores_phase_and_scale():
    rng = np.random.default_rng(0)
    sent = np.exp(2j * np.pi * rng.random((2, 40_000)))
    noise = (rng.normal(size=sent.shape) + 1j * rng.normal(size=sent.shape)) * np.sqrt(0.01 / 2)
    gain = np.array([[2j], [0.3 - 0.1j]])
    assert matched_snr_db(gain * (sent + noise), sent) == pytest.approx(20.0, abs=0.1)
