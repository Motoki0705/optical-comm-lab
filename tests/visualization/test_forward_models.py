"""Forward-model views: known answers, and agreement with the evaluation they explain."""

import json

import numpy as np
import pytest
from typer.testing import CliRunner

from optical_comm.cli.main import app
from optical_comm.forward import data, evaluate, physics, summary
from optical_comm.forward.link import ForwardLink
from optical_comm.simulation.config import load_channel_config
from optical_comm.visualization import forward_models as models
from optical_comm.visualization import forward_runs

pytestmark = pytest.mark.filterwarnings("ignore:Glyph .* missing from font")
CFG = data.load_forward_dataset_config("tiny")
CHANNEL = load_channel_config(CFG.channel)
POWER = 4.0


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(summary, "_font", lambda: "DejaVu Sans")  # CI has no Japanese font
    monkeypatch.setenv("NLC_OUTPUTS_ROOT", str(tmp_path / "outputs"))


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    root = tmp_path_factory.mktemp("datasets")
    return root, data.generate(CFG, root=root, device="cpu", log=lambda _: None)


def _record(one_step, chained, quiet):
    def rows(values):
        return [{"span": k + 1, "nmse": v} for k, v in enumerate(values)]

    return {
        "method": "x",
        "n_spans": len(one_step),
        "one_step": rows(one_step),
        "chained": rows(chained),
        "chained_without_ase": [{"span": 1, "nmse": 9.0}, {"span": len(one_step), "nmse": quiet}],
    }


def test_growth_separates_chaining_from_noise():
    spans = 10
    independent = models.growth(_record([0.1] * spans, np.arange(1, spans + 1) * 0.1, 0.25))
    assert independent.amplification == pytest.approx(1)
    assert independent.noise_factor == pytest.approx(4)
    in_phase = models.growth(_record([0.1] * spans, np.arange(1, spans + 1) ** 2 * 0.1, 10.0))
    assert in_phase.amplification == pytest.approx(spans)
    broken = _record([0.1] * spans, [0.1] * spans, 1.0)
    broken["chained"].pop(3)
    with pytest.raises(ValueError, match="incomplete chained"):
        models.growth(broken)


def test_band_errors_tell_inside_from_outside():
    n, rate = 1024, 4.0
    t = np.arange(n) / rate
    reference = np.stack([np.ones(n), np.exp(2j * np.pi * 0.25 * t)])
    inner, outer = 0.1 * np.exp(-2j * np.pi * 0.5 * t), 0.3 * np.exp(2j * np.pi * 1.5 * t)
    inside, outside = models.band_errors(reference + inner + outer, reference, rate, 0.6)
    assert (inside, outside) == pytest.approx((0.01, 0.09))


def test_agreement_with_a_scaled_and_an_unrelated_distortion():
    rng = np.random.default_rng(3)
    linear, true, other = (
        rng.normal(size=(2, 40_000)) + 1j * rng.normal(size=(2, 40_000)) for _ in range(3)
    )
    half = models.agreement(linear + 0.5 * true, linear + true, linear)
    assert (half.correlation, half.missed) == pytest.approx((1, 0.25))
    unrelated = models.agreement(linear + other, linear + true, linear)
    assert unrelated.correlation < 0.02 and unrelated.missed == pytest.approx(2, rel=0.03)
    nothing = models.agreement(linear, linear + true, linear)
    assert (nothing.correlation, nothing.missed) == (0, 1)


def test_fields_follow_the_evaluated_chain(tiny):
    root, dataset_id = tiny
    split = data.load_span_split(dataset_id, POWER, "val", root=root)
    link = ForwardLink.build(CHANNEL, POWER, split.n_symbols, "cpu")
    coarse, seed = physics.factory_for("ssfm2"), split.frame_seeds()[0]
    fields = models.fields_after(coarse, link, seed, [3, 1])
    assert list(fields) == [1, 3]
    expected = evaluate.received_fields(coarse, split, link)[0]
    assert np.allclose(fields[3], expected, rtol=0, atol=1e-6 * np.abs(expected).max())
    precise = models.fields_after(physics.precise, link, seed, [1, 3])
    for got, stored in ((precise[1], split.x[0, 1]), (precise[3], split.x_rx[0])):
        assert np.allclose(got, stored, rtol=0, atol=1e-6 * np.abs(stored).max())
    with pytest.raises(ValueError, match="spans must lie"):
        models.fields_after(coarse, link, seed, [4])


def test_views_of_coarse_ssfm(tiny, monkeypatch):
    root, dataset_id = tiny
    monkeypatch.setattr(summary, "WAVE", dataset_id)
    options = {"guard": 128, "device": "cpu", "root": root}
    paths = forward_runs.run_forward_models(
        POWER, methods=("linear", "ssfm1", "ssfm2", "ssfm8"), chosen=("ssfm8", "ssfm1"), **options
    )
    numbers = {}
    for path in paths:
        assert json.loads((path / "run_status.json").read_text())["status"] == "complete"
        assert (path / "figure.png").stat().st_size > 10_000
        record = json.loads((path / "data.json").read_text())
        assert record["conditions"]["split"] == "val"
        numbers[record["kind"]] = record["results"]
    spectrum = numbers["forward-spectrum"]["models"]
    distortion = numbers["forward-distortion"]["models"]
    split = data.load_span_split(dataset_id, POWER, "val", root=root)
    link = ForwardLink.build(CHANNEL, POWER, split.n_symbols, "cpu")
    for method, row in spectrum.items():
        fields = evaluate.received_fields(physics.factory_for(method), split, link)
        nmse = evaluate.received_nmse(fields, split)
        assert row["error_inside"] + row["error_outside"] == pytest.approx(nmse, rel=1e-4)
    for table, key in ((spectrum, "error_inside"), (distortion, "missed")):
        assert table["ssfm8"][key] < table["ssfm2"][key] < table["ssfm1"][key] < 1
    assert distortion["ssfm8"]["correlation"] > 0.99
    assert distortion["linear"]["missed"] == pytest.approx(1)


def test_unsuitable_methods_are_refused():
    with pytest.raises(ValueError, match="is not one of"):
        models.load_model("cgan", "cpu")
    with pytest.raises(ValueError, match="inside the link"):
        forward_runs.run_forward_models(0.0, chosen=("direct_bilstm",))
    with pytest.raises(ValueError, match="different methods"):
        forward_runs.run_forward_growth(0.0, chosen=("ssfm1", "ssfm1"))


def test_growth_view_reads_only_matching_records(tmp_path):
    for method in models.CHAINED:
        track = "common/physics" if method in summary.PHYSICS else "common"
        path = tmp_path / "outputs/forward" / track / method / "p+3.0dBm" / "metrics.json"
        path.parent.mkdir(parents=True)
        record = _record([1e-3] * 20, np.arange(1, 21) * 1e-3, 0.01)
        record |= {"method": method, "dataset_id": summary.WAVE, "power_dbm": 3.0}
        path.write_text(json.dumps({**record, "provenance": {"git_commit": "abc"}}))
    result = CliRunner().invoke(app, ["visualize", "forward-growth", "--out", str(tmp_path / "g")])
    assert result.exit_code == 0, result.output
    results = json.loads((tmp_path / "g" / "data.json").read_text())["results"]
    assert set(results) == set(models.CHAINED)
    assert results["kno"]["amplification"] == pytest.approx(1)
    assert results["kno"]["noise_factor"] == pytest.approx(2)
    path.write_text(json.dumps({**record, "power_dbm": 6.0, "provenance": {"git_commit": "abc"}}))
    with pytest.raises(ValueError, match="another evaluation"):
        forward_runs.run_forward_growth(3.0)
