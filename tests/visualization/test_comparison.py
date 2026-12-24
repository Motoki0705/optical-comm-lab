"""Views that join the forward models with the equalizers."""

import base64
import io
import json
import re

import numpy as np
import pytest
import yaml
from PIL import Image

from optical_comm.data.generation import generate_dataset, load_dataset_config
from optical_comm.experiments.runner import run
from optical_comm.experiments.spec import load_experiment
from optical_comm.forward import data, physics, summary
from optical_comm.forward.link import ForwardLink
from optical_comm.forward.runner import evaluate_method, physics_count
from optical_comm.simulation.config import load_channel_config
from optical_comm.visualization import bridge, compare
from optical_comm.visualization import forward_models as models

pytestmark = pytest.mark.filterwarnings("ignore:Glyph .* missing from font")
POWER, GUARD = 0.0, 128
FORWARD = data.load_forward_dataset_config("tiny")
METHODS = ("ssfm1", "ssfm8")


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """Tiny equalizer runs and forward evaluations on one channel at one launch power."""
    root, outputs = tmp_path_factory.mktemp("datasets"), tmp_path_factory.mktemp("outputs")
    patch = pytest.MonkeyPatch()
    patch.setenv("NLC_DATASET_ROOT", str(root))
    patch.setenv("NLC_OUTPUTS_ROOT", str(outputs))
    patch.setattr(summary, "_font", lambda: "DejaVu Sans")  # CI has no Japanese font
    generate_dataset(load_dataset_config("tiny"), root=root, device="cpu")
    training = {"max_epochs": 1, "batch_positions": 512, "lr": 1e-3}
    runs = [
        {"name": "dsp_only", "method": "dsp_only"},
        {"name": "linear", "method": "linear", "method_options": {"taps": 5}},
        {"name": "mlp", "method": "learned", "model_config": "mlp"},
        {"name": "dbp", "method": "dbp", "method_options": {"steps_per_span": 1}},
    ]
    path = outputs / "runs.yaml"
    path.write_text(yaml.safe_dump({
        "track": "common_comparison",
        "defaults": {"dataset": "tiny", "training_overrides": training, "lr_selection": False},
        "powers": [POWER],
        "runs": runs,
    }))  # fmt: skip
    for spec in load_experiment(path):
        run(spec, device="cpu")

    forward = tmp_path_factory.mktemp("forward")
    # The view reads the test records of the same powers, which "tiny" has at 4 dBm only.
    splits = {**FORWARD.splits, "test": data.SplitSpec(1, 1024, (POWER,))}
    config = data.ForwardDatasetConfig(FORWARD.name, FORWARD.channel, FORWARD.root_seed, splits)
    dataset_id = data.generate(config, root=forward, device="cpu", log=lambda _: None)
    patch.setattr(summary, "WAVE", dataset_id)
    link = ForwardLink.build(load_channel_config(config.channel), POWER, 1024, "cpu")
    for method in ("precise", *METHODS):
        evaluate_method(
            method, physics.factory_for(method), dataset_id, POWER, track="common/physics",
            count=physics_count(method, link), device="cpu", measure_time=False,
            dataset_root=forward, guard=GUARD,
        )  # fmt: skip
    yield forward
    patch.undo()


def _cell(q, snr=10.0):
    return bridge.Cell(q, False, snr, (1,))


def test_rank_agreement_follows_the_order_and_not_the_level():
    truth = {"dsp_only": _cell(5.0), "a": _cell(6.0), "b": _cell(7.0), "c": _cell(8.0)}
    table = {
        "precise": truth,
        "ssfm8": {n: _cell(c.q_db - 3) for n, c in truth.items()},
        "ssfm1": {n: _cell(-c.q_db) for n, c in truth.items()},
        "kno": {**{n: _cell(c.q_db) for n, c in truth.items()}, "dsp_only": _cell(None)},
    }
    found = {s: bridge.rank_agreement(table, s) for s in table}
    same = {n: _cell(13.0) for n in truth}
    assert bridge.rank_agreement({**table, "same": same}, "same") is None
    assert found == pytest.approx({"precise": 1, "ssfm8": 1, "ssfm1": -1, "kno": 1})
    bridge.bridge_figure(table, {n: n for n in truth} | {"dsp_only": "DSP only"}, 3.0)


def test_bridge_approaches_the_precise_signal_with_finer_steps(finished):
    path = bridge.run_bridge(
        ("mlp",), POWER, forwards=METHODS, guard=GUARD, device="cpu", root=finished
    )
    assert (path / "figure.png").stat().st_size > 10_000
    record = json.loads((path / "data.json").read_text())
    assert record["conditions"]["split"] == "val"
    snr = {
        signal: {n: c["snr_db"] for n, c in row["equalizers"].items()}
        for signal, row in record["results"].items()
    }
    assert list(snr) == ["precise", *METHODS]
    for name in ("dsp_only", "mlp"):
        coarse, fine = (abs(snr[m][name] - snr["precise"][name]) for m in METHODS)
        assert fine < 0.01 and fine < coarse
    assert record["results"]["ssfm8"]["rank_agreement"] is None  # no bit error, equal bounds
    # Without an equalizer: the common receiver of the forward evaluation, and the run's gain.
    split = data.load_span_split(summary.WAVE, POWER, "val", root=finished)
    link = ForwardLink.build(load_channel_config(FORWARD.channel), POWER, split.n_symbols, "cpu")
    rx = bridge.recovered_symbols(split.x_rx[0], split.tx_symbols[0], link, "cdc")
    kept = slice(GUARD, split.n_symbols - GUARD)
    gain = bridge.methods.stored_gain(compare._record(compare.TRACK, "dsp_only", POWER).run_dir)
    unbiased = rx[:, kept] / np.array(gain)[:, None]
    expected = compare.snr_db(unbiased, split.tx_symbols[0][:, kept])
    assert snr["precise"]["dsp_only"] == pytest.approx(expected, abs=1e-4)
    with pytest.raises(ValueError, match="learned runs"):
        bridge.run_bridge(("linear",), POWER, forwards=METHODS, device="cpu", root=finished)


def test_page_carries_the_reported_and_the_recomputed_numbers(finished):
    path = compare.run_compare(
        (POWER,), methods=METHODS, entries=("mlp", "linear", "dbp"), spans=(1, 3), guard=GUARD,
        device="cpu", forward_root=finished,
    )  # fmt: skip
    page = (path / "explorer.html").read_text()
    assert "http" not in re.sub(r"http://www\.w3\.org/\S+", "", page)
    shown = json.loads(re.search(r"^const D=(.*);$", page, re.MULTILINE).group(1))
    forward, equalizer = shown["tabs"]
    assert forward["distances_km"] == [80.0, 240.0] and equalizer["distances_km"] == [240.0]
    metrics = compare.forward_metrics("ssfm1", POWER)
    assert forward["cost"][0][1] == metrics["complexity"]["total"]
    assert forward["curves"][0][1] == pytest.approx([r["nmse"] for r in metrics["chained"]])
    assert forward["curves"][0][0] == [None] * 3  # the reference has no error to draw
    after_dbp = metrics["transmission"]["dbp"]
    difference = after_dbp["model"]["snr_db"] - after_dbp["reference"]["snr_db"]
    assert forward["columns"][1]["values"][0][1] == pytest.approx(difference)
    # SSFM8 lies closer to the reference than SSFM1 at every distance, and noise accumulates.
    snr = np.array(forward["snr_db"][0])
    assert np.all(np.diff(snr, axis=1) < 0)
    assert np.all(abs(snr[2] - snr[0]) <= abs(snr[1] - snr[0]))
    assert equalizer["learned"] == [False, True, False, False]
    # The receiver alone adds no cost. DBP records its count per polarization symbol only.
    mlp, linear, dbp = (
        json.loads(
            (compare._record(compare.TRACK, n, POWER).run_dir / "complexity.json").read_text()
        )
        for n in ("mlp", "linear", "dbp")
    )
    assert equalizer["cost"] == [
        [None, mlp["rmps_theoretical"] / 2, linear["rmps_theoretical"] / 2, dbp["rmps_theoretical"]]
    ]
    assert equalizer["score"]["values"][0] == [
        json.loads((p / "metrics/test.json").read_text())["q_db"]
        for p in (compare._record(compare.TRACK, n, POWER).run_dir
                  for n in ("dsp_only", "mlp", "linear", "dbp"))
    ]  # fmt: skip
    for tab in shown["tabs"]:
        (sheet,) = tab["sheets"]
        image = Image.open(io.BytesIO(base64.b64decode(sheet.split(",")[1])))
        cells = shown["cells"]
        assert image.size == (cells * len(tab["distances_km"]), cells * len(tab["models"]))
    misplaced = compare.runner.outputs_root() / "common/physics/ssfm1" / data.power_dir(1.0)
    misplaced.mkdir()
    (misplaced / "metrics.json").write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match="another evaluation"):
        compare.forward_metrics("ssfm1", 1.0)


def test_models_without_a_field_inside_the_link_stay_empty(finished, monkeypatch):
    whole = {"direct_bilstm": "ssfm1"}
    load, read = models.load_model, compare.forward_metrics
    monkeypatch.setattr(models, "load_model", lambda m, d: load(whole.get(m, m), d))
    monkeypatch.setattr(compare, "forward_metrics", lambda m, p: read(whole.get(m, m), p))
    tab, _ = compare.forward_tab(
        (POWER,), ("direct_bilstm", "ssfm8"), spans=(1, 3), guard=GUARD, limit=1.6,
        device="cpu", root=finished,
    )  # fmt: skip
    assert tab.record()["snr_db"][0][1][0] is None
    assert tab.density[0, 1, 0].sum() == 0 < tab.density[0, 1, 1].sum()
