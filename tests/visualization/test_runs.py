"""Saved views: numbers agree with each other, test data stay out, CLI is wired."""

import json

import numpy as np
import pytest
import yaml
from typer.testing import CliRunner

from optical_comm.cli.main import app
from optical_comm.data.generation import generate_dataset, load_dataset_config
from optical_comm.experiments.runner import run
from optical_comm.experiments.spec import load_experiment
from optical_comm.forward import summary
from optical_comm.visualization import methods, runs

pytestmark = pytest.mark.filterwarnings("ignore:Glyph .* missing from font")
CHANNEL = "test_dp16qam_32gbd_3x80km"
SIMULATED = {"frames": 2, "n_symbols": 1024, "guard": 128, "device": "cpu"}


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(summary, "_font", lambda: "DejaVu Sans")  # CI has no Japanese font
    monkeypatch.setenv("NLC_OUTPUTS_ROOT", str(tmp_path / "outputs"))


@pytest.fixture(scope="module")
def tiny_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("datasets")
    generate_dataset(load_dataset_config("tiny"), root=root, device="cpu")
    return root


def _load(path):
    assert json.loads((path / "run_status.json").read_text())["status"] == "complete"
    assert (path / "figure.png").stat().st_size > 10_000
    return json.loads((path / "data.json").read_text())


def test_distance_and_causes_describe_the_same_frames():
    distance = runs.run_distance(CHANNEL, [4.0, 0.0], **SIMULATED)
    causes = runs.run_causes(CHANNEL, [0.0, 4.0], **SIMULATED)
    along, split = _load(distance), _load(causes)
    assert along["conditions"]["powers_dbm"] == [0.0, 4.0]
    assert along["results"]["distance_km"] == [80.0, 160.0, 240.0]
    for row in split["results"]["by_power"]:
        end = along["results"]["snr_db"][f"{row['power_dbm']:g}"][-1]
        assert end == pytest.approx(row["snr_both_db"], abs=1e-9)
        assert row["snr_both_db"] < min(row["snr_ase_db"], row["snr_kerr_db"])
    with np.load(distance / "arrays.npz") as arrays:
        assert arrays["p+4dBm_span3"].shape == (2, 2, 1024 - 2 * 128)


def test_conditions_choose_the_directory():
    first = runs.run_causes(CHANNEL, [0.0], **SIMULATED)
    assert runs.run_causes(CHANNEL, [0.0], **SIMULATED) == first
    assert runs.run_causes(CHANNEL, [1.0], **SIMULATED) != first


def test_stored_views_use_evaluated_validation_positions(tiny_root):
    power = load_dataset_config("tiny").launch_powers_dbm[0]
    vectors = _load(runs.run_error_vectors("tiny", [power], root=tiny_root))
    ring = vectors["results"][f"{power:g}"]
    cfg = load_dataset_config("tiny")
    evaluated = cfg.symbols_per_frame - 2 * cfg.guard_symbols
    assert sum(ring["count"]) == 2 * cfg.frames["val"] * evaluated
    corr = _load(runs.run_error_correlation("tiny", [power], root=tiny_root, max_lag=20))
    assert corr["conditions"]["split"] == "val"
    assert corr["results"]["phase"][f"{power:g}"][20] == pytest.approx(1.0)


def test_test_split_and_bad_frames_are_refused():
    with pytest.raises(ValueError, match="test data"):
        runs.run_error_vectors("tiny", [0.0], split="test")
    with pytest.raises(ValueError, match="guard"):
        runs.run_distance(CHANNEL, [0.0], **{**SIMULATED, "guard": 512})


def test_cli_writes_to_the_requested_directory(tmp_path):
    result = CliRunner().invoke(
        app,
        ["visualize", "distance", "--channel", CHANNEL, "--power", "2", "--frames", "1"]
        + ["--symbols", "4096", "--device", "cpu", "--out", str(tmp_path / "view")],
    )
    assert result.exit_code == 0, result.output
    assert _load(tmp_path / "view")["conditions"]["powers_dbm"] == [2.0]


def _finished_runs(tmp_path):
    training = {"max_epochs": 1, "batch_positions": 512, "lr": 1e-3}
    experiment = {
        "track": "common_comparison",
        "defaults": {"dataset": "tiny", "training_overrides": training, "lr_selection": False},
        "powers": [3.0],
        "runs": [
            {"name": "dsp_only", "method": "dsp_only"},
            {"name": "linear", "method": "linear", "method_options": {"taps": 5}},
            {"name": "dbp_ideal", "method": "dbp", "method_options": {"steps_per_span": 4}},
            {"name": "mlp", "method": "learned", "model_config": "mlp"},
        ],
    }
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(experiment))
    specs = load_experiment(path)
    for spec in specs:
        run(spec, device="cpu")
    return {spec.name.split("__")[0]: spec.run_dir for spec in specs}


def test_finished_runs_of_every_kind_are_reproduced(tiny_root, tmp_path, monkeypatch):
    monkeypatch.setenv("NLC_DATASET_ROOT", str(tiny_root))
    dirs = _finished_runs(tmp_path)
    entries = [name for name in dirs if name != "dsp_only"]
    view = _load(runs.run_compensation(entries, 3.0, device="cpu", max_lag=20))
    table = view["results"]["runs"]
    assert list(table) == [f"common_comparison/{name}" for name in dirs]  # reference first
    for name, directory in dirs.items():
        stored = json.loads((directory / "metrics" / "val.json").read_text())
        row = table[f"common_comparison/{name}"]
        assert row["bit_errors"] == stored["ber"]["total"]["errors"]
        ratio = 10 ** ((table["common_comparison/dsp_only"]["snr_db"] - row["snr_db"]) / 10)
        assert sum(row["error_energy_share"].values()) == pytest.approx(ratio, rel=1e-3)
    assert table["common_comparison/dbp_ideal"]["exceedance"][20] < 1e-2
    with pytest.raises(ValueError, match="not a finished run"):
        runs.run_compensation(["cnn"], 3.0, device="cpu")

    with pytest.raises(ValueError, match="nothing to compare"):  # too short to make errors
        runs.run_patterns(entries, 3.0, device="cpu")
    recover, rng = methods.recover_validation, np.random.default_rng(2)

    def noisy(*args):
        symbols, metrics = recover(*args)
        return symbols + 0.15 * (rng.normal(size=symbols.shape) + 1j * rng.normal()), metrics

    with monkeypatch.context() as patch:
        patch.setattr(methods, "recover_validation", noisy)
        pattern = _load(runs.run_patterns(entries, 3.0, device="cpu"))["results"]
    counted = sum(pattern["dsp_only_by_rings"]["count"])
    assert counted == pattern["symbols"]
    reference = pattern["runs"]["common_comparison/dsp_only"]
    assert reference["fates"] == {"kept": reference["wrong_symbols"], "removed": 0, "new": 0}
    assert sum(reference["by_dsp_only_approach"]["wrong"][:10]) == 0
    for row in pattern["runs"].values():
        assert row["fates"]["kept"] + row["fates"]["new"] == row["wrong_symbols"]
        assert row["fates"]["kept"] + row["fates"]["removed"] == reference["wrong_symbols"]
        assert sum(row["by_neighbour_energy"]["wrong"]) == row["wrong_symbols"]

    path = dirs["linear"] / "metrics" / "val.json"
    stored = json.loads(path.read_text())
    stored["snr_db"]["total"] += 0.1
    path.write_text(json.dumps(stored))
    with pytest.raises(RuntimeError, match="reported"):
        runs.run_compensation(["linear"], 3.0, device="cpu")


def test_waveform_views_are_saved_with_their_numbers(tiny_root):
    power_map = runs.run_power_map(
        CHANNEL, 3.0, spans=2, shown_symbols=16, n_symbols=512, device="cpu"
    )
    numbers = _load(power_map)["results"]
    assert numbers["distance_km"][0] == 0 and numbers["distance_km"][-1] == pytest.approx(160)
    with np.load(power_map / "arrays.npz") as arrays:
        assert arrays["power_w"].shape == (len(numbers["mean_mw"]), 16 * 16)

    spectrum = _load(runs.run_spectrum(CHANNEL, 3.0, n_symbols=1024, bins=64, device="cpu"))
    outside = spectrum["results"]["power_outside_w"]
    assert len(outside["both"]) == 3
    assert all(b > k > 0 for b, k in zip(outside["both"], outside["kerr"], strict=True))

    receiver = _load(runs.run_receiver("tiny", 3.0, root=tiny_root))
    snr = receiver["results"]["snr_db"]
    assert snr["frontend"] < snr["cdc"] < snr["matched"]
    assert receiver["conditions"]["split"] == "val"


def test_explorer_repeats_the_cause_split():
    split = _load(runs.run_causes(CHANNEL, [0.0, 4.0], **SIMULATED))["results"]["by_power"]
    path = runs.run_explorer(CHANNEL, [0.0, 4.0], cells=20, bins=32, **SIMULATED)
    assert json.loads((path / "run_status.json").read_text())["status"] == "complete"
    assert (path / "explorer.html").read_text().startswith("<!DOCTYPE html>")
    numbers = json.loads((path / "data.json").read_text())["results"]
    assert numbers["symbols"] == 2 * 2 * (1024 - 2 * 128)
    for row in split:
        for cause in ("both", "ase", "kerr"):
            end = numbers[cause][f"{row['power_dbm']:g}"]["snr_db"][-1]
            assert end == pytest.approx(row[f"snr_{cause}_db"], abs=1e-9)


def test_cli_offers_every_view():
    result = CliRunner().invoke(app, ["visualize", "--help"])
    names = ("compensation", "patterns", "power-map", "spectrum", "receiver", "explorer")
    for name in (*names, "forward-growth", "forward-models"):
        assert name in result.output
