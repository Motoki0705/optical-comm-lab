"""Saved views: numbers agree with each other, test data stay out, CLI is wired."""

import json

import numpy as np
import pytest
from typer.testing import CliRunner

from optical_comm.cli.main import app
from optical_comm.data.generation import generate_dataset, load_dataset_config
from optical_comm.forward import summary
from optical_comm.visualization import runs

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
