"""Equalizer views: known corrections and inputs, and agreement with the finished runs."""

import json

import numpy as np
import pytest
import torch
import yaml
from typer.testing import CliRunner

from optical_comm.cli.main import app
from optical_comm.data.generation import generate_dataset, load_dataset_config
from optical_comm.experiments.runner import run
from optical_comm.experiments.spec import load_experiment
from optical_comm.forward import summary
from optical_comm.models.base import ContextSpec
from optical_comm.simulation.transmitter.modulation import constellation
from optical_comm.visualization import equalizer_runs, equalizers

pytestmark = pytest.mark.filterwarnings("ignore:Glyph .* missing from font")
POWERS = load_dataset_config("tiny").launch_powers_dbm


def test_correction_measures_the_part_that_was_applied():
    rng = np.random.default_rng(1)
    tx = rng.choice(constellation(16), size=(2, 4000))
    before = tx + 0.2 * (rng.normal(size=tx.shape) + 1j * rng.normal(size=tx.shape))
    for part, worse in ((0.0, 0), (0.6, 0), (1.0, 0), (3.0, 1)):
        found = equalizers.correction(before + part * (tx - before), before, tx, 16)
        assert found.applied == pytest.approx(np.full(8, part))
        assert found.remaining == pytest.approx(abs(1 - part) * found.size, abs=1e-12)
        assert np.all(found.worse == worse)
        assert found.count.sum() == tx.size and np.all(np.diff(found.size) > 0)
    # One boundary distance is half the spacing of the constellation points.
    step = np.diff(np.unique(np.round(constellation(16).real, 9))).min()
    moved = equalizers.correction(tx, tx - step / 2, tx, 16, (0.0, 1.0))
    assert moved.size == pytest.approx([1.0])


class _Fir(torch.nn.Module):
    """Two recovered positions, each a weighted sum of the inputs around it."""

    taps = torch.tensor([1.0, 0.0, 2.0, 1.0])  # offsets -1, 0, 1, 2

    def forward(self, x):
        return torch.stack([(self.taps[None, :, None] * x[:, k : k + 4]).sum(1) for k in (0, 1)], 1)


def test_influence_recovers_the_taps_of_a_linear_filter():
    model, windows = _Fir().train(), torch.randn(3, 5, 4)
    context = ContextSpec(1, 2, 2)
    for output in (0, 1):
        reach = equalizers.Reach.of(equalizers.influence(model, windows, output), context, output)
        share = dict(zip(reach.offset.tolist(), reach.share.tolist(), strict=True))
        assert [share.get(k, 0.0) for k in (-1, 0, 1, 2)] == pytest.approx([1 / 6, 0, 4 / 6, 1 / 6])
        assert reach.own == 0 and reach.within(1) == pytest.approx(5 / 6)
        assert (reach.covering(0.5), reach.covering(0.9)) == (1, 2)
    assert model.training


@pytest.fixture(scope="module")
def finished(tmp_path_factory):
    """Tiny runs at two launch powers, and the mlp trained again at the first one."""
    root, outputs = tmp_path_factory.mktemp("datasets"), tmp_path_factory.mktemp("outputs")
    patch = pytest.MonkeyPatch()
    patch.setenv("NLC_DATASET_ROOT", str(root))
    patch.setenv("NLC_OUTPUTS_ROOT", str(outputs))
    patch.setattr(summary, "_font", lambda: "DejaVu Sans")  # CI has no Japanese font
    generate_dataset(load_dataset_config("tiny"), root=root, device="cpu")
    training = {"max_epochs": 1, "batch_positions": 512, "lr": 1e-3}
    learned = {"method": "learned", "model_config": "mlp"}
    for track, powers, entries in (
        ("common_comparison", list(POWERS), [
            {"name": "dsp_only", "method": "dsp_only"},
            {"name": "linear", "method": "linear", "method_options": {"taps": 5}},
            {"name": "mlp", **learned},
        ]),
        ("ablation", [POWERS[0]], [{"name": "mlp_seed1", "seed": 1, **learned}]),
    ):  # fmt: skip
        defaults = {"dataset": "tiny", "training_overrides": training, "lr_selection": False}
        path = outputs / f"{track}.yaml"
        path.write_text(yaml.safe_dump(
            {"track": track, "defaults": defaults, "powers": powers, "runs": entries}
        ))  # fmt: skip
        for spec in load_experiment(path):
            run(spec, device="cpu")
    yield outputs
    patch.undo()


def _load(path):
    assert json.loads((path / "run_status.json").read_text())["status"] == "complete"
    assert (path / "figure.png").stat().st_size > 10_000
    return json.loads((path / "data.json").read_text())


def _metrics(outputs, track, name, power, split):
    path = outputs / track / f"{name}__p{power:+.1f}dBm" / "metrics" / f"{split}.json"
    return json.loads(path.read_text())


def test_accuracy_repeats_the_reported_values(finished):
    view = _load(equalizer_runs.run_accuracy(POWERS, entries=("linear", "mlp")))
    first, seen = POWERS[0], view["results"]["runs"]
    row = seen[f"common_comparison/mlp__p{first:+.1f}dBm"]
    own = _metrics(finished, "common_comparison", "mlp", first, "test")["q_db"]
    again = _metrics(finished, "ablation", "mlp_seed1", first, "test")["q_db"]
    base = _metrics(finished, "common_comparison", "dsp_only", first, "test")["q_db"]
    assert row["q_db"] == own and row["gain_over_dsp_only_db"] == own - base
    assert [(r["kind"], r["q_db"]) for r in row["repeats"].values()] == [("seed", again)]
    change = view["results"]["repeat_change_db"]
    assert change["count"] == 1 and change["max"] == pytest.approx(abs(again - own))
    with pytest.raises(ValueError, match="not a finished run"):
        equalizer_runs.run_accuracy(POWERS, entries=("cnn",))


def test_transfer_repeats_the_run_at_its_own_power(finished):
    view = _load(equalizer_runs.run_power_transfer(["mlp"], trained=POWERS[:1], device="cpu"))
    (model,) = view["results"]["models"].values()
    used = model[f"{POWERS[0]:g}"]["by_power"]
    assert list(used) == [f"{p:g}" for p in sorted(POWERS)]
    stored = _metrics(finished, "common_comparison", "mlp", POWERS[0], "val")
    assert used[f"{POWERS[0]:g}"]["q_db"] == pytest.approx(stored["q_db"], abs=0.05)
    with pytest.raises(ValueError, match="only learned"):
        equalizer_runs.run_power_transfer(["linear"], trained=POWERS[:1], device="cpu")


def test_correction_and_influence_views(finished):
    power = POWERS[-1]
    view = _load(equalizer_runs.run_correction(["linear", "mlp"], power, device="cpu"))
    assert view["conditions"]["split"] == "val"
    for row in view["results"].values():
        assert len(set(map(len, (row["size"], row["applied"], row["worse"])))) == 1
    model = _load(equalizer_runs.run_influence(["mlp"], power, windows=8, device="cpu"))
    (row,) = model["results"]["models"].values()
    left, out, right = row["context"]
    assert 1 <= row["half_within"] <= row["90_percent_within"] <= max(left, right) + out
    with pytest.raises(ValueError, match="learned runs"):
        equalizer_runs.run_influence(["linear"], power, device="cpu")


def test_cli_offers_the_views():
    listing = CliRunner().invoke(app, ["visualize", "--help"]).output
    for name in ("accuracy", "correction", "power-transfer", "influence"):
        assert name in listing
