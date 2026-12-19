"""boundary_profile on CPU: a 1-epoch Preformer on the synthetic dataset."""

from __future__ import annotations

import json

import yaml

from optical_comm.data.synthetic import generate_synthetic_dataset
from optical_comm.data.windowing import ScalarNormalization, predict_split
from optical_comm.experiments.runner import fit_gain, score
from optical_comm.models.registry import build_model
from optical_comm.reporting.analysis import boundary_profile, save_boundary_profile
from optical_comm.training.checkpoint import load_best
from optical_comm.training.config import load_training_config
from optical_comm.training.trainer import Trainer, seed_everything

SMALL = dict(left=8, out=16, right=8, d_model=16, n_heads=2, head_dim=8, n_layers=1, d_ff=32)


def test_boundary_profile_reproduces_the_test_metrics(tmp_path):
    handle = generate_synthetic_dataset(tmp_path / "data", symbols_per_frame=1088, guard_symbols=32)
    train, val, test = (handle.load(0.0, s) for s in ("train", "val", "test"))
    run_dir = tmp_path / "outputs" / "common_comparison" / "preformer__p+0.0dBm"
    cfg = load_training_config(
        "default", {"max_epochs": 1, "batch_positions": 512, "device": "cpu", "seed": 0}
    )
    seed_everything(0)
    Trainer(build_model("preformer", SMALL), train, val, cfg, run_dir).fit()
    model, info = load_best(run_dir / "checkpoints" / "best.pt")

    def predict(split):
        return predict_split(
            model,
            split.inputs(),
            info["prediction_batch_positions"],
            normalization=ScalarNormalization.from_dict(info["normalization"]),
            device="cpu",
            pad_mode=info["pad_mode"],
            remainder=info["remainder"],
        )

    gains = fit_gain(predict(val), val)
    test_metrics, _ = score(predict(test), test, gains, 0.95)
    (run_dir / "metrics").mkdir(parents=True)
    (run_dir / "metrics" / "test.json").write_text(json.dumps(test_metrics, default=str))
    run = {
        "name": run_dir.name,
        "track": "common_comparison",
        "dataset": "synthetic",
        "power_dbm": 0.0,
    }
    config = {"run": run, "dataset_id": handle.dataset_id}
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config))

    def loader(_config, _device):
        return handle.load(0.0, "test")

    profile = boundary_profile(run_dir, "cpu", split_loader=loader)
    n = int(test.eval_mask.sum())
    assert profile["consistency"]["ok"], profile["consistency"]
    assert profile["block"]["positions"] == n
    assert sum(profile["block"]["by_block_offset"]["count"]) == n
    assert len(profile["block"]["by_block_offset"]["index"]) == SMALL["out"]
    assert len(profile["block"]["by_boundary_distance"]["index"]) == SMALL["out"] // 2
    assert profile["segment"]["segment_length"] == 4
    assert sum(profile["segment"]["by_boundary_distance"]["count"]) == n
    json.dumps(profile, allow_nan=False)
    path = save_boundary_profile(run_dir, "cpu", split_loader=loader)
    assert path == run_dir / "analysis" / "boundary_profile.json"
    assert json.loads(path.read_text())["segment"]["segment_length"] == 4
