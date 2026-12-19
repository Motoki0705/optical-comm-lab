"""Comparison table: ΔQ against dsp_only, explicit listing of incomplete and missing runs."""

import json

import pytest

from optical_comm.evaluation.comparison import collect, export_csv
from optical_comm.evaluation.metrics import ber_report


def _metrics(method, split, power, errors, bits=1_000_000, dataset="ds-abc"):
    total = ber_report(errors, bits)
    return {
        "method": method, "dataset_id": dataset, "split": split, "power_dbm": power,
        "ber": {"total": total}, "q_db": total["q_db"],
        "q_is_lower_bound": total["q_is_lower_bound"],
        "ser": {"total": 0.0}, "evm_rms_percent": 10.0, "snr_db": {"total": 20.0},
        "gmi_bits_per_symbol": {"total": 3.9}, "mse_ratio": 0.8,
    }  # fmt: skip


def _run(root, track, run, method, power, errors, skip=(), summary=None):
    d = root / track / run
    (d / "metrics").mkdir(parents=True)
    files = {
        "config.yaml": "model: x\n",
        "provenance.json": json.dumps({"seed": 3}),
        "metrics/val.json": json.dumps(_metrics(method, "val", power, errors + 5)),
        "metrics/test.json": json.dumps(_metrics(method, "test", power, errors)),
        "complexity.json": json.dumps({"method": method, "rmps_theoretical": 10.0,
                                       "rmps_executed": 12.0, "flops_per_symbol": 30.0,
                                       "params": 7, "lookahead_positions": 2}),
    }  # fmt: skip
    for name, text in files.items():
        if name not in skip:
            (d / name).write_text(text)
    if summary is not None:
        (d / "train_summary.json").write_text(json.dumps(summary))


def test_delta_q_and_explicit_missing_runs(tmp_path):
    _run(tmp_path, "common_comparison", "dsp_only_p0", "dsp_only", 0.0, 2000)
    _run(tmp_path, "common_comparison", "mlp_p0", "mlp", 0.0, 1000,
         summary={"learned": True, "learned_margin": 0.2, "stop_reason": "early_stopping",
                  "best_epoch": 9})  # fmt: skip
    _run(tmp_path, "common_comparison", "cnn_p0", "cnn", 0.0, 0, skip=("complexity.json",))
    _run(tmp_path, "common_comparison", "mlp_p3", "mlp", 3.0, 500)
    (tmp_path / "qualification" / "sc_channel").mkdir(parents=True)  # not a run track
    table = collect(tmp_path, expected_runs=["common_comparison/mlp_p0", "ablation/missing_run"])
    rows = {r["run"]: r for r in table.to_dict("records")}
    assert len(table) == 5
    ref_q = rows["dsp_only_p0"]["test_q_db"]
    assert rows["mlp_p0"]["delta_q_db"] == pytest.approx(rows["mlp_p0"]["test_q_db"] - ref_q)
    assert rows["mlp_p0"]["delta_q_kind"] == "exact" and rows["dsp_only_p0"]["delta_q_db"] == 0
    assert rows["mlp_p0"]["learned"] is True and rows["mlp_p0"]["seed"] == 3
    assert (
        rows["cnn_p0"]["status"] == "incomplete" and rows["cnn_p0"]["missing"] == "complexity.json"
    )
    assert (
        rows["cnn_p0"]["delta_q_kind"] == "lower_bound" and rows["cnn_p0"]["test_q_is_lower_bound"]
    )
    assert rows["mlp_p3"]["delta_q_kind"] == "no_reference"
    assert rows["missing_run"]["status"] == "not_run"
    path = export_csv(table, tmp_path / "out" / "comparison.csv")
    assert path.read_text().splitlines()[0].startswith("track,run,status")


def test_inconsistent_references_raise(tmp_path):
    _run(tmp_path, "common_comparison", "dsp_a", "dsp_only", 0.0, 2000)
    _run(tmp_path, "paper_reproduction", "dsp_b", "dsp_only", 0.0, 2100)
    with pytest.raises(ValueError, match="inconsistent dsp_only"):
        collect(tmp_path)
