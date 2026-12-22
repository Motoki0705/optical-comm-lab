"""build_report on a synthetic outputs tree: rows for every status, bounds, determinism."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from optical_comm.evaluation.metrics import ber_report
from optical_comm.reporting import build_report
from optical_comm.reporting.figures import performer_scaling
from optical_comm.reporting.paper_values import load_reported_values, paper_markdown, paper_table
from optical_comm.reporting.records import RunRecord, read_record
from optical_comm.reporting.tables import runs_table


@pytest.fixture(scope="module")
def report(tree):
    out = tree["tmp"] / "report"
    result = build_report(tree["root"], out, tree["files"])
    return result, out


def _csv(out: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(out / "tables" / f"{name}.csv")


def _row(table: pd.DataFrame, run: str) -> pd.Series:
    match = table[table["run"] == run]
    assert len(match) == 1, run
    return match.iloc[0]


def test_every_expected_run_has_a_row_with_its_status(report, tree):
    result, out = report
    runs = _csv(out, "runs")
    # 4 baselines x 3 + 6 learned x 3 + 3 ablation + 3 paper = 36 expected, + 1 stray directory
    assert result["n_expected"] == 36 and result["n_unexpected"] == 1
    assert len(runs) == 37
    status = dict(zip(runs["track"] + "/" + runs["run"], runs["status"], strict=True))
    assert status["common_comparison/dbp_1step_filtered__p+3.0dBm"] == "failed"
    assert status["common_comparison/dbp_1step_filtered__p+6.0dBm"] == "not_run"
    assert status["common_comparison/transformer__p+0.0dBm"] == "running"
    assert status["common_comparison/bilstm__p+3.0dBm"] == "not_run"
    assert status["common_comparison/old_method__p+3.0dBm"] == "incomplete"
    failed = _row(runs, "dbp_1step_filtered__p+3.0dBm")
    assert "synthetic failure" in failed["error"]
    not_run = _row(runs, "bilstm__p+3.0dBm")
    assert pd.isna(not_run["test_q_db"]) and not_run["model"] == "bilstm"
    stray = _row(runs, "old_method__p+3.0dBm")
    assert not stray["expected"] and "not declared" in stray["flags"]
    assert result["status_counts"]["common_comparison"]["not_run"] >= 1


def test_zero_errors_are_bounds_not_values(report):
    _, out = report
    runs = _csv(out, "runs")
    row = _row(runs, "transformer__p+3.0dBm")
    assert row["test_bit_errors"] == 0 and row["test_zero_errors"]
    assert row["test_q_is_lower_bound"] and row["delta_q_kind"] == "lower_bound"
    assert row["test_ber_ci_low"] == 0 and row["test_ber_ci_high"] > 0
    assert "zero test errors" in row["flags"] and "time limit" in row["flags"]
    dbp = _row(runs, "dbp_ideal__p+6.0dBm")
    assert dbp["delta_q_kind"] == "lower_bound"


def test_deltas_use_dsp_only_at_the_same_dataset_and_power(report):
    _, out = report
    runs = _csv(out, "runs")
    mlp, dsp = _row(runs, "mlp__p+3.0dBm"), _row(runs, "dsp_only__p+3.0dBm")
    assert mlp["reference_run"] == "common_comparison/dsp_only__p+3.0dBm"
    assert math.isclose(mlp["delta_q_db"], mlp["test_q_db"] - dsp["test_q_db"])
    assert math.isclose(mlp["delta_snr_db"], mlp["test_snr_db"] - dsp["test_snr_db"])
    assert math.isclose(mlp["gain_q_change_db"], 0.05)
    ablation = _row(runs, "mlp_seed1__p+3.0dBm")
    assert ablation["reference_run"] == "common_comparison/dsp_only__p+3.0dBm"
    paper = _row(runs, "p5_masked_transformer_t6__p+2.0dBm")
    assert paper["reference_run"] == "paper_reproduction/p5_dsp_only__p+2.0dBm"
    assert math.isclose(mlp["delta_q_raw_db"], mlp["test_q_db_raw"] - dsp["test_q_db_raw"])
    assert math.isclose(mlp["val_delta_q_db"], mlp["val_q_db"] - dsp["val_q_db"])
    assert math.isclose(mlp["val_delta_q_raw_db"], mlp["val_q_db_raw"] - dsp["val_q_db_raw"])
    assert mlp["delta_q_kind_raw"] == "exact" and not mlp["delta_q_sign_differs"]
    not_learned = _row(runs, "mlp__p+6.0dBm")
    assert not not_learned["mse_below_zero_comp"]
    assert "validation MSE not below zero compensation" in not_learned["flags"]
    assert "learned" not in runs.columns and "learned_margin" not in runs.columns
    dbp = _row(runs, "dbp_ideal__p+0.0dBm")
    assert dbp["rmps_theoretical_per_pol_symbol"] == 235520.0  # DBP is already per pol symbol
    assert _row(runs, "mlp__p+3.0dBm")["rmps_theoretical_per_pol_symbol"] == 136156.0


def test_raw_delta_q_and_sign_change_are_reported(report):
    """mlp +6 dBm: corrected Delta Q < 0 < raw Delta Q; every table says so."""
    result, out = report
    runs = _csv(out, "runs")
    flip, dsp = _row(runs, "mlp__p+6.0dBm"), _row(runs, "dsp_only__p+6.0dBm")
    assert flip["delta_q_db"] < 0 < flip["delta_q_raw_db"] and flip["delta_q_sign_differs"]
    assert math.isclose(flip["delta_q_raw_db"], flip["delta_q_db"] + 0.15)
    assert math.isclose(flip["val_delta_q_db"], flip["delta_q_db"] + 0.30)
    assert math.isclose(flip["val_delta_q_raw_db"], flip["val_q_db_raw"] - dsp["val_q_db_raw"])
    assert "sign of delta Q differs" in flip["flags"]
    assert runs["delta_q_sign_differs"].eq(True).sum() == 1
    assert result["sign_differs"] == [
        f"common_comparison/mlp__p+6.0dBm: delta Q {flip['delta_q_db']:+.3f} dB gain-corrected "
        f"vs {flip['delta_q_raw_db']:+.3f} dB raw"
    ]
    assert flip["delta_q_claim"] == "below 0.1 dB" and flip["delta_q_claim_raw"] == "gain"
    assert flip["delta_q_claim_differs"] and "claim depends on the gain" in flip["flags"]
    assert runs["delta_q_claim_differs"].eq(True).sum() == 1
    assert result["claim_differs"] == [
        f"common_comparison/mlp__p+6.0dBm: below 0.1 dB ({flip['delta_q_db']:+.3f} dB) "
        f"gain-corrected vs gain ({flip['delta_q_raw_db']:+.3f} dB) raw"
    ]
    bound = _row(runs, "dbp_ideal__p+3.0dBm")
    assert bound["delta_q_claim"] == bound["delta_q_claim_raw"] == "gain"
    readme = (out / "README.md").read_text()
    assert "Gain correction and the Delta Q conclusion" in readme
    assert "common_comparison/mlp__p+6.0dBm" in readme
    table = _csv(out, "common_comparison")
    mlp = table[table["entry"] == "mlp"].iloc[0]
    assert mlp["delta_q_sign_differs@p+6.0dBm"] and not mlp["delta_q_sign_differs@p+3.0dBm"]
    assert math.isclose(mlp["delta_q_raw_db@p+6.0dBm"], flip["delta_q_raw_db"])
    assert math.isclose(mlp["val_delta_q_db@p+6.0dBm"], flip["val_delta_q_db"])
    assert float(mlp["mse_not_below_zero_comp_at"]) == 6.0  # CSV "+6.0"
    md = (out / "tables" / "common_comparison.md").read_text()
    assert f"({flip['delta_q_db']:+.2f} / {flip['delta_q_raw_db']:+.2f}) !" in md
    points = _csv(out, "common_scatter_points")
    point = points[(points["entry"] == "mlp") & (points["power_dbm"] == 6.0)].iloc[0]
    assert point["delta_q_sign_differs"] and point["plotted"] and point["plotted_raw"]
    assert math.isclose(point["y_delta_q_raw_db"], point["q_db_raw"] - point["q_dsp_raw_db"])
    assert math.isclose(point["y_delta_q_db"], flip["delta_q_db"])
    assert points["delta_q_sign_differs"].eq(True).sum() == 1
    scatter_md = (out / "tables" / "common_scatter_points.md").read_text()
    assert "Sign of Delta Q differs between gain-corrected and raw" in scatter_md
    assert "MLP +6 dBm" in scatter_md
    assert "MLP +6 dBm (below 0.1 dB / gain)" in scatter_md
    focus = _csv(out, "performer_preformer_focus")
    assert {"delta_q_raw_db", "delta_q_claim_differs", "val_delta_q_db"} <= set(focus.columns)
    assert (out / "figures" / "common_scatter_rmps_dq_raw.png").stat().st_size > 10_000
    docs = (out / "tables" / "columns.md").read_text()
    assert "MSE below zero compensation" in docs and "NOT a compensation claim" in docs


def test_tables_are_deterministic(tree):
    a = build_report(tree["root"], tree["tmp"] / "a", tree["files"])
    b = build_report(tree["root"], tree["tmp"] / "b", tree["files"])
    assert a["tables"].keys() == b["tables"].keys()
    for path in sorted((tree["tmp"] / "a" / "tables").iterdir()):
        assert path.read_bytes() == (tree["tmp"] / "b" / "tables" / path.name).read_bytes(), path


def test_figures_are_written_at_150_dpi(report):
    result, out = report
    expected = {
        "q_snr_vs_power__sc_dp16qam_32gbd_20x80km",
        "q_snr_vs_power__hamgini_16qam_32gbd_40x80km_pre50",
        "common_scatter_rmps_dq",
        "common_scatter_rmps_dq_raw",
        "training_curves__common_comparison__p+3.0dBm",
        "constellations__common_comparison__p+6.0dBm",
        "performer_preformer_focus__p+3.0dBm",
        "boundary_profiles",
        "ablation__performer",
        "ablation__seed",
    }
    assert expected <= set(result["figures"]), result["skipped"]
    for name in expected:
        path = Path(result["figures"][name])
        assert path.parent == out / "figures" and path.stat().st_size > 10_000
        dpi = Image.open(path).info["dpi"]
        assert round(dpi[0]) == 150
    assert "performer_scaling" in result["skipped"]
    assert "optical_comm.models.performer.analysis" in result["skipped"]["performer_scaling"]
    summary = json.loads((out / "report.json").read_text())
    assert summary["figures"] == result["figures"]
    assert "build_report" in (out / "README.md").read_text()


def test_common_summary_marks_bounds_and_missing(report):
    _, out = report
    md = (out / "tables" / "common_comparison.md").read_text()
    table = _csv(out, "common_comparison")
    dbp = table[table["entry"] == "dbp_ideal"].iloc[0]
    assert dbp["q_lower_bound@p+3.0dBm"] and dbp["delta_q_kind@p+3.0dBm"] == "lower_bound"
    assert "failed" in md and "not run" in md and "running" in md and ">=" in md
    assert set(table["entry"]) >= {"dsp_only", "linear", "dbp_ideal", "mlp", "bilstm"}


def test_scatter_has_one_row_per_method_and_power(report):
    result, out = report
    points = _csv(out, "common_scatter_points")
    entries = {
        "linear",
        "dbp_ideal",
        "dbp_1step_filtered",
        "mlp",
        "bilstm",
        "transformer",
        "performer",
        "preformer",
        "ltne_sc_derived",
    }
    assert set(points["entry"]) == entries and len(points) == 3 * len(entries)
    assert not points["run"].str.startswith("paper_reproduction").any()
    assert set(points["marker"]) == {"o", "s", "D"}
    drawn = points[points["plotted"]]
    assert drawn["status"].eq("complete").all()
    old = drawn[drawn["entry"] == "dbp_ideal"].iloc[0]
    assert (
        old["x_rmps_per_pol_symbol"] == 235520.0 and "already per polarization" in old["x_source"]
    )
    mlp = drawn[drawn["entry"] == "mlp"]
    assert (mlp["x_rmps_per_pol_symbol"] == 136156.0).all()
    assert mlp["x_plotted"].nunique() == 3  # powers of one method are offset, not stacked
    bound = drawn[drawn["delta_q_kind"] == "lower_bound"]
    assert set(bound["entry"]) == {"dbp_ideal", "transformer"} and bound["q_is_lower_bound"].all()
    missing = points[~points["plotted"]]
    assert {"failed", "not_run", "running"} <= set(missing["status"])
    for row in drawn.itertuples():
        assert math.isclose(row.y_delta_q_db, row.q_db - row.q_dsp_db)
    assert "README.md" in (out / "tables" / "common_scatter_points.md").read_text()
    assert "LTNE-derived (SC, not original LTNE)" in set(points["label"])


def test_training_conditions_flag_protocol_deviations(report):
    result, out = report
    table = _csv(out, "common_training_conditions")
    check = dict(zip(table["run"], table["protocol_check"], strict=True))
    assert check["common_comparison/mlp__p+3.0dBm"] == "ok"
    assert check["common_comparison/bilstm__p+3.0dBm"] == "declared exception only"
    # context +-14 and the polarization swap are both declared in the protocol exceptions
    assert check["common_comparison/ltne_sc_derived__p+3.0dBm"] == "declared exception only"
    assert not any("ltne_sc_derived" in w and "UNDECLARED" in w for w in result["warnings"])
    mlp = _row(table, "common_comparison/mlp__p+3.0dBm")
    assert mlp["epochs_completed"] == 3 and mlp["optimizer_steps"] == 372
    assert mlp["same_dataset_as_dsp"] and mlp["same_test_bits_as_dsp"]


def test_focus_table_states_the_hypothesis_per_run(report):
    _, out = report
    focus = _csv(out, "performer_preformer_focus")
    performer = _row(focus, "common_comparison/performer__p+3.0dBm")
    assert performer["hyp_rmps_about_1e5"] == "yes"
    assert performer["hyp_delta_q_ge_2db"] == ("yes" if performer["delta_q_db"] >= 2 else "no")
    raw_yes = performer["delta_q_raw_db"] >= 2
    assert performer["hyp_delta_q_ge_2db_raw"] == ("yes" if raw_yes else "no")
    assert "mse_below_zero_comp" in focus.columns and "learned" not in focus.columns
    preformer = _row(focus, "common_comparison/preformer__p+3.0dBm")
    assert preformer["hypothesis"] == "no" and preformer["boundary_profile"].endswith(".json")
    assert math.isclose(preformer["block_edge_mse_ratio"], 1.5)
    assert math.isclose(preformer["segment_boundary_mse_ratio"], 1.2)
    missing = _row(focus, "common_comparison/performer__p+0.0dBm")
    assert missing["status"] == "not_run" and missing["hypothesis"] == "not measured"
    assert missing["boundary_profile"] == "not measured"
    transformer = _row(focus, "common_comparison/transformer__p+3.0dBm")
    assert transformer["delta_q_kind"] == "lower_bound"
    roles = set(focus["role"])
    assert roles == {"focus", "focus variant", "exact-attention partner", "reference"}


def test_ablation_pairs_compare_against_the_partner(report):
    _, out = report
    pairs = _csv(out, "ablation")
    row = pairs[
        (pairs["run"] == "ablation/performer_l128__p+3.0dBm")
        & (pairs["partner"] == "common_comparison/performer__p+3.0dBm")
    ].iloc[0]
    assert math.isclose(row["delta_q_vs_partner_db"], row["run_q_db"] - row["partner_q_db"])
    assert math.isclose(row["delta_q_vs_partner_raw_db"], row["delta_q_vs_partner_db"])
    assert math.isclose(row["val_delta_q_vs_partner_db"], row["delta_q_vs_partner_db"])
    assert math.isclose(
        row["run_delta_q_vs_dsp_raw_db"] - row["partner_delta_q_vs_dsp_raw_db"],
        row["delta_q_vs_partner_raw_db"],
    )
    assert row["run_mse_below_zero_comp"] and not row["delta_q_sign_differs"]
    assert row["delta_params"] == -1000 and "left: 64 -> 32" in row["changed"]
    partner_missing = pairs[pairs["run"] == "ablation/transformer_l128__p+3.0dBm"].iloc[0]
    assert partner_missing["run_status"] == "not_run"
    seeds = _csv(out, "seed_spread")
    mlp = seeds[seeds["model"] == "mlp"].iloc[0]
    assert mlp["seeds"] == "0,1" and mlp["n_complete"] == 2 and mlp["q_db_range"] > 0
    assert len(str(mlp["delta_q_raw_db_values"]).split(",")) == 2


def test_paper_values_stay_in_their_own_columns(report):
    _, out = report
    paper = _csv(out, "paper_reproduction")
    reported = pd.read_csv(Path(__file__).parents[2] / "docs" / "papers" / "reported_values.csv")
    assert len(paper) >= len(reported)
    masked = paper[(paper["paper"] == 5) & (paper["paper_method"] == "b=128 masked")]
    q = masked[masked["metric"] == "Q"].iloc[0]
    assert q["status"] == "measured" and str(q["paper_value"]) == "8.68"
    runs = _csv(out, "runs")
    measured = _row(runs, "p5_masked_transformer_t6__p+2.0dBm")["test_q_db"]
    assert math.isclose(q["measured_value"], measured)
    raw = _row(runs, "p5_masked_transformer_t6__p+2.0dBm")["test_q_db_raw"]
    assert math.isclose(q["measured_value_raw"], raw) and q["measured_kind_raw"] == "exact"
    assert q["changes_from_paper"] == "3 encoder layers"
    rmps = masked[masked["metric"] == "RMPS"].iloc[0]
    assert rmps["measured_value"] == 305300.0
    nomask = paper[(paper["paper"] == 5) & (paper["paper_method"] == "b=128 unmasked")]
    assert set(nomask["status"]) == {"not run"} and nomask["measured_value"].isna().all()
    p6 = paper[paper["paper"] == 6]
    assert set(p6.status) == {"not run"} and p6.measured_value.isna().all()


def _ofdm(name, errors=0, params=60):
    return RunRecord(
        "paper_reproduction",
        f"p6_{name}__p-2.0dBm",
        Path("."),
        None,
        True,
        status="complete",
        test={
            "dataset_id": "ofdm-test",
            "power_dbm": -2.0,
            "split": "test",
            "confidence": 0.95,
            "ber": {"total": ber_report(errors, 10_000)},
        },
        train_summary={"learned": True},
        complexity={
            "params": params,
            "benchmark": {
                "device_name": "test",
                "precision": "fp32",
                "protocol": "inference",
                "batch_positions": 4096,
                "throughput_symbols_per_s": 2000,
            },
        },
    )


def _paper6(*records):
    table = paper_table(records, load_reported_values())
    return table[table.paper == 6]


def _saved_transformer(tmp_path, monkeypatch, positions, *, manifest=True, total=525_280):
    """A finished run with a successful reload and a nonzero observed test BER."""
    monkeypatch.setattr("optical_comm.reporting.records.repo_root", lambda: tmp_path)
    run = _ofdm("transformer_ofdm", errors=200, params=100)
    folder = tmp_path / "outputs" / run.track / run.name
    (folder / "metrics").mkdir(parents=True)
    files = {
        "run_status.json": {"status": "complete"},
        "provenance.json": {},
        "config.yaml": {"run": {"method": "learned", "power_dbm": -2.0}},
        "train_summary.json": {"learned": True, "reload_check": {"ok": True}},
        "metrics/val.json": {"q_db": 10.0},
        "metrics/test.json": {**run.test, "q_db": 9.0},
        "complexity.json": run.complexity,
    }
    for filename, data in files.items():
        (folder / filename).write_text(json.dumps(data))
    log = [
        {"epoch": i, "steps_in_epoch": 1 if n < 4116 else 128, "train_positions": n}
        for i, n in enumerate(positions, start=1)
    ]
    (folder / "train_log.jsonl").write_text("".join(json.dumps(e) + "\n" for e in log))
    if manifest:
        path = tmp_path / "datasets" / "ofdm-test" / "manifest.json"
        path.parent.mkdir(parents=True)
        train = {"eval_positions": total} if total is not None else {}
        path.write_text(json.dumps({"files": {"p-2.0dBm/train.h5": train}}))
    return read_record(run.track, run.name, folder, None, expected=True)


@pytest.mark.parametrize("positions", [[1372, 1764], [525_280, 499_015, 525_280]])
def test_invalid_training_excludes_even_a_complete_reloaded_reference(
    tmp_path, monkeypatch, positions
):
    ref = _saved_transformer(tmp_path, monkeypatch, positions)
    dsp = _ofdm("dsp_only", errors=1)
    dsp.config = {"run": {"method": "dsp_only", "power_dbm": -2.0}}
    dsp.test["q_db"] = 11.0
    row = _row(runs_table([ref, dsp]), ref.name)
    assert row.status == "invalid" and "525,280" in row["flags"] and "95%" in row["flags"]
    for col in ("test_ber", "test_q_db", "val_q_db", "delta_q_db", "params"):
        assert row[col] is None
    p6 = _paper6(_ofdm("ltne_fang"), ref, _ofdm("performer_ofdm", errors=3))
    excluded = p6[p6.reference_runs == ref.key]
    assert len(excluded) == 4 and set(excluded.status) == {"invalid"}
    assert excluded.measured_value.isna().all() and excluded.measured_kind.isna().all()
    for reason in paper_markdown(excluded)["basis / reason"]:
        assert "training covered" in reason and "95%" in reason and "525,280" in reason
    assert len(p6[p6.status == "measured"]) == 2


def test_training_coverage_accepts_the_exact_threshold(tmp_path, monkeypatch):
    ref = _saved_transformer(tmp_path, monkeypatch, [499_016, 525_280])
    row = runs_table([ref]).iloc[0]
    assert ref.complete and row.test_ber == 0.02
    assert "not verifiable" not in row["flags"]
    p6 = _paper6(_ofdm("ltne_fang"), ref)
    assert set(p6[p6.reference_runs == ref.key].status) == {"measured"}


@pytest.mark.parametrize("missing", [{"manifest": False}, {"total": None}])
def test_missing_coverage_basis_warns_without_excluding(tmp_path, monkeypatch, missing):
    ref = _saved_transformer(tmp_path, monkeypatch, [1372], **missing)
    row = runs_table([ref]).iloc[0]
    assert ref.complete and row.test_ber == 0.02
    assert "training coverage not verifiable" in row["flags"]
    p6 = _paper6(_ofdm("ltne_fang"), ref)
    assert set(p6[p6.reference_runs == ref.key].status) == {"measured"}


def test_invalid_training_is_excluded_across_common_and_ablation_tables(
    tree, tmp_path, monkeypatch
):
    monkeypatch.setattr("optical_comm.reporting.records.repo_root", lambda: tmp_path)
    name = "common_comparison/preformer__p+3.0dBm"
    test = json.loads((tree["root"] / name / "metrics/test.json").read_text())
    path = tmp_path / "datasets" / test["dataset_id"] / "manifest.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"files": {"p+3.0dBm/train.h5": {"eval_positions": 600_000}}}))
    out = tmp_path / "report"
    build_report(tree["root"], out, tree["files"])
    common = _csv(out, "common_comparison").set_index("entry").loc["mlp"]
    assert common["status@p+3.0dBm"] == "invalid" and pd.isna(common["delta_q_db@p+3.0dBm"])
    assert "95%" in common["reason@p+3.0dBm"] and common["status@p+6.0dBm"] == "complete"
    point = _row(_csv(out, "common_scatter_points"), name)
    assert not point.plotted and pd.isna(point.x_rmps_per_pol_symbol) and "95%" in point["flags"]
    condition = _row(_csv(out, "common_training_conditions"), name)
    assert "95%" in condition.protocol_check and pd.isna(condition.test_bits)
    focus = _row(_csv(out, "performer_preformer_focus"), name)
    assert "95%" in focus["flags"] and focus.hypothesis == "not measured"
    assert pd.isna(focus.block_edge_mse_ratio)
    pairs = _csv(out, "ablation")
    excluded = pairs[pairs.run == "ablation/performer_l128__p+3.0dBm"]
    assert not excluded.empty and excluded.reason.str.contains("95%").all()
    assert excluded.delta_q_vs_partner_db.isna().all() and excluded.rmps_ratio.isna().all()
    seed = _csv(out, "seed_spread").set_index("model").loc["mlp"]
    assert "95%" in seed.reason and seed.n_complete == 0 and pd.isna(seed.q_db_mean)


@pytest.mark.parametrize(
    ("key", "value"),
    [("dataset_id", "other"), ("power_dbm", 2.0), ("split", "val"), ("bits", 9999)],
)
def test_ofdm_comparisons_require_the_same_saved_test(key, value):
    ref = _ofdm("transformer_ofdm", errors=10)
    data = ref.test["ber"]["total"] if key == "bits" else ref.test
    data[key] = value
    p6 = _paper6(_ofdm("ltne_fang"), ref)
    rejected = p6[p6.reference_runs == ref.key]
    assert len(rejected) == 4 and set(rejected.status) == {"not measured"}
    assert rejected.measured_value.isna().all()
    assert all(key in reason for reason in rejected.reason)


def test_paper_markdown_preserves_run_flags():
    ltne = _ofdm("ltne_fang")
    table = paper_table([ltne], load_reported_values(), {ltne.key: "time limit reached"})
    ber = table[(table.paper == 6) & (table.metric == "BER")]
    assert paper_markdown(ber)["flags"].iloc[0] == ber.measured_flags.iloc[0]
    assert "time limit reached" in ber.measured_flags.iloc[0]


def test_ofdm_zero_errors_give_a_ber_upper_bound_but_no_reduction():
    ltne = _ofdm("ltne_fang")
    ltne.test["ber"]["total"]["ber_ci_high"] = 0.0003  # Use the stored value even if rounded.
    transformer = _ofdm("transformer_ofdm")
    performer = _ofdm("performer_ofdm")
    p6 = _paper6(ltne, transformer, performer, _ofdm("dsp_only", errors=1))
    ber = p6[p6.metric == "BER"].iloc[0]
    assert ber.status == "measured" and ber.measured_kind == "upper_bound"
    assert ber.measured_value == 0.0003 and "one-sided 95%" in ber.measured_basis
    assert "-2 dBm" in ber.measured_basis and "4 dBm" in ber.measured_basis
    assert (
        "DSP-only had 1 test error" in ber.measured_basis and "cannot resolve" in ber.measured_basis
    )
    reductions = p6[p6.metric == "BER reduction"].set_index("paper_method", drop=False)
    assert reductions.measured_value.isna().all()
    assert set(reductions.status) == {"not measured"}
    assert set(reductions.measured_kind) == {"undetermined"}
    for label, ref in (("standard Transformer", transformer), ("Performer", performer)):
        row = reductions.loc[f"LTNE vs {label}"]
        assert row.reference_runs == ref.key
        assert ref.base_name in row.reason and "LTNE" in row.reason
        assert "both had 0 errors" in row.reason and "10,000 test bits at -2 dBm" in row.reason
    assert list(paper_markdown(reductions)["basis / reason"]) == list(reductions.reason)


def test_ofdm_ratios_use_the_declared_power_and_allow_whole_symbol_batches():
    ltne = _ofdm("ltne_fang")
    ltne.complexity.update(input_length=29, rmps_theoretical_per_pol_symbol=12_345)
    transformer = _ofdm("transformer_ofdm", params=100)
    transformer.complexity.update(context={"out": 196}, rmps_theoretical_per_pol_symbol=678)
    transformer.complexity["benchmark"].update(batch_positions=4116, throughput_symbols_per_s=8000)
    other = _ofdm("ltne_fang", errors=7, params=20)
    other.name = "p6_ltne_fang__p+2.0dBm"
    p6 = _paper6(other, ltne, transformer)
    assert len(p6) == 6 and set(p6.measured_runs) == {ltne.key}
    assert set(p6.measured_powers_dbm) == {"-2"}
    params = p6[p6.metric == "parameter reduction"].iloc[0]
    assert params.reference_runs == transformer.key and params.measured_kind == "exact"
    assert params.measured_value == pytest.approx(40)
    assert "assumed" in params.measured_basis and "transformer_ofdm" in params.measured_basis
    speed = p6[p6.metric == "inference speed-up"]
    assert set(speed.paper_value) == {"10", "2.5"}
    assert set(speed.status) == {"measured"} and set(speed.reference_runs) == {transformer.key}
    assert set(speed.measured_kind) == {"exact"} and set(speed.measured_value) == {0.25}
    for basis in speed.measured_basis:
        assert "29-position" in basis and "2 network passes" in basis and "196" in basis
        assert "RMPS per polarization symbol" in basis and "12,345" in basis and "678" in basis
        assert "complexity.json" in basis and "right after training" in basis
        assert "4096" in basis and "4116" in basis and "21 OFDM symbols" in basis
        assert "benchmark_idle" not in basis


def test_idle_benchmarks_are_a_cross_check_only(tmp_path):
    ltne = _ofdm("ltne_fang")
    ref = _ofdm("transformer_ofdm")
    ref.complexity["benchmark"]["throughput_symbols_per_s"] = 8000
    for record, rate in ((ltne, 100), (ref, 500)):
        record.run_dir = tmp_path / record.name
        path = record.run_dir / "analysis" / "benchmark_idle.json"
        path.parent.mkdir(parents=True)
        benchmark = {**record.complexity["benchmark"], "throughput_symbols_per_s": rate}
        path.write_text(json.dumps({"run": record.name, "measured": True, "benchmark": benchmark}))
    table = _paper6(ltne, ref)
    speed = table[table.metric == "inference speed-up"]
    assert set(speed.measured_value) == {0.25}
    assert all("benchmark_idle.json" in s and "0.2x" in s for s in speed.measured_basis)


@pytest.mark.parametrize(
    ("override", "reason"),
    [
        ({"error": "batch size incompatible"}, "batch size incompatible"),
        ({"throughput_symbols_per_s": 0}, "throughput"),
        ({"device_name": "different"}, "device_name"),
        ({"precision": "fp16"}, "precision"),
        ({"protocol": "different"}, "protocol"),
    ],
)
def test_ofdm_failed_or_incomparable_benchmark_leaves_both_speedups_unmeasured(override, reason):
    transformer = _ofdm("transformer_ofdm")
    transformer.complexity["benchmark"].update(override)
    p6 = _paper6(_ofdm("ltne_fang"), transformer)
    speed = p6[p6.metric == "inference speed-up"]
    assert len(speed) == 2 and set(speed.status) == {"not measured"}
    assert speed.measured_value.isna().all() and all(reason in text for text in speed.reason)


def test_ofdm_ber_reduction_with_a_positive_reference_keeps_the_bound_direction():
    ltne = _ofdm("ltne_fang")
    transformer = _ofdm("transformer_ofdm", errors=30)
    ltne.test["ber"]["total"]["ber_ci_high"] = 0.0003
    p6 = _paper6(ltne, transformer)
    row = p6[p6.reference_runs == transformer.key]
    reduction = row[row.metric == "BER reduction"].iloc[0]
    assert reduction.measured_kind == "lower_bound"
    assert reduction.measured_value == pytest.approx(90)
    del ltne.test["ber"]["total"]["ber_ci_high"]
    p6 = _paper6(ltne, transformer)
    assert p6[p6.metric.str.startswith("BER")].measured_value.isna().all()


def test_ofdm_nonzero_ber_and_missing_or_unusable_references():
    transformer = _ofdm("transformer_ofdm", errors=3)
    del transformer.complexity["params"]
    p6 = _paper6(_ofdm("ltne_fang", errors=6), transformer, _ofdm("performer_ofdm"))
    ber = p6[p6.metric == "BER"].iloc[0]
    assert ber.measured_kind == "exact" and ber.measured_value == 0.0006
    reductions = p6[p6.metric == "BER reduction"].set_index("paper_method")
    standard = reductions.loc["LTNE vs standard Transformer"]
    assert standard.measured_kind == "exact" and standard.measured_value == -100
    performer = reductions.loc["LTNE vs Performer"]
    assert performer.measured_value is None and performer.measured_kind == "undetermined"
    assert "both" not in performer.reason and "0 test errors" in performer.reason
    params = p6[p6.metric == "parameter reduction"].iloc[0]
    assert params.status == "not measured" and "params" in params.reason


def test_performer_scaling_figure_from_saved_rows(tmp_path):
    rows = [
        {
            "input_length": n,
            "attention": kind,
            "n_features": 64 if kind == "favor" else None,
            "windows_per_batch": 8,
            "peak_memory_bytes": n * (n if kind == "exact" else 64) * 100,
            "latency_median_s": n * 1e-6,
            "benchmark": {"device_name": "GPU", "precision": "fp32"},
        }
        for n in (128, 256, 512)
        for kind in ("exact", "favor")
    ]
    path = performer_scaling(rows, tmp_path / "scaling.png")
    assert path.stat().st_size > 10_000


def test_undeclared_deviation_is_flagged(tree, monkeypatch):
    """A swap that the protocol does not declare for the run is reported as UNDECLARED."""
    from optical_comm.reporting import focus
    from optical_comm.reporting.records import load_records
    from optical_comm.reporting.tables import References

    records = load_records(tree["root"], tree["files"])
    exceptions = dict(focus.KNOWN_EXCEPTIONS)
    exceptions["ltne_sc_derived"] = ("context only", frozenset({"context"}))
    monkeypatch.setattr(focus, "KNOWN_EXCEPTIONS", exceptions)
    table = focus.training_conditions(records, References(records))
    check = dict(zip(table["run"], table["protocol_check"], strict=True))
    ltne = check["common_comparison/ltne_sc_derived__p+3.0dBm"]
    assert ltne.startswith("UNDECLARED") and "polarization swap" in ltne
