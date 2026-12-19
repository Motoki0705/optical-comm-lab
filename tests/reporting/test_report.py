"""build_report on a synthetic outputs tree: rows for every status, bounds, determinism."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd
import pytest
from PIL import Image

from optical_comm.reporting import build_report
from optical_comm.reporting.figures import performer_scaling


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
    assert (paper[paper["paper"] == 6]["status"] == "not measured").all()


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
