"""Declarations in optical_comm.reporting match the real experiment files and paper values."""

from __future__ import annotations

from pathlib import Path

from optical_comm.experiments.tracking import expected_runs, experiment_files
from optical_comm.reporting.ablation import ABLATION_PAIRS, ablation_pairs
from optical_comm.reporting.focus import FOCUS_RUNS, KNOWN_EXCEPTIONS
from optical_comm.reporting.paper_values import (
    COMPARISONS,
    KEY_COLUMNS,
    load_reported_values,
    not_measured_reason,
    paper_table,
)
from optical_comm.reporting.records import RunRecord, load_records
from optical_comm.reporting.tables import References, rmps_per_pol


def _entries() -> set[tuple[str, str]]:
    return {(s.track, s.name.split("__")[0]) for s in expected_runs(experiment_files())}


def test_every_comparison_answers_a_reported_value_and_every_value_is_listed():
    reported = load_reported_values()
    keys = {tuple(r[c] for c in KEY_COLUMNS) for r in reported.to_dict("records")}
    assert all(c.key in keys for c in COMPARISONS)
    table = paper_table([], reported)
    listed = {
        tuple(r)
        for r in table[["paper", "source", "condition", "paper_method", "metric"]].itertuples(
            index=False
        )
    }
    assert listed == keys
    unmatched = [
        r
        for r in reported.to_dict("records")
        if tuple(r[c] for c in KEY_COLUMNS) not in {c.key for c in COMPARISONS}
    ]
    assert all("no comparison defined" not in not_measured_reason(r) for r in unmatched)
    assert set(table["status"]) <= {"not run", "not measured"}


def test_comparison_runs_exist_in_the_paper_reproduction_files():
    entries = {e for t, e in _entries() if t == "paper_reproduction"}
    for comparison in COMPARISONS:
        assert comparison.measure.run in entries, comparison.measure.run
        assert comparison.measure.reference in (None, *entries), comparison.measure.reference


def test_ablation_pairs_and_focus_runs_match_the_experiment_files():
    entries = _entries()
    for pair in ABLATION_PAIRS:
        assert pair.run in entries, pair.run
        assert pair.partner is None or pair.partner in entries, pair.partner
    paired = {pair.run for pair in ABLATION_PAIRS} | {p.partner for p in ABLATION_PAIRS}
    assert {(t, e) for t, e in entries if t == "ablation"} <= paired
    assert {(t, e) for t, e, _ in FOCUS_RUNS} <= entries
    assert {("common_comparison", e) for e in KNOWN_EXCEPTIONS} <= entries


def _record(method: str, complexity: dict) -> RunRecord:
    record = RunRecord("common_comparison", "x__p+3.0dBm", Path("."), None, True)
    record.config = {"run": {"method": method}}
    record.complexity = complexity
    return record


def test_rmps_is_read_per_polarization_symbol():
    learned = _record("learned", {"rmps_theoretical": 1000.0})
    assert rmps_per_pol(learned) == (500.0, "rmps_theoretical / 2")
    dbp_old = _record("dbp", {"rmps_theoretical": 235520.0})
    assert rmps_per_pol(dbp_old)[0] == 235520.0
    dbp_new = _record("dbp", {"rmps_theoretical": 7.0, "rmps_theoretical_per_pol_symbol": 7.0})
    assert rmps_per_pol(dbp_new) == (7.0, "rmps_theoretical_per_pol_symbol")
    assert rmps_per_pol(_record("learned", {}))[0] is None


def test_derived_transformer_is_paired_at_each_power_without_expanding_other_pairs(tmp_path):
    records = load_records(tmp_path, experiment_files())
    refs = References(records)
    prefix = "ablation/transformer_swiglu_rope__"
    before = ablation_pairs([r for r in records if not r.key.startswith(prefix)], refs)
    after = ablation_pairs(records, refs)
    added = after["run"].str.startswith(prefix)
    assert after[~added].reset_index(drop=True).equals(before)
    assert list(after.loc[added, "power_dbm"]) == [0.0, 3.0, 6.0]
    for row in after[added].itertuples():
        assert row.partner == f"common_comparison/transformer__p{row.power_dbm:+.1f}dBm"
        assert row.partner_status == "not_run"
