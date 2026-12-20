"""Declarations in optical_comm.reporting match the real experiment files and paper values."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from torch import nn

from optical_comm.experiments.tracking import expected_runs, experiment_files
from optical_comm.models.registry import build_model
from optical_comm.reporting.ablation import ABLATION_PAIRS, ablation_pairs
from optical_comm.reporting.focus import FOCUS_RUNS, KNOWN_EXCEPTIONS, training_conditions
from optical_comm.reporting.paper_values import (
    COMPARISONS,
    KEY_COLUMNS,
    load_reported_values,
    not_measured_reason,
    paper_table,
)
from optical_comm.reporting.records import RunRecord, load_records
from optical_comm.reporting.tables import References, rmps_per_pol
from optical_comm.training.config import load_training_config

REG400_0 = "ablation/transformer_swiglu_rope_reg400__p+0.0dBm"
RETRY = "ablation/transformer_swiglu_rope_reg400_retry__p+0.0dBm"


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
    prefix = "ablation/transformer_swiglu_rope"
    reg400 = f"{prefix}_reg400__"
    before = ablation_pairs([r for r in records if not r.key.startswith(prefix)], refs)
    after = ablation_pairs(records, refs)
    added = after["run"].str.startswith(prefix)
    assert after[~added].reset_index(drop=True).equals(before)
    pairs = after[added]
    assert len(pairs) == 12
    assert set(pairs.partner_status) == {"not_run"}
    assert pairs.delta_q_vs_partner_db.isna().all()
    for power in (0, 3, 6):
        tag = f"p{power:+.1f}dBm"
        base = f"{prefix}__{tag}"
        common = f"common_comparison/transformer__{tag}"
        group = pairs[pairs.power_dbm == power]
        expected = {
            (base, common),
            (reg400 + tag, base),
            (reg400 + tag, common),
        }
        if power == 0:
            expected.update((RETRY, partner) for partner in (base, common, REG400_0))
        assert set(zip(group.run, group.partner, strict=True)) == expected


def test_swiglu_rope_training_and_protocol(tmp_path):
    records = load_records(tmp_path, experiment_files())
    keys = {f"ablation/transformer_swiglu_rope__p{p:+.1f}dBm" for p in (0, 3, 6)}
    derived = [r for r in records if r.key.startswith("ablation/transformer_swiglu_rope__")]
    assert {r.key for r in derived} == keys
    expected = replace(load_training_config(), micro_batch_positions=1024, max_wall_time_s=None)
    for record in derived:
        spec = record.spec
        assert spec is not None and spec.seed == 0 and spec.lr_selection
        assert load_training_config(spec.training, spec.training_overrides) == expected

    table = training_conditions(records, References(records))
    declared = table.declared_exception.str.contains(
        "no wall-time cap (user request 2026-12-20)", regex=False, na=False
    )
    assert set(table.loc[declared, "run"]) == keys
    assert set(table.loc[declared, "protocol_check"]) == {"declared exception only"}
    assert table.loc[declared, "max_wall_time_s"].isna().all()
    regularized = {f"ablation/transformer_swiglu_rope_reg400__p{p:+.1f}dBm" for p in (0, 3, 6)}
    assert set(table.loc[table.run.str.startswith("ablation/"), "run"]) == keys | regularized | {
        RETRY
    }
    declared = table.declared_exception.str.contains(
        "user request 2026-12-21", regex=False, na=False
    )
    assert set(table.loc[declared, "run"]) == regularized
    assert set(table.loc[declared, "protocol_check"]) == {"declared exception only"}

    derived[0].config["training_config"] = {"max_wall_time_s": 1800, "patience": 16}
    check = training_conditions(derived[:1], References([])).protocol_check.iloc[0]
    assert check.startswith("UNDECLARED") and "max_wall_time_s" in check and "patience" in check


def test_reg400_resolves_common_defaults_and_all_dropout_modules(tmp_path):
    records = load_records(tmp_path, experiment_files())
    runs = [r for r in records if r.key.startswith("ablation/transformer_swiglu_rope_reg400__")]
    assert sorted(r.power_dbm for r in runs) == [0, 3, 6]
    expected = replace(
        load_training_config(),
        optimizer="adamw",
        weight_decay=0.1,
        max_epochs=400,
        max_wall_time_s=None,
        micro_batch_positions=1024,
    )
    for run in runs:
        spec = run.spec
        assert spec is not None and spec.seed == 0 and spec.lr_selection
        assert spec.dataset == "sc_dp16qam_32gbd_20x80km" and spec.training == "default"
        assert spec.model_config == "transformer_swiglu_rope"
        assert spec.model_overrides == {"dropout": 0.1}
        cfg = load_training_config(spec.training, spec.training_overrides)
        assert cfg == expected and cfg.schedule_epochs == 400
        model = build_model(run.model, run.model_config)
        drops = [m.p for m in model.modules() if isinstance(m, nn.Dropout)]
        assert drops == [0.1] * (1 + 6 * 4)  # input, then attention, SwiGLU and two residuals


def test_reg400_exception_rejects_other_settings(tmp_path):
    records = load_records(tmp_path, experiment_files())
    run = next(r for r in records if r.key == "ablation/transformer_swiglu_rope_reg400__p+3.0dBm")
    spec = run.spec
    assert spec is not None
    cfg = load_training_config(spec.training, spec.training_overrides)
    run.config["training_config"] = cfg.to_dict()
    run.config["model_config"] = run.model_config
    run.lr_selection = {
        "schedule_epochs": 400,
        "trial_epochs": 5,
        "candidates": [{"lr": x} for x in cfg.lr_candidates],
        "selected_lr": cfg.lr,
    }
    other = replace(run, name="transformer_swiglu_rope_reg400__p+1.0dBm")
    table = training_conditions([run, other], References([]))
    assert list(table.run) == [run.key]
    assert list(table.protocol_check) == ["declared exception only"]

    run.config["training_config"] = {
        "optimizer": "adam",
        "weight_decay": 0.0,
        "max_epochs": 100,
        "max_wall_time_s": 1800,
        "micro_batch_positions": 512,
        "patience": 16,
    }
    run.config["model_config"] = {**run.model_config, "dropout": 0.0}
    run.lr_selection = {"schedule_epochs": 100, "trial_epochs": 3}
    check = training_conditions([run], References([])).protocol_check.iloc[0]
    assert check.startswith("UNDECLARED")
    assert all(key in check for key in run.config["training_config"])
    assert "dropout" in check and "400-epoch schedule" in check and "5 epochs" in check


def test_reg400_retry_only_changes_lr_policy_at_zero_dbm(tmp_path):
    records = load_records(tmp_path, experiment_files())
    source = next(r for r in records if r.key == REG400_0)
    retries = [r for r in records if r.base_name == "transformer_swiglu_rope_reg400_retry"]
    assert [r.key for r in retries] == [RETRY]
    retry = retries[0]
    spec = retry.spec
    assert spec is not None and source.spec is not None
    assert spec == replace(
        source.spec,
        name=retry.name,
        notes=retry.notes,
        training_overrides={**source.training_overrides, "lr": 0.001},
        lr_selection=False,
    )
    cfg = load_training_config(spec.training, retry.training_overrides)
    assert cfg == replace(
        load_training_config(source.spec.training, source.training_overrides), lr=0.001
    )
    assert retry.model_config == source.model_config

    other = replace(retry, name=retry.name.replace("+0.0", "+3.0"))
    table = training_conditions([source, retry, other], References([])).set_index("run")
    assert list(table.index) == [REG400_0, RETRY]
    assert "retry" not in table.at[REG400_0, "declared_exception"]
    exception = table.at[RETRY, "declared_exception"]
    assert REG400_0 in exception and "next-best" in exception and "1e-3" in exception
    assert table.at[RETRY, "protocol_check"] == "declared exception only"
    assert table.at[RETRY, "lr_selection_epochs"] == 0


def test_reg400_retry_rejects_changes_in_spec_or_saved_settings(tmp_path):
    records = load_records(tmp_path, experiment_files())
    retry = next(r for r in records if r.key == RETRY)
    spec = retry.spec
    assert spec is not None
    cfg = load_training_config(spec.training, retry.training_overrides).to_dict()
    retry.config = {
        "run": spec.to_dict(),
        "training_config": cfg,
        "model_config": retry.model_config,
        "lr_selection": None,
        "selected_lr": 0.001,
    }

    def check(record):
        return training_conditions([record], References([])).protocol_check.iloc[0]

    assert check(retry) == "declared exception only"
    for changed in (
        replace(spec, lr_selection=True),
        replace(spec, seed=1),
        replace(spec, training_overrides={**retry.training_overrides, "lr": 0.003}),
    ):
        assert check(replace(retry, spec=changed)).startswith("UNDECLARED")
    assert check(replace(retry, lr_selection={"selected_lr": 0.001})).startswith("UNDECLARED")
    for field, value in (
        ("run", {**spec.to_dict(), "lr_selection": True}),
        ("selected_lr", 0.003),
        ("lr_selection", [{"lr": 0.001}]),
        ("model_config", {**retry.model_config, "dropout": 0.0}),
        ("model_config", {**retry.model_config, "n_layers": 4}),
        ("training_config", {**cfg, "lr": 0.003}),
        ("training_config", {**cfg, "weight_decay": 0.0}),
        ("training_config", {**cfg, "patience": 16}),
        ("training_config", {**cfg, "lr_schedule_epochs": 100}),
    ):
        result = check(replace(retry, config={**retry.config, field: value}))
        assert result.startswith("UNDECLARED"), (field, value, result)
