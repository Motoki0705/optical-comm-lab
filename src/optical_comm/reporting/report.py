"""``build_report``: every table and figure of the final report from saved outputs.

Inputs are read only (``outputs_root`` is never written). Layout of ``out_dir``::

    tables/runs.{csv,md}                     one row per expected run (+ stray run dirs)
    tables/common_comparison.{csv,md}        methods x powers, Q and ΔQ (corrected and raw)
    tables/ablation.{csv,md}                 changed component vs partner
    tables/seed_spread.{csv,md}              runs identical except for the seed
    tables/paper_reproduction.{csv,md}       measured vs paper values (separate columns)
    tables/columns.md                        column definitions of every table
    figures/q_snr_vs_power__<dataset>.png    per dataset
    tables/common_scatter_points.{csv,md}    one row per (common method, power) of the scatter
    tables/common_training_conditions.{csv,md}  settings, actual training, protocol check
    tables/performer_preformer_focus.{csv,md}   focus runs with the hypothesis check
    figures/common_scatter_rmps_dq.png       ΔQ (gain-corrected, primary) vs RMPS per pol. symbol
    figures/common_scatter_rmps_dq_raw.png   the same with raw ΔQ (no gain correction)
    figures/training_curves__common_comparison__p+3.0dBm.png
    figures/performer_preformer_focus__p+3.0dBm.png
    figures/boundary_profiles.png            when analysis/boundary_profile.json exist
    figures/constellations__common_comparison__p+6.0dBm.png
    figures/ablation__<family>.png
    figures/performer_scaling.png            when the scaling JSON exists
    README.md                                index and regeneration command
    report.json                              the returned summary
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from optical_comm.experiments.spec import power_tag
from optical_comm.reporting import figures
from optical_comm.reporting.ablation import (
    ABLATION_COLUMN_DOCS,
    SEED_COLUMN_DOCS,
    ablation_pairs,
    pair_families,
    seed_spread,
    summary_markdown,
)
from optical_comm.reporting.focus import (
    CONDITION_COLUMNS,
    FOCUS_COLUMNS,
    HYPOTHESIS_DELTA_Q_DB,
    HYPOTHESIS_RMPS_BAND,
    SCATTER_COLUMNS,
    SCATTER_POWERS,
    focus_records,
    focus_table,
    load_profile,
    scatter_points,
    training_conditions,
)
from optical_comm.reporting.paper_values import (
    PAPER_COLUMN_DOCS,
    load_reported_values,
    paper_markdown,
    paper_table,
)
from optical_comm.reporting.records import load_records
from optical_comm.reporting.tables import (
    RUN_COLUMNS,
    References,
    common_summary,
    runs_table,
    write_column_docs,
    write_table,
)

COMMON = "common_comparison"
SCALING_FILE = Path("analysis") / "performer_scaling.json"
SCALING_COMMAND = "python -m optical_comm.models.performer.analysis --device cuda --out {path}"


def build_report(
    outputs_root: Path,
    out_dir: Path,
    experiment_files: list[Path],
    *,
    reported_values: Path | None = None,
    performer_scaling: Path | None = None,
    constellation_runs: Sequence[str] = (),
    constellation_power_dbm: float = 6.0,
    focus_power_dbm: float = 3.0,
    scatter_powers: Sequence[float] = SCATTER_POWERS,
    command: str | None = None,
) -> dict[str, Any]:
    """Write tables (CSV + Markdown) and figures (PNG) under ``out_dir``; return a summary.

    ``experiment_files`` declare the expected runs (missing ones appear as ``not_run``).
    ``reported_values`` defaults to ``docs/papers/reported_values.csv``;
    ``performer_scaling`` to ``<outputs_root>/analysis/performer_scaling.json`` (the
    figure is skipped with the command to produce it when absent).
    ``constellation_runs`` adds ``track/run`` panels to the constellation figure.
    ``command`` is the regeneration command written to ``README.md`` and the scatter table
    (the CLI passes its own command line).
    """
    outputs_root, out_dir = Path(outputs_root), Path(out_dir)
    command = command or default_command(outputs_root, out_dir, experiment_files)
    tables_dir, figures_dir = out_dir / "tables", out_dir / "figures"
    records = load_records(outputs_root, experiment_files)
    refs = References(records)
    result: dict[str, Any] = {
        "outputs_root": str(outputs_root),
        "experiment_files": [str(p) for p in experiment_files],
        "n_expected": sum(r.expected for r in records),
        "n_unexpected": sum(not r.expected for r in records),
        "status_counts": {},
        "tables": {},
        "figures": {},
        "skipped": {},
        "warnings": list(refs.warnings),
        "sign_differs": [],
        "claim_differs": [],
    }
    for record in records:
        counts = result["status_counts"].setdefault(record.track, Counter())
        counts[record.status] += 1
    result["status_counts"] = {
        t: dict(sorted(c.items())) for t, c in result["status_counts"].items()
    }

    # tables
    runs = runs_table(records, refs)
    result["tables"]["runs"] = write_table(
        runs,
        tables_dir,
        "runs",
        title="All runs",
        notes=[
            "Test metrics after the validation-fitted gain correction (primary; raw Q in "
            "test_q_db_raw). Deltas vs dsp_only on the same dataset_id and power: "
            "delta_q_db (corrected vs corrected), delta_q_raw_db (raw vs raw), "
            "val_delta_q_db / val_delta_q_raw_db (validation split).",
            "mse_below_zero_comp is training success only (validation MSE below zero "
            "compensation); it does not mean the run compensates: judge by delta Q.",
        ],
    )
    result["sign_differs"] = [
        f"{t}/{r}: delta Q {c:+.3f} dB gain-corrected vs {w:+.3f} dB raw"
        for t, r, c, w, f in zip(
            runs["track"],
            runs["run"],
            runs["delta_q_db"],
            runs["delta_q_raw_db"],
            runs["delta_q_sign_differs"],
            strict=True,
        )
        if f
    ]
    result["claim_differs"] = [
        f"{t}/{r}: {c} ({d:+.3f} dB) gain-corrected vs {w} ({x:+.3f} dB) raw"
        for t, r, c, d, w, x, f in zip(
            runs["track"],
            runs["run"],
            runs["delta_q_claim"],
            runs["delta_q_db"],
            runs["delta_q_claim_raw"],
            runs["delta_q_raw_db"],
            runs["delta_q_claim_differs"],
            strict=True,
        )
        if f and d is not None and x is not None
    ]
    numeric, cells = common_summary(records, refs)
    result["tables"]["common_comparison"] = write_table(
        numeric,
        tables_dir,
        "common_comparison",
        markdown=cells,
        title="Common comparison: test Q [dB] (Delta Q vs DSP only: corrected / raw)",
        notes=[
            "Cell: gain-corrected Q (gain-corrected Delta Q / raw Delta Q), each Delta Q "
            "against DSP only's own corrected or raw Q; '!' = the two Delta Q have opposite "
            "signs (the conclusion depends on the gain correction).",
            ">= marks lower bounds (zero test errors); <= upper bounds. Empty: not "
            "declared at this power. Differences below 0.1 dB are not claimed.",
        ],
    )
    pairs = ablation_pairs(records, refs)
    result["tables"]["ablation"] = write_table(
        pairs,
        tables_dir,
        "ablation",
        markdown=summary_markdown(pairs),
        title="Ablation: changed component vs partner",
        notes=[
            "dQ = Q(run) - Q(partner) on the same test data, gain-corrected (primary); "
            "dQ raw without the gain correction ('!' = opposite signs); val dQ on the "
            "validation split. 'changed' lists every configuration difference, partner -> run."
        ],
    )
    seeds = seed_spread(records, refs)
    result["tables"]["seed_spread"] = write_table(
        seeds, tables_dir, "seed_spread", title="Seed spread"
    )
    reported = load_reported_values(reported_values)
    flags = {
        f"{t}/{r}": f
        for t, r, f in zip(runs["track"], runs["run"], runs["flags"], strict=True)
        if f
    }
    paper = paper_table(records, reported, flags)
    result["tables"]["paper_reproduction"] = write_table(
        paper,
        tables_dir,
        "paper_reproduction",
        markdown=paper_markdown(paper),
        title="Paper reproduction: measured vs reported",
        notes=[
            "Paper values are copied from docs/papers/reported_values.csv; measured values "
            "come only from paper_reproduction runs. Read measured_basis: conventions differ."
        ],
    )
    points = scatter_points(records, refs, outputs_root, scatter_powers)
    result["tables"]["common_scatter_points"] = write_table(
        points,
        tables_dir,
        "common_scatter_points",
        title="Points of figures/common_scatter_rmps_dq.png (y_delta_q_db) and "
        "common_scatter_rmps_dq_raw.png (y_delta_q_raw_db)",
        notes=[
            "Regenerate: see the command in ../README.md (nlc report).",
            "plotted / plotted_raw = False rows are drawn in the figure's 'Missing' box.",
            figures.sign_change_note(points.to_dict("records"))
            or "Sign of Delta Q: the same with and without the gain correction for every "
            "drawn point.",
            figures.claim_change_note(points.to_dict("records"))
            or "Claim at the 0.1 dB level: the same with and without the gain correction.",
        ],
    )
    conditions = training_conditions(records, refs)
    result["tables"]["common_training_conditions"] = write_table(
        conditions,
        tables_dir,
        "common_training_conditions",
        title="Common track: training conditions, actual training and protocol exceptions",
        notes=[
            "protocol_check flags every difference from the declared common protocol "
            "that is not a declared exception."
        ],
    )
    focus = focus_table(records, refs)
    result["tables"]["performer_preformer_focus"] = write_table(
        focus,
        tables_dir,
        "performer_preformer_focus",
        title="Performer / Preformer focus",
        notes=[
            f"Hypothesis checked per run, never used to select runs: RMPS per polarization "
            f"symbol in [{HYPOTHESIS_RMPS_BAND[0]:g}, {HYPOTHESIS_RMPS_BAND[1]:g}] and Delta Q "
            f">= {HYPOTHESIS_DELTA_Q_DB:g} dB (gain-corrected; hyp_delta_q_ge_2db_raw repeats "
            "the decision on the raw Delta Q). Missing values are 'not measured'."
        ],
    )
    undeclared = conditions[conditions["protocol_check"].astype(str).str.startswith("UNDECLARED")]
    result["warnings"] += [
        f"{r}: {c}" for r, c in zip(undeclared["run"], undeclared["protocol_check"], strict=True)
    ]
    result["tables"]["columns"] = write_column_docs(
        tables_dir,
        {
            "runs": RUN_COLUMNS,
            "ablation": ABLATION_COLUMN_DOCS,
            "seed_spread": SEED_COLUMN_DOCS,
            "paper_reproduction": PAPER_COLUMN_DOCS,
            "common_scatter_points": SCATTER_COLUMNS,
            "common_training_conditions": CONDITION_COLUMNS,
            "performer_preformer_focus": FOCUS_COLUMNS,
            "common_comparison": {
                "q_db@<tag>": "Test Q at the power tag [dB].",
                "q_lower_bound@<tag>": "Q is a lower bound (zero test errors).",
                "delta_q_db@<tag>": "Delta Q vs dsp_only at that power, gain-corrected [dB].",
                "delta_q_kind@<tag>": "exact, lower_bound, upper_bound, undetermined, ...",
                "delta_q_raw_db@<tag>": "Delta Q vs dsp_only, raw vs raw [dB].",
                "delta_q_kind_raw@<tag>": "Bound kind of the raw Delta Q.",
                "delta_q_sign_differs@<tag>": "Corrected and raw Delta Q have opposite signs.",
                "val_delta_q_db@<tag>": "Validation Delta Q vs dsp_only, gain-corrected [dB].",
                "val_delta_q_raw_db@<tag>": "Validation Delta Q vs dsp_only, raw [dB].",
                "status@<tag>": "Run status at that power.",
                "reason@<tag>": "Training coverage exclusion or verification caveat.",
                "mse_not_below_zero_comp_at": "Powers where the learned run's validation MSE "
                "is not below zero compensation.",
            },
        },
    )

    # figures
    def draw(name: str, fn: Any, *args: Any, **kwargs: Any) -> None:
        path = figures_dir / f"{name}.png"
        try:
            result["figures"][name] = str(fn(*args, path, **kwargs))
        except figures.NothingToPlot as exc:
            result["skipped"][name] = str(exc)

    datasets = list(dict.fromkeys(r.dataset for r in records if r.track != "ablation"))
    for dataset in datasets:
        draw(f"q_snr_vs_power__{dataset}", figures.power_sweep, records, dataset)
    tag = power_tag(focus_power_dbm)
    draw("common_scatter_rmps_dq", figures.common_scatter, points, records)
    draw("common_scatter_rmps_dq_raw", figures.common_scatter, points, records, raw=True)
    draw(
        f"training_curves__{COMMON}__{tag}",
        figures.training_curves,
        [r for r in records if r.status != "invalid"],
        COMMON,
        focus_power_dbm,
    )
    draw(f"performer_preformer_focus__{tag}", figures.focus_figure, focus, records, focus_power_dbm)
    profiles = [(r, p) for r, _ in focus_records(records) if (p := load_profile(r)) is not None]
    draw("boundary_profiles", figures.boundary_profiles, profiles)
    common_dataset = next((r.dataset for r in records if r.track == COMMON), None)
    if common_dataset is not None:
        draw(
            f"constellations__{COMMON}__{power_tag(constellation_power_dbm)}",
            figures.constellations,
            records,
            COMMON,
            common_dataset,
            constellation_power_dbm,
            extra_runs=list(constellation_runs),
        )
    for family, group in pair_families(pairs).items():
        if family == "unpaired":
            continue
        draw(
            f"ablation__{family}",
            figures.ablation_family,
            group.to_dict("records"),
            records,
            refs,
            family,
        )
    scaling = Path(performer_scaling) if performer_scaling else outputs_root / SCALING_FILE
    if scaling.is_file():
        draw("performer_scaling", figures.performer_scaling, json.loads(scaling.read_text()))
    else:
        result["skipped"]["performer_scaling"] = (
            f"{scaling} not found; produce it with: {SCALING_COMMAND.format(path=scaling)}"
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    result["command"] = command
    (out_dir / "README.md").write_text(readme(result))
    (out_dir / "report.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def default_command(outputs_root: Path, out_dir: Path, experiment_files: Sequence[Path]) -> str:
    files = ", ".join(f"Path({str(p)!r})" for p in experiment_files)
    return (
        'python -c "from pathlib import Path; from optical_comm.reporting import build_report; '
        f'build_report(Path({str(outputs_root)!r}), Path({str(out_dir)!r}), [{files}])"'
    )


def readme(result: dict[str, Any]) -> str:
    """Index of the report directory with the regeneration command."""
    lines = [
        "# Report tables and figures",
        "",
        "Generated by `optical_comm.reporting.build_report` from the saved run outputs only.",
        "",
        "Regenerate:",
        "",
        "```",
        str(result["command"]),
        "```",
        "",
        f"Expected runs: {result['n_expected']} (stray run directories: {result['n_unexpected']}).",
        "",
        "## Tables",
        "",
        *(
            f"- `{name}`: {paths['csv'] if isinstance(paths, dict) else paths}"
            for name, paths in result["tables"].items()
        ),
        "",
        "## Figures",
        "",
        *(f"- `{name}`: {path}" for name, path in result["figures"].items()),
        "",
        "## Not drawn",
        "",
        *(f"- `{name}`: {reason}" for name, reason in result["skipped"].items()),
        "",
    ]
    lines += [
        "## Gain correction and the Delta Q conclusion",
        "",
        "Delta Q is reported gain-corrected (primary, as declared) and raw (each against DSP "
        "only's own corrected or raw Q). A lower validation MSE than zero compensation "
        "(mse_below_zero_comp) is training success only, not a compensation claim.",
        "",
        "Claim at the 0.1 dB level (gain / loss / below 0.1 dB) differs between corrected "
        "and raw, i.e. the conclusion depends on the gain correction:",
        "",
        *(f"- {s}" for s in result["claim_differs"] or ["none"]),
        "",
        "Sign of Delta Q differs between corrected and raw (any size):",
        "",
        *(f"- {s}" for s in result["sign_differs"] or ["none"]),
        "",
    ]
    if result["warnings"]:
        lines += ["## Warnings", "", *(f"- {w}" for w in result["warnings"]), ""]
    return "\n".join(lines)
