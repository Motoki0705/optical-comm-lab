"""``nlc``: generate fixed data, run experiments, re-check results and compare.

Examples::

    nlc generate sc_dp16qam_32gbd_20x80km
    nlc run configs/experiment/common_comparison/models.yaml --only mlp__p+3.0dBm
    nlc sweep configs/experiment/common_comparison/models.yaml
    nlc progress
    nlc compare --out reports/nlc-rebuild-20261219/tables/comparison.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Annotated

import typer

app = typer.Typer(add_completion=False, no_args_is_help=True)


@app.command()
def generate(
    dataset: Annotated[str, typer.Argument(help="configs/dataset/<name>.yaml or a path")],
    device: str = "cuda",
) -> None:
    """Propagate once per power/split/frame and store (or hash-verify) the dataset.

    Holds the shared GPU lock (outputs/.gpu.lock) for the whole dataset.
    """
    from optical_comm.data.generation import generate_dataset, load_dataset_config
    from optical_comm.experiments.runner import gpu_lock

    with gpu_lock():
        handle = generate_dataset(load_dataset_config(dataset), device=device)
    typer.echo(f"{handle.dataset_id} -> {handle.path}")


def _select(experiment: Path, only: list[str] | None):  # noqa: ANN202
    from optical_comm.experiments.spec import load_experiment

    specs = load_experiment(experiment)
    if only:
        wanted = set(only)
        specs = [s for s in specs if s.name in wanted or s.name.split("__")[0] in wanted]
        missing = wanted - {s.name for s in specs} - {s.name.split("__")[0] for s in specs}
        if missing:
            raise typer.BadParameter(f"unknown runs: {sorted(missing)}")
    return specs


@app.command("run")
def run_cmd(
    experiment: Path,
    only: Annotated[list[str] | None, typer.Option(help="run name or method name")] = None,
    device: str = "auto",
    force: bool = False,
) -> None:
    """Execute selected runs of an experiment file (stops at the first failure)."""
    from optical_comm.experiments.runner import run
    from optical_comm.experiments.tracking import write_progress

    for spec in _select(experiment, only):
        record = run(spec, device=device, force=force)
        typer.echo(f"{spec.track}/{spec.name}: {record['status']} test Q={record.get('test_q_db')}")
    write_progress()


@app.command()
def sweep(
    experiments: list[Path],
    only: Annotated[list[str] | None, typer.Option(help="run name or method name")] = None,
    device: str = "auto",
    retry_failed: bool = False,
) -> None:
    """Execute every run of the experiment files in order, continuing after failures."""
    from optical_comm.experiments.sweep import sweep as do_sweep

    specs = [s for e in experiments for s in _select(e, only)]
    result = do_sweep(specs, device=device, retry_failed=retry_failed)
    typer.echo({k: len(v) for k, v in result.items()})
    if result["failed"]:
        typer.echo(f"failed: {result['failed']}")


@app.command()
def progress() -> None:
    """Rewrite outputs/progress.{csv,md} from the experiment files and run directories."""
    from optical_comm.experiments.tracking import write_progress

    table = write_progress()
    typer.echo(table.groupby(["track", "status"]).size().to_string())


@app.command()
def recheck(experiment: Path, only: list[str] | None = None, device: str = "auto") -> None:
    """Reload saved weights and re-evaluate test; compare with the saved test metrics."""
    from optical_comm.experiments.verification import recheck_run

    for spec in _select(experiment, only):
        typer.echo(recheck_run(spec, device=device))


@app.command()
def rebenchmark(
    experiments: list[Path],
    only: Annotated[list[str] | None, typer.Option(help="run name or method name")] = None,
    device: str = "auto",
) -> None:
    """Re-measure inference speed of finished runs one at a time (idle-GPU pass)."""
    from optical_comm.experiments.benchmarking import rebenchmark_run

    for spec in [s for e in experiments for s in _select(e, only)]:
        record = rebenchmark_run(spec, device=device)
        typer.echo({k: record.get(k) for k in ("run", "measured", "gpu_before", "reason")})


@app.command()
def compare(out: Path = Path("reports/nlc-rebuild-20261219/tables/comparison.csv")) -> None:
    """Collect every run into one comparison table with ΔQ against dsp_only."""
    from optical_comm.evaluation.comparison import collect, export_csv
    from optical_comm.experiments.spec import outputs_root
    from optical_comm.experiments.tracking import expected_runs

    expected = [f"{s.track}/{s.name}" for s in expected_runs()]
    table = collect(outputs_root(), expected_runs=expected)
    typer.echo(export_csv(table, out))


@app.command()
def report(
    out: Path = Path("reports/nlc-rebuild-20261219"),
    constellation_run: Annotated[
        list[str] | None, typer.Option(help="extra track/run constellation panel")
    ] = None,
) -> None:
    """Build every report table and figure from the saved run outputs only."""
    from optical_comm.experiments.spec import outputs_root
    from optical_comm.experiments.tracking import experiment_files
    from optical_comm.reporting import build_report

    summary = build_report(
        outputs_root(),
        out,
        experiment_files(),
        constellation_runs=tuple(constellation_run or ()),
        command=" ".join(["nlc", *sys.argv[1:]]),
    )
    typer.echo(json.dumps({k: summary[k] for k in ("n_expected", "status_counts")}, indent=1))
    for name, reason in summary.get("skipped", {}).items():
        typer.echo(f"skipped {name}: {reason}")


if __name__ == "__main__":
    app()
