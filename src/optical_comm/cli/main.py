"""``nlc``: generate fixed data, run experiments, re-check results and compare.

Examples::

    nlc generate sc_dp16qam_32gbd_20x80km
    nlc run configs/experiment/common_comparison/models.yaml --only mlp__p+3.0dBm
    nlc sweep configs/experiment/common_comparison/models.yaml
    nlc progress
    nlc compare --out reports/nlc-rebuild-20261219/tables/comparison.csv
    nlc visualize causes --power 0 --power 6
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


visualize = typer.Typer(no_args_is_help=True, help="Draw the link and its residual distortion.")
app.add_typer(visualize, name="visualize")

COMMON = "sc_dp16qam_32gbd_20x80km"
Channel = Annotated[str, typer.Option(help="single-carrier configs/channel/<name>.yaml")]
Dataset = Annotated[str, typer.Option(help="configs/dataset/<name>.yaml, already generated")]
Split = Annotated[str, typer.Option(help="train or val (test is kept for final reports)")]
Out = Annotated[Path | None, typer.Option(help="directory instead of outputs/visualization/...")]


@visualize.command("distance")
def visualize_distance(
    channel: Channel = COMMON,
    power: Annotated[list[float], typer.Option(help="launch power [dBm]")] = [0.0, 3.0, 6.0],  # noqa: B006
    frames: int = 2,
    symbols: int = 16384,
    device: str = "auto",
    out: Out = None,
) -> None:
    """Constellation and SNR after every span."""
    from optical_comm.visualization.runs import run_distance

    typer.echo(
        run_distance(channel, power, frames=frames, n_symbols=symbols, device=device, out=out)
    )


@visualize.command("causes")
def visualize_causes(
    channel: Channel = COMMON,
    power: Annotated[list[float], typer.Option(help="launch power [dBm]")] = [  # noqa: B006
        float(p) for p in range(-3, 8)
    ],
    frames: int = 4,
    symbols: int = 16384,
    device: str = "auto",
    out: Out = None,
) -> None:
    """SNR with ASE only, Kerr only and both."""
    from optical_comm.visualization.runs import run_causes

    typer.echo(run_causes(channel, power, frames=frames, n_symbols=symbols, device=device, out=out))


@visualize.command("error-vectors")
def visualize_error_vectors(
    dataset: Dataset = COMMON,
    power: Annotated[list[float], typer.Option(help="launch power [dBm]")] = [0.0, 3.0, 6.0],  # noqa: B006
    split: Split = "val",
    out: Out = None,
) -> None:
    """Error ellipse of every constellation point, amplitude and phase spread."""
    from optical_comm.visualization.runs import run_error_vectors

    typer.echo(run_error_vectors(dataset, power, split=split, out=out))


@visualize.command("error-correlation")
def visualize_error_correlation(
    dataset: Dataset = COMMON,
    power: Annotated[list[float], typer.Option(help="launch power [dBm]")] = [0.0, 3.0, 6.0],  # noqa: B006
    split: Split = "val",
    out: Out = None,
) -> None:
    """Correlation of the error along time and between polarizations."""
    from optical_comm.visualization.runs import run_error_correlation

    typer.echo(run_error_correlation(dataset, power, split=split, out=out))


Power = Annotated[float, typer.Option(help="launch power [dBm]")]


Runs = Annotated[
    list[str], typer.Option(help="finished run: <entry> of common_comparison, or <track>/<entry>")
]
COMPARED = ["dbp_1step_filtered", "dbp_ideal", "bilstm", "masked_transformer"]


@visualize.command("compensation")
def visualize_compensation(
    power: Power = 3.0,
    run: Runs = COMPARED,
    device: str = "auto",
    out: Out = None,
) -> None:
    """Distortion that remains after DBP and learned equalizers, against DSP only."""
    from optical_comm.visualization.runs import run_compensation

    typer.echo(run_compensation(run, power, device=device, out=out))


@visualize.command("patterns")
def visualize_patterns(
    power: Power = 3.0,
    run: Runs = COMPARED,
    device: str = "auto",
    out: Out = None,
) -> None:
    """Which symbol sequences are decided wrongly, and which errors a method removes."""
    from optical_comm.visualization.runs import run_patterns

    typer.echo(run_patterns(run, power, device=device, out=out))


@visualize.command("power-map")
def visualize_power_map(
    channel: Channel = COMMON,
    power: Power = 3.0,
    spans: int = 2,
    shown: Annotated[int, typer.Option(help="symbols on the time axis")] = 40,
    symbols: int = 4096,
    device: str = "auto",
    out: Out = None,
) -> None:
    """Power over time and distance inside the first spans."""
    from optical_comm.visualization.runs import run_power_map

    typer.echo(
        run_power_map(
            channel, power, spans=spans, shown_symbols=shown, n_symbols=symbols,
            device=device, out=out,
        )
    )  # fmt: skip


@visualize.command("spectrum")
def visualize_spectrum(
    channel: Channel = COMMON,
    power: Power = 6.0,
    frames: int = 2,
    symbols: int = 8192,
    device: str = "auto",
    out: Out = None,
) -> None:
    """Spectrum along the link, with and without ASE."""
    from optical_comm.visualization.runs import run_spectrum

    typer.echo(
        run_spectrum(channel, power, frames=frames, n_symbols=symbols, device=device, out=out)
    )


@visualize.command("receiver")
def visualize_receiver(dataset: Dataset = COMMON, power: Power = 3.0, out: Out = None) -> None:
    """Constellation and waveform after every stage of the common DSP."""
    from optical_comm.visualization.runs import run_receiver

    typer.echo(run_receiver(dataset, power, out=out))


@visualize.command("explorer")
def visualize_explorer(
    channel: Channel = COMMON,
    power: Annotated[list[float], typer.Option(help="launch power [dBm]")] = [  # noqa: B006
        float(p) for p in range(-3, 8)
    ],
    frames: int = 2,
    symbols: int = 16384,
    device: str = "auto",
    out: Out = None,
) -> None:
    """HTML page with sliders for distance and launch power."""
    from optical_comm.visualization.runs import run_explorer

    typer.echo(
        run_explorer(channel, power, frames=frames, n_symbols=symbols, device=device, out=out)
    )


Chosen = Annotated[
    list[str] | None, typer.Option(help="method drawn in colour (1 to 5, the rest is grey)")
]


@visualize.command("forward-growth")
def visualize_forward_growth(power: Power = 3.0, method: Chosen = None, out: Out = None) -> None:
    """Why the error of a forward model grows along the link (from stored evaluations)."""
    from optical_comm.visualization.forward_runs import CHOSEN, run_forward_growth

    typer.echo(run_forward_growth(power, chosen=method or CHOSEN, out=out))


@visualize.command("forward-models")
def visualize_forward_models(
    power: Power = 3.0, method: Chosen = None, device: str = "auto", out: Out = None
) -> None:
    """Waveform, error spectrum and Kerr distortion of the forward models (three views)."""
    from optical_comm.visualization.forward_runs import CHOSEN, run_forward_models

    for path in run_forward_models(power, chosen=method or CHOSEN, device=device, out=out):
        typer.echo(path)


Models = Annotated[
    list[str] | None, typer.Option("--run", help="learned entry of common_comparison")
]


@visualize.command("accuracy")
def visualize_accuracy(out: Out = None) -> None:
    """Reported Q of every method, and how much it changed when training was repeated."""
    from optical_comm.visualization.equalizer_runs import run_accuracy

    typer.echo(run_accuracy(out=out))


@visualize.command("correction")
def visualize_correction(
    power: Power = 3.0, run: Models = None, device: str = "auto", out: Out = None
) -> None:
    """Needed against applied correction, by the size of the distortion."""
    from optical_comm.visualization.equalizer_runs import COMPARED, run_correction

    typer.echo(run_correction(run or COMPARED, power, device=device, out=out))


@visualize.command("power-transfer")
def visualize_power_transfer(run: Models = None, device: str = "auto", out: Out = None) -> None:
    """Learned models used at launch powers they were not trained for."""
    from optical_comm.visualization.equalizer_runs import COMPARED, run_power_transfer

    typer.echo(run_power_transfer(run or COMPARED, device=device, out=out))


@visualize.command("influence")
def visualize_influence(
    power: Power = 3.0, run: Models = None, device: str = "auto", out: Out = None
) -> None:
    """Which neighbouring symbols every learned model reads."""
    from optical_comm.visualization.equalizer_runs import LEARNED, run_influence

    typer.echo(run_influence(run or LEARNED, power, device=device, out=out))


@visualize.command("bridge")
def visualize_bridge(
    power: Power = 3.0, run: Models = None, device: str = "auto", out: Out = None
) -> None:
    """Whether equalizers score the same on signals made by approximate forward models."""
    from optical_comm.visualization.bridge import LEARNED, run_bridge

    typer.echo(run_bridge(run or LEARNED, power, device=device, out=out))


@visualize.command("compare")
def visualize_compare(device: str = "auto", out: Out = None) -> None:
    """Interactive page: cost, accuracy and constellations of any two models."""
    from optical_comm.visualization.compare import run_compare

    typer.echo(run_compare(device=device, out=out))


if __name__ == "__main__":
    app()
