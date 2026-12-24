"""Separate power and distance figures for the frozen-checkpoint evaluation."""

from __future__ import annotations

import csv
import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from optical_comm.data.storage import default_dataset_root, read_manifest
from optical_comm.forward import data, summary
from optical_comm.forward import generalization as gen
from optical_comm.forward.generalization import Record


def _check_teachers(plan: gen.Plan) -> None:
    """Dataset IDs cover configuration only. Check the per-array hashes too."""
    tracked = read_manifest(summary.DATASETS / plan.dataset_id)
    actual = read_manifest(default_dataset_root() / plan.dataset_id)
    cfg = plan.dataset
    files = {f"{data.power_dir(p)}/test.h5": p for p in plan.test.powers_dbm}
    for manifest in (tracked, actual):
        if (
            manifest["dataset_id"] != plan.dataset_id
            or manifest["config"] != cfg.content()
            or manifest["channel"] != plan.channel.to_dict()
            or manifest["channel_hash"] != plan.channel.config_hash()
            or manifest["files"].keys() != files.keys()
        ):
            raise ValueError(f"{plan.dataset_id}: teacher manifest identity/files")
        for key, power in files.items():
            record = manifest["files"][key]
            arrays = record["arrays"]
            if (
                record["split"] != "test"
                or record["power_dbm"] != power
                or arrays.keys() != set(data.ARRAYS)
                or not all(re.fullmatch("[0-9a-f]{64}", a["sha256"]) for a in arrays.values())
                or arrays != tracked["files"][key]["arrays"]
            ):
                raise ValueError(f"{plan.dataset_id}: teacher manifest arrays {key}")
            data.checked_frame_seeds(
                record["frames"],
                cfg.root_seed,
                "test",
                power,
                plan.test.frames,
                seed_power_dbm=cfg.seed_power(power),
            )


def collect(methods: Sequence[str]) -> tuple[list[Record], list[Record]]:
    """Fail before plotting if a requested result is missing or from another run."""
    rows, spans = [], []
    sources = {name: gen.checkpoint(name) for name in methods}
    commit = gen.evaluation_commit()
    if commit is None:
        raise FileNotFoundError("no generalization records")
    for plan in gen.plans():
        _check_teachers(plan)
        for power in plan.test.powers_dbm:
            reference = {}
            for method, source in sources.items():
                path = plan.path(method, power)
                record = json.loads(path.read_text())
                expected = gen.identity(plan, power, method, source)
                metrics = gen.validate(record, expected, plan, commit)
                for rx, t in record.get("transmission", {}).items():
                    if reference.setdefault(rx, t["reference"]) != t["reference"]:
                        raise ValueError(f"{path}: inconsistent {rx} reference")
                prov = record["provenance"]
                row = dict(
                    method=method,
                    n_spans=record["n_spans"],
                    power_dbm=power,
                    training_power=power in summary.POWERS,
                    comparison=record["comparison"],
                    status=record["status"],
                    reason=record.get("reason"),
                    dataset_id=record["dataset_id"],
                    root_seed=prov["root_seed"],
                    n_frames=record["n_frames"],
                    checkpoint=prov.get("checkpoint"),
                    checkpoint_sha256=prov.get("checkpoint_sha256"),
                    training_git_commit=prov.get("training_git_commit"),
                    git_commit=prov["git_commit"],
                    git_dirty_src=prov["git_dirty_src"],
                    metrics_path=str(path),
                )
                rows.append(dict(row, received_nmse=record.get("received_nmse"), **metrics))
                for noisy, quiet in zip(
                    record.get("chained", []), record.get("chained_without_ase", []), strict=True
                ):
                    spans.append(
                        dict(
                            row,
                            span=noisy["span"],
                            nmse=noisy["nmse"],
                            nmse_without_ase=quiet["nmse"],
                        )
                    )
    return rows, spans


def _figure(rows: list[Record], *, distance: bool) -> Figure:
    """One panel per method with common scales, preserving the sign of SNR differences."""
    groups: dict[str, list[Record]] = {}
    for row in rows:
        if row["n_spans"] == (30 if distance else 20):
            groups.setdefault(row["method"], []).append(row)
    if not groups:
        raise ValueError("no matching conditions")
    columns = min(4, len(groups))
    height = math.ceil(len(groups) / columns)
    fig = Figure(figsize=(4 * columns + 1, 2.5 * height + 1.5), layout="constrained")
    bottom = (0.7 if columns == 1 else 0.45) / fig.get_figheight()
    fig.get_layout_engine().set(rect=(0, bottom, 1, 1 - bottom))
    axes = fig.subplots(height, columns, sharex=True, sharey=True, squeeze=False)
    colors = ("#006b85", "#c35016")
    labels = ("ASE あり", "ASE なし") if distance else ("固定 DBP", "CDC")
    fields = ("nmse", "nmse_without_ase") if distance else ("dbp_delta_snr_db", "cdc_delta_snr_db")
    legend = [
        Line2D([], [], color=c, ls=ls, label=label)
        for c, ls, label in zip(colors, ("-", "--"), labels, strict=True)
    ]
    if not distance:
        legend.extend(
            Line2D([], [], color="#333", ls="", marker=m, label=label)
            for m, label in (("s", "学習電力"), ("o", "未学習電力"))
        )
    fig.legend(handles=legend, loc="lower center", ncols=min(4, 2 * columns), frameon=False)
    fig.suptitle("+3 dBm での距離汎化" if distance else "20 スパンでの電力汎化")
    fig.supylabel("連結 NMSE" if distance else "SNR 差 [dB]（方式 − 精密 SSFM）")
    # An exact synthetic reference can have zero error. Keep it visible.
    if distance:
        errors = [r[key] for r in rows if r["n_spans"] == 30 for key in fields]
        if 0 in errors:
            threshold = min((v for v in errors if v > 0), default=1.0)
            axes[0, 0].set_yscale("symlog", linthresh=threshold)
        else:
            axes[0, 0].set_yscale("log")
    else:
        # Keep sub-dB differences visible on the shared, signed power scale.
        axes[0, 0].set_yscale("symlog", linthresh=0.01)
        ticks = [-10, -1, -0.1, -0.01, 0, 0.01, 0.1, 1, 10]
        axes[0, 0].set_yticks(ticks, [f"{t:g}" for t in ticks])
    for ax, (method, points) in zip(axes.flat, groups.items(), strict=False):
        title = f"{summary.LETTERS[method]} {summary.METHOD_NAMES[method]}"
        ax.set_title(title + ("（非対比較）" if method == "cgan" else ""), fontsize=11)
        ax.grid(alpha=0.2)
        if ax.get_subplotspec().num1 + columns >= len(groups):
            ax.tick_params(labelbottom=True)
            ax.set_xlabel("スパン数" if distance else "送信電力の合計 [dBm]")
        x = [p["span" if distance else "power_dbm"] for p in points]
        if distance:
            ax.set_xticks([1, 5, 10, 15, 20, 25, 30])
            ax.axvline(20, color="0.55", ls=":")
        else:
            ax.axhline(0, color="0.6", lw=0.8)
            ax.set_xticks(x, [f"{v:g}" for v in x])
        for key, color, style in zip(fields, colors, ("-", "--"), strict=True):
            y = [p[key] for p in points]
            ax.plot(x, y, color=color, ls=style)
            if not distance:
                for xi, yi, p in zip(x, y, points, strict=True):
                    ax.plot(xi, yi, "s" if p["training_power"] else "o", color=color, ms=4)
    for ax in list(axes.flat)[len(groups) :]:
        ax.set_visible(False)
    return fig


def summarize(methods: Sequence[str], out: Path) -> None:
    rows, spans = collect(methods)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as temp:
        stage = Path(temp)
        for name, records in (("summary", rows), ("spans", spans)):
            with (stage / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
                fields = list(dict.fromkeys(k for record in records for k in record))
                writer = csv.DictWriter(stream, fields, lineterminator="\n")
                writer.writeheader()
                writer.writerows(records)
        with rc_context({"font.family": summary._font(), "svg.hashsalt": "f19"}):
            for name, records in (("power", rows), ("distance", spans)):
                if not records:
                    continue
                fig = _figure(records, distance=name == "distance")
                svg = stage / f"{name}.svg"
                fig.savefig(svg, metadata={"Date": None})
                svg.write_text(
                    re.sub(r"[ \t]+\n", "\n", svg.read_text(encoding="utf-8")), encoding="utf-8"
                )
                fig.savefig(stage / f"{name}.png", dpi=160)
        for path in stage.iterdir():
            path.replace(out / path.name)
        if not spans:
            for ext in ("png", "svg"):
                (out / f"distance.{ext}").unlink(missing_ok=True)
