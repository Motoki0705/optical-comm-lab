"""Frozen common checkpoints on matched, independent test frames (forward §2 and §6).

Run python -m optical_comm.forward.generalization generate, then evaluate, then
summarize. Evaluation publishes each condition atomically. Repeat the same command
after interruption. Conflicting records must be investigated, never replaced.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import shlex
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from optical_comm.data.storage import canonical_json
from optical_comm.experiments.runner import gpu_lock
from optical_comm.forward import data, physics, runner, summary, train
from optical_comm.forward.evaluate import fixed_dbp
from optical_comm.forward.models import SpanSurrogate
from optical_comm.forward.surrogate import LinkMap, surrogate_factory
from optical_comm.simulation.config import ChannelConfig, load_channel_config

TRACK = "generalization"
TRAIN_COMMIT = "616e92523644c53fad58d194a47123c24389c6e3"
ROOT_SEED = 20261222
POWERS = (-3.0, 0.0, 1.5, 3.0, 4.5, 6.0, 7.5)
METHODS = tuple(name for name in summary.METHOD_NAMES if name != "precise")
DISTANCE_REASON = "Frozen 20-span whole-link map has no distance input or reusable span map."
type Record = dict[str, Any]


@dataclass(frozen=True)
class Plan:
    channel: ChannelConfig
    dataset: data.ForwardDatasetConfig

    @property
    def dataset_id(self) -> str:
        return data.dataset_id_for(self.dataset, self.channel)

    @property
    def test(self) -> data.SplitSpec:
        return self.dataset.splits["test"]

    def path(self, method: str, power: float) -> Path:
        condition = f"{self.channel.fiber.n_spans}span_{data.power_dir(power)}"
        return runner.outputs_root() / TRACK / method / condition / "metrics.json"


def plans() -> list[Plan]:
    common = data.load_forward_dataset_config("fwd_sc_dp16qam_32gbd_20x80km")
    base = load_channel_config(common.channel)
    if data.dataset_id_for(common, base) != summary.WAVE:
        raise ValueError("common channel or dataset has changed")
    result = []
    for spans, powers in ((20, POWERS), (30, (3.0,))):
        channel = (
            base
            if spans == 20
            else replace(
                base.with_overrides({"fiber": {"n_spans": spans}}, "sc_dp16qam_32gbd_30x80km"),
                description="Distance generalization of the common single-channel link.",
            )
        )
        # Match the waveform test sample size. Four frames give 507,904 scored
        # polarization symbols and 2,031,616 bits after guards. Q may be bounded.
        test = replace(common.splits["test"], powers_dbm=powers)
        cfg = data.ForwardDatasetConfig(
            f"fwd_generalization_{spans}x80km",
            channel.name,
            ROOT_SEED,
            {"test": test},
            shared_test_frames=True,
        )
        result.append(Plan(channel, cfg))
    return result


def generate(device: str) -> None:
    for plan in plans():
        dataset_id = data.generate(
            plan.dataset,
            channel=plan.channel,
            device=device,
            file_lock=gpu_lock if torch.device(device).type == "cuda" else contextlib.nullcontext,
            regenerate="python -m optical_comm.forward.generalization generate --device "
            + shlex.quote(device),
        )
        print(dataset_id, flush=True)


def checkpoint(method: str) -> Record:
    """Verify run identity before any test access. Never consult common test scores."""
    if method in summary.PHYSICS:
        return {}
    directory = runner.outputs_root() / "common" / method
    path = directory / "best.pt"
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    status = json.loads((directory / "run_status.json").read_text())
    run = json.loads((directory / "train_summary.json").read_text())
    cfg = train.load_training_config()
    spec = train.load_model_spec(method)
    best = run["best"]
    if not (
        status["status"] == "complete"
        and status["run"] == run["run"] == method
        and run["track"] == "common"
        and run["dataset_id"] == summary.WAVE
        and run["git_commit"] == TRAIN_COMMIT
        and run["git_dirty_src"] is False
        and run["exception"] is None
        and run["reload_check"]["matched"] is True
        and run["training"] == asdict(cfg)
        and cfg.seed == 0
        and canonical_json(run["model"]) == canonical_json(asdict(spec))
        and best["config"] == run["selected"]["config"]
        and best["model"] == spec.model
        and best["scale"] == run["scale"] == cfg.scale
        and best["sps"] == 4
    ):
        raise ValueError(f"{method}: inconsistent common training record")
    return dict(
        checkpoint=str(path.resolve()),
        checkpoint_sha256=digest,
        training_git_commit=run["git_commit"],
        training_dataset_id=run["dataset_id"],
        seed=cfg.seed,
        scale=best["scale"],
        batch_positions=cfg.batch_positions,
        best=best,
    )


def load_frozen(source: Record) -> SpanSurrogate:
    path = Path(source["checkpoint"])
    model, info = train.load_best(path)
    if (
        info != source["best"]
        or hashlib.sha256(path.read_bytes()).hexdigest() != source["checkpoint_sha256"]
    ):
        raise ValueError(f"{path}: checkpoint mismatch")
    return model


def identity(plan: Plan, power: float, method: str, source: Record) -> Record:
    return dict(
        method=method,
        track=TRACK,
        dataset_id=plan.dataset_id,
        split="test",
        power_dbm=power,
        n_spans=plan.channel.fiber.n_spans,
        n_frames=plan.test.frames,
        n_symbols_per_frame=plan.test.symbols,
        comparison="unpaired" if method == "cgan" else "paired",
        provenance={**source, "dataset_id": plan.dataset_id, "root_seed": plan.dataset.root_seed},
    )


def validate(record: Record, expected: Record, plan: Plan) -> Record:
    """Require a complete publication for this exact input, including every span."""
    prov = record["provenance"]
    if not prov.get("git_commit") or not expected["provenance"].items() <= prov.items():
        raise ValueError("provenance mismatch")
    for key, value in expected.items():
        if key != "provenance" and record.get(key) != value:
            raise ValueError(f"condition mismatch: {key}")
    spans = expected["n_spans"]
    link_model = expected["method"] in summary.LINK
    if link_model and spans != 20:
        if record["status"] != "unavailable" or record["reason"] != DISTANCE_REASON:
            raise ValueError("invalid distance exclusion")
        return {}
    if (
        record["status"] != "complete"
        or record["fixed_dbp"] != fixed_dbp(plan.channel, expected["power_dbm"]).to_dict()
    ):
        raise ValueError("incomplete evaluation or wrong DBP")
    if link_model:
        values = [record["received_nmse"]]
    else:
        values = []
        for key in ("chained", "chained_without_ase"):
            if [r["span"] for r in record[key]] != list(range(1, spans + 1)):
                raise ValueError(f"incomplete {key}")
            values.extend(r["nmse"] for r in record[key])
    if any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("invalid NMSE")
    fields = {}
    for rx in runner.RECEIVERS:
        metrics = summary._receiver(record["transmission"][rx], expected["comparison"], plan.test)
        fields.update({f"{rx}_{k}": v for k, v in metrics.items()})
    return fields


def _condition(plan: Plan, power: float, pending: list[tuple[Path, Record]], device: str) -> None:
    split = data.load_span_split(plan.dataset_id, power, "test")
    references: dict[str, list[np.ndarray]] = {}
    lock = gpu_lock if torch.device(device).type == "cuda" else contextlib.nullcontext
    for path, expected in pending:
        method = expected["method"]
        source = expected["provenance"]
        model = load_frozen(source) if "checkpoint" in source else None
        with lock():
            started = time.perf_counter()
            link, record = runner._test_record(method, TRACK, split, plan.channel, device, source)
            record["comparison"] = expected["comparison"]
            record["provenance"]["device"] = device
            if model is not None and model.kind == "link" and link.n_spans != 20:
                record.update(status="unavailable", reason=DISTANCE_REASON)
            else:
                if model is None:
                    factory = physics.factory_for(method)
                else:
                    build = LinkMap if model.kind == "link" else surrogate_factory
                    factory = build(model.to(device), source["scale"], source["batch_positions"])
                    if model.requires_power:
                        record["condition_power_mw"] = 10 ** (power / 10)
                # Whole-link methods regenerate the launch from the seed as in common.
                wave = replace(split, x=np.empty(0)) if isinstance(factory, LinkMap) else split
                received = runner.waveform_metrics(
                    factory, wave, link, range(1, link.n_spans + 1), record
                )
                if not references:
                    references = {
                        rx: runner.recover_reference(split, link, rx) for rx in runner.RECEIVERS
                    }
                record.update(
                    status="complete",
                    fixed_dbp=fixed_dbp(plan.channel, power).to_dict(),
                    transmission=runner.transmission_metrics(
                        received,
                        split,
                        link,
                        references.items(),
                        unpaired=record["comparison"] == "unpaired",
                    ),
                )
                del received, factory
            del model, link
            if torch.device(device).type == "cuda":
                torch.cuda.empty_cache()
            record["runtime_s"] = time.perf_counter() - started
        validate(record, expected, plan)
        runner._write_json(path, record, exclusive=True)
        print(record["status"], path, flush=True)


def evaluate(methods: Sequence[str], device: str) -> None:
    sources = {name: checkpoint(name) for name in methods}
    for plan in plans():
        for power in plan.test.powers_dbm:
            pending = []
            for name, source in sources.items():
                path = plan.path(name, power)
                expected = identity(plan, power, name, source)
                if path.exists() or path.is_symlink():
                    validate(json.loads(path.read_text()), expected, plan)
                    print("skip", path, flush=True)
                else:
                    pending.append((path, expected))
            if pending:
                _condition(plan, power, pending, device)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    generate_args = actions.add_parser("generate")
    evaluate_args = actions.add_parser("evaluate")
    report_args = actions.add_parser("summarize")
    for cmd in (generate_args, evaluate_args):
        cmd.add_argument("--device", default="cuda")
    for cmd in (evaluate_args, report_args):
        cmd.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    report_args.add_argument("--out", type=Path, default=Path("reports/forward/generalization"))
    args = parser.parse_args(argv)
    if args.action == "generate":
        generate(args.device)
    elif args.action == "evaluate":
        evaluate(args.methods, args.device)
    else:
        from optical_comm.forward.generalization_summary import summarize

        summarize(args.methods, args.out)


if __name__ == "__main__":
    main()
