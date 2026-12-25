"""Frozen common checkpoints on matched, independent test frames (forward §2 and §6).

Run python -m optical_comm.forward.generalization generate, then evaluate, then
summarize. Evaluation publishes each condition atomically. Repeat the same command
after interruption. Conflicting records must be investigated, never replaced.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import re
import shlex
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from optical_comm.data.storage import canonical_json, load_config_mapping, repo_root
from optical_comm.experiments.runner import gpu_lock
from optical_comm.forward import data, physics, runner, summary, train
from optical_comm.forward.evaluate import fixed_dbp
from optical_comm.forward.models import SpanSurrogate
from optical_comm.forward.surrogate import LinkMap, surrogate_factory
from optical_comm.simulation.config import ChannelConfig, load_channel_config

TRACK = "generalization"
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


def checkpoint_pins() -> dict[str, Record]:
    """Use the versioned input list, never a digest or commit inferred from the current run.

    Every method has its commits here, its own or those of the whole list. An evaluation
    commit of None marks weights that wait for their evaluation.
    """
    path = repo_root() / "configs/forward/generalization_checkpoints.yaml"
    listed, _ = load_config_mapping(path, "forward")
    weights = listed.pop("checkpoints")
    pins = {name: {**listed, **weights.get(name, {})} for name in METHODS}
    commits = [pin["training_git_commit"] for pin in pins.values()]
    commits += [c for pin in pins.values() if (c := pin["evaluation_git_commit"]) is not None]
    if set(weights) != set(METHODS) - set(summary.PHYSICS) or not all(
        re.fullmatch("[0-9a-f]{40}", str(commit)) for commit in commits
    ):
        raise ValueError("invalid common checkpoint list")
    return pins


def _verified_bytes(path: Path, size: int, digest: str) -> bytes:
    payload = path.read_bytes()
    if len(payload) != size or hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f"{path}: pinned checkpoint size or SHA-256 mismatch")
    return payload


def checkpoint(method: str) -> Record:
    """Verify run identity before any test access. Never consult common test scores."""
    if method in summary.PHYSICS:
        return {}
    directory = runner.outputs_root() / "common" / method
    path = directory / "best.pt"
    pin = checkpoint_pins()[method]
    _verified_bytes(path, pin["bytes"], pin["sha256"])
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
        and run["git_commit"] == pin["training_git_commit"]
        and run["git_dirty_src"] is False
        and run["exception"] is None
        and run["reload_check"]["matched"] is True
        and canonical_json(run["training"]) == canonical_json(asdict(cfg))
        and cfg.seed == 0
        and spec.name == method
        and best["scale"] == run["scale"] == cfg.scale
        and best["sps"] == 4
    ):
        raise ValueError(f"{method}: inconsistent common training record")
    summary.check_selection(run, spec, cfg, plans()[0].channel)
    return dict(
        checkpoint=str(path.resolve()),
        checkpoint_sha256=pin["sha256"],
        checkpoint_bytes=pin["bytes"],
        training_git_commit=run["git_commit"],
        training_dataset_id=run["dataset_id"],
        seed=cfg.seed,
        scale=best["scale"],
        batch_positions=cfg.batch_positions,
        best=best,
    )


def load_frozen(source: Record) -> SpanSurrogate:
    path = Path(source["checkpoint"])
    payload = _verified_bytes(path, source["checkpoint_bytes"], source["checkpoint_sha256"])
    model, info = train.load_best(io.BytesIO(payload))
    if info != source["best"]:
        raise ValueError(f"{path}: checkpoint metadata mismatch")
    return model


def replay_validation(source: Record, channel: ChannelConfig, device: str) -> Record:
    """Replay the common val split once per pending model, before opening any test file."""
    cfg = train.load_training_config()
    model = load_frozen(source).to(device)
    val: train.Examples | train.LinkValidation
    if model.kind == "link":
        val = train.load_link_validation(
            summary.WAVE, cfg, channel, device, cgan=model.name == "cgan"
        )
    else:
        val = train.load_examples(summary.WAVE, "val", cfg, channel, fdd=model.fdd, device=device)
    measured = train.validate(model, val, cfg.batch_positions)
    if not train.validation_matches(source["best"]["validation"], measured):
        raise ValueError(f"{source['checkpoint']}: validation replay mismatch")
    return measured


def _clean_commit(provenance: Record) -> str:
    commit = provenance.get("git_commit")
    if provenance.get("git_dirty_src") is not False or not re.fullmatch(
        "[0-9a-f]{40}", commit or ""
    ):
        raise ValueError("generalization requires a clean evaluation commit")
    return commit


def evaluation_commits(methods: Sequence[str], current: str | None = None) -> dict[str, str]:
    """The one evaluation version of each method, after a look at every stored record.

    An evaluation passes its own commit: a method with a listed one belongs to that alone.
    Reports may run at a later HEAD, but only with listed commits.
    """
    commits = {name: pin["evaluation_git_commit"] for name, pin in checkpoint_pins().items()}
    for name in methods:
        if current is None and commits[name] is None:
            raise ValueError(f"{name}: the list of checkpoints has no evaluation commit")
        if current is not None and commits[name] not in (None, current):
            raise ValueError(f"{name}: evaluation commit mismatch with the list of checkpoints")
    # Records of other methods are checked too: a subset cannot hide them.
    for path in sorted((runner.outputs_root() / TRACK).glob("*/*/metrics.json")):
        name = path.parents[1].name
        commit = _clean_commit(json.loads(path.read_text())["provenance"])
        if commits[name] is None:
            commits[name] = commit if current is None else current
        if commit != commits[name]:
            raise ValueError(f"{path}: evaluation commit mismatch")
    return commits


def _check_nmse(nmse: float, error: float, signal: float) -> None:
    # JSON preserves the binary64 operands and quotient from ErrorSums.report.
    if not (
        all(type(v) in (int, float) and math.isfinite(v) for v in (nmse, error, signal))
        and error >= 0
        and signal > 0
        and nmse == error / signal
    ):
        raise ValueError("inconsistent NMSE and energy sums")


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


def validate(record: Record, expected: Record, plan: Plan, commit: str) -> Record:
    """Require a complete publication for this exact input, including every span."""
    prov = record["provenance"]
    if _clean_commit(prov) != commit:
        raise ValueError("evaluation commit mismatch")
    if not expected["provenance"].items() <= prov.items():
        raise ValueError("provenance mismatch")
    for key, value in expected.items():
        if key != "provenance" and record.get(key) != value:
            raise ValueError(f"condition mismatch: {key}")
    if "best" in expected["provenance"] and not train.validation_matches(
        expected["provenance"]["best"]["validation"], prov.get("validation_replay", {})
    ):
        raise ValueError("invalid validation replay")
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
        _check_nmse(
            record["received_nmse"],
            record["received_sum_sq_error"],
            record["received_sum_sq_signal"],
        )
    else:
        for key in ("chained", "chained_without_ase"):
            if [r["span"] for r in record[key]] != list(range(1, spans + 1)):
                raise ValueError(f"incomplete {key}")
            for row in record[key]:
                _check_nmse(row["nmse"], row["sum_sq_error"], row["sum_sq_signal"])
    fields = {}
    for rx in runner.RECEIVERS:
        metrics = summary._receiver(record["transmission"][rx], expected["comparison"], plan.test)
        fields.update({f"{rx}_{k}": v for k, v in metrics.items()})
    return fields


def _condition(
    plan: Plan, power: float, pending: list[tuple[Path, Record]], device: str, commit: str
) -> None:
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
            if _clean_commit(record["provenance"]) != commit:
                raise ValueError("evaluation commit changed")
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
        if _clean_commit(runner._git()) != commit:
            raise ValueError("evaluation commit changed")
        validate(record, expected, plan, commit)
        runner._write_json(path, record, exclusive=True)
        print(record["status"], path, flush=True)


def evaluate(methods: Sequence[str], device: str) -> None:
    commit = _clean_commit(runner._git())
    evaluation_commits(methods, commit)
    sources = {name: checkpoint(name) for name in methods}
    jobs = []
    pending_models = set()
    conditions = plans()
    for plan in conditions:
        for power in plan.test.powers_dbm:
            pending = []
            for name, source in sources.items():
                path = plan.path(name, power)
                expected = identity(plan, power, name, source)
                if path.exists() or path.is_symlink():
                    validate(json.loads(path.read_text()), expected, plan, commit)
                    print("skip", path, flush=True)
                else:
                    pending.append(name)
                    if source:
                        pending_models.add(name)
            if pending:
                jobs.append((plan, power, pending))

    lock = gpu_lock if torch.device(device).type == "cuda" else contextlib.nullcontext
    for name in sorted(pending_models):
        source = sources[name]
        with lock():
            source["validation_replay"] = replay_validation(source, conditions[0].channel, device)
            if torch.device(device).type == "cuda":
                torch.cuda.empty_cache()
    for plan, power, names in jobs:
        tasks = [(plan.path(n, power), identity(plan, power, n, sources[n])) for n in names]
        _condition(plan, power, tasks, device, commit)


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
    report_args.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.action == "generate":
        generate(args.device)
    elif args.action == "evaluate":
        evaluate(args.methods, args.device)
    else:
        from optical_comm.forward.generalization_summary import summarize

        default = Path("reports/forward/generalization")
        if set(args.methods) != set(METHODS) and (
            args.out is None or args.out.resolve() == default.resolve()
        ):
            report_args.error("partial --methods requires --out outside the published report")
        summarize(args.methods, args.out or default)


if __name__ == "__main__":
    main()
