"""Check the steps, generate teachers or train and evaluate one original-paper plan (#78)."""

from __future__ import annotations

import argparse
import contextlib
import json
import shlex
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch

from optical_comm.data.storage import (
    MANIFEST_NAME,
    default_dataset_root,
    load_config_mapping,
    read_manifest,
    repo_root,
)
from optical_comm.experiments.runner import gpu_lock
from optical_comm.forward import complexity, data, runner, train
from optical_comm.forward.models import MODELS
from optical_comm.forward.models.ssfm import span_parameters
from optical_comm.forward.paper_studies import STUDIES
from optical_comm.forward.single_polarization import SCALAR, SECTION
from optical_comm.forward.teacher_steps import compare_steps, record_holds
from optical_comm.simulation.channels import AnyChannelConfig, load_channel
from optical_comm.simulation.ofdm.config import OfdmChannelConfig


@dataclass(frozen=True)
class PaperPlan:
    study: int
    channel: AnyChannelConfig
    dataset: data.ForwardDatasetConfig
    model: train.ModelSpec
    training: train.TrainingConfig
    training_spans: train.TrainingSpans
    source: dict[str, Any]

    @property
    def supports_evaluation(self) -> bool:
        return self.study in STUDIES

    @property
    def dataset_id(self) -> str:
        return data.dataset_id_for(self.dataset, self.channel)

    @property
    def step_check_powers(self) -> tuple[float, ...]:
        """Lowest and highest power of the precise SSFM, in teachers and the evaluation."""
        used = [p for split in self.dataset.splits.values() for p in split.powers_dbm]
        if (sweep := STUDIES[self.study].test_sweep) is not None:
            used += sweep(self)
        return tuple(sorted({min(used), max(used)}))

    def resolved(self) -> dict[str, Any]:
        """Keep the base/override choices as well as all defaults used for this run."""
        config_type = MODELS[self.model.model][1]
        candidates = self.model.candidates()
        if self.model.model in train.PHYSICS_MODELS:
            for candidate in candidates:
                candidate["physics"] = span_parameters(self.channel, self.training.scale)
        return {
            "track": "paper",
            "study": self.study,
            "channel": self.channel.to_dict(),
            "channel_hash": self.channel.config_hash(),
            "dataset": self.dataset.content(),
            "dataset_id": self.dataset_id,
            "model": asdict(self.model),
            "candidates": [asdict(config_type(**cfg)) for cfg in candidates],
            "training": asdict(self.training),
            "training_spans": self.training_spans,
            "source": self.source,
        }


def read_plan(name: str | Path) -> tuple[dict[str, Any], Path]:
    """A plan with ``base`` takes every section that it leaves out from that plan.

    The base is the name of a repository plan. It also names the channel and the dataset directory,
    so a path is refused like in a run name."""
    values, path = load_config_mapping(name, "forward/paper")
    if "base" in values:
        base = values["base"]
        runner.check_run_path("paper", base)
        path_of_base = repo_root() / "configs/forward/paper" / f"{base}.yaml"
        shared, _ = load_config_mapping(path_of_base, "forward/paper")
        if "base" in shared or values.get("study", shared["study"]) != shared["study"]:
            raise ValueError(f"base {base!r} must be a plan of the same study without a base")
        values = {**shared, **values}
    return values, path


def load_plan(name: str | Path) -> PaperPlan:
    values, path = read_plan(name)
    study = values["study"]
    model = train.ModelSpec(**values["model"])
    if (
        values["track"] != "paper"
        or study not in STUDIES
        or model.model not in STUDIES[study].models
    ):
        raise ValueError("unsupported paper track, study or model")
    runner.check_run_path("paper", model.name)
    dataset = data.ForwardDatasetConfig.from_mapping(values["dataset"], source=str(path))
    owner = values.get("base", model.name)  # a baseline shares the teachers of its base plan
    if dataset.channel != f"paper_{owner}" or dataset.name != f"fwd_{dataset.channel}":
        raise ValueError("expected paper_<name> channel and fwd_paper_<name> dataset")
    ch, fit = values["channel"], values["training"]
    channel = load_channel(ch["base"]).with_overrides(ch["overrides"], dataset.channel)
    if isinstance(channel, OfdmChannelConfig) is not STUDIES[study].ofdm:
        raise ValueError(f"study {study}: {ch['base']} has the wrong waveform")
    # The common channel description refers to its original rate, grid and length.
    channel = replace(channel, description="")
    training = replace(train.load_training_config(fit["base"]), **fit["overrides"])
    if SECTION in ch:
        if "gamma_per_w_km" in ch["overrides"].get("fiber", {}):
            raise ValueError(f"{SECTION} derives the fibre gamma. Do not override it as well")
        channel = SCALAR[type(channel)].wrap(channel, ch[SECTION])
        training = train.ScalarTrainingConfig(**vars(training))
    spans = values["training_spans"]
    train.check_training_spans(spans, channel.fiber.n_spans)
    powers = tuple(training.powers_dbm)
    # A study with its own test split checks that split itself.
    paired = [k for k in dataset.splits if k != "test" or not STUDIES[study].test_sweep]
    stored = not STUDIES[study].link_teacher

    def complete(name: str) -> bool:
        split = dataset.splits[name]
        # Training files may leave out the spans that the training does not read.
        kept = stored and name == "train" and split.store_spans == tuple(spans)
        return (kept or split.store_spans is stored) and split.powers_dbm == powers

    needed = set(data.SPLITS) - ({"train"} if STUDIES[study].unpaired else set())
    if (
        set(dataset.splits) != needed
        or not all(map(complete, paired))
        or len({data.power_dir(p) for p in powers}) != len(powers)
    ):
        kind = "span teachers" if stored else "received fields without span teachers"
        raise ValueError(
            f"paper plans need {kind} at all training powers in {sorted(needed)} and no other split"
        )
    if STUDIES[study].count_link and not all(
        complexity.countable_fft(s.symbols * channel.signal.sps_sim)
        for s in dataset.splits.values()
    ):
        raise ValueError(
            f"study {study} counts multiplications and needs power-of-two frames, in samples too"
        )
    plan = PaperPlan(study, channel, dataset, model, training, spans, values)
    STUDIES[study].check(plan)
    return plan


def _lock(device: str) -> contextlib.AbstractContextManager[Any]:
    return gpu_lock() if torch.device(device).type == "cuda" else contextlib.nullcontext()


def check_steps(plan: PaperPlan, device: str) -> dict[str, Any]:
    """Fail when the teacher's step error is not negligible for this study."""
    rule = STUDIES[plan.study].step_rule
    if rule is None:
        raise ValueError(f"study {plan.study} has no teacher step check")
    with _lock(device):
        record = compare_steps(plan, rule, device)
    print(json.dumps(record), flush=True)
    if not record["passed"]:
        failed = [point["power_dbm"] for point in record["points"] if not point["passed"]]
        raise RuntimeError(
            f"study {plan.study}: the teacher step error is above the limit at {failed} dBm"
        )
    return record


def _step_check(plan: PaperPlan, device: str) -> dict[str, Any] | None:
    """The passing record that these teachers need, from their manifest or from a new check."""
    rule = STUDIES[plan.study].step_rule
    if rule is None:
        return None
    directory = default_dataset_root() / plan.dataset_id
    if (directory / MANIFEST_NAME).is_file():
        record = read_manifest(directory).get("step_check")
        if record_holds(plan, rule, record):
            print(f"step check of {plan.dataset_id} already passed", flush=True)
            return record
    return check_steps(plan, device)


def generate(plan: PaperPlan, device: str) -> str:
    # Finish the check, and release its GPU lock, before any teacher file or directory.
    step_check = _step_check(plan, device)
    source = shlex.quote(data._relative(plan.dataset.source))
    return data.generate(
        plan.dataset,
        device=device,
        channel=plan.channel,
        regenerate=f"python -m optical_comm.forward.paper --plan {source} generate"
        f" --device {shlex.quote(device)}",
        file_lock=lambda: _lock(device),
        step_check=step_check,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, help="forward/paper name or YAML path")
    parser.add_argument("action", choices=("check-steps", "generate", "train"))
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    plan = load_plan(args.plan)
    if args.action == "check-steps":
        check_steps(plan, args.device)
        return
    if args.action == "generate":
        print(json.dumps({"dataset_id": generate(plan, args.device)}))
        return
    summary = train.run_training(
        plan.model,
        plan.training,
        plan.dataset_id,
        track="paper",
        device=args.device,
        evaluate=True,
        paper=plan,
    )
    print(json.dumps({k: summary[k] for k in ("run", "stop_reason", "updates", "best")}))


if __name__ == "__main__":
    main()
