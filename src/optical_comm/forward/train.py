"""Select and train one learned span map on the mixed-power teacher (README §5).

    python -m optical_comm.forward.train --config fdd_bilstm --dataset <id> \
        --track common --device cuda --evaluate [--q-dataset <id>]
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import sys
import time
import traceback
from collections.abc import Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn

from optical_comm.data.storage import default_dataset_root, load_config_mapping, read_manifest
from optical_comm.experiments import runner as experiment_runner
from optical_comm.forward import data, runner
from optical_comm.forward.link import ForwardLink
from optical_comm.forward.models import build_model
from optical_comm.forward.models.base import (
    SpanContext,
    SpanSurrogate,
    cyclic_windows,
    field_to_steps,
    steps_to_field,
)
from optical_comm.forward.models.bilstm import Seq2SeqSpan
from optical_comm.forward.models.ssfm import span_parameters
from optical_comm.forward.surrogate import (
    chain_count,
    launch_powers_mw,
    predict_steps,
    surrogate_factory,
    to_target,
)
from optical_comm.simulation.config import ChannelConfig, load_channel_config
from optical_comm.training.schedulers import WarmupCosine

SEQ_MODELS = ("seq2seq", "param_seq2seq")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    model: str
    config: dict[str, Any]
    windows: Sequence[int] = ()
    pads: Sequence[int] = ()
    changes_from_paper: Sequence[str] = ()
    assumptions: Sequence[str] = ()
    steps: Sequence[int] = ()

    def candidates(self) -> list[dict[str, Any]]:
        if self.model == "learned_ssfm":
            if self.pads or self.windows or not self.steps or min(self.steps) < 1:
                raise ValueError("Learned SSFM needs positive step counts")
            return [dict(self.config, steps=k) for k in self.steps]
        if self.model == "seno":
            if (
                self.pads
                or not self.steps
                or min(self.steps) < 1
                or not self.windows
                or any(w < 9 or w % 2 == 0 for w in self.windows)
            ):
                raise ValueError("SENO needs positive step counts and odd windows >= 9")
            return [
                dict(self.config, steps=k, half_window=w // 2)
                for k in self.steps
                for w in self.windows
            ]
        if self.steps:
            raise ValueError("step candidates are only for Learned SSFM and SENO")
        if self.model in ("fno", "kno", "ssfm_fno"):
            if self.windows or self.pads:
                raise ValueError("full-frame operators have a fixed training crop")
            return [dict(self.config)]
        if self.model in SEQ_MODELS:
            if self.windows or not self.pads or min(self.pads) < 0:
                raise ValueError("Seq2Seq needs non-negative padding candidates")
            return [dict(self.config, pad=m) for m in self.pads]
        if self.pads or not self.windows or any(w < 1 or w % 2 == 0 for w in self.windows):
            raise ValueError("single-output models need positive odd window lengths")
        return [dict(self.config, half_window=w // 2) for w in self.windows]


@dataclass(frozen=True)
class TrainingConfig:
    seed: int
    powers_dbm: Sequence[float]
    scale_powers_mw: Sequence[float]
    batch_positions: int
    learning_rates: Sequence[float]
    candidate_updates: int
    max_updates: int
    time_limit_s: float
    validation_interval: int
    patience: int
    grad_clip: float
    warmup_fraction: float
    initial_block: int
    transfer_fraction: float
    transfer_min_updates: int
    transfer_lr_ratio: float

    def __post_init__(self) -> None:
        if len(set(self.powers_dbm)) != len(self.powers_dbm) or len(self.powers_dbm) != len(
            self.scale_powers_mw
        ):
            raise ValueError("need one nominal power per distinct training power")
        if not self.powers_dbm or not self.learning_rates or not 0 <= self.warmup_fraction < 1:
            raise ValueError("invalid powers, learning rates or warmup fraction")
        positive = (
            *self.scale_powers_mw,
            *self.learning_rates,
            self.batch_positions,
            self.candidate_updates,
            self.max_updates,
            self.time_limit_s,
            self.validation_interval,
            self.patience,
            self.grad_clip,
            self.initial_block,
            self.transfer_fraction,
            self.transfer_min_updates,
            self.transfer_lr_ratio,
        )
        if any(not math.isfinite(v) or v <= 0 for v in positive):
            raise ValueError("training budgets, scales and rates must be positive and finite")

    @property
    def scale(self) -> float:
        mean_w = 1e-3 * sum(self.scale_powers_mw) / len(self.scale_powers_mw)
        return math.sqrt(mean_w / 2)

    def transfer_updates(self, first: int) -> int:
        return max(self.transfer_min_updates, round(first * self.transfer_fraction))

    def first_stage_budget(self) -> int:
        """Largest k=16 budget leaving room for the k=512 transfer within the common cap."""
        first = self.max_updates - self.transfer_min_updates
        while first > 0 and first + self.transfer_updates(first) > self.max_updates:
            first -= 1
        if first < 1:
            raise ValueError("max_updates is too small for both Seq2Seq stages")
        return first


def load_model_spec(path: str | Path) -> ModelSpec:
    return ModelSpec(**load_config_mapping(path, "forward/model")[0])


def load_training_config(path: str | Path = "common") -> TrainingConfig:
    return TrainingConfig(**load_config_mapping(path, "forward/training")[0])


@dataclass(frozen=True)
class Examples:
    """Rows are (power, frame, span) in that order. Time never wraps across rows."""

    inputs: Tensor
    targets: Tensor
    powers: Sequence[float]

    @property
    def positions(self) -> int:
        return self.inputs.shape[0] * self.inputs.shape[1]

    def power_mw(self) -> Tensor:
        """Nominal launch powers, in the same order as the rows of inputs."""
        powers = launch_powers_mw(self.powers, self.inputs.device)
        return powers.repeat_interleave(len(self.inputs) // len(self.powers))

    def sample(
        self,
        ctx: SpanContext,
        positions: int,
        generator: torch.Generator,
        *,
        power_mw: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        if positions % ctx.out:
            raise ValueError("batch_positions must be divisible by the output block length")
        rows, symbols, _ = self.inputs.shape
        size = (positions // ctx.out,)
        device = self.inputs.device
        series = torch.randint(rows, size, device=device, generator=generator)
        starts = torch.randint(symbols, size, device=device, generator=generator)
        indices = torch.stack((series, starts), dim=1)
        return (
            cyclic_windows(self.inputs, indices, ctx, power_mw),
            cyclic_windows(self.targets, indices, SpanContext(0, ctx.out, 0)),
        )


def load_examples(
    dataset_id: str,
    split: str,
    cfg: TrainingConfig,
    channel: ChannelConfig,
    *,
    fdd: bool,
    device: str,
    root: Path | None = None,
) -> Examples:
    """Store only normalized float32 inputs and targets on the training device."""
    if split not in ("train", "val"):
        raise ValueError("only train and val are available for fitting")
    sps = channel.signal.sps_sim
    for i, power in enumerate(cfg.powers_dbm):
        teacher = data.load_span_split(dataset_id, power, split, root=root, arrays=("x", "y"))
        if teacher.meta["channel_hash"] != channel.config_hash():
            raise ValueError("channel config changed since the dataset was generated")
        frames, spans, _, samples = teacher.x.shape
        link = ForwardLink.build(channel, power, samples // sps, device)
        rows = frames * spans
        if i == 0:
            shape = (len(cfg.powers_dbm) * rows, link.n_symbols, 4 * sps)
            inputs = torch.empty(shape, device=device, dtype=torch.float32)
            targets = torch.empty_like(inputs)
        if (
            shape != (len(cfg.powers_dbm) * rows, link.n_symbols, 4 * sps)
            or teacher.x.shape != teacher.y.shape
            or spans != link.n_spans
        ):
            raise ValueError("inconsistent teacher shapes across powers or spans")
        # The shared propagator accepts a single dual-polarization field. Copy
        # one frame at a time from the read-only arrays, keeping its FFT precision.
        for frame in range(frames):
            start = i * rows + frame * spans
            x = torch.tensor(teacher.x[frame], device=device, dtype=link.propagator.dtype)
            y = torch.tensor(teacher.y[frame], device=device, dtype=link.propagator.dtype)
            inputs[start : start + spans] = field_to_steps((x / cfg.scale).to(torch.complex64), sps)
            for k in range(spans):
                t = to_target(link, y[k], fdd) / cfg.scale
                targets[start + k] = field_to_steps(t.to(torch.complex64), sps)
    return Examples(inputs, targets, cfg.powers_dbm)


@torch.no_grad()
def validate(model: SpanSurrogate, val: Examples, batch_positions: int) -> dict[str, Any]:
    """Full one-step energy ratio per power, evaluated with the inference context."""
    model.eval()
    predicted = predict_steps(
        model,
        val.inputs,
        batch_positions,
        power_mw=val.power_mw() if model.requires_power else None,
    )

    def energy(x: Tensor) -> Tensor:
        return x.reshape(len(val.powers), -1).square().sum(dim=1, dtype=torch.float64)

    ratios = (energy(predicted - val.targets) / energy(val.targets)).tolist()
    if not all(math.isfinite(r) for r in ratios):
        raise FloatingPointError("non-finite validation NMSE")
    # Keep records JSON-serializable even for an exact zero-error test double.
    score = sum(math.log10(max(r, sys.float_info.min)) for r in ratios) / len(ratios)
    return {"score": score, "nmse": dict(zip(map(str, val.powers), ratios, strict=True))}


def load_best(path: Path, device: str = "cpu") -> tuple[SpanSurrogate, dict[str, Any]]:
    """Rebuild a fresh model in the stored inference context, independent of the YAML files."""
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = build_model(checkpoint["model"], checkpoint["config"], checkpoint["sps"]).to(device)
    model.load_state_dict(checkpoint.pop("state_dict"))
    model.eval()
    if asdict(_inference_context(model, checkpoint["context"]["out"])) != checkpoint["context"]:
        raise ValueError("checkpoint inference context mismatch")
    return model, checkpoint


def _inference_context(model: SpanSurrogate, symbols: int) -> SpanContext:
    return SpanContext(0, symbols, 0) if model.kind == "field" else model.context()


def _training_output(model: SpanSurrogate, x: Tensor, ctx: SpanContext) -> Tensor:
    if model.kind == "window":
        return model(x)
    # Every row has its own FFT period, including both margins. Only the
    # central block counts towards the output budget and contributes to MSE.
    predicted = model(steps_to_field(x, model.sps))
    return field_to_steps(predicted, model.sps)[:, ctx.left : ctx.left + ctx.out]


@dataclass
class _Trainer:
    spec: ModelSpec
    cfg: TrainingConfig
    train: Examples
    val: Examples
    directory: Path
    summary: dict[str, Any]

    def log(self, event: dict[str, Any]) -> None:
        with (self.directory / "train_log.jsonl").open("a") as handle:
            handle.write(json.dumps(event, allow_nan=False) + "\n")

    def new_model(self, config: dict[str, Any]) -> SpanSurrogate:
        torch.manual_seed(self.cfg.seed)
        return build_model(self.spec.model, config, self.summary["sps"]).to(
            self.train.inputs.device
        )

    def checkpoint(
        self, model: SpanSurrogate, stage: str, rate: float, validation: dict[str, Any]
    ) -> bool:
        """Keep one global best across both stages, always at the inference block length."""
        info = {
            "model": model.name,
            "config": asdict(model.config),
            "sps": model.sps,
            "scale": self.cfg.scale,
            "context": asdict(_inference_context(model, self.val.inputs.shape[1])),
            "stage": stage,
            "updates": self.summary["updates"],
            "learning_rate": rate,
            "validation": validation,
        }
        best = self.summary.get("best")
        improved = best is None or validation["score"] < best["validation"]["score"]
        payload = {**info, "state_dict": model.state_dict()}
        for name in ("last.pt", "best.pt") if improved else ("last.pt",):
            tmp = self.directory / "tmp" / name
            torch.save(payload, tmp)
            tmp.replace(self.directory / name)
        if improved:
            self.summary["best"] = info
        return improved

    def stage(
        self,
        model: SpanSurrogate,
        stage: str,
        rate: float,
        budget: int,
        generator: torch.Generator,
        deadline: float = math.inf,
    ) -> dict[str, Any]:
        cfg = self.cfg
        candidate = stage == "candidate"
        model.train()
        if isinstance(model, Seq2SeqSpan):
            model.set_block(model.config.block if stage == "transfer" else cfg.initial_block)
        ctx = model.context()
        power_mw = self.train.power_mw() if model.requires_power else None
        warmup = 0 if stage == "transfer" else round(budget * cfg.warmup_fraction)
        schedule = WarmupCosine(rate, warmup, budget)
        optimizer = torch.optim.Adam(model.parameters(), lr=rate)
        record: dict[str, Any] = {
            "stage": stage,
            "config": asdict(model.config),
            "learning_rate": rate,
            "block": ctx.out,
            "budget": budget,
            "updates": 0,
        }
        self.summary["candidates" if candidate else "stages"].append(record)
        started = time.perf_counter()
        stale = 0
        for step in range(1, budget + 1):
            lr = schedule.lr_at(step - 1)
            optimizer.param_groups[0]["lr"] = lr
            x, target = self.train.sample(ctx, cfg.batch_positions, generator, power_mw=power_mw)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(_training_output(model, x, ctx), target)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            if not math.isfinite(float(norm)):
                raise FloatingPointError("non-finite gradient norm")
            optimizer.step()
            record["updates"] = step
            if not candidate:
                self.summary["updates"] += 1
            expired = time.perf_counter() >= deadline
            due = not candidate and self.summary["updates"] % cfg.validation_interval == 0
            if not (due or step == budget or expired):
                continue

            validation = validate(model, self.val, cfg.batch_positions)
            record["validation"] = validation
            if not candidate:
                improved = self.checkpoint(model, stage, rate, validation)
                stale = 0 if improved else stale + 1
            record["wall_time_s"] = time.perf_counter() - started
            record["epochs"] = step * cfg.batch_positions / self.train.positions
            if time.perf_counter() >= deadline:
                record["stop_reason"] = "time_limit"
            elif stale >= cfg.patience:
                record["stop_reason"] = "early_stopping"
            elif step == budget:
                record["stop_reason"] = "max_updates"
            self.log(
                {
                    **record,
                    "main_updates": self.summary["updates"],
                    "lr": lr,
                    "loss": float(loss.detach()),
                    "validation_block": _inference_context(model, self.val.inputs.shape[1]).out,
                }
            )
            if "stop_reason" in record:
                break
            model.train()
        return record

    def fit(self) -> SpanSurrogate:
        cfg = self.cfg
        device = self.train.inputs.device
        seq = self.spec.model in SEQ_MODELS
        budget = cfg.first_stage_budget() if seq else cfg.max_updates
        if seq:
            block = self.spec.config["block"]
            if block < 1 or cfg.batch_positions % block or self.val.inputs.shape[1] % block:
                raise ValueError("Seq2Seq block must divide batch_positions and validation length")
        for config in self.spec.candidates():
            for rate in cfg.learning_rates:
                # Matched initialization and sampled positions across trials.
                try:
                    self.stage(
                        self.new_model(config),
                        "candidate",
                        rate,
                        cfg.candidate_updates,
                        torch.Generator(device=device).manual_seed(cfg.seed),
                    )
                except FloatingPointError as exc:
                    failed = self.summary["candidates"][-1]
                    failed.update(stop_reason="diverged", exception=str(exc))
                    self.log(failed)
        viable = [c for c in self.summary["candidates"] if "validation" in c]
        if not viable:
            raise FloatingPointError("no candidate has finite validation NMSE")
        chosen = min(viable, key=lambda c: c["validation"]["score"])
        self.summary["selected"] = chosen
        rate = chosen["learning_rate"]

        # Main training starts fresh. Reserve room for transfer under both common caps.
        model = self.new_model(chosen["config"])
        generator = torch.Generator(device=device).manual_seed(cfg.seed)
        started = time.perf_counter()
        deadline = started + cfg.time_limit_s
        first = self.stage(
            model,
            "main",
            rate,
            budget,
            generator,
            started + cfg.time_limit_s * budget / cfg.max_updates,
        )
        best_path = self.directory / "best.pt"
        if seq and time.perf_counter() < deadline:
            model, _ = load_best(best_path, str(device))
            self.stage(
                model,
                "transfer",
                rate * cfg.transfer_lr_ratio,
                cfg.transfer_updates(first["updates"]),
                generator,
                deadline,
            )
        last = self.summary["stages"][-1]
        self.summary.update(
            main_wall_time_s=time.perf_counter() - started,
            stop_reason="time_limit"
            if last["stop_reason"] == "time_limit"
            else first["stop_reason"],
            possibly_unconverged=first["stop_reason"] != "early_stopping"
            or last["stop_reason"] == "time_limit",
        )
        loaded, info = load_best(best_path, str(device))
        check = validate(loaded, self.val, cfg.batch_positions)
        expected = self.summary["best"]["validation"]
        matches = (
            info == self.summary["best"]
            and math.isclose(expected["score"], check["score"], abs_tol=1e-6)
            and all(
                math.isclose(value, check["nmse"][power], rel_tol=1e-6, abs_tol=1e-12)
                for power, value in expected["nmse"].items()
            )
        )
        self.summary["reload_check"] = {"matched": matches, "validation": check}
        if not matches:
            raise RuntimeError("reloaded best disagrees with recorded validation")
        return loaded


@contextlib.contextmanager
def _training_run(directory: Path) -> Iterator[None]:
    """Keep the hourly mirror out until setup, training and optional evaluation finish."""
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / "run_status.json"
    record = {"run": directory.name, "started": experiment_runner._now()}
    runner._write_json(path, {**record, "status": "running"})
    try:
        yield
    except BaseException as exc:
        runner._write_json(
            path,
            {
                **record,
                "status": "failed",
                "finished": experiment_runner._now(),
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            },
        )
        raise
    else:
        runner._write_json(
            path, {**record, "status": "complete", "finished": experiment_runner._now()}
        )


def run_training(
    spec: ModelSpec,
    cfg: TrainingConfig,
    dataset_id: str,
    *,
    device: str = "cuda",
    track: str = "common",
    run: str | None = None,
    root: Path | None = None,
    dataset_root: Path | None = None,
    evaluate: bool = False,
    q_dataset_id: str | None = None,
    measure_time: bool = True,
) -> dict[str, Any]:
    """One run, one GPU lock including selection, reload and optional test evaluation."""
    name = run or spec.name
    if (
        not track
        or Path(track).is_absolute()
        or ".." in Path(track).parts
        or Path(name).name != name
        or name in ("", "..")
    ):
        raise ValueError("expected a relative track and a single run name")
    if "run_status.json" in (*Path(track).parts, name):
        raise ValueError("run_status.json is reserved for the mirror status file")
    if q_dataset_id is not None and not evaluate:
        raise ValueError("--q-dataset requires --evaluate")
    directory = (root or runner.outputs_root()) / track / name
    lock: contextlib.AbstractContextManager[Any] = contextlib.nullcontext()
    if torch.device(device).type == "cuda":
        lock = experiment_runner.gpu_lock()
    with lock, _training_run(directory):
        (directory / "tmp").mkdir()
        started = time.perf_counter()
        summary: dict[str, Any] = {
            **runner._git(),
            "torch": str(torch.__version__),
            "device": device,
            "run": name,
            "track": track,
            "dataset_id": dataset_id,
            "model": asdict(spec),
            "training": asdict(cfg),
            "scale": cfg.scale,
            "candidates": [],
            "stages": [],
            "updates": 0,
            "exception": None,
        }
        path = directory / "train_summary.json"
        try:
            manifest = read_manifest((dataset_root or default_dataset_root()) / dataset_id)
            channel = load_channel_config(manifest["config"]["channel"])
            summary["sps"] = channel.signal.sps_sim
            if spec.model in ("learned_ssfm", "ssfm_fno"):
                params = span_parameters(channel, cfg.scale)
                spec = replace(spec, config=dict(spec.config, physics=params))
            train, val = (
                load_examples(
                    dataset_id,
                    split,
                    cfg,
                    channel,
                    fdd=spec.config["fdd"],
                    device=device,
                    root=dataset_root,
                )
                for split in ("train", "val")
            )
            summary["train_positions"] = train.positions
            model = _Trainer(spec, cfg, train, val, directory, summary).fit()
            del train, val
            summary["epochs"] = (
                summary["updates"] * cfg.batch_positions / summary["train_positions"]
            )
            summary["wall_time_s"] = time.perf_counter() - started
            runner._write_json(path, summary)
            if evaluate:
                test_symbols = manifest["config"]["splits"]["test"]["symbols"]
                count = chain_count(model, test_symbols, model.sps, channel.fiber.n_spans)
                factory = surrogate_factory(model, cfg.scale, cfg.batch_positions)
                for power in cfg.powers_dbm:
                    runner.evaluate_method(
                        name,
                        factory,
                        dataset_id,
                        power,
                        track=track,
                        count=count,
                        device=device,
                        root=root,
                        dataset_root=dataset_root,
                        q_dataset_id=q_dataset_id,
                        measure_time=measure_time,
                        provenance={"checkpoint": "best.pt", **summary["best"]},
                    )
        except Exception as exc:
            summary.setdefault("stop_reason", "exception")
            summary.setdefault("wall_time_s", time.perf_counter() - started)
            summary["exception"] = f"{type(exc).__name__}: {exc}"
            if "train_positions" in summary:
                summary["epochs"] = (
                    summary["updates"] * cfg.batch_positions / summary["train_positions"]
                )
            runner._write_json(path, summary)
            raise
        return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", required=True, help="forward/model name or YAML path")
    parser.add_argument("--training", default="common", help="forward/training name or YAML path")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--track", default="common")
    parser.add_argument("--run", help="new output directory name (default: model spec name)")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--q-dataset")
    parser.add_argument("--no-timing", action="store_true")
    args = parser.parse_args(argv)
    cfg = load_training_config(args.training)
    if args.seed is not None:
        cfg = replace(cfg, seed=args.seed)
    summary = run_training(
        load_model_spec(args.config),
        cfg,
        args.dataset,
        track=args.track,
        run=args.run,
        device=args.device,
        evaluate=args.evaluate,
        q_dataset_id=args.q_dataset,
        measure_time=not args.no_timing,
    )
    print(json.dumps({k: summary[k] for k in ("run", "stop_reason", "updates", "best")}))


if __name__ == "__main__":
    main()
