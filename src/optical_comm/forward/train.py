"""Select and train one learned span or whole-link map at mixed powers (README §5).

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
from typing import TYPE_CHECKING, Any, BinaryIO, ClassVar, Literal

import numpy as np
import torch
from torch import Tensor, nn

from optical_comm.data.storage import default_dataset_root, load_config_mapping, read_manifest
from optical_comm.experiments import runner as experiment_runner
from optical_comm.forward import data, runner
from optical_comm.forward.evaluate import (
    received_fields,
    received_nmse,
    recovered_symbols,
    seed_of,
    symbol_metrics,
    waveform_errors,
)
from optical_comm.forward.link import ForwardLink
from optical_comm.forward.models import MODELS, build_model
from optical_comm.forward.models.base import (
    SpanContext,
    SpanSurrogate,
    cyclic_windows,
    field_to_steps,
    steps_to_field,
)
from optical_comm.forward.models.bilstm import Seq2SeqSpan
from optical_comm.forward.models.overall import CGAN, DirectBiLSTM, ScalarCGAN
from optical_comm.forward.models.pino import PINOSpan
from optical_comm.forward.models.ssfm import span_parameters
from optical_comm.forward.models.transformer import ScalarOFDMTransformerSpan
from optical_comm.forward.paper_studies import STUDIES
from optical_comm.forward.pino_training import Launches
from optical_comm.forward.single_polarization import polarizations
from optical_comm.forward.surrogate import (
    LinkMap,
    chain_count,
    launch_powers_mw,
    linear_ase,
    predict_steps,
    surrogate_factory,
    to_target,
)
from optical_comm.forward.terminal_training import TerminalFrames
from optical_comm.simulation.config import ChannelConfig, load_channel_config
from optical_comm.training.schedulers import WarmupCosine

if TYPE_CHECKING:
    from optical_comm.forward.paper import PaperPlan

type TrainingSpans = Literal["all"] | list[int]

SEQ_MODELS = ("seq2seq", "param_seq2seq", "staged_seq2seq", "coded_seq2seq")
# Their configs carry the fibre constants and scale of the channel they are trained on.
PHYSICS_MODELS = ("learned_ssfm", "learned_ssfm_link", "ssfm_fno", "pino", "pino_link")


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
        if self.model in ("learned_ssfm", "learned_ssfm_link", "seno_samples"):
            if self.pads or self.windows or not self.steps or min(self.steps) < 1:
                raise ValueError(
                    f"{self.model} needs positive step counts without window or pad grids"
                )
            grid = [dict(self.config, steps=k) for k in self.steps]
            if self.model != "learned_ssfm_link":
                return grid
            # The config lists the sharing rules to compare.
            return [dict(config, shared=shared) for config in grid for shared in config["shared"]]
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
        if self.model in ("fno", "fno_sp", "kno", "ssfm_fno"):
            if self.windows or self.pads:
                raise ValueError("full-frame operators have a fixed training crop")
            return [dict(self.config)]
        if self.model in (*SEQ_MODELS, "pino", "pino_sp", "pino_link"):
            if self.windows or not self.pads or min(self.pads) < 0:
                raise ValueError("block models need non-negative padding candidates")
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
    polarizations: ClassVar[int] = 2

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
        """Root mean power of one polarization that carries a signal."""
        mean_w = 1e-3 * sum(self.scale_powers_mw) / len(self.scale_powers_mw)
        return math.sqrt(mean_w / self.polarizations)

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


class ScalarTrainingConfig(TrainingConfig):
    """Single-polarization plans: the whole nominal power is in X."""

    polarizations: ClassVar[int] = 1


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
    spans: int = 1  # rows of one frame

    @property
    def n_symbols(self) -> int:
        return self.inputs.shape[1]

    @property
    def positions(self) -> int:
        return self.inputs.shape[0] * self.inputs.shape[1]

    def power_mw(self) -> Tensor:
        """Nominal launch powers, in the same order as the rows of inputs."""
        powers = launch_powers_mw(self.powers, self.inputs.device)
        return powers.repeat_interleave(len(self.inputs) // len(self.powers))

    def one_span(self, generator: torch.Generator) -> tuple[int, Examples]:
        """A training span drawn at random, and the rows of all frames at that span."""
        k = int(torch.randint(self.spans, (1,), device=self.inputs.device, generator=generator))
        rows = slice(k, None, self.spans)
        return k, Examples(self.inputs[rows], self.targets[rows], self.powers)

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


def check_training_spans(spans: TrainingSpans, n_spans: int) -> None:
    if spans == "all":
        return
    if (
        not isinstance(spans, list)
        or not spans
        or any(type(i) is not int or not 0 <= i < n_spans for i in spans)
        or len(set(spans)) != len(spans)
    ):
        raise ValueError("training_spans must be 'all' or distinct zero-based span indices")


def load_examples(
    dataset_id: str,
    split: str,
    cfg: TrainingConfig,
    channel: ChannelConfig,
    *,
    fdd: bool,
    device: str,
    root: Path | None = None,
    training_spans: TrainingSpans = "all",
) -> Examples:
    """Store only normalized float32 inputs and targets on the training device."""
    if split not in ("train", "val"):
        raise ValueError("only train and val are available for fitting")
    check_training_spans(training_spans, channel.fiber.n_spans)
    wanted = list(range(channel.fiber.n_spans))
    if split == "train" and training_spans != "all":
        wanted = training_spans
    spans = len(wanted)
    sps, pols = channel.signal.sps_sim, polarizations(channel)
    for i, power in enumerate(cfg.powers_dbm):
        teacher = data.load_span_split(
            dataset_id, power, split, root=root, arrays=("x", "y"), partial_spans=True
        )
        if teacher.meta["channel_hash"] != channel.config_hash():
            raise ValueError("channel config changed since the dataset was generated")
        frames, stored_spans, _, samples = teacher.x.shape
        kept = teacher.meta["stored_spans"]
        link = ForwardLink.build(channel, power, samples // sps, device)
        rows = frames * spans
        shape = (len(cfg.powers_dbm) * rows, link.n_symbols, 2 * pols * sps)
        if i == 0:
            inputs = torch.empty(shape, device=device, dtype=torch.float32)
            targets = torch.empty_like(inputs)
        if (
            shape != inputs.shape
            or teacher.x.shape != teacher.y.shape
            or stored_spans != len(kept)
            or not set(wanted) <= set(kept)
        ):
            raise ValueError("inconsistent teacher shapes across powers or spans")
        selected = [kept.index(span) for span in wanted]
        # The shared propagator accepts a single field with both rows. Copy
        # one frame at a time from the read-only arrays, keeping its FFT precision.
        for frame in range(frames):
            start = i * rows + frame * spans
            x = torch.tensor(teacher.x[frame, selected], device=device, dtype=link.propagator.dtype)
            y = torch.tensor(teacher.y[frame, selected], device=device, dtype=link.propagator.dtype)
            x = (x[:, :pols] / cfg.scale).to(torch.complex64)
            inputs[start : start + spans] = field_to_steps(x, sps)
            for k in range(spans):
                t = to_target(link, y[k], fdd) / cfg.scale
                targets[start + k] = field_to_steps(t[:pols].to(torch.complex64), sps)
    return Examples(inputs, targets, cfg.powers_dbm, spans)


@dataclass(frozen=True)
class LinkValidation:
    """Keep validation references in memory, isolated from the test-only symbol cache."""

    scale: float
    frames: list[tuple[data.SpanSplit, ForwardLink, float | None]]

    @property
    def n_symbols(self) -> int:
        return self.frames[0][0].n_symbols

    def score(self, model: SpanSurrogate, batch_positions: int) -> dict[str, Any]:
        factory = LinkMap(model, self.scale, batch_positions)
        values = {}
        # The paper of the scalar CGAN compares Eq. (7), so its checkpoints are ranked by it.
        by_power = isinstance(model, ScalarCGAN)
        by_snr = factory.unpaired and not by_power
        for split, link, reference_snr in self.frames:
            fields = received_fields(factory, split, link)
            if by_power:
                value = waveform_errors(fields, split.x_rx)["power_nmse"]
            elif by_snr:
                snr = _dbp_snr(fields, split, link)
                if reference_snr is None:
                    raise ValueError("CGAN needs a validation DBP reference")
                value = abs(snr - reference_snr)
            else:
                value = received_nmse(fields, split)
            if not math.isfinite(value):
                raise FloatingPointError("non-finite link validation")
            values[str(link.launch_power_dbm)] = value
        if by_snr:
            return {"score": sum(values.values()) / len(values), "abs_delta_snr_db": values}
        logs = [math.log10(max(r, sys.float_info.min)) for r in values.values()]
        name = "received_power_nmse" if by_power else "received_nmse"
        return {"score": sum(logs) / len(logs), name: values}


def _dbp_snr(fields: Sequence[np.ndarray], split: data.SpanSplit, link: ForwardLink) -> float:
    symbols = [recovered_symbols(y, split.tx_symbols[i], link, "dbp") for i, y in enumerate(fields)]
    snr = symbol_metrics(symbols, split)["snr_db"]
    if snr is None or not math.isfinite(snr):
        raise FloatingPointError("undefined validation DBP SNR")
    return float(snr)


def _link_teachers(
    dataset_id: str,
    split: str,
    cfg: TrainingConfig,
    channel: ChannelConfig,
    device: str,
    root: Path | None,
) -> Iterator[tuple[data.SpanSplit, ForwardLink]]:
    for power in cfg.powers_dbm:
        teacher = data.load_span_split(
            dataset_id, power, split, root=root, arrays=("tx_symbols", "x_rx", "tx_bits")
        )
        if teacher.meta["channel_hash"] != channel.config_hash():
            raise ValueError("channel config changed since the dataset was generated")
        yield teacher, ForwardLink.build(channel, power, teacher.n_symbols, device)


def load_link_validation(
    dataset_id: str,
    cfg: TrainingConfig,
    channel: ChannelConfig,
    device: str,
    root: Path | None = None,
    *,
    cgan: bool,
) -> LinkValidation:
    """Use validation only, including the precise DBP reference for CGAN."""
    validation = LinkValidation(cfg.scale, [])
    for teacher, link in _link_teachers(dataset_id, "val", cfg, channel, device, root):
        ref = _dbp_snr(list(teacher.x_rx), teacher, link) if cgan else None
        validation.frames.append((teacher, link, ref))
    return validation


def _link_examples(
    dataset_id: str,
    cfg: TrainingConfig,
    channel: ChannelConfig,
    device: str,
    root: Path | None,
    *,
    cgan: bool,
) -> tuple[Examples, LinkValidation]:
    """The stored symbols and seed reproduce x0, even without any saved span fields."""
    inputs: list[Tensor] = []
    targets: list[Tensor] = []
    for teacher, link in _link_teachers(dataset_id, "train", cfg, channel, device, root):
        for frame, item in enumerate(teacher.meta["frames"]):
            seed = seed_of(item["seed"])
            _, symbols, x = link.launch(seed)
            if not np.array_equal(symbols, teacher.tx_symbols[frame]):
                raise ValueError("seed does not reproduce the stored symbols")
            y = link.propagator.to_tensor(teacher.x_rx[frame].astype(np.complex128))
            if not cgan:
                y = y - linear_ase(link, [link.ase(seed, k) for k in range(link.n_spans)])
            for rows, field in ((inputs, x), (targets, y)):
                signal = (field[: link.polarizations] / cfg.scale).to(torch.complex64)
                rows.append(field_to_steps(signal, channel.signal.sps_sim))
    # The scalar CGAN is not ranked by its SNR and needs no DBP reference.
    dbp = cgan and polarizations(channel) == 2
    validation = load_link_validation(dataset_id, cfg, channel, device, root, cgan=dbp)
    return Examples(torch.stack(inputs), torch.stack(targets), cfg.powers_dbm), validation


def _step(network: nn.Module, optimizer: torch.optim.Optimizer, clip: float) -> None:
    norm = nn.utils.clip_grad_norm_(network.parameters(), clip)
    if not math.isfinite(float(norm)):
        raise FloatingPointError("non-finite gradient norm")
    optimizer.step()


def _adversarial_loss(
    model: CGAN,
    x: Tensor,
    target: Tensor,
    discriminator: nn.Module,
    optimizer: torch.optim.Optimizer,
    clip: float,
) -> tuple[Tensor, Tensor]:
    """One D step, followed by the differentiable G objective on the same batch."""
    condition = model.condition(x)
    fake = model(x)
    real_pair = torch.cat((condition, target[:, 0]), dim=1)
    fake_pair = torch.cat((condition, fake[:, 0]), dim=1)
    discriminator.train().requires_grad_(True)
    optimizer.zero_grad(set_to_none=True)
    real_logits, fake_logits = discriminator(torch.cat((real_pair, fake_pair.detach()))).chunk(2)

    # Soft-label log likelihood in logits, including Yang's labels above 1.
    def cross_entropy(logits: Tensor, low: float, high: float) -> Tensor:
        labels = torch.empty_like(logits).uniform_(low, high)
        return (nn.functional.softplus(logits) - labels * logits).mean()

    d_loss = cross_entropy(real_logits, 0.7, 1.2) + cross_entropy(fake_logits, 0, 0.3)
    d_loss.backward()
    _step(discriminator, optimizer, clip)
    discriminator.eval().requires_grad_(False)
    adversarial = nn.functional.logsigmoid(-discriminator(fake_pair)).mean()
    l1 = (fake - target).abs().sum(dim=-1).mean()
    return adversarial + model.config.l1_weight * l1, d_loss.detach()


def _direct_backward(model: DirectBiLSTM, x: Tensor, target: Tensor) -> Tensor:
    """Accumulate one full-batch mean before clipping and a single Adam step."""
    total = x.new_zeros(())
    for start in range(0, len(x), model.windows_per_pass):
        batch = slice(start, start + model.windows_per_pass)
        loss = (
            nn.functional.mse_loss(model(x[batch]), target[batch], reduction="sum") / target.numel()
        )
        loss.backward()
        total += loss.detach()
    return total


def _nmse(model: SpanSurrogate, val: Examples, batch_positions: int) -> list[float]:
    """Span errors per power, pooled over its rows before division."""
    predicted = predict_steps(
        model,
        val.inputs,
        batch_positions,
        power_mw=val.power_mw() if model.requires_power else None,
    )

    def energy(x: Tensor) -> Tensor:
        return x.reshape(len(val.powers), -1).square().sum(dim=1, dtype=torch.float64)

    return (energy(predicted - val.targets) / energy(val.targets)).tolist()


@torch.no_grad()
def validate(
    model: SpanSurrogate, val: Examples | LinkValidation | TerminalFrames, batch_positions: int
) -> dict[str, Any]:
    """Evaluate the declared selection metric in the inference context."""
    if isinstance(val, LinkValidation):
        return val.score(model, batch_positions)
    model.eval()
    ratios = (
        val.nmse(model) if isinstance(val, TerminalFrames) else _nmse(model, val, batch_positions)
    )
    if not all(math.isfinite(r) for r in ratios):
        raise FloatingPointError("non-finite validation NMSE")
    # Keep records JSON-serializable even for an exact zero-error test double.
    score = sum(math.log10(max(r, sys.float_info.min)) for r in ratios) / len(ratios)
    return {"score": score, "nmse": dict(zip(map(str, val.powers), ratios, strict=True))}


def validation_matches(expected: dict[str, Any], check: dict[str, Any]) -> bool:
    """The reload tolerance applies to the pooled score and every individual power."""
    return (
        check.keys() == expected.keys()
        and math.isfinite(expected["score"])
        and math.isclose(expected["score"], check["score"], abs_tol=1e-6)
        and all(
            values.keys() == check[metric].keys()
            and all(
                math.isfinite(value)
                and math.isclose(value, check[metric][power], rel_tol=1e-6, abs_tol=1e-12)
                for power, value in values.items()
            )
            for metric, values in expected.items()
            if metric != "score"
        )
    )


def load_best(path: Path | BinaryIO, device: str = "cpu") -> tuple[SpanSurrogate, dict[str, Any]]:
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
    train: Examples | Launches | TerminalFrames
    val: Examples | LinkValidation | TerminalFrames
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
            "context": asdict(_inference_context(model, self.val.n_symbols)),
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
            model.start_stage(stage == "transfer", cfg.initial_block)
        ctx = model.context()
        power_mw = (
            self.train.power_mw()
            if model.requires_power and isinstance(self.train, Examples)
            else None
        )
        later = None
        examples = self.train
        epoch = None
        if isinstance(model, ScalarOFDMTransformerSpan) and isinstance(examples, Examples):
            # N. Zhang 2022: every epoch covers the positions of one training span.
            epoch = max(1, examples.positions // examples.spans // cfg.batch_positions)
            by_span = [0] * examples.spans
        warmup = 0 if stage == "transfer" else round(budget * cfg.warmup_fraction)
        schedule = WarmupCosine(rate, warmup, budget)
        optimizer = torch.optim.Adam(model.parameters(), lr=rate)
        if isinstance(model, CGAN):
            discriminator = model.discriminator().to(self.train.inputs.device)
            d_optimizer = torch.optim.Adam(
                discriminator.parameters(), lr=model.config.discriminator_lr
            )
        record: dict[str, Any] = {
            "stage": stage,
            "config": asdict(model.config),
            "learning_rate": rate,
            "block": ctx.out,
            "budget": budget,
            "updates": 0,
        }
        if epoch is not None:
            record["epochs_by_span"] = by_span
        self.summary["candidates" if candidate else "stages"].append(record)
        started = time.perf_counter()
        device = self.train.inputs.device
        physics_start = started
        gpu_start = None
        if isinstance(model, PINOSpan) and device.type == "cuda":
            gpu_start = torch.cuda.Event(enable_timing=True)
            gpu_end = torch.cuda.Event(enable_timing=True)
            gpu_start.record(torch.cuda.current_stream(device))
            record["physics_gpu_s"] = 0.0

        def finish_physics_interval() -> None:
            # Count even a partial interval on failure, but never validation or saving.
            if gpu_start is not None:
                gpu_end.record(torch.cuda.current_stream(device))
                gpu_end.synchronize()
                record["physics_gpu_s"] += gpu_start.elapsed_time(gpu_end) / 1000
            elapsed = time.perf_counter() - physics_start
            record["physics_training_s"] = record.get("physics_training_s", 0.0) + elapsed

        stale = 0
        for step in range(1, budget + 1):
            try:
                # Yang 2021 gives one constant rate for both networks.
                lr = rate if isinstance(model, ScalarCGAN) else schedule.lr_at(step - 1)
                optimizer.param_groups[0]["lr"] = lr
                optimizer.zero_grad(set_to_none=True)
                if isinstance(model, PINOSpan):
                    assert isinstance(self.train, Launches)
                    cycle, offset = divmod(step - 1, model.config.refresh)
                    if offset == 0 and self.train.links[0].n_spans > 1:
                        later = self.train.rollout(model, cfg.batch_positions, cycle)
                    x = self.train.sample(model, later, cfg.batch_positions, generator)
                    residual, boundary = model.losses(x, generator)
                    loss = residual + boundary
                    loss.backward()
                elif isinstance(self.train, TerminalFrames):
                    loss = self.train.loss(model, cfg.batch_positions, generator)
                    loss.backward()
                else:
                    assert isinstance(self.train, Examples)
                    if epoch is not None and (step - 1) % epoch == 0:
                        k, examples = self.train.one_span(generator)
                        by_span[k] += 1
                    assert isinstance(examples, Examples)
                    x, target = examples.sample(
                        ctx, cfg.batch_positions, generator, power_mw=power_mw
                    )
                    if isinstance(model, CGAN):
                        loss, d_loss = _adversarial_loss(
                            model, x, target, discriminator, d_optimizer, cfg.grad_clip
                        )
                        loss.backward()
                    elif isinstance(model, DirectBiLSTM):
                        loss = _direct_backward(model, x, target)
                    else:
                        loss = model.loss(_training_output(model, x, ctx), target)
                        loss.backward()
                _step(model, optimizer, cfg.grad_clip)
            except Exception:
                if isinstance(model, PINOSpan):
                    finish_physics_interval()
                raise
            record["updates"] = step
            if not candidate:
                self.summary["updates"] += 1
            expired = time.perf_counter() >= deadline
            due = not candidate and self.summary["updates"] % cfg.validation_interval == 0
            if not (due or step == budget or expired):
                continue

            if isinstance(model, PINOSpan):
                finish_physics_interval()
                record.update(
                    residual_mse=float(residual.detach()),
                    boundary_mse=float(boundary.detach()),
                )
            validation = validate(model, self.val, cfg.batch_positions)
            if isinstance(model, CGAN):
                record["discriminator_loss"] = float(d_loss)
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
                    "validation_block": _inference_context(model, self.val.n_symbols).out,
                }
            )
            if "stop_reason" in record:
                break
            model.train()
            physics_start = time.perf_counter()
            if gpu_start is not None:
                gpu_start.record(torch.cuda.current_stream(device))
        return record

    def fit(self) -> SpanSurrogate:
        cfg = self.cfg
        device = self.train.inputs.device
        seq = self.spec.model in SEQ_MODELS
        budget = cfg.first_stage_budget() if seq else cfg.max_updates
        if seq:
            block = self.spec.config["block"]
            # Stage 2 trains on the inference block unless the model names its own.
            trained = self.spec.config.get("transfer_block", block)
            if (
                min(block, trained) < 1
                or cfg.batch_positions % trained
                or self.val.n_symbols % block
            ):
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
            raise FloatingPointError("no candidate has finite validation metric")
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
        return self.reload()

    def score(self, model: SpanSurrogate) -> dict[str, Any]:
        return validate(model, self.val, self.cfg.batch_positions)

    def reload(self) -> SpanSurrogate:
        """The best checkpoint, after it reproduced its recorded validation."""
        device = str(self.train.inputs.device)
        loaded, info = load_best(self.directory / "best.pt", device)
        check = self.score(loaded)
        expected = self.summary["best"]["validation"]
        matches = info == self.summary["best"] and validation_matches(expected, check)
        self.summary["reload_check"] = {"matched": matches, "validation": check}
        if not matches:
            raise RuntimeError("reloaded best disagrees with recorded validation")
        return loaded


def check_q_blocks(spec: ModelSpec, manifest: dict[str, Any], sps: int) -> None:
    """Q frames are not counted, but the windows of the model must tile them exactly."""
    symbols = manifest["config"]["splits"]["test"]["symbols"]
    with torch.random.fork_rng(devices=[]):  # only the layout matters, not the weights
        models = [build_model(spec.model, config, sps).eval() for config in spec.candidates()]
    blocks = {model.context().out for model in models if model.kind != "field"}
    if any(symbols % block for block in blocks):
        raise ValueError(
            f"{manifest['dataset_id']}: Q frames of {symbols} symbols are not a multiple of the "
            f"output block {sorted(blocks)} of {spec.name}"
        )


@contextlib.contextmanager
def _training_run(directory: Path, *, track: str | None = None) -> Iterator[None]:
    """Keep the hourly mirror out until setup, training and optional evaluation finish."""
    directory.mkdir(parents=True, exist_ok=False)
    path = directory / "run_status.json"
    record = {"run": directory.name, "started": experiment_runner._now()}
    if track is not None:
        record["track"] = track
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
    paper: PaperPlan | None = None,
) -> dict[str, Any]:
    """One run, one GPU lock including selection, reload and optional test evaluation."""
    name = run or spec.name
    runner.check_run_path(track, name)
    if paper is not None and (
        track != "paper"
        or not evaluate
        or q_dataset_id is not None
        or (spec, cfg, dataset_id) != (paper.model, paper.training, paper.dataset_id)
    ):
        raise ValueError("paper runs require the matching plan and its own evaluation data")
    if q_dataset_id is not None and not evaluate:
        raise ValueError("--q-dataset requires --evaluate")
    directory = (root or runner.outputs_root()) / track / name
    lock: contextlib.AbstractContextManager[Any] = contextlib.nullcontext()
    if torch.device(device).type == "cuda":
        lock = experiment_runner.gpu_lock()
    with lock, _training_run(directory, track=track if paper else None):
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
            if paper is not None:
                summary.update(study=paper.study, training_spans=paper.training_spans)
                runner._write_json(directory / "config.json", paper.resolved())
            manifest = read_manifest((dataset_root or default_dataset_root()) / dataset_id)
            if paper is None:
                channel = load_channel_config(manifest["config"]["channel"])
                if evaluate:
                    runner.check_common_test(manifest, channel)
            else:
                channel = paper.channel
                if (
                    manifest["dataset_id"] != dataset_id
                    or manifest["config"] != paper.dataset.content()
                    or manifest["channel_hash"] != channel.config_hash()
                ):
                    raise ValueError("teacher manifest does not match the paper plan")
            summary["sps"] = channel.signal.sps_sim
            if spec.model in PHYSICS_MODELS:
                params = span_parameters(channel, cfg.scale)
                spec = replace(spec, config=dict(spec.config, physics=params))
            if q_dataset_id is not None:
                q_manifest = read_manifest((dataset_root or default_dataset_root()) / q_dataset_id)
                check_q_blocks(spec, q_manifest, channel.signal.sps_sim)
            train: Examples | Launches | TerminalFrames
            val: Examples | LinkValidation | TerminalFrames
            if spec.model == "pino":
                train = Launches.build(
                    data.ForwardDatasetConfig.from_mapping(manifest["config"]),
                    channel,
                    cfg.powers_dbm,
                    cfg.scale,
                    device,
                )
                val = load_examples(
                    dataset_id, "val", cfg, channel, fdd=False, device=device, root=dataset_root
                )
            elif spec.model == "pino_link":
                # Launch signals only. The teacher of the validation split ranks checkpoints.
                spans = [
                    ForwardLink.build(
                        channel.with_overrides({"fiber": {"n_spans": 1}}),
                        power,
                        spec.config["launch_symbols"],
                        device,
                    )
                    for power in cfg.powers_dbm
                ]
                train = Launches.launch(spans, manifest["config"]["root_seed"], 1, cfg.scale)
                val = load_examples(
                    dataset_id, "val", cfg, channel, fdd=False, device=device, root=dataset_root
                )
            elif MODELS[spec.model][0].kind == "link":
                cgan = issubclass(MODELS[spec.model][0], CGAN)
                train, val = _link_examples(
                    dataset_id, cfg, channel, device, dataset_root, cgan=cgan
                )
            elif spec.model == "learned_ssfm_link":
                train, val = (
                    TerminalFrames.load(
                        dataset_id,
                        split,
                        cfg.powers_dbm,
                        cfg.scale,
                        channel,
                        device,
                        dataset_root,
                    )
                    for split in ("train", "val")
                )
            else:
                config_type = MODELS[spec.model][1]
                fdd = config_type(**spec.config).fdd
                train, val = (
                    load_examples(
                        dataset_id,
                        split,
                        cfg,
                        channel,
                        fdd=fdd,
                        training_spans=paper.training_spans if paper else "all",
                        device=device,
                        root=dataset_root,
                    )
                    for split in ("train", "val")
                )
            summary["train_positions"] = train.positions
            if spec.model == "pino_link":
                from optical_comm.forward.transfer_training import LinkTrainer

                trainer: _Trainer = LinkTrainer(spec, cfg, train, val, directory, summary)
            else:
                trainer = _Trainer(spec, cfg, train, val, directory, summary)
            model = trainer.fit()
            del trainer
            del train, val
            summary["epochs"] = (
                summary["updates"] * cfg.batch_positions / summary["train_positions"]
            )
            summary["wall_time_s"] = time.perf_counter() - started
            runner._write_json(path, summary)
            if evaluate:
                if paper is not None and not paper.supports_evaluation:
                    summary["evaluation_status"] = "not_implemented"
                    raise NotImplementedError(f"研究{paper.study} の研究固有評価は未実装")
                factory = (
                    LinkMap(model, cfg.scale, cfg.batch_positions)
                    if model.kind == "link"
                    else surrogate_factory(model, cfg.scale, cfg.batch_positions)
                )
                if paper is not None:
                    study = STUDIES[paper.study]
                    # Same as the training powers unless a study keeps its own test split.
                    for power in paper.dataset.splits["test"].powers_dbm:
                        study.evaluate(
                            paper,
                            name,
                            factory,
                            power,
                            device=device,
                            root=root,
                            dataset_root=dataset_root,
                            measure_time=measure_time,
                            provenance={"checkpoint": "best.pt", **summary["best"]},
                        )
                    if study.status is not None:
                        summary["evaluation_status"] = study.status
                        runner._write_json(path, summary)
                    return summary
                test_symbols = manifest["config"]["splits"]["test"]["symbols"]
                count = chain_count(model, test_symbols, model.sps, channel.fiber.n_spans)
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
