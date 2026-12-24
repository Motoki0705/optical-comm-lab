"""Split-step error of a plan's teacher against the paper's finer fixed step.

The teachers use the 0.05 degree phase rule with a distance cap, which is far
cheaper than the fixed step of the wide-band papers. This check propagates one
training frame with both, on the same ASE, and refuses the plan when the
difference is not negligible against the accuracy the study compares. It never
reads a test seed, a stored teacher or a model. ``paper.generate`` requires a
passing record before it writes any teacher and keeps it in the manifest.

The step grid follows the launch power: a lower power has longer steps, so a small
error at a high power does not bound the error at a low one. The check therefore
runs at the lowest and the highest power at which the plan uses the precise SSFM
(``PaperPlan.step_check_powers``), and every one of them must pass. When the evaluation
leaves the teachers' channel, for a longer link or another peak power, the rule names
the channels to check (``StepRule.channels``), and every one of them must pass as well.

Equal steps ``h`` add up spurious four-wave mixing once its phase mismatch over
one step reaches ``2 pi``. Three waves inside an occupied bandwidth ``B`` reach at
most ``|beta2| (2 pi B)^2``, for products that fall next to the band. The longest
step without any such resonance is ``1 / (2 pi |beta2| B^2)``: 13 m for 747 GHz and
135 m for 233 GHz. Products inside the band start to resonate at four times that.
"""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from optical_comm.data.generation import frame_seed
from optical_comm.evaluation.metrics import snr_db
from optical_comm.forward import evaluate
from optical_comm.forward.link import ForwardLink
from optical_comm.simulation.channels import AnyChannelConfig
from optical_comm.simulation.ofdm.config import OfdmChannelConfig

if TYPE_CHECKING:
    from optical_comm.forward.paper import PaperPlan


def longest_step_km(channel: AnyChannelConfig) -> float:
    """First resonance of spurious four-wave mixing between equal steps, over the WDM band."""
    signal = channel.signal
    band_ghz = (signal.n_channels - 1) * signal.channel_spacing_ghz
    if isinstance(channel, OfdmChannelConfig):
        band_ghz += channel.ofdm.occupied_bandwidth_hz / 1e9
    else:
        band_ghz += (1 + signal.rolloff) * signal.symbol_rate_gbaud
    return 1e-3 / (2 * math.pi * abs(channel.beta2) * (band_ghz * 1e9) ** 2)


@dataclass(frozen=True)
class StepRule:
    """The paper's fixed step and the accepted errors. The plan gives the powers."""

    fine_step_km: float
    max_nmse: float
    basis: str
    max_snr_db: float | None = None  # centre-channel SNR difference after each receiver
    receivers: Sequence[str] = ()
    n_symbols: int | None = None  # a shorter frame than the teachers', stored as ``n_symbols``
    # Overrides of the plan's channel, each of them checked. Empty: the teachers' channel only.
    channels: Sequence[Mapping[str, Mapping[str, Any]]] = ()


def _symbols(plan: PaperPlan, rule: StepRule) -> int:
    """Frame length of the teachers unless the rule names its own. Unpaired studies have no
    training teacher."""
    if rule.n_symbols is not None:
        return rule.n_symbols
    splits = plan.dataset.splits
    return splits["train" if "train" in splits else "val"].symbols


def _launch_seed(plan: PaperPlan) -> np.random.SeedSequence:
    key = max(plan.training.powers_dbm)
    return frame_seed(plan.dataset.seed_root("train"), "train", key, 0)


def _conditions(plan: PaperPlan, rule: StepRule) -> dict[str, Any]:
    """What a record must share with a plan, in the form that JSON returns."""
    seed = _launch_seed(plan)
    rule = replace(rule, n_symbols=_symbols(plan, rule))
    limits = asdict(rule) | {"channels": list(rule.channels)}
    if not rule.channels:
        del limits["channels"]  # records of the other studies have no such entry
    return {
        "study_id": plan.study,
        "channel_hash": plan.channel.config_hash(),
        "n_symbols": rule.n_symbols,
        "launch_seed": {"entropy": str(seed.entropy), "spawn_key": list(seed.spawn_key)},
        "powers_dbm": list(plan.step_check_powers),
        **limits,
        "receivers": list(rule.receivers),
    }


def _points(plan: PaperPlan, rule: StepRule) -> list[tuple[PaperPlan, dict[str, Any]]]:
    """The plan on every channel to check, with what identifies the point in the record."""
    return [
        (
            replace(plan, channel=plan.channel.with_overrides(change)) if change else plan,
            {"power_dbm": power, **({"channel": change} if change else {})},
        )
        for change in rule.channels or ({},)
        for power in plan.step_check_powers
    ]


def _within_limits(
    rule: StepRule, nmse: Sequence[float | None], snr: Mapping[str, float | None]
) -> bool:
    if not all(v is not None and v <= rule.max_nmse for v in nmse):
        return False
    limit = rule.max_snr_db
    return limit is None or (
        snr.keys() == set(rule.receivers)
        and all(v is not None and abs(v) <= limit for v in snr.values())
    )


def record_holds(plan: PaperPlan, rule: StepRule, record: Mapping[str, Any] | None) -> bool:
    """Whether a stored record still answers for this plan. ``passed`` alone does not."""
    if not record or record.get("passed") is not True:
        return False
    points, expected = record.get("points", ()), _points(plan, rule)
    return (
        all(record.get(key) == value for key, value in _conditions(plan, rule).items())
        and len(points) == len(expected)
        and all(
            {key: point.get(key) for key in ("power_dbm", "channel") if key in point} == label
            and len(point.get("nmse_by_span", ())) == checked.channel.fiber.n_spans
            and _within_limits(rule, point["nmse_by_span"], point.get("delta_snr_db", {}))
            for point, (checked, label) in zip(points, expected, strict=True)
        )
    )


def compare_steps(plan: PaperPlan, rule: StepRule, device: str) -> dict[str, Any]:
    """The same seed at every power and channel of the plan's check. One failure fails it."""
    points = [
        {**label, **_compare_at(checked, rule, label["power_dbm"], device)}
        for checked, label in _points(plan, rule)
    ]
    return {
        **_conditions(plan, rule),
        "longest_step_km": longest_step_km(plan.channel),
        "points": points,
        "passed": all(point["passed"] for point in points),
        "device": device,
        "runtime_s": sum(point["runtime_s"] for point in points),
    }


@torch.no_grad()
def _compare_at(plan: PaperPlan, rule: StepRule, power_dbm: float, device: str) -> dict[str, Any]:
    """Full-band NMSE after every span, both fields starting from the same launch."""
    started = time.perf_counter()
    symbols = _symbols(plan, rule)
    fine_channel = plan.channel.with_overrides({"ssfm": {"max_step_km": rule.fine_step_km}})
    teacher = ForwardLink.build(plan.channel, power_dbm, symbols, device)
    fine = ForwardLink.build(fine_channel, power_dbm, symbols, device)
    if fine.steps.size < 2 * teacher.steps.size:
        raise ValueError(
            f"the fine grid must have at least twice the teacher's steps, found {fine.steps.size} "
            f"against {teacher.steps.size}. Lower fine_step_km of the study's step rule together "
            "with the teacher's distance cap. The reference is then finer than the paper's step"
        )
    seed = _launch_seed(plan)
    _, tx, x = fine.launch(seed)
    errors = evaluate.SpanErrors(range(1, fine.n_spans + 1))
    fields = errors.advance(fine, teacher.reference_span, seed, x, x, 0, fine.n_spans)
    nmse = [row["nmse"] for row in errors.report()["chained"]]
    snr: dict[str, float | None] = {}
    if rule.max_snr_db is not None and None not in fields:
        window = evaluate.eval_positions(symbols, evaluate.GUARD_SYMBOLS)
        for name in rule.receivers:
            a, b = (
                snr_db(
                    evaluate.recovered_symbols(y.cpu().numpy(), tx, fine, name)[:, window],
                    tx[:, window],
                )
                for y in fields
            )
            snr[name] = None if a is None or b is None else b - a
    return {
        "power_dbm": power_dbm,
        "teacher_steps_per_span": int(teacher.steps.size),
        "teacher_max_step_km": float(teacher.steps.max()) / 1000,
        "fine_steps_per_span": int(fine.steps.size),
        "nmse_by_span": nmse,
        "nmse_one_span": nmse[0],
        "nmse_link": nmse[-1],
        "delta_snr_db": snr,
        "passed": _within_limits(rule, nmse, snr),
        "runtime_s": time.perf_counter() - started,
    }
