"""Split-step error of a plan's teacher against the paper's finer fixed step.

The teachers use the 0.05 degree phase rule with a distance cap, which is far
cheaper than the fixed step of the wide-band papers. This check propagates one
training frame with both, on the same ASE, and refuses the plan when the
difference is not negligible against the accuracy the study compares. It never
reads a test seed, a stored teacher or a model.

Equal steps ``h`` add up spurious four-wave mixing once its phase mismatch over
one step reaches ``2 pi``. Three waves inside an occupied bandwidth ``B`` reach at
most ``|beta2| (2 pi B)^2``, for products that fall next to the band. The longest
step without any such resonance is ``1 / (2 pi |beta2| B^2)``: 13 m for 747 GHz and
135 m for 233 GHz. Products inside the band start to resonate at four times that.
"""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

from optical_comm.data.generation import frame_seed
from optical_comm.evaluation.metrics import snr_db
from optical_comm.forward import evaluate
from optical_comm.forward.link import ForwardLink
from optical_comm.simulation.config import ChannelConfig

if TYPE_CHECKING:
    from optical_comm.forward.paper import PaperPlan


def longest_step_km(channel: ChannelConfig) -> float:
    """First resonance of spurious four-wave mixing between equal steps, over the WDM band."""
    signal = channel.signal
    band_ghz = (signal.n_channels - 1) * signal.channel_spacing_ghz
    band_ghz += (1 + signal.rolloff) * signal.symbol_rate_gbaud
    return 1e-3 / (2 * math.pi * abs(channel.beta2) * (band_ghz * 1e9) ** 2)


@dataclass(frozen=True)
class StepRule:
    """The power with the largest error, the paper's fixed step and the accepted errors."""

    power_dbm: float
    fine_step_km: float
    max_nmse: float
    basis: str
    max_snr_db: float | None = None  # centre-channel SNR difference after each receiver
    receivers: Sequence[str] = ()


@torch.no_grad()
def compare_steps(plan: PaperPlan, rule: StepRule, device: str) -> dict[str, Any]:
    """Full-band NMSE after every span, both fields starting from the same launch."""
    started = time.perf_counter()
    symbols = plan.dataset.splits["train"].symbols
    fine_channel = plan.channel.with_overrides({"ssfm": {"max_step_km": rule.fine_step_km}})
    teacher = ForwardLink.build(plan.channel, rule.power_dbm, symbols, device)
    fine = ForwardLink.build(fine_channel, rule.power_dbm, symbols, device)
    if fine.steps.size < 2 * teacher.steps.size:
        raise ValueError("the fine grid must have at least twice the teacher's steps")
    key = max(plan.training.powers_dbm)
    seed = frame_seed(plan.dataset.seed_root("train"), "train", key, 0)
    _, tx, x = fine.launch(seed)
    errors = evaluate.SpanErrors(range(1, fine.n_spans + 1))
    fields = errors.advance(fine, teacher.reference_span, seed, x, x, 0, fine.n_spans)
    nmse = [row["nmse"] for row in errors.report()["chained"]]
    passed = all(v is not None and v <= rule.max_nmse for v in nmse)
    snr = {}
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
            passed &= snr[name] is not None and abs(snr[name]) <= rule.max_snr_db
    return {
        "study_id": plan.study,
        "channel_hash": plan.channel.config_hash(),
        "power_dbm": rule.power_dbm,
        "n_symbols": symbols,
        "teacher_steps_per_span": int(teacher.steps.size),
        "teacher_max_step_km": float(teacher.steps.max()) / 1000,
        "fine_steps_per_span": int(fine.steps.size),
        "fine_step_km": rule.fine_step_km,
        "longest_step_km": longest_step_km(plan.channel),
        "nmse_by_span": nmse,
        "nmse_one_span": nmse[0],
        "nmse_link": nmse[-1],
        "max_nmse": rule.max_nmse,
        "delta_snr_db": snr,
        "max_snr_db": rule.max_snr_db,
        "basis": rule.basis,
        "passed": passed,
        "device": device,
        "runtime_s": time.perf_counter() - started,
    }
