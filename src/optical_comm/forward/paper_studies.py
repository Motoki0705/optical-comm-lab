"""Paper plan contracts and dispatch, independent of the published report's inventory."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

from optical_comm.forward import evaluate, paper_metrics, runner
from optical_comm.forward.physics import SpanFnFactory
from optical_comm.forward.surrogate import SpanMap, chain_count

if TYPE_CHECKING:
    from optical_comm.forward.paper import PaperPlan


@dataclass(frozen=True)
class Study:
    model: str
    check_plan: Callable[[PaperPlan], None]
    evaluator: Callable[..., dict[str, Any]]
    status: str | None
    count_link: bool = True

    def check(self, plan: PaperPlan) -> None:
        if plan.model.model != self.model:
            raise ValueError(f"study {plan.study} requires {self.model}")
        self.check_plan(plan)

    def evaluate(
        self, plan: PaperPlan, name: str, factory: SpanFnFactory, power: float, **kwargs: Any
    ) -> dict[str, Any]:
        # Also protect callers that construct/replace a plan without load_plan.
        self.check(plan)
        if power not in plan.training.powers_dbm:
            raise ValueError(f"unexpected test power {power} for study {plan.study}")
        if self.count_link and isinstance(factory, SpanMap):
            symbols = plan.dataset.splits["test"].symbols
            kwargs["count"] = chain_count(
                factory.model, symbols, factory.model.sps, plan.channel.fiber.n_spans
            )
        return self.evaluator(name, factory, plan.dataset_id, power, channel=plan.channel, **kwargs)


def _single(
    plan: PaperPlan, *, rate: int, spans: int, powers: tuple[float, ...], ase: bool
) -> None:
    ch = plan.channel
    signal = ch.signal
    if (
        signal.n_channels != 1
        or signal.modulation_order != 16
        or signal.rolloff != 0.1
        or signal.sps_sim != 4
        or signal.symbol_rate_gbaud != rate
        or signal.precompensation_fraction != 0
        or ch.amplifier.ase != ase
        or ch.fiber.span_length_km != 80
        or ch.fiber.n_spans != spans
        or ch.ssfm.max_step_km is None
        or ch.ssfm.max_step_km > 0.1
        or tuple(plan.training.powers_dbm) != powers
        or any(split.powers_dbm != powers for split in plan.dataset.splits.values())
        or plan.training_spans != "all"
    ):
        raise ValueError(
            f"study {plan.study} requires DP-16QAM, {rate} GBd at 4 sps, no precompensation, "
            f"{spans} x 80 km, ASE={ase}, <=0.1 km steps and all spans at {powers} dBm"
        )
    if ase and plan.dataset.splits["test"].symbols <= 2 * evaluate.GUARD_SYMBOLS:
        raise ValueError("no CDC symbols remain after guard removal")


def _seno(plan: PaperPlan) -> None:
    _single(plan, rate=32, spans=1, powers=(5,), ase=False)
    if not plan.model.steps or any(k not in (4, 8) for k in plan.model.steps):
        raise ValueError("study 15 requires 4 or 8 local steps per 80 km")


STUDIES = {
    3: Study(
        "bilstm",
        lambda p: runner.check_full_band(p.channel),
        runner.evaluate_full_band,
        "full_band_nmse",
        count_link=False,
    ),
    9: Study(
        "co_lstm",
        lambda p: runner.check_distance_cdc(p.channel),
        runner.evaluate_distance_cdc,
        "distance_cdc_snr",
    ),
    13: Study("kno", lambda p: None, partial(runner.evaluate_method, track="paper"), None),
    12: Study(
        "ssfm_fno",
        partial(_single, rate=64, spans=30, powers=(0,), ase=True),
        paper_metrics.evaluate_hybrid,
        "coarse_and_corrected_cdc",
    ),
    7: Study(
        "deeponet",
        partial(_single, rate=28, spans=10, powers=(-3, 0, 3), ase=True),
        paper_metrics.evaluate_deeponet,
        "span_nmse_and_cdc",
    ),
    15: Study(
        "seno", _seno, paper_metrics.evaluate_seno, "frozen_generalization", count_link=False
    ),
}
