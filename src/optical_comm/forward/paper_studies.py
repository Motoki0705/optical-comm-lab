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
    plan: PaperPlan,
    *,
    rate: int,
    spans: int,
    powers: tuple[float, ...],
    ase: bool,
    span_km: int = 80,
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
        or ch.fiber.span_length_km != span_km
        or ch.fiber.n_spans != spans
        or ch.ssfm.max_step_km is None
        or ch.ssfm.max_step_km > 0.1
        or tuple(plan.training.powers_dbm) != powers
        or any(split.powers_dbm != powers for split in plan.dataset.splits.values())
        or plan.training_spans != "all"
    ):
        raise ValueError(
            f"study {plan.study} requires DP-16QAM, {rate} GBd at 4 sps, no precompensation, "
            f"{spans} x {span_km} km, ASE={ase}, <=0.1 km steps and all spans at {powers} dBm"
        )
    if ase and plan.dataset.splits["test"].symbols <= 2 * evaluate.GUARD_SYMBOLS:
        raise ValueError("no CDC symbols remain after guard removal")


# Each name identifies the training power and length of one teacher fibre.
SENO_PLANS = {"seno": (5, 80), "seno_p10": (10, 80), "seno_d120": (5, 120)}


def _seno(plan: PaperPlan) -> None:
    name = plan.model.name
    if name not in SENO_PLANS or plan.channel.name != f"paper_{name}":
        raise ValueError("study 15 requires a named SENO plan and matching channel")
    power, km = SENO_PLANS[name]
    _single(plan, rate=30, spans=1, powers=(power,), ase=False, span_km=km)
    if (
        tuple(plan.model.steps) != (km // 20,)
        or plan.model.windows
        or plan.model.pads
        or plan.model.config.get("window_samples") != 40
        or plan.model.config.get("output_samples") != 16
        or plan.dataset.test_root_seed != 780315
        or plan.dataset.root_seed == plan.dataset.test_root_seed
        or tuple(plan.training.scale_powers_mw) != (10.0 ** (power / 10),)
    ):
        raise ValueError(
            "study 15 requires 20 km steps, 40/16 samples, paired test and fixed scale"
        )


def _learned_link(plan: PaperPlan) -> None:
    _single(plan, rate=32, spans=10, powers=(0,), ase=True)
    config = plan.model.config
    symbols = plan.dataset.splits["train"].symbols
    if (
        tuple(plan.model.steps) != (1,)
        or config.get("n_spans") != plan.channel.fiber.n_spans
        or config.get("shared") != [False, True]
        or config.get("taps") != 17
        or (config.get("block"), config.get("pad")) != (symbols, 0)
        or plan.dataset.splits["val"].symbols != symbols
        or plan.training.batch_positions % symbols
    ):
        raise ValueError(
            "study 11 requires one step and 17 taps per span, per-span and shared candidates, "
            "and whole training and validation frames of equal length without padding"
        )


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
    11: Study(
        "learned_ssfm_link",
        _learned_link,
        paper_metrics.evaluate_learned_link,
        "learned_and_coarse_cdc",
    ),
    7: Study(
        "deeponet",
        partial(_single, rate=28, spans=10, powers=(-3, 0, 3), ase=True),
        paper_metrics.evaluate_deeponet,
        "span_nmse_and_cdc",
    ),
    15: Study("seno_samples", _seno, paper_metrics.evaluate_seno, "seno_nmse", count_link=False),
}
