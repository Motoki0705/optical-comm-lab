"""Paper plan contracts and dispatch, independent of the published report's inventory."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Any

from optical_comm.forward import evaluate, ofdm, paper_metrics, runner
from optical_comm.forward.physics import SpanFnFactory
from optical_comm.forward.single_polarization import (
    SinglePolarizationOfdmChannel,
    intensity_levels,
)
from optical_comm.forward.surrogate import LinkMap, SpanMap, chain_count
from optical_comm.forward.teacher_steps import StepRule, longest_step_km

if TYPE_CHECKING:
    from optical_comm.forward.paper import PaperPlan


@dataclass(frozen=True)
class Study:
    model: str
    check_plan: Callable[[PaperPlan], None]
    evaluator: Callable[..., dict[str, Any]]
    status: str | None
    count_link: bool = True
    step_rule: StepRule | None = None  # required before generating a wide-band teacher
    # Launch powers of a test split without span fields, relaunched from its seeds at each one.
    test_sweep: Callable[[PaperPlan], Sequence[float]] | None = None
    link_teacher: bool = False  # the model maps the whole link and needs no span fields
    unpaired: bool = False  # trained on launch signals only, without a training teacher
    baseline: str | None = None  # model of the plans that the study's own model is compared with
    ofdm: bool = False  # every other study is a single-carrier one
    intensity: bool = False  # OOK or PAM4 with direct detection. Every other study is coherent

    @property
    def models(self) -> tuple[str, ...]:
        return (self.model,) if self.baseline is None else (self.model, self.baseline)

    def check(self, plan: PaperPlan) -> None:
        if plan.model.model not in self.models:
            raise ValueError(f"study {plan.study} requires {self.model}")
        if (intensity_levels(plan.channel) is not None) is not self.intensity:
            wanted = "2 or 4" if self.intensity else "no"
            raise ValueError(f"study {plan.study} requires {wanted} intensity_levels")
        self.check_plan(plan)

    def evaluate(
        self,
        plan: PaperPlan,
        name: str,
        factory: SpanFnFactory | LinkMap,
        power: float,
        **kwargs: Any,
    ) -> dict[str, Any]:
        # Also protect callers that construct/replace a plan without load_plan.
        self.check(plan)
        # Equal to the training powers unless the study keeps its own test split.
        if power not in plan.dataset.splits["test"].powers_dbm:
            raise ValueError(f"unexpected test power {power} for study {plan.study}")
        if self.count_link and isinstance(factory, SpanMap | LinkMap):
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
    max_step_km: float = 0.1,
    gamma_sp: float | None = None,  # single polarization when given [1/(W km)]
    own_test: bool = False,
) -> None:
    ch = plan.channel
    signal = ch.signal
    stored = [s for k, s in plan.dataset.splits.items() if k != "test" or not own_test]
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
        or ch.ssfm.max_step_km > max_step_km
        or (max_step_km > 0.1 and ch.ssfm.max_nonlinear_phase_deg > 0.05)
        or getattr(ch, "gamma_sp_per_w_km", None) != gamma_sp
        or tuple(plan.training.powers_dbm) != powers
        or any(split.powers_dbm != powers for split in stored)
        or plan.training_spans != "all"
    ):
        kind = "DP" if gamma_sp is None else f"single-polarization (gamma_SP {gamma_sp})"
        raise ValueError(
            f"study {plan.study} requires {kind}-16QAM, {rate} GBd at 4 sps, no precompensation, "
            f"{spans} x {span_km} km, ASE={ase}, <={max_step_km} km steps and all spans at "
            f"{powers} dBm"
        )
    if ase and plan.dataset.splits["test"].symbols <= 2 * evaluate.GUARD_SYMBOLS:
        raise ValueError("no CDC symbols remain after guard removal")


def _relaunched_test(plan: PaperPlan, power: float, root_seed: int) -> None:
    test = plan.dataset.splits["test"]
    if (
        test.powers_dbm != (power,)
        or test.store_spans
        or plan.dataset.test_root_seed != root_seed
        or plan.dataset.root_seed == plan.dataset.test_root_seed
    ):
        raise ValueError(
            f"study {plan.study} requires a test split without span fields, stored at {power} dBm "
            "with its own root seed. The evaluation launches it at every test power"
        )


def _scalar(plan: PaperPlan, **conditions: Any) -> None:
    """Single polarization with ASE, the common step rule and exact mean powers in X."""
    _single(plan, ase=True, max_step_km=1.0, own_test=True, **conditions)
    fit = plan.training
    exact = [10 ** (p / 10) for p in fit.powers_dbm]
    if not all(map(math.isclose, fit.scale_powers_mw, exact)):
        raise ValueError(f"study {plan.study} requires the exact mean powers in mW as scale")


def _fno(plan: PaperPlan) -> None:
    _scalar(plan, rate=28, spans=15, powers=paper_metrics.FNO_TRAINING_DBM, gamma_sp=1.3)
    _relaunched_test(plan, 0, 780306)


def _cgan(plan: PaperPlan) -> None:
    if plan.model.name not in paper_metrics.CGAN_LINKS:
        raise ValueError("study 2 requires a named CGAN plan")
    link = paper_metrics.CGAN_LINKS[plan.model.name]
    _scalar(
        plan,
        rate=30,
        spans=link.spans,
        span_km=50,
        powers=link.trained,
        gamma_sp=1.3174420805,
    )
    fiber, config = plan.channel.fiber, plan.model.config
    if (
        (fiber.dispersion_ps_per_nm_km, fiber.beta3_ps3_per_km) != (16.75, 0.15716679)
        or tuple(plan.model.windows) != (10 * link.spans + 1,)
        or config.get("latent") != 10
        or tuple(config.get("widths", ())) != (288, 256, 64)
        or tuple(config.get("discriminator_widths", ())) != (256, 256, 64)
    ):
        raise ValueError(
            "study 2 requires D 16.75 with slope 0.075, five symbols per span on each side, "
            "latent 10 and the layer widths of Fig. 6"
        )
    _relaunched_test(plan, 0, 780302)


def _pino(plan: PaperPlan) -> None:
    _scalar(plan, rate=14, spans=4, powers=paper_metrics.PINO_DBM, gamma_sp=1.3)
    config, osnr = plan.model.config, getattr(plan.channel, "launch_osnr_db", None)
    if (
        osnr != 30
        or tuple(plan.model.pads) != (4,)
        or (config.get("n_spans"), config.get("launch_symbols")) != (4, 808)
        or plan.channel.fiber.beta3_ps3_per_km != 0
        or plan.channel.amplifier.noise_figure_db != 5
    ):
        raise ValueError(
            "study 4 requires a launch OSNR of 30 dB, NF 5 dB, no beta3, 4 overlapping symbols on "
            "each side, 808 launch symbols per power and one network for each of the 4 spans"
        )
    _relaunched_test(plan, 0, 780304)


def _ofdm(plan: PaperPlan) -> None:
    ch, spec, fit = plan.channel, plan.model, plan.training
    if not isinstance(ch, SinglePolarizationOfdmChannel):
        raise ValueError("study 5 requires a single-polarization OFDM channel")
    signal, training_spans = ch.ofdm, [1, 3, 5, 7, 9]
    longest = 5 * max(paper_metrics.OFDM_SUBCARRIERS) // 4
    if (
        (ch.gamma_sp_per_w_km, ch.launch_osnr_db) != (1.3, None)
        or (signal.modulation_order, signal.sample_rate_gsps, signal.oversampling_sim)
        != (16, 30, 4)
        or (signal.fft_size, signal.cyclic_prefix, signal.n_used) != (256, 64, 256)
        or (signal.pilot_subcarriers, signal.training_symbols) != (1, 2)
        or (ch.fiber.span_length_km, ch.fiber.n_spans) != (80, 10)
        or (ch.amplifier.ase, ch.amplifier.noise_figure_db) != (False, 5)
        or (tuple(spec.windows), spec.config.get("width"), spec.config.get("ffn"))
        != ((11,), 256, 1024)
        or (tuple(fit.powers_dbm), fit.batch_positions, plan.training_spans)
        != ((4,), 1000, training_spans)
        or ch.ssfm.max_step_km is None
        or ch.ssfm.max_step_km > 1
        or ch.ssfm.max_nonlinear_phase_deg > 0.05
        or not math.isclose(fit.scale_powers_mw[0], 10**0.4)
        or any(s.symbols % longest for s in plan.dataset.splits.values())
    ):
        raise ValueError(
            "study 5 requires single-polarization (gamma_SP 1.3) 16QAM OFDM at 30 GS/s with 4 "
            "samples, 256 used subcarriers with 1 pilot, 64 prefix samples and 2 training symbols, "
            "ASE-free teachers over 10 x 80 km at 4 dBm with <=1 km and <=0.05 degree steps, NF 5 "
            f"dB in the evaluation, training spans {training_spans}, window 11, width 256, FFN "
            f"1024, batches of 1000 and frames of whole {longest}-sample OFDM symbols"
        )
    # The evaluation relaunches the test frames with every tested signal.
    symbols = plan.dataset.splits["test"].symbols
    stored = ofdm.data_symbols(signal, symbols)
    for subcarriers in paper_metrics.OFDM_SUBCARRIERS:
        tested = ch.with_overrides(paper_metrics.ofdm_test(subcarriers, ase=False))
        paper_metrics.ofdm_payload(tested.ofdm, symbols, stored)
    _relaunched_test(plan, 4, 780505)


# Intensity levels, length [km] and dispersion [ps/(nm km)] of each plan of study 1.
IMDD_PLANS = {
    "direct_bilstm": (2, 80, 17),
    "direct_bilstm_ook_20km": (2, 20, 17),
    "direct_bilstm_ook_d32": (2, 80, 32),
    "direct_bilstm_pam4": (4, 80, 17),
    "direct_bilstm_pam4_20km": (4, 20, 17),
    "direct_bilstm_pam4_d32": (4, 80, 32),
}
IMDD_DBM = (0, 5, 10, 15)
IMDD_WINDOWS = (11, 17)  # the dispersion of 80 km at D 32 with the 99.99 % band, and a margin
IMDD_TEST_SEED = 780601


def _imdd(plan: PaperPlan) -> None:
    ch, spec, fit = plan.channel, plan.model, plan.training
    signal, fiber = ch.signal, ch.fiber
    found = (intensity_levels(ch), fiber.span_length_km, fiber.dispersion_ps_per_nm_km)
    if (
        found != IMDD_PLANS.get(spec.name)
        or (fiber.n_spans, fiber.alpha_db_per_km, fiber.beta3_ps3_per_km) != (1, 0.2, 0)
        or getattr(ch, "gamma_sp_per_w_km", None) != 1.3
        or (signal.symbol_rate_gbaud, signal.wavelength_nm) != (10, 1550)
        or signal.sps_sim < 8
        or ch.amplifier.ase
        or ch.ssfm.max_step_km is None
        or ch.ssfm.max_step_km > 1
        or ch.ssfm.max_nonlinear_phase_deg > 0.05
        or tuple(spec.windows) != IMDD_WINDOWS
        or spec.config.get("fdd")
        or tuple(fit.powers_dbm) != IMDD_DBM
        or any(s.powers_dbm != IMDD_DBM for s in plan.dataset.splits.values())
        or not all(map(math.isclose, fit.scale_powers_mw, (10 ** (p / 10) for p in IMDD_DBM)))
        or plan.training_spans != "all"
        or plan.dataset.test_root_seed != IMDD_TEST_SEED
        or plan.dataset.root_seed == IMDD_TEST_SEED
    ):
        raise ValueError(
            f"study 1 requires one of the plans {IMDD_PLANS} (levels, km, D) at 10 GBd with at "
            "least 8 samples, one span without ASE, gamma_SP 1.3, 0.2 dB/km, no beta3, 1550 nm, "
            f"<=1 km and <=0.05 degree steps, windows {IMDD_WINDOWS} without FDD, all splits at "
            f"{IMDD_DBM} dBm with their mean powers as scale, and its own test seed"
        )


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


def _wdm(
    plan: PaperPlan,
    *,
    rate: float,
    spacing: float,
    rolloff: float,
    spans: int,
    powers: tuple[float, ...],
    channels: int = 5,
    sps: int = 20,
    training_spans: str | list[int] = "all",
) -> None:
    """Several carriers with ASE, below the first resonance of equal steps."""
    ch, signal = plan.channel, plan.channel.signal
    found = (
        signal.n_channels,
        signal.modulation_order,
        signal.symbol_rate_gbaud,
        signal.channel_spacing_ghz,
        signal.rolloff,
        signal.sps_sim,
        signal.precompensation_fraction,
        ch.fiber.n_spans,
        ch.fiber.span_length_km,
        ch.amplifier.ase,
        ch.amplifier.noise_figure_db,
    )
    lengths = {s.symbols for s in plan.dataset.splits.values()}
    total_mw = [channels * 10 ** (p / 10) for p in powers]
    max_step_km = min(0.1, longest_step_km(ch))
    if (
        found != (channels, 16, rate, spacing, rolloff, sps, 0, spans, 80, True, 5)
        or ch.ssfm.max_step_km is None
        or ch.ssfm.max_step_km > max_step_km
        or ch.ssfm.max_nonlinear_phase_deg > 0.05
        or tuple(plan.training.powers_dbm) != powers
        or not all(map(math.isclose, plan.training.scale_powers_mw, total_mw))
        or plan.training_spans != training_spans
        or len(lengths) != 1
    ):
        raise ValueError(
            f"study {plan.study} requires {channels} x {rate} GBd DP-16QAM on a {spacing} GHz grid "
            f"at {sps} sps, roll-off {rolloff}, {spans} x 80 km with ASE and NF 5 dB, "
            f"<={max_step_km:.4f} km and <=0.05 degree steps, training spans {training_spans} at "
            f"{powers} dBm per channel, the total power as scale and one frame length"
        )
    (symbols,) = lengths
    if not float(symbols * spacing / rate).is_integer():
        raise ValueError(f"study {plan.study}: {spacing} GHz is not on an FFT bin")
    if symbols <= 2 * evaluate.GUARD_SYMBOLS:
        raise ValueError(f"study {plan.study}: no symbols remain after guard removal")


def _windows(plan: PaperPlan, inference: tuple[int, int], *stages: tuple[int, int]) -> None:
    """(margin, block) of inference, stage 1 and stage 2, the margin on each side."""
    config, fit = plan.model.config, plan.training
    found = (
        (*plan.model.pads, config.get("block")),
        (config.get("initial_pad"), fit.initial_block),
        (config.get("transfer_pad"), config.get("transfer_block")),
    )
    if found != (inference, *stages) or not config.get("fdd"):
        raise ValueError(
            f"study {plan.study} requires FDD and (margin, block) windows {inference} in "
            f"inference and {stages} in the two training stages"
        )
    blocks = [block for _, block in stages]
    if any(fit.batch_positions % b for b in blocks) or any(
        s.symbols % inference[1] for s in plan.dataset.splits.values()
    ):
        raise ValueError(f"study {plan.study}: blocks must divide the batch and every frame")


def _seq2seq(plan: PaperPlan) -> None:
    _wdm(plan, rate=140, spacing=150, rolloff=0.05, spans=15, powers=(8.5,))
    _windows(plan, (200, 600), (20, 20), (20, 600))
    # Stage 2 runs for 4.5% of the updates of stage 1, without the common minimum.
    if (plan.training.transfer_fraction, plan.training.transfer_min_updates) != (0.045, 1):
        raise ValueError("study 10 requires 4.5% of stage 1's updates in stage 2")


def _coded(plan: PaperPlan) -> None:
    powers = paper_metrics.CODED_TRAINING_DBM
    _wdm(plan, rate=30, spacing=50, rolloff=0.1, spans=10, powers=powers)
    _windows(plan, (40, 1000), (20, 20), (40, 300))
    codes = plan.model.config.get("fixed_codes", ())
    expected = paper_metrics.fixed_link_codes(plan.channel)
    if len(codes) != 3 or not all(map(math.isclose, codes, expected)):
        raise ValueError(f"study 14 requires the fixed codes {expected} of its channel")
    _relaunched_test(plan, 3.5, 780314)


# Model and training spans of study 8's own plan and of its two baselines on the same teachers.
TRANSFORMER_PLANS: dict[str, tuple[str, str | list[int]]] = {
    "fdd_transformer": ("transformer", "all"),
    "fdd_transformer_bilstm": ("bilstm", "all"),
    "fdd_transformer_bilstm_span1": ("bilstm", [0]),
}
# Comparison paper: Table VI for five channels, and the nonlinear memory of these 21 channels.
TRANSFORMER_WINDOWS = (45, 93)


def _transformer(plan: PaperPlan) -> None:
    model, spans = TRANSFORMER_PLANS.get(plan.model.name, (None, "all"))
    if (
        plan.model.model != model
        or not plan.model.config.get("fdd")
        or tuple(plan.model.windows) != TRANSFORMER_WINDOWS
        or plan.dataset.channel != "paper_fdd_transformer"
        or plan.dataset.check_spans != 1
    ):
        raise ValueError(
            f"study 8 requires one of the plans {sorted(TRANSFORMER_PLANS)} with FDD, windows "
            f"{TRANSFORMER_WINDOWS} and the teachers of fdd_transformer, checked over one span"
        )
    _wdm(
        plan,
        rate=30,
        spacing=50,
        rolloff=0.1,
        spans=15,
        powers=(2.5,),
        channels=21,
        sps=70,
        training_spans=spans,
    )


STUDIES = {
    1: Study(
        "direct_bilstm_sp",
        _imdd,
        paper_metrics.evaluate_imdd,
        "amplitude_and_direct_detection",
        step_rule=StepRule(
            fine_step_km=0.01,
            max_nmse=0.005 / 100,
            basis="1/100 of the smallest reported nMSE 0.005, for the field. The paper's step is "
            "unknown. At 15 dBm the 0.05 degree rule already takes steps far below 0.1 km, so the "
            "reference needs 0.01 km",
        ),
        link_teacher=True,
        intensity=True,
    ),
    2: Study(
        "cgan_sp",
        _cgan,
        paper_metrics.evaluate_cgan,
        "power_nmse_and_snr",
        step_rule=StepRule(
            fine_step_km=0.01,
            max_nmse=0.0009 / 100,
            basis="1/100 of the smallest reported normalized MSE 0.0009, against the paper's "
            "fixed step of 0.01 km",
        ),
        test_sweep=lambda p: paper_metrics.CGAN_LINKS[p.model.name].tested,
        link_teacher=True,
    ),
    3: Study(
        "bilstm",
        lambda p: runner.check_full_band(p.channel),
        runner.evaluate_full_band,
        "full_band_nmse",
        count_link=False,
    ),
    4: Study(
        "pino_link",
        _pino,
        paper_metrics.evaluate_pino,
        "symbol_mse_and_snr",
        step_rule=StepRule(
            fine_step_km=0.1,
            max_nmse=5e-4 / 100,
            basis="1/100 of the reported symbol error 5e-4. The paper's step is unknown, so the "
            "reference is the 0.1 km of the other single-carrier studies",
        ),
        test_sweep=lambda p: paper_metrics.PINO_DBM,
        unpaired=True,
    ),
    5: Study(
        "ofdm_transformer_sp",
        _ofdm,
        paper_metrics.evaluate_ofdm,
        "evm_and_dbp_snr",
        count_link=False,
        step_rule=StepRule(
            fine_step_km=0.01,
            max_nmse=0.0206**2 / 100,
            basis="1/100 of the relative squared error behind the reported EVM of 2.06 % without "
            "ASE, against the paper's fixed step of 0.01 km, over the 1600 km of the evaluation "
            "with its smallest and its largest number of subcarriers",
            n_symbols=20_480,
            channels=[paper_metrics.ofdm_test(n, ase=False) for n in (256, 2048)],
        ),
        test_sweep=lambda p: (4.0,),
        ofdm=True,
    ),
    6: Study(
        "fno_sp",
        _fno,
        paper_metrics.evaluate_fno,
        "power_sweep_nmse_and_snr",
        step_rule=StepRule(
            fine_step_km=0.1,
            max_nmse=0.002 / 100,
            basis="1/100 of the reported MSE 0.002. The paper's step is unknown, so the "
            "reference is the 0.1 km of the other single-carrier studies",
        ),
        test_sweep=lambda p: paper_metrics.FNO_TEST_DBM,
    ),
    8: Study(
        "transformer",
        _transformer,
        paper_metrics.evaluate_transformer,
        "full_band_nmse_and_q",
        count_link=False,
        step_rule=StepRule(
            fine_step_km=0.0032,
            max_nmse=0.0037 / 100,
            basis="No NMSE is reported. Limit of study 10, which has the same 1200 km, span count "
            "and nearly the same total power. The paper's step is unknown, so the reference is "
            "half the teacher's cap",
            n_symbols=1536,
        ),
        baseline="bilstm",
    ),
    9: Study(
        "co_lstm",
        lambda p: runner.check_distance_cdc(p.channel),
        runner.evaluate_distance_cdc,
        "distance_cdc_snr",
    ),
    10: Study(
        "staged_seq2seq",
        _seq2seq,
        paper_metrics.evaluate_seq2seq,
        "full_band_nmse_and_cdc",
        count_link=False,
        step_rule=StepRule(
            fine_step_km=0.005,
            max_nmse=0.0037 / 100,
            basis="1/100 of the reported NMSE 0.0037 at 1200 km",
        ),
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
    14: Study(
        "coded_seq2seq",
        _coded,
        paper_metrics.evaluate_coded,
        "power_sweep_q",
        count_link=False,
        step_rule=StepRule(
            fine_step_km=0.01,
            max_nmse=0.0037 / 100,
            basis="0.004 dB = 1/10 of the smallest reported mean Q error. NMSE limit of study 10",
            max_snr_db=0.004,
            receivers=tuple(paper_metrics.CODED_RECEIVERS),
        ),
        test_sweep=lambda p: paper_metrics.CODED_TEST_DBM,
    ),
    15: Study("seno_samples", _seno, paper_metrics.evaluate_seno, "seno_nmse", count_link=False),
}
