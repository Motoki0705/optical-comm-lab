"""Paper comparisons on independent frames, after checkpoint selection."""

from __future__ import annotations

import csv
import json
import math
import time
from collections.abc import Callable, Iterable, Sequence
from copy import copy
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import torch

from optical_comm.data.storage import array_sha256, repo_root
from optical_comm.forward import (
    complexity,
    evaluate,
    intensity,
    ofdm,
    physics,
    runner,
    timing,
)
from optical_comm.forward.data import SpanSplit
from optical_comm.forward.link import ForwardLink
from optical_comm.forward.physics import SpanFnFactory
from optical_comm.forward.single_polarization import Y_SKIPPED, intensity_levels
from optical_comm.forward.surrogate import LinkMap, SpanMap, chain_count
from optical_comm.simulation.config import ChannelConfig
from optical_comm.simulation.ofdm.config import OfdmSignalConfig
from optical_comm.simulation.pipeline import stream_seed

type Record = dict[str, Any]
type Model = SpanFnFactory | LinkMap
POOLED = {1: "X polarization only (Y is empty)", 2: "both polarizations"}


def _reported(study: int, *metrics: str, condition: str | None = None) -> Record:
    """Carry the exact source, condition and relation into each measurement."""
    with (repo_root() / "docs/forward/reported_values.csv").open(encoding="utf-8") as stream:
        rows = [r for r in csv.DictReader(stream) if int(r["study_id"]) == study]
    result = {}
    for metric in metrics:
        (row,) = [r for r in rows if r["metric"] == metric and condition in (None, r["condition"])]
        result[metric] = {**row, "value": float(row["value"])}
    return result


def _divergence(*rows: Record) -> Record:
    """An aggregate may not silently discard a failed frame, span or test condition."""
    failed = [r for r in rows if r.get("status") == "diverged"]
    if not failed:
        return {}
    first = min(failed, key=lambda r: r["first_diverged_span"])
    return {k: first[k] for k in ("status", "reason", "first_diverged_span")}


def _cost(
    factory: Model, link: ForwardLink, split: SpanSplit, measure_time: bool, result: Record
) -> Record:
    if result.get("status") == "diverged":
        return {"timing_skipped": "model diverged at this test condition"}
    if not measure_time:
        return {"timing_skipped": "disabled by measure_time=False"}
    return {"timing": timing.measure(factory, link, split.frame_seeds()[0])}


def _evaluate(
    comparison: Callable[..., Record],
    name: str,
    factory: Model,
    dataset_id: str,
    power_dbm: float,
    *,
    channel: ChannelConfig,
    device: str,
    provenance: Record | None = None,
    measure_time: bool = True,
    root: Path | None = None,
    dataset_root: Path | None = None,
    arrays: Sequence[str] = ("x", "tx_symbols"),
    **options: Any,
) -> Record:
    out = runner._new_metrics_path("paper", name, power_dbm, root)
    started = time.perf_counter()
    split = runner.load_span_split(
        dataset_id, power_dbm, "test", root=dataset_root, arrays=tuple(arrays)
    )
    launch = split.x[:, 0] if "x" in arrays else split.x  # empty when launched from the seeds
    if not np.isfinite(launch).all() or not np.isfinite(split.tx_symbols).all():
        raise ValueError("non-finite test launch field or symbols")
    link, record = runner._test_record(name, "paper", split, channel, device, provenance)
    definition = (
        "sum(|model - precise SSFM|²)/sum(|precise SSFM|²), pre-EDFA, all "
        f"samples, {POOLED[link.polarizations]} and all frames pooled before division"
    )
    record.update(
        {
            "ase": channel.amplifier.ase,
            "nmse_definition": definition,
            **comparison(factory, split, link, measure_time, **options),
        }
    )
    record["runtime_s"] = time.perf_counter() - started
    # Strict preflight confined to these plans, including timing and provenance.
    json.dumps(record, default=float, allow_nan=False)
    runner._write_json(out, record, exclusive=True)
    return record


def _pool_snr(point: Record) -> None:
    pols = point["polarizations"].values()
    for system in ("reference", "model"):
        key = system + "_snr_db"
        point[key] = None
        if system == "model" and point.get("status") == "diverged":
            break
        rows = [p[system] for p in pols]
        signal = sum(p["sum_sq_signal"] for p in rows)
        error = sum(p["sum_sq_error"] for p in rows)
        if not all(
            math.isfinite(x)
            for x in (signal, error, *(p["snr_db"] for p in rows if p["snr_db"] is not None))
        ):
            if system == "reference":
                raise ValueError("non-finite reference SNR or energy")
            point.update(
                status="diverged",
                first_diverged_span=point["span"],
                reason="non-finite model SNR or energy",
            )
            for pol in pols:
                pol.update(
                    model=dict(sum_sq_signal=None, sum_sq_error=None, snr_db=None),
                    delta_snr_db=None,
                )
        elif signal and error:
            point[key] = 10 * (math.log10(signal) - math.log10(error))
    ref, model = point["reference_snr_db"], point["model_snr_db"]
    if ref is None or model is None:
        point.update(
            abs_delta_snr_db=None, snr_skipped=point.get("reason", "zero signal or error energy")
        )
    else:
        point["abs_delta_snr_db"] = abs(model - ref)


def _cdc(
    factory: SpanFnFactory,
    split: SpanSplit,
    link: ForwardLink,
    measure_time: bool,
    spans: Sequence[int],
    count: Record | None,
    *,
    per_span: bool = False,
) -> Record:
    errors = evaluate.SpanErrors(
        range(1, link.n_spans + 1) if per_span else spans, one_step=per_span
    )
    points = evaluate.cdc_by_distance(factory, split, link, spans, errors=errors)
    for point in points:
        _pool_snr(point)
    fields = errors.report()
    failure = _divergence(*points, *fields["chained"], *fields.get("one_step", []))
    return dict(
        complexity=count,
        transmission={"cdc": points},
        snr_definition="10 log10(sum symbol energy / sum error energy), pooled "
        f"{'X+Y' if link.polarizations == 2 else 'over X'} after guard removal, matched ASE. "
        "Absolute model minus reference difference in dB.",
        dbp_skipped="Only post-CDC constellation SNR is compared",
        **fields,
        **failure,
        # Only the chained propagation is timed, so a failure elsewhere does not matter.
        **_cost(factory, link, split, measure_time, _divergence(*fields["chained"])),
    )


def _missing(key: str, **rows: Record) -> str:
    """Which system lacks one metric, and why. Empty when both have it."""
    return "; ".join(
        f"{name}: {row.get('reason') or row.get('snr_skipped')}"
        for name, row in rows.items()
        if row[key] is None
    )


def _against_coarse(
    factory: SpanFnFactory,
    split: SpanSplit,
    link: ForwardLink,
    measure_time: bool,
    spans: Sequence[int],
    count: Record,
    *,
    per_span: bool = False,
) -> Record:
    """The model and the fixed one-step SSFM on the same frames and ASE."""
    corrected = _cdc(factory, split, link, measure_time, spans, count, per_span=per_span)
    coarse = _cdc(
        physics.coarse_ssfm(1),
        split,
        link,
        measure_time,
        spans,
        runner.physics_count("ssfm1", link),
        per_span=per_span,
    )
    improvements = []
    for i, point in enumerate(corrected["transmission"]["cdc"]):
        baseline = coarse["transmission"]["cdc"][i]
        raw, fitted = (
            next(r for r in rows["chained"] if r["span"] == point["span"])
            for rows in (coarse, corrected)
        )
        change: Record = dict(distance_km=point["distance_km"])
        # Each difference depends on its own two values. A field can be finite
        # where the receiver behind it fails.
        for name, skipped, key, before, after in (
            ("abs_snr_error_reduction_db", "snr_skipped", "abs_delta_snr_db", baseline, point),
            ("nmse_reduction", "nmse_skipped", "nmse", raw, fitted),
        ):
            if reason := _missing(key, coarse_ssfm=before, model=after):
                change.update({name: None, skipped: reason})
            else:
                change[name] = before[key] - after[key]
        improvements.append({**change, **_divergence(baseline, point, raw, fitted)})
    corrected.update(_divergence(corrected, coarse))
    return dict(coarse_ssfm=coarse, improvement=improvements, **corrected)


def _hybrid(
    factory: SpanFnFactory, split: SpanSplit, link: ForwardLink, measure_time: bool, count: Record
) -> Record:
    return dict(
        study_id=12,
        reported_values=_reported(12, "SNR誤差"),
        comparison="Reference only. Original SNR definition unconfirmed. "
        "Reduction = one coarse step alone minus corrected error.",
        speed_ratio_skipped="Hardware and timing scope of the reported SSFM ratios unconfirmed",
        **_against_coarse(factory, split, link, measure_time, (10, 20, 30), count),
    )


def _learned_link(
    factory: SpanFnFactory, split: SpanSplit, link: ForwardLink, measure_time: bool, count: Record
) -> Record:
    return dict(
        study_id=11,
        reported_values=_reported(11, "星座SNR差"),
        comparison="Reference only. Original modulation, rate, power, span length and SNR "
        "definition unconfirmed. Reduction = fixed one-step SSFM minus learned error.",
        one_step_scope="Diagnostic. Training saw only the output of the last span, so "
        "single spans may compensate for one another.",
        speed_ratio_skipped="Reported ratio uses other SSFM settings and unconfirmed hardware",
        wdm_skipped="Seven channels omitted: rate, spacing and power unconfirmed",
        **_against_coarse(factory, split, link, measure_time, (10,), count, per_span=True),
    )


def _deeponet(
    factory: SpanFnFactory, split: SpanSplit, link: ForwardLink, measure_time: bool, count: Record
) -> Record:
    result = _cdc(factory, split, link, measure_time, (10,), count, per_span=True)
    reported = _reported(7, "MSE", "SSFM SNR", "DeepONet SNR")
    if link.launch_power_dbm == 0:
        (point,) = result["transmission"]["cdc"]
        point.update(
            reported_reference_snr_db=reported["SSFM SNR"]["value"],
            reported_model_snr_db=reported["DeepONet SNR"]["value"],
        )
    return dict(
        study_id=7,
        reported_values=reported,
        comparison="Reference only. Abstract MSE denominator unknown. R §3.7.2 SNR "
        "at 0 dBm only, journal correspondence unconfirmed. No SNR calibration.",
        variable_distance_skipped="Fixed trunk query at each 80 km span end",
        **result,
    )


# The common counting rule is radix 2 only. WDM frames also need the factors 3, 5 and 7.
NO_FFT_COUNT = "The radix-2 counting rule requires a power-of-two FFT length (this run: {})"


def _full_band(link: ForwardLink, final: Record) -> Record:
    """The error after the last span, as the value next to a reported full-band NMSE."""
    return dict(
        distance_km=link.channel.link_length / 1000, nmse=final["nmse"], **_divergence(final)
    )


def _seq2seq(
    factory: SpanFnFactory, split: SpanSplit, link: ForwardLink, measure_time: bool
) -> Record:
    result = _cdc(factory, split, link, measure_time, (link.n_spans,), None, per_span=True)
    return dict(
        study_id=10,
        figure_table="式(1)・図3–5",
        reported_values=_reported(10, "NMSE"),
        full_band_nmse=_full_band(link, result["chained"][-1]),
        comparison="Reported 0.0037 at 1200 km is the full-band field error energy over the SSFM "
        "energy, as here. Original ASE treatment, frame length, stage-2 margins, sampled spans "
        "and test block unconfirmed. Post-CDC SNR of the centre channel is for information.",
        fft_length=link.n_samples,
        complexity_skipped=NO_FFT_COUNT.format(link.n_samples),
        speed_ratio_skipped="Reported times use other sequence lengths, steps and hardware",
        **result,
    )


# Study 14: training powers of the paper, its test sweep and the three receivers.
CODED_TRAINING_DBM = (1.5, 3.54, 4.68, 5.19, 5.64, 6.05)
CODED_TEST_DBM = tuple(p / 2 for p in range(-4, 15))
CODED_RECEIVERS = {"cdc": "CDC後", "dbp3": "3段DBP後", "dbp10": "10段DBP後"}
USABLE = ("measured", "target_met")  # the latter for noise-loaded Q only
MIN_BIT_ERRORS = 100  # needed in both systems for a direct Q, as for the common Q frames


def fixed_link_codes(channel: ChannelConfig) -> tuple[float, float, float]:
    """Span length / 80 km, sample interval [ps] and symbol rate / channel spacing."""
    signal = channel.signal
    return (
        channel.fiber.span_length_km / 80,
        1000 / (signal.symbol_rate_gbaud * signal.sps_sim),
        signal.symbol_rate_gbaud / signal.channel_spacing_ghz,
    )


def power_role(power_dbm: float, trained: Sequence[float] = CODED_TRAINING_DBM) -> str:
    if any(math.isclose(power_dbm, p) for p in trained):
        return "trained"
    inside = min(trained) < power_dbm < max(trained)
    return "interpolation" if inside else "extrapolation"


def _receiver_errors(
    name: str,
    reference: Sequence[torch.Tensor],
    model: Sequence[torch.Tensor] | None,
    failure: Record,
    split: SpanSplit,
    test: ForwardLink,
) -> Record:
    """Q and SNR of one receiver. ``error_db`` is model minus reference, ``error_status``
    says whether the value may enter a mean (``USABLE``)."""
    guard = evaluate.GUARD_SYMBOLS

    def recover(fields: Sequence[torch.Tensor]) -> list[np.ndarray]:
        return [
            evaluate.recovered_symbols(y.cpu().numpy(), split.tx_symbols[i], test, name)
            for i, y in enumerate(fields)
        ]

    ref = recover(reference)
    if not all(np.isfinite(s).all() for s in ref):
        raise ValueError(f"non-finite reference symbols after {name}")
    row: Record = {"reference": evaluate.symbol_metrics(ref, split, guard), "model": None}
    mine: list[np.ndarray] = []
    if model is not None:
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                mine = recover(model)
            if not all(np.isfinite(s).all() for s in mine):
                raise FloatingPointError
        except (FloatingPointError, OverflowError):
            reason = "non-finite model receiver output"
            failure = dict(status="diverged", first_diverged_span=test.n_spans, reason=reason)
    if failure:
        lost = dict.fromkeys(("q", "q_noise_loaded", "snr"))
        return dict(row, error_db=lost, error_status=dict.fromkeys(lost, "diverged"), **failure)
    row["model"] = evaluate.symbol_metrics(mine, split, guard)
    paired = evaluate.paired_difference(row["model"], row["reference"])
    q_status = paired["delta_q_status"]
    counts = [row[system]["ber"]["errors"] for system in ("reference", "model")]
    if q_status == "measured" and min(counts) < MIN_BIT_ERRORS:
        q_status = "too_few_errors"
    noise = evaluate.loaded_noise_q_error(mine, ref, split, guard=guard)
    noise["status"] = evaluate.loaded_q_status(noise, row["reference"]["ber"])
    if noise["status"] != "target_met":
        noise["delta_q_db"] = None  # not a value at the target BER. Direct Q stays in ``q``
    row["noise_loaded"], snr = noise, paired["delta_snr_db"]
    return dict(
        row,
        error_db=dict(q=paired["delta_q_db"], q_noise_loaded=noise["delta_q_db"], snr=snr),
        error_status=dict(
            q=q_status,
            q_noise_loaded=noise["status"],
            snr="zero_error_energy" if snr is None else "measured",
        ),
    )


type Received = tuple[Record, list[torch.Tensor], list[torch.Tensor] | None]


def _chain_fields(
    factory: SpanFnFactory,
    split: SpanSplit,
    test: ForwardLink,
    launches: np.ndarray,
    *,
    stored: bool = False,
) -> Received:
    """Errors of every span, then the received fields of the precise SSFM and the model.

    ``stored`` reads the reference from the span teachers of the test split instead of
    propagating it again, and adds the one-step errors of every span."""
    span_fn = factory(test)
    errors = evaluate.SpanErrors(range(1, test.n_spans + 1), one_step=stored)
    received = []
    with torch.no_grad():
        for i, (x, seed) in enumerate(zip(launches, split.frame_seeds(), strict=True)):
            field = test.propagator.to_tensor(x)
            outputs = split.y[i] if stored else None
            received.append(
                errors.advance(test, span_fn, seed, field, field, 0, test.n_spans, outputs=outputs)
            )
    rows = errors.report()
    chained = rows["chained"]
    failure = _divergence(*chained)
    model = None if failure else [y for _, y in received if y is not None]
    return (
        dict(nmse=chained[-1]["nmse"], **rows, **failure),
        [y for y, _ in received],
        model,
    )


def _sweep_point(
    factory: Model,
    split: SpanSplit,
    link: ForwardLink,
    power: float,
    study: int,
    trained: Sequence[float],
    receivers_used: Iterable[str],
    compare: Callable[..., Received],
) -> Record:
    test = ForwardLink.build(link.channel, power, split.n_symbols, link.device)
    launches = _launch(split, test, study)
    errors, reference, model = compare(factory, split, test, launches)
    receivers = {
        name: _receiver_errors(name, reference, model, _divergence(errors), split, test)
        for name in receivers_used
    }
    point = dict(
        power_dbm=power,
        power_mw_per_channel=10 ** (power / 10),
        role=power_role(power, trained),
        distance_km=test.channel.link_length / 1000,
        reference_steps_per_span=len(test.steps),
        launch_sha256=array_sha256(launches),
    )
    failure = _divergence(errors, *receivers.values())
    return {**point, **errors, "receivers": receivers, **failure}


def _sweep(
    factory: Model,
    split: SpanSplit,
    link: ForwardLink,
    measure_time: bool,
    *,
    study: int,
    trained: Sequence[float],
    tested: Sequence[float],
    receivers: Iterable[str],
    compare: Callable[..., Received] = _chain_fields,
) -> Record:
    """Launch the same test seeds at every power. ``link`` has the power of the stored split."""
    points = [
        _sweep_point(factory, split, link, power, study, trained, receivers, compare)
        for power in tested
    ]
    record: Record = dict(
        training_powers_dbm=list(trained),
        reference="Precise SSFM repropagated from paired test seeds at each power, same ASE.",
        min_bit_errors=MIN_BIT_ERRORS,
        guard_symbols=evaluate.GUARD_SYMBOLS,
        test_symbols_sha256=array_sha256(split.tx_symbols),
        test_frames=split.meta["frames"],
        points=points,
    )
    for point in points:
        if failure := _divergence(point):
            record.update(failure, first_diverged_point={"power_dbm": point["power_dbm"]})
            break
    # Time the chain at the power of the stored test split only.
    (anchor,) = [p for p in points if p["power_dbm"] == link.launch_power_dbm]
    failure = _divergence(*anchor.get("chained", [anchor]))
    record.update(_cost(factory, link, split, measure_time, failure))
    return record


def _by_role(points: list[Record]) -> dict[str, list[Record]]:
    roles = ("trained", "interpolation", "extrapolation")
    return {"all": points, **{r: [p for p in points if p["role"] == r] for r in roles}}


def _mean_error(points: Sequence[Record], receiver: str, metric: str) -> Record:
    """Mean absolute error in dB. Bounded, sparse and unmatched values stay out and are listed."""
    rows = [(p["power_dbm"], p["receivers"][receiver]) for p in points]
    left_out = [
        dict(power_dbm=power, status=row["error_status"][metric])
        for power, row in rows
        if row["error_status"][metric] not in USABLE
    ]
    used = [
        abs(row["error_db"][metric]) for _, row in rows if row["error_status"][metric] in USABLE
    ]
    mean: Record = dict(mean_abs_db=None, n_points=len(rows), n_used=len(used), left_out=left_out)
    if any(item["status"] == "diverged" for item in left_out):
        mean.update(status="diverged", skipped="model diverged at one or more of these powers")
    elif not used:
        mean["skipped"] = "no usable value at these powers"
    else:
        mean["mean_abs_db"] = sum(used) / len(used)
    return mean


def _coded(
    factory: SpanFnFactory, split: SpanSplit, link: ForwardLink, measure_time: bool
) -> Record:
    sweep = _sweep(
        factory,
        split,
        link,
        measure_time,
        study=14,
        trained=CODED_TRAINING_DBM,
        tested=CODED_TEST_DBM,
        receivers=CODED_RECEIVERS,
    )
    groups = _by_role(sweep["points"])
    return dict(
        study_id=14,
        figure_table="図8–10",
        reported_values={
            name: _reported(14, "平均Q誤差", condition=condition)["平均Q誤差"]
            for name, condition in CODED_RECEIVERS.items()
        },
        comparison="Reported mean Q errors 0.06 / 0.04 / 0.04 dB. Direct Q counts bit errors of "
        "this test only. Noise-loaded Q adds the same noise to both systems at reference BER 4e-2 "
        "(comparison paper) and leaves out powers that miss it. Their use in the original, signs "
        "and averaging are unconfirmed.",
        dbp_definition="Centre channel only, 3 or 10 equal-phase steps per span at 20 sps, xi = 1. "
        "Per span is assumed.",
        fixed_codes=list(fixed_link_codes(link.channel)),
        fixed_codes_scope="Constant in training and test. Generalization covers the power only.",
        mean_error={
            receiver: {
                metric: {role: _mean_error(rows, receiver, metric) for role, rows in groups.items()}
                for metric in ("q", "q_noise_loaded", "snr")
            }
            for receiver in CODED_RECEIVERS
        },
        fft_length=link.n_samples,
        complexity=None,
        complexity_skipped=NO_FFT_COUNT.format(link.n_samples),
        speed_ratio_skipped="Reported times use other sequence lengths, steps and hardware",
        **sweep,
    )


def _transformer(
    factory: SpanFnFactory, split: SpanSplit, link: ForwardLink, measure_time: bool
) -> Record:
    """Study 8's Transformer or one of its baselines, on the stored test teachers."""
    launches = _launch(split, link, 8)  # exact, where the stored inputs are complex64
    errors, reference, model = _chain_fields(factory, split, link, launches, stored=True)
    receivers = {
        name: _receiver_errors(name, reference, model, _divergence(errors), split, link)
        for name in CODED_RECEIVERS
    }
    network = factory.model.name if isinstance(factory, SpanMap) else None
    # Every span applies the same map, so one span is enough and bounds the precise SSFM.
    span = replace(link, channel=link.channel.with_overrides({"fiber": {"n_spans": 1}}))
    cost = _cost(factory, span, split, measure_time, _divergence(errors))
    if "timing" in cost and network == "transformer":
        seed = split.frame_seeds()[0]
        cost["reference_timing"] = timing.measure(physics.precise, span, seed, warmup=0, repeats=1)
    return dict(
        study_id=8,
        figure_table="総説 §3.3.3・表1",
        network=network,
        reported_values=_reported(8, *TRANSFORMER_REPORTED),
        comparison="The reported values compare two trained models. ``transformer_improvement`` "
        "takes the record of the Transformer and one of a baseline.",
        full_band_nmse=_full_band(link, errors["chained"][-1]),
        receivers=receivers,
        reference="Stored span teachers of the test split (complex64), same ASE in both systems",
        reference_sha256=split.meta["sha256"]["y"],
        test_symbols_sha256=array_sha256(split.tx_symbols),
        launch_sha256=array_sha256(launches),
        test_frames=split.meta["frames"],
        min_bit_errors=MIN_BIT_ERRORS,
        guard_symbols=evaluate.GUARD_SYMBOLS,
        dbp_definition="Centre channel only, 3 or 10 equal-phase steps per span at "
        f"{link.channel.signal.sps_sim} sps, xi = 1",
        fft_length=link.n_samples,
        complexity=None,
        complexity_skipped=NO_FFT_COUNT.format(link.n_samples),
        speed_ratio_skipped="Step rule, frame length and hardware of the reported ratios are "
        "unconfirmed",
        chained=errors["chained"],
        one_step=errors["one_step"],
        **_divergence(*errors["chained"], *errors["one_step"], *receivers.values()),
        **cost,
    )


TRANSFORMER_REPORTED = ("NMSE改善率", "Q誤差の改善量")


def transformer_improvement(transformer: Record, baseline: Record) -> Record:
    """Study 8: the Transformer against one baseline, from their records of the same test."""
    shared = ["study_id", "split", "dataset_id", "power_dbm", "n_spans", "test_frames"]
    shared += ["test_symbols_sha256", "launch_sha256", "reference_sha256"]
    records = (transformer, baseline)
    if missing := [key for key in shared if any(r.get(key) in (None, "", []) for r in records)]:
        raise ValueError(f"a record does not identify its {missing}")
    if unequal := [key for key in shared if transformer[key] != baseline[key]]:
        raise ValueError(f"the two records differ in {unequal}")
    if (transformer["network"], baseline["network"]) != ("transformer", "bilstm"):
        raise ValueError("expected the record of the Transformer, then one of FDD-BiLSTM")
    rows = {"transformer": transformer["full_band_nmse"], "baseline": baseline["full_band_nmse"]}
    ours, theirs = rows["transformer"]["nmse"], rows["baseline"]["nmse"]
    field: Record = dict(nmse_improvement=None)
    if reason := _missing("nmse", **rows) or ("" if theirs else "baseline: zero NMSE"):
        field["nmse_skipped"] = reason
    else:
        field["nmse_improvement"] = 1 - ours / theirs

    def reduction(receiver: str, metric: str) -> Record:
        rows = {
            name: record["receivers"][receiver]
            for name, record in (("transformer", transformer), ("baseline", baseline))
        }
        status = {name: row["error_status"][metric] for name, row in rows.items()}
        if left_out := {name: s for name, s in status.items() if s not in USABLE}:
            return dict(value_db=None, skipped=left_out)
        ours, theirs = (abs(row["error_db"][metric]) for row in rows.values())
        return dict(value_db=theirs - ours)

    return dict(
        study_id=8,
        baseline=baseline["method"],
        distance_km=rows["baseline"]["distance_km"],
        **field,
        q_error_reduction={
            name: {metric: reduction(name, metric) for metric in ("q", "q_noise_loaded")}
            for name in CODED_RECEIVERS
        },
        definition="1 - NMSE_transformer / NMSE_baseline of the full band after the last span, and "
        "|Q error of the baseline| - |Q error of the Transformer| of the centre channel in dB",
        reported_values=_reported(8, *TRANSFORMER_REPORTED),
        comparison="The review gives 34 % and 1.44 dB without a definition, a distance, a receiver "
        "or the training spans of its baseline. They are not confirmed to be these quantities.",
    )


# Study 6: the paper's first training set and its test range.
FNO_TRAINING_DBM = (-3.0, 0.0, 3.0)
FNO_TEST_DBM = tuple(float(p) for p in range(-5, 6))
SCALAR_RECEIVERS = ("cdc", "dbp10")


def _largest(points: Sequence[Record], value: Callable[[Record], float | None]) -> Record:
    """Largest value over test powers, for bounds such as "below 0.002"."""
    if failure := _divergence(*points):
        return dict(value=None, n_points=len(points), **failure)
    found = {p["power_dbm"]: value(p) for p in points}
    missing = [power for power, v in found.items() if v is None]
    if missing or not found:
        return dict(value=None, n_points=len(points), skipped=f"no value at {missing} dBm")
    worst = max(found, key=lambda power: found[power] or 0.0)
    return dict(value=found[worst], n_points=len(points), power_dbm=worst)


def _abs_snr(receiver: str) -> Callable[[Record], float | None]:
    def value(point: Record) -> float | None:
        delta = point["receivers"][receiver]["error_db"]["snr"]
        return None if delta is None else abs(delta)

    return value


def _fno(
    factory: SpanFnFactory,
    split: SpanSplit,
    link: ForwardLink,
    measure_time: bool,
    count: Record | None = None,
) -> Record:
    sweep = _sweep(
        factory,
        split,
        link,
        measure_time,
        study=6,
        trained=FNO_TRAINING_DBM,
        tested=FNO_TEST_DBM,
        receivers=SCALAR_RECEIVERS,
    )
    return dict(
        study_id=6,
        figure_table="抄録",
        reported_values=_reported(6, "MSE", "実効SNR差"),
        comparison="Reported MSE < 0.002 and effective SNR within 1 dB at 1200 km. The MSE "
        "normalization, the ASE setting behind it and the receiver of the effective SNR are "
        "unconfirmed. The review gives nMSE < 0.0025 without ASE at -1 / 2 / 5 dBm and well "
        "below 0.02 for the three training sets. Here: field NMSE with ASE and the symbol SNR.",
        snr_definition="10 log10(symbol energy / error energy) in X after guard removal. "
        "Model minus precise SSFM on the same ASE",
        dbp_definition="10 equal-phase steps per span at 4 sps, xi = 1",
        y_skipped=Y_SKIPPED,
        formats_skipped="4QAM and 64QAM of the paper's training sets are left out",
        largest={
            role: {
                "nmse": _largest(rows, lambda p: p["nmse"]),
                **{f"abs_delta_snr_db_{r}": _largest(rows, _abs_snr(r)) for r in SCALAR_RECEIVERS},
            }
            for role, rows in _by_role(sweep["points"]).items()
        },
        complexity=count,
        speed_ratio_skipped="Hardware and step of the reported SSFM are unconfirmed",
        **sweep,
    )


@dataclass(frozen=True)
class CganLink:
    """One plan of study 2 and the rows of reported_values.csv that belong to it."""

    spans: int
    trained: tuple[float, ...]
    tested: tuple[float, ...]
    metric: str
    condition: str  # with the test power
    count_samples: int

    def reported_error(self, power_dbm: float) -> float:
        condition = self.condition.format(f"{power_dbm:g}".replace("-", "−"))
        return _reported(2, self.metric, condition=condition)[self.metric]["value"]


CGAN_LINKS = {
    "cgan": CganLink(
        spans=4,
        trained=(-2.0, 0.0, 2.0, 4.0),
        tested=(-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 4.5),
        metric="式(7)の正規化MSE",
        condition="200 km {} dBm",
        count_samples=500,
    ),
    "cgan_1000km": CganLink(
        spans=20,
        trained=(0.0,),
        tested=(0.0,),
        metric="振幅の正規化MSE",
        condition="1000 km {} dBm 20回平均",
        count_samples=40000,
    ),
}
STREAM_OTHER_ASE = 5  # 0 to 2 belong to the simulator, 3 and 4 to CGAN and the launch noise


def _map_fields(
    factory: LinkMap, split: SpanSplit, test: ForwardLink, launches: np.ndarray
) -> Received:
    """Received fields of one whole-link map, and how much ASE alone changes the reference."""
    quiet = replace(test, channel=test.channel.with_overrides({"amplifier": {"ase": False}}))
    reference, model, redrawn, silent = [], [], [], []
    with torch.no_grad():
        for x, seed in zip(launches, split.frame_seeds(), strict=True):
            field = test.propagator.to_tensor(x)
            reference.append(test.propagate(field, seed))
            model.append(factory.predict(test, field, factory.draw(test, seed)))
            redrawn.append(test.propagate(field, stream_seed(seed, STREAM_OTHER_ASE)))
            silent.append(quiet.propagate(field, seed))
    ref, mine, *others = (
        [y[: test.polarizations].cpu().numpy() for y in fields]
        for fields in (reference, model, redrawn, silent)
    )
    if not all(np.isfinite(y).all() for y in ref):
        raise ValueError("non-finite received reference")
    noise = [evaluate.waveform_errors(fields, ref) for fields in others]
    errors: Record = {**evaluate.waveform_errors(mine, ref)}
    failed = not all(map(math.isfinite, errors.values()))
    if failed:
        errors = dict(
            dict.fromkeys(errors),
            status="diverged",
            first_diverged_span=test.n_spans,  # the map has no output before the last one
            reason="non-finite received field of the whole-link map",
        )
    errors["ase_only"] = dict(zip(("another_draw", "no_ase"), noise, strict=True))
    return errors, reference, None if failed else model


def _published_count(samples: int, factory: LinkMap, link: ForwardLink) -> Record:
    """Eqs. (8) and (10) of the paper at its own data length, in real multiplications."""
    config, spans = factory.model.config, link.n_spans
    sizes = (80 * spans + config.latent + 8, *config.widths, 8)
    step = 4 * samples * math.log2(samples) + 10 * samples
    reported = _reported(
        2,
        "GANの実乗算",
        "SSFMの実乗算",
        condition=f"{link.channel.link_length / 1000:g} km {samples} samples",
    )
    return dict(
        data_samples=samples,
        gan=samples / 4 * sum(a * b for a, b in pairwise(sizes)),
        ssfm_paper_step=spans * round(link.channel.fiber.span_length_km / 0.01) * step,
        ssfm_this_teacher=spans * len(link.steps) * step,
        reported_values=reported,
        definition="Whole link and all data samples. Eq. (10) without the power input, BN and "
        "activations. Eq. (8) with k = 10: the text gives no k, and 10 returns both reported "
        "SSFM counts. ``complexity`` uses the common rules per symbol instead.",
    )


def _cgan(
    factory: LinkMap,
    split: SpanSplit,
    link: ForwardLink,
    measure_time: bool,
    count: Record | None = None,
) -> Record:
    plan = link.channel.name.removeprefix("paper_")
    conditions = CGAN_LINKS[plan]
    sweep = _sweep(
        factory,
        split,
        link,
        measure_time,
        study=2,
        trained=conditions.trained,
        tested=conditions.tested,
        receivers=("cdc", "dbp"),
        compare=_map_fields,
    )
    for point in sweep["points"]:
        point["reported_nmse"] = conditions.reported_error(point["power_dbm"])
    sweep["reference"] = (
        "Precise SSFM repropagated from the same test seeds at each power. Its ASE is shared "
        "between the powers, not with the model: the generator draws its own latent, so model and "
        "reference are not paired in their noise."
    )
    return dict(
        study_id=2,
        plan=plan,
        nmse_definition="sum((f(model) - f(precise SSFM))²)/sum(f(precise SSFM)²) of the received "
        "field after the last EDFA and its ASE, X polarization only (Y is empty), all samples and "
        "frames pooled before division. nmse: complex field, amplitude_nmse: |E|, power_nmse: |E|²",
        comparison="Reported values follow Eq. (7), the normalized MSE of power in the text and on "
        "the axis of Fig. 11, whose caption says amplitudes. power_nmse and amplitude_nmse are the "
        "two readings. The model does not know the ASE of the reference. ase_only holds the same "
        "errors of the precise SSFM with another draw and without any ASE, on these test frames. "
        "They are reference values for the contribution of the noise, not a lower limit: the "
        "conditional mean of |E| or |E|² has the smallest squared error, not the noiseless field.",
        dbp_definition="As many equal-phase steps per span as the teacher at 4 sps, xi = 1. The "
        "paper gives no DBP step",
        y_skipped=Y_SKIPPED,
        latent="Seed stream 3 of each test frame, one draw per symbol, independent of the ASE",
        complexity=count,
        reference_complexity=runner.physics_count("precise", link),
        published_count=_published_count(conditions.count_samples, factory, link),
        speed_ratio_skipped="Reported times use an RTX 2080 Ti and SSFM steps of 0.01 km",
        formats_skipped="Other modulation formats, Gaussian inputs, 10 dBm and the other distances "
        "of Figs. 7 to 16 are left out",
        **sweep,
    )


# Study 4: training and test powers, and the symbol error of its Fig. 2(b).
PINO_DBM = (-3.0, 0.0, 3.0)
PINO_SYMBOL_MSE = 5e-4


def _symbol_errors(values: np.ndarray) -> Record:
    return dict(
        share_below=float(np.mean(values < PINO_SYMBOL_MSE)),
        median=float(np.median(values)),
        p95=float(np.quantile(values, 0.95)),
    )


def _chain_with_symbols(
    factory: SpanFnFactory, split: SpanSplit, test: ForwardLink, launches: np.ndarray
) -> Received:
    """The chain of all spans, with the error of each symbol after the first one."""
    errors, reference, model = _chain_fields(factory, split, test, launches)
    span_fn, sps = factory(test), test.channel.signal.sps_sim
    power = 1e-3 * 10 ** (test.launch_power_dbm / 10)
    rows = []
    with torch.no_grad():
        for x in launches:
            field = test.propagator.to_tensor(x)
            difference = span_fn(field, 0) - test.reference_span(field, 0)
            error = difference[: test.polarizations].abs().square().sum(0)
            rows.append((error.reshape(-1, sps).mean(1) / power).cpu().numpy())
    before = np.concatenate(rows)
    if np.isfinite(before).all():
        errors["symbol_mse_80_km"] = dict(
            after_gain=_symbol_errors(before * test.gain), before_gain=_symbol_errors(before)
        )
    else:
        failure = dict(status="diverged", first_diverged_span=1, reason="non-finite symbol error")
        errors.update(symbol_mse_80_km=None, **failure)
    return errors, reference, model


def _pino(
    factory: SpanFnFactory,
    split: SpanSplit,
    link: ForwardLink,
    measure_time: bool,
    count: Record | None = None,
) -> Record:
    sweep = _sweep(
        factory,
        split,
        link,
        measure_time,
        study=4,
        trained=PINO_DBM,
        tested=PINO_DBM,
        receivers=SCALAR_RECEIVERS,
        compare=_chain_with_symbols,
    )
    return dict(
        study_id=4,
        figure_table="図2(b)",
        reported_values=_reported(4, "シンボルMSEが0.0005未満の割合"),
        comparison="Reported: more than 95% of the symbols below 5e-4 after 80 km at each power, "
        "the MSE normalized by the launch power. The paper does not say whether the field has the "
        "span loss. Its waveforms in Fig. 3 have about the launch amplitude, so after_gain is the "
        "nearer reading. before_gain is smaller by the span loss of 16 dB.",
        symbol_mse_definition="Mean of |model - precise SSFM|² over the 4 samples of a symbol, "
        "divided by the nominal launch power, after span 1. Shares over all symbols and frames",
        snr_definition="10 log10(symbol energy / error energy) in X after guard removal. "
        "Model minus precise SSFM on the same launch noise and ASE",
        dbp_definition="10 equal-phase steps per span at 4 sps, xi = 1. The paper gives no step",
        launch_noise="OSNR 30 dB in 0.1 nm, in the launch of both systems, seed stream 4",
        y_skipped=Y_SKIPPED,
        complexity=count,
        speed_ratio_skipped="Hardware and SSFM step of the reported factor 1013 are unconfirmed",
        formats_skipped="OOK and QPSK are left out",
        **sweep,
    )


# Study 5: signals of Fig. 5, and the spans after which Fig. 6 compares the SNR.
OFDM_SUBCARRIERS = (256, 512, 1024, 2048)
OFDM_DBP_SPANS = (5, 10, 15, 20)
OFDM_COUNT = {"samples": 200 * 320, "spans": 20}  # of the reported multiplications
OFDM_COMMON_SAMPLES = 65_536  # nearest frame that the radix-2 counting rule covers


def ofdm_test(subcarriers: int, *, ase: bool) -> dict[str, dict[str, Any]]:
    """From the teachers' channel to a test: whole link, a quarter of the symbol as prefix."""
    return {
        "ofdm": {"fft_size": subcarriers, "cyclic_prefix": subcarriers // 4},
        "fiber": {"n_spans": OFDM_DBP_SPANS[-1]},
        "amplifier": {"ase": ase},
    }


def ofdm_payload(signal: OfdmSignalConfig, n_samples: int, stored: int) -> int:
    """Data symbols of a tested signal. Its relaunch is compared with the first of the stored."""
    where = f"study 5 at {signal.fft_size} subcarriers"
    try:
        count = ofdm.data_symbols(signal, n_samples)
    except ValueError as error:
        raise ValueError(f"{where}: {error}") from error
    if count > stored:
        raise ValueError(
            f"{where}: {count} data symbols in {n_samples} DAC samples, but only {stored} stored"
        )
    return count


def _evm(row: Record) -> float | None:
    return None if row["nmse"] is None else 100 * math.sqrt(row["nmse"])


def _ofdm_point(
    factory: SpanFnFactory, split: SpanSplit, link: ForwardLink, subcarriers: int, ase: bool
) -> Record:
    """One signal over the whole link: EVM after every span, and with ASE the SNR after DBP."""
    channel = link.channel.with_overrides(ofdm_test(subcarriers, ase=ase))
    test = ForwardLink.build(channel, link.launch_power_dbm, split.n_symbols, link.device)
    signal = channel.ofdm
    # Fewer data symbols fit next to longer training symbols. They are the first of the stored.
    count = ofdm_payload(signal, split.n_symbols, split.tx_symbols.shape[-1])
    split = replace(split, tx_symbols=split.tx_symbols[..., :count])
    launches = _launch(split, test, 5)
    receivers = []
    if ase:
        errors = evaluate.SpanErrors(range(1, test.n_spans + 1))
        receivers = evaluate.cdc_by_distance(
            factory,
            replace(split, x=launches[:, None]),
            test,
            OFDM_DBP_SPANS,
            errors=errors,
            receiver="dbp",
            guard=0,
        )
        chained = errors.report()["chained"]
    else:
        chained = _chain_fields(factory, split, test, launches)[0]["chained"]
    for row in chained:
        row["evm_percent"] = _evm(row)
    for row in receivers:
        _pool_snr(row)
        row["delta_snr_db"] = row["polarizations"]["X"]["delta_snr_db"]
    return dict(
        subcarriers=subcarriers,
        cyclic_prefix=signal.cyclic_prefix,
        ase=ase,
        distance_km=channel.link_length / 1000,
        payload=dict(
            ofdm_symbols=count // signal.n_data,
            data_subcarriers=signal.n_data,
            overhead=f"{signal.training_symbols} training symbols per frame and "
            f"{signal.pilot_subcarriers} pilot subcarrier of the shared transmitter",
        ),
        reference_steps_per_span=len(test.steps),
        launch_sha256=array_sha256(launches),
        nmse=chained[-1]["nmse"],
        evm_percent=chained[-1]["evm_percent"],
        chained=chained,
        dbp=receivers,
        **_divergence(*chained, *receivers),
    )


def _ofdm(
    factory: SpanFnFactory, split: SpanSplit, link: ForwardLink, measure_time: bool
) -> Record:
    points = [
        _ofdm_point(factory, split, link, n, ase) for n in OFDM_SUBCARRIERS for ase in (False, True)
    ]
    # The anchor of the timing is the signal behind the paper's own times, with ASE.
    anchor = next(p for p in points if p["ase"])
    channel = link.channel.with_overrides(ofdm_test(anchor["subcarriers"], ase=True))
    test = ForwardLink.build(channel, link.launch_power_dbm, split.n_symbols, link.device)
    reported = {
        ase: _reported(5, "EVM", condition=f"2048副搬送波 1600 km ASE{label}")["EVM"]
        for ase, label in ((False, "なし"), (True, "あり"))
    }
    return dict(
        study_id=5,
        figure_table="図5・6",
        ase=[False, True],
        n_spans=test.n_spans,
        evm=[
            {
                **{k: p[k] for k in ("subcarriers", "distance_km", "ase", "evm_percent")},
                "reported_percent": reported[p["ase"]]["value"],
                **_divergence(*p["chained"]),
            }
            for p in points
            if p["subcarriers"] == 2048
        ],
        reported_values={
            "evm_no_ase": reported[False],
            "evm_ase": reported[True],
            **_reported(5, "SNR差の範囲下端", "SNR差の範囲上端"),
        },
        comparison="EVM is 100 sqrt(NMSE) of the field before the last EDFA, in %, without any "
        "compensation and with the same ASE. Whether the paper takes the field before or after "
        "that EDFA is not recorded. The reported SNR differences of 0.60 to 1.02 dB have no "
        "recorded subcarrier count, DBP step or receiver, so every count is measured here.",
        snr_definition="10 log10(symbol energy / error energy) over the data subcarriers of all "
        "frames after DBP. delta_snr_db is the model minus the precise SSFM on the same ASE",
        dbp_definition="As many equal-phase steps per span as the teacher at 4 samples, xi = 1, "
        "over the distance so far. " + ofdm.RECEIVER,
        y_skipped=Y_SKIPPED,
        test_symbols_sha256=array_sha256(split.tx_symbols),
        test_frames=split.meta["frames"],
        points=points,
        speed_ratio_skipped="The reported times are CPU times of an unrecorded processor",
        left_out="160 and 500 GBd, which need their own trained models, and the BiLSTM comparison",
        **_ofdm_count(factory, test),
        **_divergence(*points),
        **_cost(factory, test, split, measure_time, _divergence(*anchor["chained"])),
    )


def _ofdm_count(factory: Model, test: ForwardLink) -> Record:
    """The paper's rule on its own signal, and the common rules on the nearest radix-2 frame."""
    if not isinstance(factory, SpanMap):
        return dict(complexity_skipped="physics test control without a learned model")
    model = factory.model
    per_sample = model.matrix_products()
    return dict(
        published_count=dict(
            per_sample=per_sample,
            transformer=per_sample * OFDM_COUNT["samples"] * OFDM_COUNT["spans"],
            **OFDM_COUNT,
            reported_values=_reported(5, "Transformerの乗算数", "SSFMの乗算数"),
            definition="Weight matrices only, for 200 OFDM symbols of 320 samples and 20 spans",
        ),
        common_rule_count=dict(
            n_symbols=OFDM_COMMON_SAMPLES,
            model=chain_count(model, OFDM_COMMON_SAMPLES, model.sps, test.n_spans),
            reference=complexity.ssfm_link_count(
                OFDM_COMMON_SAMPLES, model.sps, len(test.steps), test.n_spans, 1
            ),
            scope="Per DAC sample, for a frame of 65,536 of them instead of the evaluated "
            f"{test.n_symbols:,}. No whole number of 320-sample OFDM symbols has that length, "
            "so this is not a count of an evaluated frame",
        ),
        complexity=None,
        complexity_skipped=NO_FFT_COUNT.format(test.n_samples),
    )


# Study 1: share of the reference's power inside the band that splits the error.
BAND_SHARE = 0.99


def _with_sums(sums: Record) -> Record:
    """The ratio of every pair of sums, null without an error, and the sums themselves."""
    ratios = {
        name: None if s["sum_sq_error"] is None else s["sum_sq_error"] / s["sum_sq_signal"]
        for name, s in sums.items()
    }
    return dict(ratios, sums=sums)


def _spectrum_errors(
    model: Sequence[np.ndarray] | None, reference: Sequence[np.ndarray], rate_ghz: float
) -> Record:
    """nMSE of the power spectrum, and how much of the field error is out of band.

    Without a model the band and the sums of the reference remain."""
    frequency = np.abs(np.fft.fftfreq(reference[0].size, 1 / rate_ghz))
    lines = np.abs(np.fft.fft(reference)) ** 2  # [frame, bin]
    ascending = np.argsort(frequency)
    inside = np.cumsum(lines.sum(axis=0)[ascending])
    edge = frequency[ascending][np.searchsorted(inside, BAND_SHARE * inside[-1])]
    first_bins = {"nmse": 0, "nmse_without_carrier": 1}
    sums: Record = {
        name: dict(sum_sq_error=None, sum_sq_signal=float(np.sum(lines[:, k:] ** 2)))
        for name, k in first_bins.items()
    }
    share = None
    if model is not None:
        difference = np.abs(np.fft.fft(model)) ** 2 - lines
        for name, k in first_bins.items():
            sums[name]["sum_sq_error"] = float(np.sum(difference[:, k:] ** 2))
        error = np.sum(np.abs(np.fft.fft(np.subtract(model, reference))) ** 2, axis=0)
        if total := float(np.sum(error)):
            share = float(np.sum(error[frequency > edge])) / total
    return dict(
        **_with_sums(sums),
        band_ghz=float(edge),
        error_share_outside=share,
        definition="sum((S_model - S_reference)²)/sum(S_reference²) with S = |FFT(E)|² of whole "
        "frames, all bins and frames pooled, without smoothing. The carrier line at frequency "
        "zero holds much of the power, so the ratio without it is given as well. sums: numerator "
        "and denominator of each ratio. "
        f"error_share_outside: error energy at |f| > band_ghz, the band with {BAND_SHARE:.0%} of "
        "the reference's power",
    )


def _decisions(
    fields: Sequence[np.ndarray], sent: np.ndarray, thresholds: np.ndarray, link: ForwardLink
) -> Record:
    """Symbol errors and one opening per eye, over the nominal spacing of the levels."""
    current = intensity.detect(np.stack(fields), link.channel.signal.sps_sim)
    spacing = 2e-3 * 10 ** (link.launch_power_dbm / 10) / thresholds.size
    pairs = [(current[sent == k], current[sent == k + 1]) for k in range(thresholds.size)]
    return dict(
        symbol_errors=int(np.sum(np.searchsorted(thresholds, current) != sent)),
        eye_opening=[float(upper.min() - lower.max()) / spacing for lower, upper in pairs],
    )


def _imdd(
    factory: Model,
    split: SpanSplit,
    link: ForwardLink,
    measure_time: bool,
    count: Record | None = None,
    *,
    training: SpanSplit,
) -> Record:
    channel, levels = link.channel, intensity_levels(link.channel)
    sps, name = channel.signal.sps_sim, {2: "OOK", 4: "PAM4"}[levels]
    # Both systems in the precision of the stored reference.
    model = [y[0].astype(split.x_rx.dtype) for y in evaluate.received_fields(factory, split, link)]
    model, reference = (np.asarray(e, dtype=np.complex128) for e in (model, split.x_rx[:, 0]))

    def index(symbols: np.ndarray) -> np.ndarray:
        return np.rint(symbols[:, 0].real * (levels - 1)).astype(int)

    # Halfway between the mean currents of neighbouring levels in the precise SSFM.
    current, known = intensity.detect(training.x_rx[:, 0], sps), index(training.tx_symbols)
    means = np.array([current[known == k].mean() for k in range(levels)])
    thresholds = (means[1:] + means[:-1]) / 2
    sent = index(split.tx_symbols)
    detection: Record = dict(
        symbols=sent.size,
        thresholds_w=thresholds.tolist(),
        reference=_decisions(reference, sent, thresholds, link),
        model=None,
        definition=f"|E|² through a Gaussian low-pass (3 dB at {intensity.BANDWIDTH:g} symbol "
        "rates), at the symbol centres. Thresholds halfway between the mean currents of the "
        "levels in the training frames of the precise SSFM at this power, the same for both. "
        "eye_opening: smallest current of the upper level minus largest of the lower one, over "
        "the nominal level spacing 2 P / (M - 1), the same for both. The transmitter scales each "
        "frame to the mean power P, so the spacing of a frame differs from the nominal one with "
        "its share of each level, by about 1 % for 16,384 symbols. Negative: closed",
    )
    sums: Record = {**evaluate.waveform_sums(model, reference)}
    errors = _with_sums(sums)
    failed = not all(math.isfinite(errors[name]) for name in sums)
    if failed:
        errors = dict(
            _with_sums({name: {**s, "sum_sq_error": None} for name, s in sums.items()}),
            status="diverged",
            first_diverged_span=link.n_spans,
            reason="non-finite received field of the whole-link map",
        )
    else:
        detection["model"] = _decisions(model, sent, thresholds, link)
    rate_ghz = sps * channel.signal.symbol_rate_gbaud
    limits = {
        "distance": ("振幅nMSE", f"{name} 20–80 km"),
        "power": ("波形nMSE", "0〜15 dBm 20–80 km"),
        "dispersion": ("波形nMSE", "分散16–32 ps/(nm·km)"),
        "spectrum": ("スペクトル電力nMSE", f"{name} 20–80 km"),
    }
    return dict(
        study_id=1,
        modulation=name,
        distance_km=channel.link_length / 1000,
        dispersion_ps_per_nm_km=channel.fiber.dispersion_ps_per_nm_km,
        nmse_definition="sum((f(model) - f(precise SSFM))²)/sum(f(precise SSFM)²) of the received "
        "field after the ideal gain, X polarization only (Y is empty), all samples and frames "
        "pooled before division. nmse: complex field, amplitude_nmse: |E|, power_nmse: |E|². "
        "sums: numerator and denominator of each",
        reported_values={
            key: _reported(1, metric, condition=condition)[metric]
            for key, (metric, condition) in limits.items()
        },
        comparison="Reference only. The paper is not available and the review defines none of its "
        "nMSEs. It gives neither the power of the distance sweep nor that of the dispersion "
        "sweep, and an optical low-pass filter that this network does not have.",
        y_skipped=Y_SKIPPED,
        **errors,
        spectrum=_spectrum_errors(None if failed else model, reference, rate_ghz),
        direct_detection=detection,
        complexity=count,
        reference_complexity=runner.physics_count("precise", link),
        speed_ratio_skipped="Hardware and SSFM step of the reported 20 % are unknown",
        **_cost(factory, link, split, measure_time, errors),
    )


def _training_condition_change(rows: list[Record], anchor: Record) -> None:
    """Within one frozen model only. Eq. (S1) requires a different trained model."""
    for row in rows:
        row["change_from_training_condition_db"] = None
        if _divergence(row, anchor):
            row.update(
                change_status="diverged", change_skipped="point or training condition diverged"
            )
        elif row["nmse"] > 0 and anchor["nmse"] > 0:
            row["change_from_training_condition_db"] = row["nmse_db"] - anchor["nmse_db"]
        else:
            row["change_skipped"] = "zero NMSE at this point or the training condition"


def _repeat(factory: SpanFnFactory, steps: int) -> SpanFnFactory:
    # Physics controls already use the requested link length. The neural map
    # changes its receptive field and iteration count, sharing every parameter.
    if not isinstance(factory, SpanMap):
        return factory
    model = copy(factory.model)
    model.config = replace(model.config, steps=steps)
    return replace(factory, model=model)


def _launch(split: SpanSplit, test: ForwardLink, study: int) -> np.ndarray:
    """Launch at the actual power of ``test`` from the shared test seeds, ``[F, 2, n]``."""
    launches = []
    for frame, seed in enumerate(split.frame_seeds()):
        _, symbols, x = test.launch(seed)
        if not np.array_equal(symbols, split.tx_symbols[frame]):
            raise ValueError(f"study {study} test seed does not reproduce launch symbols")
        launches.append(x.cpu().numpy())
    return np.stack(launches)


def _seno_point(
    factory: SpanFnFactory,
    split: SpanSplit,
    link: ForwardLink,
    power: int,
    km: int,
    spans: int,
) -> tuple[Record, ForwardLink]:
    channel = link.channel.with_overrides({"fiber": {"n_spans": spans, "span_length_km": km}})
    test = ForwardLink.build(channel, power, split.n_symbols, link.device)
    # Rescaling stored complex64 fields would introduce different rounding in the 10 dBm pair.
    x = _launch(split, test, 15)[:, None]
    (row,) = evaluate.chain_without_ase(factory, replace(split, x=x), test, (spans,), checked=True)
    row.update(
        power_dbm=power,
        distance_km=km * spans,
        span_length_km=km,
        local_steps=spans * (km // 20),
        reference_steps_per_span=len(test.steps),
        launch_sha256=array_sha256(x),
        nmse_db=10 * math.log10(row["nmse"]) if row["nmse"] else None,
    )
    if row["nmse_db"] is None:
        row["nmse_db_skipped"] = row.get("reason", "zero NMSE, logarithm undefined")
    return row, test


def _seno(
    factory: SpanFnFactory,
    split: SpanSplit,
    link: ForwardLink,
    measure_time: bool,
) -> Record:
    plan = link.channel.name.removeprefix("paper_")
    record = dict(
        study_id=15,
        plan=plan,
        local_step_km=20,
        training_power_dbm=link.launch_power_dbm,
        training_fibre_km=link.channel.fiber.span_length_km,
        test_symbols_sha256=array_sha256(split.tx_symbols),
        test_frames=split.meta["frames"],
        reference="Precise SSFM repropagated from paired test seeds at each condition, no ASE.",
        delta_gen_skipped="Supplement Eq. (S1) requires two completed runs at the same test point.",
        speed_ratio_skipped="Frame length differs from Supplement Table S2",
        transmission_skipped="Pre-EDFA fields only, no receiver",
    )
    if plan != "seno":
        power = int(link.launch_power_dbm)
        km = int(link.channel.fiber.span_length_km)
        spans = 5 if plan == "seno_p10" else 1
        point, test = _seno_point(factory, split, link, power, km, spans)
        return dict(
            **record,
            role="baseline",
            paired_plan="seno",
            sweep="power" if spans == 5 else "distance",
            point=point,
            **_divergence(point),
            **_seno_cost(factory, test, split, measure_time, point),
        )

    power_rows, distance_rows = [], []
    for power in range(11):
        row, test = _seno_point(factory, split, link, power, 80, 5)
        if power == 5:
            power_cost = _seno_cost(factory, test, split, measure_time, row)
        power_rows.append(row)
    for km in range(20, 121, 20):
        rule = _repeat(factory, km // 20)
        row, test = _seno_point(rule, split, link, 5, km, 1)
        row.update(**_seno_cost(rule, test, split, measure_time, row))
        distance_rows.append(row)

    power_anchor = next(r for r in power_rows if r["power_dbm"] == 5)
    distance_anchor = next(r for r in distance_rows if r["distance_km"] == 80)
    _training_condition_change(power_rows, power_anchor)
    _training_condition_change(distance_rows, distance_anchor)
    beyond = [r for r in distance_rows if r["distance_km"] > 80]
    if _divergence(*beyond):
        worst = dict(
            worst_beyond_80_km_nmse_db=None,
            worst_beyond_80_km_status="diverged",
            worst_beyond_80_km_skipped="model diverged beyond 80 km",
        )
    else:
        worst = dict(worst_beyond_80_km_nmse_db=max(beyond, key=lambda r: r["nmse"])["nmse_db"])
    # Span indices restart at each launch. Keep the first failed test point in sweep order.
    for row in power_rows + distance_rows:
        if row.get("status") == "diverged":
            record.update(
                _divergence(row),
                first_diverged_point={k: row[k] for k in ("power_dbm", "distance_km")},
            )
            break
    return dict(
        **record,
        role="generalization",
        reported_values=_reported(15, "最悪NMSE"),
        comparison="Absolute NMSE is reference only. Paper ASE treatment unconfirmed.",
        change_from_training_condition_definition=(
            "10 log10(NMSE / anchor NMSE) within one frozen model and sweep"
        ),
        power=dict(
            anchor={
                "power_dbm": 5,
                "distance_km": 400,
                "nmse": power_anchor["nmse"],
                **_divergence(power_anchor),
            },
            points=power_rows,
            paired_plan_at_10_dbm="seno_p10",
            cost_scope="5 x 80 km, timed at 5 dBm only",
            **power_cost,
        ),
        distance=dict(
            anchor={
                "power_dbm": 5,
                "distance_km": 80,
                "nmse": distance_anchor["nmse"],
                **_divergence(distance_anchor),
            },
            points=distance_rows,
            paired_plan_at_120_km="seno_d120",
            **worst,
            geometry="single fibre, no intermediate gain",
        ),
    )


def _seno_cost(
    factory: SpanFnFactory, link: ForwardLink, split: SpanSplit, measure_time: bool, result: Record
) -> Record:
    cost = _cost(factory, link, split, measure_time, result)
    if isinstance(factory, SpanMap):
        cost["complexity"] = chain_count(
            factory.model, link.n_symbols, factory.model.sps, link.n_spans
        )
    else:
        cost["complexity_skipped"] = "physics test control without a learned model"
    return cost


def evaluate_seno(
    name: str, factory: SpanFnFactory, dataset_id: str, power_dbm: float, **kwargs: Any
) -> Record:
    channel = kwargs["channel"]
    if (
        isinstance(factory, SpanMap)
        and factory.model.config.steps * 20 != channel.fiber.span_length_km
    ):
        raise ValueError("study 15 model and teacher disagree on the 20 km step count")
    return _evaluate(_seno, name, factory, dataset_id, power_dbm, **kwargs)


def evaluate_seq2seq(*args: Any, **kwargs: Any) -> Record:
    return _evaluate(_seq2seq, *args, **kwargs)


# All that a sweep reads. The file also holds x_rx. The fields of a sweep come from the seeds.
LABELS = ("tx_symbols", "tx_bits")


def evaluate_coded(
    name: str, factory: SpanFnFactory, dataset_id: str, power_dbm: float, **kwargs: Any
) -> Record:
    codes = fixed_link_codes(kwargs["channel"])
    if isinstance(factory, SpanMap) and not np.allclose(factory.model.config.fixed_codes, codes):
        raise ValueError("study 14 model and channel disagree on the fixed codes")
    return _evaluate(_coded, name, factory, dataset_id, power_dbm, arrays=LABELS, **kwargs)


def evaluate_transformer(*args: Any, **kwargs: Any) -> Record:
    # The launch comes from the seeds, every other span input from the stored outputs.
    return _evaluate(_transformer, *args, arrays=("y", *LABELS), **kwargs)


def evaluate_fno(*args: Any, **kwargs: Any) -> Record:
    return _evaluate(_fno, *args, arrays=LABELS, **kwargs)


def evaluate_cgan(
    name: str, factory: Model, dataset_id: str, power_dbm: float, **kwargs: Any
) -> Record:
    if not isinstance(factory, LinkMap):
        raise ValueError("study 2 evaluates one map of the whole link")
    return _evaluate(_cgan, name, factory, dataset_id, power_dbm, arrays=LABELS, **kwargs)


def evaluate_pino(*args: Any, **kwargs: Any) -> Record:
    return _evaluate(_pino, *args, arrays=LABELS, **kwargs)


def evaluate_ofdm(*args: Any, **kwargs: Any) -> Record:
    return _evaluate(_ofdm, *args, arrays=("tx_symbols",), **kwargs)


def evaluate_imdd(
    name: str, factory: Model, dataset_id: str, power_dbm: float, **kwargs: Any
) -> Record:
    arrays, root = ("x_rx", "tx_symbols"), kwargs.get("dataset_root")
    training = runner.load_span_split(dataset_id, power_dbm, "train", root=root, arrays=arrays)
    options = dict(arrays=arrays, training=training, **kwargs)
    return _evaluate(_imdd, name, factory, dataset_id, power_dbm, **options)


def evaluate_hybrid(*args: Any, **kwargs: Any) -> Record:
    return _evaluate(_hybrid, *args, **kwargs)


def evaluate_learned_link(*args: Any, **kwargs: Any) -> Record:
    return _evaluate(_learned_link, *args, **kwargs)


def evaluate_deeponet(*args: Any, **kwargs: Any) -> Record:
    return _evaluate(_deeponet, *args, **kwargs)
