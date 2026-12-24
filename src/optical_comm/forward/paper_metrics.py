"""Paper comparisons on independent frames, after checkpoint selection."""

from __future__ import annotations

import csv
import json
import math
import time
from collections.abc import Callable, Sequence
from copy import copy
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from optical_comm.data.storage import array_sha256, repo_root
from optical_comm.forward import evaluate, physics, runner, timing
from optical_comm.forward.data import SpanSplit
from optical_comm.forward.link import ForwardLink
from optical_comm.forward.physics import SpanFnFactory
from optical_comm.forward.surrogate import SpanMap, chain_count
from optical_comm.simulation.config import ChannelConfig

type Record = dict[str, Any]


def _reported(study: int, *metrics: str) -> Record:
    """Carry the exact source, condition and relation into each measurement."""
    with (repo_root() / "docs/forward/reported_values.csv").open(encoding="utf-8") as stream:
        rows = [r for r in csv.DictReader(stream) if int(r["study_id"]) == study]
    result = {}
    for metric in metrics:
        (row,) = [r for r in rows if r["metric"] == metric]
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
    factory: SpanFnFactory, link: ForwardLink, split: SpanSplit, measure_time: bool, result: Record
) -> Record:
    if result.get("status") == "diverged":
        return {"timing_skipped": "model diverged at this test condition"}
    if not measure_time:
        return {"timing_skipped": "disabled by measure_time=False"}
    return {"timing": timing.measure(factory, link, split.frame_seeds()[0])}


def _evaluate(
    comparison: Callable[..., Record],
    name: str,
    factory: SpanFnFactory,
    dataset_id: str,
    power_dbm: float,
    *,
    channel: ChannelConfig,
    device: str,
    provenance: Record | None = None,
    measure_time: bool = True,
    root: Path | None = None,
    dataset_root: Path | None = None,
    **options: Any,
) -> Record:
    out = runner._new_metrics_path("paper", name, power_dbm, root)
    started = time.perf_counter()
    split = runner.load_span_split(
        dataset_id, power_dbm, "test", root=dataset_root, arrays=("x", "tx_symbols")
    )
    if not np.isfinite(split.x[:, 0]).all() or not np.isfinite(split.tx_symbols).all():
        raise ValueError("non-finite test launch field or symbols")
    link, record = runner._test_record(name, "paper", split, channel, device, provenance)
    record.update(
        ase=channel.amplifier.ase,
        nmse_definition="sum(|model - precise SSFM|²)/sum(|precise SSFM|²), pre-EDFA, "
        "all samples, both polarizations and all frames pooled before division",
        **comparison(factory, split, link, measure_time, **options),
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
        snr_definition="10 log10(sum symbol energy / sum error energy), pooled X+Y after "
        "guard removal, matched ASE. Absolute model minus reference difference in dB.",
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


def _seq2seq(
    factory: SpanFnFactory, split: SpanSplit, link: ForwardLink, measure_time: bool
) -> Record:
    result = _cdc(factory, split, link, measure_time, (link.n_spans,), None, per_span=True)
    final = result["chained"][-1]
    return dict(
        study_id=10,
        figure_table="式(1)・図3–5",
        reported_values=_reported(10, "NMSE"),
        full_band_nmse=dict(
            distance_km=link.channel.link_length / 1000, nmse=final["nmse"], **_divergence(final)
        ),
        comparison="Reported 0.0037 at 1200 km is the full-band field error energy over the SSFM "
        "energy, as here. Original ASE treatment, frame length, stage-2 margins, sampled spans "
        "and test block unconfirmed. Post-CDC SNR of the centre channel is for information.",
        fft_length=link.n_samples,
        complexity_skipped=NO_FFT_COUNT.format(link.n_samples),
        speed_ratio_skipped="Reported times use other sequence lengths, steps and hardware",
        **result,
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
    # Launch at the actual power from the shared test seeds. Rescaling stored
    # complex64 fields would introduce different rounding in the 10 dBm pair.
    launches = []
    for frame, seed in enumerate(split.frame_seeds()):
        _, symbols, x = test.launch(seed)
        if not np.array_equal(symbols, split.tx_symbols[frame]):
            raise ValueError("study 15 test seed does not reproduce launch symbols")
        launches.append(x.cpu().numpy())
    x = np.stack(launches)[:, None]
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


def evaluate_hybrid(*args: Any, **kwargs: Any) -> Record:
    return _evaluate(_hybrid, *args, **kwargs)


def evaluate_learned_link(*args: Any, **kwargs: Any) -> Record:
    return _evaluate(_learned_link, *args, **kwargs)


def evaluate_deeponet(*args: Any, **kwargs: Any) -> Record:
    return _evaluate(_deeponet, *args, **kwargs)
