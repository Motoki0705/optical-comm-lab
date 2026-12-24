"""Single-carrier paper comparisons on independent frames, after checkpoint selection."""

from __future__ import annotations

import csv
import math
import time
from collections.abc import Callable, Sequence
from copy import copy
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

from optical_comm.data.storage import repo_root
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


def _cost(
    factory: SpanFnFactory, link: ForwardLink, split: SpanSplit, measure_time: bool
) -> Record:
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
    link, record = runner._test_record(name, "paper", split, channel, device, provenance)
    record.update(
        ase=channel.amplifier.ase,
        nmse_definition="sum(|model - precise SSFM|²)/sum(|precise SSFM|²), pre-EDFA, "
        "all samples, both polarizations and all frames pooled before division",
        **comparison(factory, split, link, measure_time, **options),
    )
    record["runtime_s"] = time.perf_counter() - started
    runner._write_json(out, record, exclusive=True)
    return record


def _cdc(
    factory: SpanFnFactory,
    split: SpanSplit,
    link: ForwardLink,
    measure_time: bool,
    spans: Sequence[int],
    count: Record,
    *,
    per_span: bool = False,
) -> Record:
    errors = evaluate.SpanErrors(
        range(1, link.n_spans + 1) if per_span else spans, one_step=per_span
    )
    points = evaluate.cdc_by_distance(factory, split, link, spans, errors=errors)
    for point in points:
        for system in ("reference", "model"):
            rows = [p[system] for p in point["polarizations"].values()]
            signal = sum(p["sum_sq_signal"] for p in rows)
            error = sum(p["sum_sq_error"] for p in rows)
            point[system + "_snr_db"] = (
                10 * math.log10(signal / error) if signal and error else None
            )
        ref, model = point["reference_snr_db"], point["model_snr_db"]
        if ref is None or model is None:
            point.update(abs_delta_snr_db=None, snr_skipped="zero signal or error energy")
        else:
            point["abs_delta_snr_db"] = abs(model - ref)
    return dict(
        complexity=count,
        transmission={"cdc": points},
        snr_definition="10 log10(sum symbol energy / sum error energy), pooled X+Y after "
        "guard removal, matched ASE. Absolute model minus reference difference in dB.",
        dbp_skipped="Only post-CDC constellation SNR is compared",
        **errors.report(),
        **_cost(factory, link, split, measure_time),
    )


def _hybrid(
    factory: SpanFnFactory, split: SpanSplit, link: ForwardLink, measure_time: bool, count: Record
) -> Record:
    spans = (10, 20, 30)
    corrected = _cdc(factory, split, link, measure_time, spans, count)
    coarse = _cdc(
        physics.coarse_ssfm(1),
        split,
        link,
        measure_time,
        spans,
        runner.physics_count("ssfm1", link),
    )
    improvements = []
    for i, point in enumerate(corrected["transmission"]["cdc"]):
        before = coarse["transmission"]["cdc"][i]["abs_delta_snr_db"]
        after = point["abs_delta_snr_db"]
        improvements.append(
            dict(
                distance_km=point["distance_km"],
                abs_snr_error_reduction_db=before - after if None not in (before, after) else None,
                nmse_reduction=coarse["chained"][i]["nmse"] - corrected["chained"][i]["nmse"],
            )
        )
    return dict(
        study_id=12,
        reported_values=_reported(12, "SNR誤差"),
        comparison="Reference only. Original SNR definition unconfirmed. "
        "Reduction = one coarse step alone minus corrected error.",
        speed_ratio_skipped="Hardware and timing scope of the reported SSFM ratios unconfirmed",
        coarse_ssfm=coarse,
        improvement=improvements,
        **corrected,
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


def _degradation(rows: list[Record], base: Record) -> None:
    for row in rows:
        row.update(nmse_db=None, relative_degradation_db=None)
        if row["nmse"] > 0:
            row["nmse_db"] = 10 * math.log10(row["nmse"])
            if base["nmse"] > 0:
                row["relative_degradation_db"] = 10 * math.log10(row["nmse"] / base["nmse"])
                continue
        row["degradation_skipped"] = "zero NMSE at test point or base, logarithm undefined"


def _repeat(factory: SpanFnFactory, steps: int) -> SpanFnFactory:
    # Physics controls already use the requested link length. The neural map
    # changes its receptive field and iteration count, sharing every parameter.
    if not isinstance(factory, SpanMap):
        return factory
    model = copy(factory.model)
    model.config = replace(model.config, steps=steps)
    return replace(factory, model=model)


def _seno(
    factory: SpanFnFactory,
    split: SpanSplit,
    link: ForwardLink,
    measure_time: bool,
    steps_per_span: int,
) -> Record:
    step_km = 80 // steps_per_span
    power_rows, distance_rows = [], []
    channel = link.channel.with_overrides({"fiber": {"n_spans": 5}})
    for power in range(11):
        test = ForwardLink.build(channel, power, split.n_symbols, link.device)
        # Only the launch amplitude changes. Never substitute an 80 km teacher for a sweep target.
        x = split.x.astype(np.complex128) * 10 ** ((power - link.launch_power_dbm) / 20)
        (row,) = evaluate.chain_without_ase(factory, replace(split, x=x), test, (5,))
        row.update(
            power_dbm=power,
            distance_km=400,
            local_steps=5 * steps_per_span,
            reference_steps_per_span=len(test.steps),
        )
        if power == 5:
            power_cost = _seno_cost(factory, test, split, measure_time)
        power_rows.append(row)

    for km in range(20, 121, 20):
        steps = km // step_km
        channel = link.channel.with_overrides({"fiber": {"span_length_km": km}})
        test = ForwardLink.build(channel, 5, split.n_symbols, link.device)
        rule = _repeat(factory, steps)
        (row,) = evaluate.chain_without_ase(rule, split, test, (1,))
        row.update(
            power_dbm=5,
            distance_km=km,
            local_steps=steps,
            reference_steps_per_span=len(test.steps),
            **_seno_cost(rule, test, split, measure_time),
        )
        distance_rows.append(row)

    power_base = next(r for r in power_rows if r["power_dbm"] == 5)
    distance_base = next(r for r in distance_rows if r["distance_km"] == 80)
    _degradation(power_rows, power_base)
    _degradation(distance_rows, distance_base)
    unseen = [r for r in distance_rows if r["distance_km"] != 80]
    extrapolation = [r["relative_degradation_db"] for r in unseen if r["distance_km"] > 80]
    worst = max(unseen, key=lambda r: r["nmse"])
    return dict(
        study_id=15,
        reported_values=_reported(15, "最悪NMSE", "最大相対劣化", "相対劣化"),
        comparison="Reference only. Paper ASE treatment and local step length unknown.",
        local_step_km=step_km,
        reference="Precise SSFM at each point from the same held-out launch frames, "
        "scaling field amplitude by 10^((power_dbm - 5)/20). Same frozen weights throughout.",
        relative_degradation_definition="10 log10(NMSE / base NMSE) within each sweep",
        power=dict(
            base={"power_dbm": 5, "distance_km": 400, "nmse": power_base["nmse"]},
            points=power_rows,
            cost_scope="5 x 80 km, timed at 5 dBm only",
            **power_cost,
        ),
        distance=dict(
            base={"power_dbm": 5, "distance_km": 80, "nmse": distance_base["nmse"]},
            points=distance_rows,
            worst_unseen_nmse_db=worst["nmse_db"],
            max_degradation_100_120_db=None if None in extrapolation else max(extrapolation),
            geometry="single fibre, no intermediate gain",
        ),
        speed_ratio_skipped="Different frame length and hardware from Supplement Table S2",
        transmission_skipped="SENO compares fields before the final EDFA, no receiver",
    )


def _seno_cost(
    factory: SpanFnFactory, link: ForwardLink, split: SpanSplit, measure_time: bool
) -> Record:
    cost = _cost(factory, link, split, measure_time)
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
    steps = factory.model.config.steps if isinstance(factory, SpanMap) else 4
    if steps not in (4, 8):
        raise ValueError("study 15 requires 4 or 8 local steps per 80 km")
    return _evaluate(_seno, name, factory, dataset_id, power_dbm, steps_per_span=steps, **kwargs)


def evaluate_hybrid(*args: Any, **kwargs: Any) -> Record:
    return _evaluate(_hybrid, *args, **kwargs)


def evaluate_deeponet(*args: Any, **kwargs: Any) -> Record:
    return _evaluate(_deeponet, *args, **kwargs)
