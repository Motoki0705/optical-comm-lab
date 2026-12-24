"""Evaluate one span or whole-link method at one launch power on the test split and save the record.

Whole-link models replace the span errors with received NMSE. CGAN transmission
differences are unpaired because the generator draws independent latent noise.

``outputs/forward/<track>/<method>/<power>/metrics.json`` holds the one-step,
chained (with and without ASE) and transmission metrics, the paired differences
to the precise SSFM after the same fixed DBP and after CDC only, the auxiliary
noise-loaded Q error, the complexity count and the GPU timing. The precise
SSFM's recovered symbols are cached once per (dataset, power, receiver) under
``outputs/forward/reference/<dataset>/<power>/bulk/`` (ignored by git).

Usage (physics baselines)::

    python -m optical_comm.forward.runner --dataset fwd_sc_dp16qam_32gbd_20x80km-b0a21cf13978 \
        --q-dataset fwd_sc_dp16qam_32gbd_20x80km_q64-438f34ab7fb0 \
        --methods precise linear ssfm1 --powers 0 3 6 --device cuda

Use a new --track for reruns. Existing metrics are never replaced.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import platform
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Sequence
from contextlib import AbstractContextManager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from optical_comm.data.storage import default_dataset_root, read_manifest, repo_root
from optical_comm.experiments.spec import outputs_root as shared_outputs_root
from optical_comm.forward import complexity, physics, timing
from optical_comm.forward.data import SpanSplit, load_span_split, power_dir
from optical_comm.forward.evaluate import (
    GUARD_SYMBOLS,
    cdc_by_distance,
    chain,
    chain_without_ase,
    fixed_dbp,
    loaded_noise_q_error,
    one_step_errors,
    paired_difference,
    received_errors,
    received_fields,
    recovered_symbols,
    residual_quantiles,
    seed_of,
    symbol_metrics,
)
from optical_comm.forward.link import ForwardLink
from optical_comm.forward.physics import SpanFnFactory
from optical_comm.forward.surrogate import LinkMap
from optical_comm.simulation.config import ChannelConfig, load_channel_config

RECEIVERS = ("dbp", "cdc")
QUIET_SPANS = (1, 5, 10, 20)


def outputs_root() -> Path:
    return shared_outputs_root() / "forward"


def _git() -> dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            return subprocess.run(
                ["git", *args], cwd=repo_root(), capture_output=True, text=True, check=True
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    status = run("status", "--porcelain", "--untracked-files=all", "--", "src", "configs/forward")
    return {
        "git_commit": run("rev-parse", "HEAD"),
        "git_dirty_src": bool(status) if status is not None else None,
    }


def check_run_path(track: str, name: str) -> None:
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


def _new_metrics_path(track: str, name: str, power_dbm: float, root: Path | None = None) -> Path:
    check_run_path(track, name)
    path = (root or outputs_root()) / track / name / power_dir(power_dbm) / "metrics.json"
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"{path} already exists. Choose a new --track.")
    return path


def _write_json(path: Path, payload: Any, *, exclusive: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        tmp = Path(staging) / path.name
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=float) + "\n")
        if exclusive:
            # Publish the complete record only if nobody else has claimed this path.
            path.hardlink_to(tmp)
        else:
            tmp.replace(path)  # Training may update its own summary after an evaluation error.


def reference_symbols(
    split: SpanSplit, link: ForwardLink, receiver: str, *, root: Path | None = None
) -> list[np.ndarray]:
    # The cache key is the dataset, power and receiver; the fixed DBP depends on nothing else.
    """Precise-SSFM symbols after ``receiver``, from the stored received fields (cached)."""
    base = (root or outputs_root()) / "reference" / split.meta["dataset_id"]
    path = base / power_dir(split.meta["power_dbm"]) / "bulk" / f"symbols_{receiver}.npz"
    if path.is_file():
        cached = np.load(path)
        return [cached[f"f{i}"] for i in range(split.n_frames)]
    symbols = recover_reference(split, link, receiver)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {f"f{i}": s for i, s in enumerate(symbols)}
    np.savez(path, **arrays)
    return symbols


def _test_record(
    name: str,
    track: str,
    split: SpanSplit,
    channel: ChannelConfig | None,
    device: str,
    provenance: dict[str, Any] | None,
) -> tuple[ForwardLink, dict[str, Any]]:
    power_dbm = split.meta["power_dbm"]
    if channel is None:
        channel = load_channel_config(split.meta["channel"])
    elif channel.name != split.meta["channel"]:
        raise ValueError("resolved channel does not match the test data")
    if channel.config_hash() != split.meta["channel_hash"]:
        raise ValueError("channel config changed since the dataset was generated")
    link = ForwardLink.build(channel, power_dbm, split.n_symbols, device)
    record: dict[str, Any] = {
        "method": name,
        "track": track,
        "dataset_id": split.meta["dataset_id"],
        "split": "test",
        "power_dbm": float(power_dbm),
        "n_frames": split.n_frames,
        "n_symbols_per_frame": split.n_symbols,
        "n_spans": split.n_spans,
        "provenance": {
            **(provenance or {}),
            **_git(),
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "platform": platform.platform(),
            "evaluated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        },
    }
    return link, record


def check_full_band(channel: ChannelConfig) -> None:
    if channel.amplifier.ase or channel.signal.n_channels != 5:
        raise ValueError("study 3 requires five channels and ASE disabled")
    if channel.fiber.n_spans != 5 or channel.fiber.span_length_km != 80:
        raise ValueError("study 3 Fig. 3(b) requires 5 spans of 80 km")


def evaluate_full_band(
    name: str,
    factory: SpanFnFactory,
    dataset_id: str,
    power_dbm: float,
    *,
    channel: ChannelConfig,
    device: str,
    provenance: dict[str, Any] | None = None,
    measure_time: bool = True,
    root: Path | None = None,
    dataset_root: Path | None = None,
) -> dict[str, Any]:
    """Yang 2022 Fig. 3(b): final pre-EDFA field of all carriers, before the receiver."""
    check_full_band(channel)
    out = _new_metrics_path("paper", name, power_dbm, root)
    started = time.perf_counter()
    split = load_span_split(
        dataset_id, power_dbm, "test", root=dataset_root, arrays=("x", "tx_symbols")
    )
    link, record = _test_record(name, "paper", split, channel, device, provenance)
    record.update(
        study_id=3,
        figure_table="図3(b)",
        power_mw_per_channel=10.0 ** (power_dbm / 10.0),
        n_channels=channel.signal.n_channels,
        distance_km=link.n_spans * channel.fiber.span_length_km,
        ase=False,
        nmse_definition=(
            "sum(|model - precise SSFM|^2) / sum(|precise SSFM|^2), summed over all frames, "
            "both polarizations and all full-band samples before the final EDFA and receiver"
        ),
        chained_without_ase=chain_without_ase(factory, split, link, (link.n_spans,)),
        fft_length=link.n_samples,
        complexity=None,
        complexity_skipped=(
            "Study 3 omits counts: the radix-2 rule requires a power-of-two FFT length "
            f"(this run: {link.n_samples})"
        ),
        transmission={},
        transmission_skipped="DBP/CDC ΔQ and ΔSNR are outside the Fig. 3(b) field comparison",
    )
    if measure_time:
        record["timing"] = timing.measure(factory, link, split.frame_seeds()[0])
    else:
        record["timing_skipped"] = "disabled by measure_time=False"
    record["runtime_s"] = time.perf_counter() - started
    _write_json(out, record, exclusive=True)
    return record


def check_distance_cdc(channel: ChannelConfig) -> None:
    if (
        channel.fiber.n_spans != 20
        or channel.fiber.span_length_km != 80
        or not channel.amplifier.ase
        or channel.signal.precompensation_fraction != 0
    ):
        raise ValueError("study 9 requires 20 spans of 80 km, ASE and no pre-compensation")


def evaluate_distance_cdc(
    name: str,
    factory: SpanFnFactory,
    dataset_id: str,
    power_dbm: float,
    *,
    channel: ChannelConfig,
    count: dict[str, Any],
    device: str,
    provenance: dict[str, Any] | None = None,
    measure_time: bool = True,
    root: Path | None = None,
    dataset_root: Path | None = None,
) -> dict[str, Any]:
    """Zheng 2024: compare post-CDC constellation SNR and separate noiseless field NMSE."""
    spans = (10, 20)
    check_distance_cdc(channel)
    out = _new_metrics_path("paper", name, power_dbm, root)
    started = time.perf_counter()
    split = load_span_split(
        dataset_id, power_dbm, "test", root=dataset_root, arrays=("x", "tx_symbols")
    )
    link, record = _test_record(name, "paper", split, channel, device, provenance)
    record.update(
        study_id=9,
        ase=True,
        reported_values={
            "delta_snr_db": {
                "source": "R",
                "figure_table": "§5.1.2",
                "metric": "SNR差",
                "relation": "<",
                "value": 0.5,
                "unit": "dB",
            },
            "chained_without_ase": {
                "source": "原報",
                "figure_table": "図4",
                "metric": "NMSE",
                "ase": False,
                "csv_row": None,
            },
        },
        complexity=count,
        transmission={"cdc": cdc_by_distance(factory, split, link, spans)},
        dbp_skipped="Post-DBP ΔQ is outside the study 9 constellation SNR comparison",
        chained_without_ase=chain_without_ase(factory, split, link, spans),
    )
    if measure_time:
        record["timing"] = timing.measure(factory, link, split.frame_seeds()[0])
    else:
        record["timing_skipped"] = "disabled by measure_time=False"
    record["runtime_s"] = time.perf_counter() - started
    _write_json(out, record, exclusive=True)
    return record


def recover_reference(split: SpanSplit, link: ForwardLink, receiver: str) -> list[np.ndarray]:
    """Recover directly from the stored precise SSFM fields, without a disk cache."""
    return [
        recovered_symbols(split.x_rx[f].astype(np.complex128), split.tx_symbols[f], link, receiver)
        for f in range(split.n_frames)
    ]


def waveform_metrics(
    factory: SpanFnFactory | LinkMap,
    split: SpanSplit,
    link: ForwardLink,
    spans: Sequence[int],
    record: dict[str, Any],
) -> list[np.ndarray]:
    """Record waveform errors and return the received fields for both receivers."""
    unpaired = isinstance(factory, LinkMap) and factory.unpaired
    if isinstance(factory, LinkMap):
        received = received_fields(factory, split, link)
        sums = received_errors(received, split)
        record.update(
            received_nmse=sums.error / sums.signal,
            received_sum_sq_error=sums.error,
            received_sum_sq_signal=sums.signal,
        )
        record["comparison"] = "unpaired" if unpaired else "paired"
        if unpaired:
            record["linear_residual_quantiles"] = residual_quantiles(received, split, link)
    else:
        record["one_step"] = one_step_errors(factory, split, link)
        per_span, received = chain(factory, split, link)
        record["chained"] = per_span
        record["chained_without_ase"] = chain_without_ase(factory, split, link, spans)
    return received


def transmission_metrics(
    received: Sequence[np.ndarray],
    q_split: SpanSplit,
    q_link: ForwardLink,
    references: Iterable[tuple[str, list[np.ndarray]]],
    *,
    unpaired: bool,
    guard: int = GUARD_SYMBOLS,
) -> dict[str, Any]:
    """Use the same receiver, guard and energy aggregation on each side."""
    transmission: dict[str, Any] = {}
    for receiver, ref in references:
        mine = [
            recovered_symbols(r, q_split.tx_symbols[f], q_link, receiver)
            for f, r in enumerate(received)
        ]
        m_ref, m_model = symbol_metrics(ref, q_split, guard), symbol_metrics(mine, q_split, guard)
        transmission[receiver] = {
            "reference": m_ref,
            "model": m_model,
            "unpaired" if unpaired else "paired": paired_difference(m_model, m_ref),
            "noise_loaded": loaded_noise_q_error(mine, ref, q_split, guard=guard),
        }
    return transmission


def evaluate_method(
    name: str,
    factory: SpanFnFactory | LinkMap,
    dataset_id: str,
    power_dbm: float,
    *,
    track: str,
    count: dict[str, Any],
    device: str = "cuda",
    provenance: dict[str, Any] | None = None,
    measure_time: bool = True,
    root: Path | None = None,
    dataset_root: Path | None = None,
    guard: int = GUARD_SYMBOLS,
    q_dataset_id: str | None = None,
    channel: ChannelConfig | None = None,
) -> dict[str, Any]:
    """Full evaluation of one method; writes and returns ``metrics.json``.

    Waveform errors use the test split of ``dataset_id``; the transmission metrics
    use the counting-only test frames of ``q_dataset_id`` when given (§6).
    """
    out = _new_metrics_path(track, name, power_dbm, root)
    started = time.perf_counter()
    if isinstance(factory, LinkMap):
        split = load_span_split(
            dataset_id,
            power_dbm,
            "test",
            root=dataset_root,
            arrays=("x_rx", "tx_symbols", "tx_bits"),
        )
    else:
        split = load_span_split(dataset_id, power_dbm, "test", root=dataset_root)
    paper_channel = channel is not None
    link, record = _test_record(name, track, split, channel, device, provenance)
    channel = link.channel
    record["fixed_dbp"] = fixed_dbp(channel, power_dbm).to_dict()
    record["complexity"] = count
    spans: tuple[int, ...] = QUIET_SPANS
    if paper_channel:
        spans = tuple(k for k in QUIET_SPANS if k < link.n_spans) + (link.n_spans,)
    received = waveform_metrics(factory, split, link, spans, record)
    q_split, q_link = split, link
    if q_dataset_id is not None:  # transmission metrics on the counting-only test frames
        q_split = load_span_split(
            q_dataset_id,
            power_dbm,
            "test",
            root=dataset_root,
            arrays=("x_rx", "tx_symbols", "tx_bits"),
        )
        if q_split.meta["channel_hash"] != split.meta["channel_hash"]:
            raise ValueError("the counting dataset uses another channel")
        q_link = ForwardLink.build(channel, power_dbm, q_split.n_symbols, device)
        received = received_fields(factory, q_split, q_link)
    record["transmission_frames"] = {
        "dataset_id": q_split.meta["dataset_id"],
        "n_frames": q_split.n_frames,
        "n_symbols_per_frame": q_split.n_symbols,
    }
    receivers: tuple[str, ...] = RECEIVERS
    if paper_channel and q_dataset_id is None:
        record["transmission_frames"]["q_dataset_status"] = "no separate Q dataset"
        if q_split.n_symbols <= 2 * guard:
            record["transmission_skipped"] = "no test symbols remain after guard removal"
            receivers = ()
    references = ((rx, reference_symbols(q_split, q_link, rx, root=root)) for rx in receivers)
    record["transmission"] = transmission_metrics(
        received,
        q_split,
        q_link,
        references,
        unpaired=isinstance(factory, LinkMap) and factory.unpaired,
        guard=guard,
    )
    if measure_time:
        seed = seed_of(split.meta["frames"][0]["seed"])
        record["timing"] = timing.measure(factory, link, seed)
    record["runtime_s"] = time.perf_counter() - started
    _write_json(out, record, exclusive=True)
    return record


def check_common_test(manifest: dict[str, Any], channel: ChannelConfig) -> None:
    """Refuse a common dataset before any work when its test frames cannot be counted.

    Every common method is compared by its multiplications, so this does not
    depend on whether one model uses an FFT itself.
    """
    symbols = manifest["config"]["splits"]["test"]["symbols"]
    n = symbols * channel.signal.sps_sim
    if not complexity.countable_fft(n):
        raise ValueError(
            f"{manifest['dataset_id']}: test frames of {symbols} symbols need an FFT of length "
            f"{n}, but the radix-2 counting rule requires a power-of-two FFT length"
        )


def physics_count(method: str, link: ForwardLink) -> dict[str, Any]:
    return complexity.ssfm_link_count(
        link.n_symbols,
        link.channel.signal.sps_sim,
        physics.steps_per_span(method, link),
        link.n_spans,
        link.polarizations,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate physics span methods on the test split")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--methods", nargs="+", required=True, help="precise linear ssfm<K> ...")
    parser.add_argument("--powers", nargs="+", type=float, default=[0.0, 3.0, 6.0])
    parser.add_argument("--track", default="common/physics")
    parser.add_argument("--q-dataset", default=None, help="counting-only test frames for Q")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-timing", action="store_true")
    args = parser.parse_args(argv)
    # Check the whole batch before taking the GPU lock or evaluating any power.
    for method in args.methods:
        for power in args.powers:
            _new_metrics_path(args.track, method, power)
    manifest = read_manifest(default_dataset_root() / args.dataset)
    check_common_test(manifest, load_channel_config(manifest["config"]["channel"]))
    lock: Callable[[], AbstractContextManager[Any]] = contextlib.nullcontext
    if args.device.startswith("cuda"):
        from optical_comm.experiments.runner import gpu_lock

        lock = gpu_lock
    for method in args.methods:
        factory = physics.factory_for(method)
        for power in args.powers:
            with lock():  # one job per (method, power); the GPU is released in between
                split = load_span_split(args.dataset, power, "test", arrays=("tx_symbols",))
                channel = load_channel_config(split.meta["channel"])
                link = ForwardLink.build(channel, power, split.n_symbols, "cpu")
                rec = evaluate_method(
                    method,
                    factory,
                    args.dataset,
                    power,
                    track=args.track,
                    count=physics_count(method, link),
                    device=args.device,
                    provenance={"command": " ".join(sys.argv)},
                    measure_time=not args.no_timing,
                    q_dataset_id=args.q_dataset,
                )
            dbp = rec["transmission"]["dbp"]
            print(
                json.dumps(
                    {
                        "method": method,
                        "power_dbm": power,
                        "q_ref": dbp["reference"]["q_db"],
                        "q_model": dbp["model"]["q_db"],
                        "paired": dbp["paired"],
                        "chained_nmse_20": rec["chained"][-1]["nmse"],
                    }
                ),
                flush=True,
            )


if __name__ == "__main__":
    main()
