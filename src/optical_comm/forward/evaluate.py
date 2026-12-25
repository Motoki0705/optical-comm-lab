"""Accuracy of a span surrogate against the precise SSFM (docs/forward/README.md §6).

Three levels, always on the same frames and the same ASE draws as the reference:

1. one-step: the teacher input ``x_k`` -> ``ŷ_k``; NMSE against ``y_k`` and the
   nonlinear-residual NMSE ``Σ|ŷ−y|² / Σ|y−L(x)|²`` (``L``: same span with γ = 0);
2. chained: the surrogate's own output feeds the next span (with the reference's
   ASE ``n_k``); NMSE of ``ŷ_k`` per span, also without any ASE;
3. transmission: the chained received field goes through the shared front-end,
   a **fixed** DBP (or CDC only) and the common DSP; BER, Q and SNR at the
   evaluation positions are compared with the precise SSFM's, frame by frame.

Decisions, BER, Q and SNR use the compensation study's functions
(``symbols_to_bits``, ``ber_report``, ``q_from_ber``, ``snr_db``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch

from optical_comm.baselines.dbp import DbpConfig, backpropagate, dbp_equalize
from optical_comm.dsp.chain import common_dsp, recover_symbols
from optical_comm.evaluation.metrics import ber_report, q_from_ber, snr_db
from optical_comm.forward import ofdm
from optical_comm.forward.data import SpanSplit
from optical_comm.forward.link import ForwardLink, SpanFn, reference_steps
from optical_comm.forward.physics import SpanFnFactory, linear_span
from optical_comm.forward.single_polarization import Y_SKIPPED, intensity_levels
from optical_comm.forward.surrogate import LinkMap
from optical_comm.simulation.config import ChannelConfig
from optical_comm.simulation.ofdm.config import OfdmChannelConfig
from optical_comm.simulation.transmitter.modulation import symbols_to_bits

GUARD_SYMBOLS = 1024  # same evaluation positions as the compensation study
NL_RESIDUAL_FLOOR = 1e-6  # Σ|y−L(x)|² below this fraction of Σ|y|²: residual NMSE withheld
PAPER_TARGET_BER = 4e-2  # Shi et al. (arXiv:2501.07830v3) Sec. IV-A noise loading


def seed_of(record: dict[str, Any]) -> np.random.SeedSequence:
    """``SeedSequence`` of a frame from its manifest record."""
    return np.random.SeedSequence(int(record["entropy"]), spawn_key=tuple(record["spawn_key"]))


def fixed_dbp(channel: ChannelConfig, launch_power_dbm: float) -> DbpConfig:
    """The fixed DBP of the vertical axis: as many equal-phase steps per span as the
    reference SSFM uses at this power, ξ = 1, no intensity filter, at ``sps_sim``.

    It depends only on the channel and the power, never on the surrogate.
    """
    steps = int(reference_steps(channel, launch_power_dbm).size)
    return DbpConfig(steps_per_span=steps, xi=1.0, sps=channel.signal.sps_sim)


def _sum_sq(a: torch.Tensor) -> float:
    return float((a.real**2 + a.imag**2).sum())


@dataclass
class ErrorSums:
    """Accumulated ``Σ|ŷ−y|²``, ``Σ|y|²`` and ``Σ|y−L(x)|²`` of one span over frames."""

    error: float = 0.0
    signal: float = 0.0
    nonlinear: float = 0.0

    def add(self, error: float, signal: float, nonlinear: float = 0.0) -> None:
        self.error += error
        self.signal += signal
        self.nonlinear += nonlinear

    def report(self) -> dict[str, Any]:
        nmse = self.error / self.signal if self.signal > 0 else None
        withheld = self.nonlinear < NL_RESIDUAL_FLOOR * self.signal
        return {
            "nmse": nmse,
            "nl_residual_nmse": None
            if withheld or self.nonlinear == 0
            else self.error / self.nonlinear,
            "nl_residual_withheld": bool(withheld),
            "sum_sq_error": self.error,
            "sum_sq_signal": self.signal,
            "sum_sq_nonlinear": self.nonlinear,
        }


def one_step_errors(
    factory: SpanFnFactory, split: SpanSplit, link: ForwardLink
) -> list[dict[str, Any]]:
    """Per-span one-step errors with teacher inputs, summed over the frames of ``split``."""
    span_fn, lin = factory(link), linear_span(link)
    sums = [ErrorSums() for _ in range(split.n_spans)]
    with torch.no_grad():
        for frame in range(split.n_frames):
            for k in range(split.n_spans):
                x = link.propagator.to_tensor(split.x[frame, k].astype(np.complex128))
                y = link.propagator.to_tensor(split.y[frame, k].astype(np.complex128))
                y_hat = span_fn(x, k)
                sums[k].add(_sum_sq(y_hat - y), _sum_sq(y), _sum_sq(y - lin(x, k)))
    return [{"span": k + 1, **s.report()} for k, s in enumerate(sums)]


def chain(
    factory: SpanFnFactory, split: SpanSplit, link: ForwardLink
) -> tuple[list[dict[str, Any]], list[np.ndarray]]:
    """Chained errors with the reference ASE; returns per-span reports and the received fields."""
    span_fn = factory(link)
    sums = [ErrorSums() for _ in range(split.n_spans)]
    received: list[np.ndarray] = []
    with torch.no_grad():
        for frame, seed in enumerate(split.frame_seeds()):
            x = link.propagator.to_tensor(split.x[frame, 0].astype(np.complex128))

            def record(k: int, x_k: torch.Tensor, y_k: torch.Tensor, frame: int = frame) -> None:
                y = link.propagator.to_tensor(split.y[frame, k].astype(np.complex128))
                sums[k].add(_sum_sq(y_k - y), _sum_sq(y))

            out = link.propagate(x, seed, span_fn=span_fn, on_span=record)
            received.append(out.cpu().numpy())
    return [{"span": k + 1, **s.report()} for k, s in enumerate(sums)], received


def received_fields(
    factory: SpanFnFactory | LinkMap, split: SpanSplit, link: ForwardLink
) -> list[np.ndarray]:
    """Chained or whole-link fields (launch from the stored ``x_0`` or the seed)."""
    span_fn = None if isinstance(factory, LinkMap) else factory(link)
    received: list[np.ndarray] = []
    with torch.no_grad():
        for frame, seed in enumerate(split.frame_seeds()):
            if split.x.size:
                x = link.propagator.to_tensor(split.x[frame, 0].astype(np.complex128))
            else:
                _, symbols, x = link.launch(seed)
                if not np.array_equal(symbols, split.tx_symbols[frame]):
                    raise ValueError(
                        f"frame {frame}: the seed does not reproduce the stored symbols"
                    )
            if isinstance(factory, LinkMap):
                out = factory.predict(link, x, factory.draw(link, seed))
            else:
                out = link.propagate(x, seed, span_fn=span_fn)
            received.append(out.cpu().numpy())
    return received


def received_errors(fields: Sequence[np.ndarray], split: SpanSplit) -> ErrorSums:
    """Whole-link error, pooled before division over frames, polarizations and samples."""
    error = sum(float(np.sum(np.abs(y - x) ** 2)) for y, x in zip(fields, split.x_rx, strict=True))
    return ErrorSums(error, float(np.sum(np.abs(split.x_rx) ** 2, dtype=np.float64)))


def received_nmse(fields: Sequence[np.ndarray], split: SpanSplit) -> float:
    sums = received_errors(fields, split)
    return sums.error / sums.signal


def waveform_sums(
    fields: Sequence[np.ndarray], references: Sequence[np.ndarray] | np.ndarray
) -> dict[str, dict[str, float]]:
    """``sum((f(model) - f(reference))²)`` and ``sum(f(reference)²)`` over all frames and
    samples, for the complex field, its amplitude and its power."""
    forms: dict[str, Callable[[np.ndarray], np.ndarray]] = {
        "nmse": lambda e: e,
        "amplitude_nmse": np.abs,
        "power_nmse": lambda e: np.abs(e) ** 2,
    }

    def energy(e: np.ndarray) -> float:
        return float(np.sum(np.abs(e) ** 2, dtype=np.float64))

    result = {}
    with np.errstate(over="ignore", invalid="ignore"):  # the caller checks for finite values
        for name, form in forms.items():
            pairs = [(form(y), form(x)) for y, x in zip(fields, references, strict=True)]
            result[name] = {
                "sum_sq_error": sum(energy(y - x) for y, x in pairs),
                "sum_sq_signal": sum(energy(x) for _, x in pairs),
            }
    return result


def waveform_errors(
    fields: Sequence[np.ndarray], references: Sequence[np.ndarray] | np.ndarray
) -> dict[str, float]:
    """The ratio of the two ``waveform_sums`` of each form."""
    sums = waveform_sums(fields, references)
    return {name: s["sum_sq_error"] / s["sum_sq_signal"] for name, s in sums.items()}


def residual_quantiles(
    fields: Sequence[np.ndarray], split: SpanSplit, link: ForwardLink
) -> dict[str, Any]:
    """Compare marginal field errors against a common noiseless linear signal."""
    ref, model = [], []
    for frame, (y, seed) in enumerate(zip(fields, split.frame_seeds(), strict=True)):
        _, _, x = link.launch(seed)
        for _ in range(link.n_spans):
            x = link.propagator.run(x, [link.channel.span_length], []) * link.amplitude_gain
        baseline = x.cpu().numpy()
        rms = np.sqrt(np.mean(np.abs(baseline) ** 2))
        ref.append(np.abs(split.x_rx[frame] - baseline) / rms)
        model.append(np.abs(y - baseline) / rms)
    probs = [0.1, 0.5, 0.9, 0.99]
    return {
        "probabilities": probs,
        "reference": np.quantile(ref, probs).tolist(),
        "model": np.quantile(model, probs).tolist(),
    }


def chain_without_ase(
    factory: SpanFnFactory,
    split: SpanSplit,
    link: ForwardLink,
    spans: Sequence[int],
    *,
    checked: bool = False,
) -> list[dict[str, Any]]:
    """Chained NMSE against the precise SSFM when neither chain has any ASE."""
    quiet = replace(link, channel=link.channel.with_overrides({"amplifier": {"ase": False}}))
    span_fn = factory(quiet)
    errors = SpanErrors(spans, checked=checked)
    with torch.no_grad():
        for frame, seed in enumerate(split.frame_seeds()):
            x = quiet.propagator.to_tensor(split.x[frame, 0].astype(np.complex128))
            errors.advance(quiet, span_fn, seed, x, x, 0, max(spans))
    return errors.report()["chained"]


def eval_positions(n_symbols: int, guard: int = GUARD_SYMBOLS) -> slice:
    if not 0 <= 2 * guard < n_symbols:
        raise ValueError("guard too large for the frame")
    return slice(guard, n_symbols - guard)


def recovered_symbols(
    received: np.ndarray, tx_symbols: np.ndarray, link: ForwardLink, receiver: str
) -> np.ndarray:
    """Symbols ``[2, N]`` after the shared front-end and ``receiver``: 'cdc', the fixed 'dbp'
    or 'dbp<K>' with K equal-phase steps per span at the simulation rate and xi = 1.

    Single-polarization links give ``[1, N]``: the blind phase and amplitude estimates
    of the shared DSP are undefined for the empty Y, so only X reaches them. OFDM links give
    their data symbols after DBP (``forward.ofdm.RECEIVER``). Intensity-modulated links have
    no coherent receiver at all, only ``forward.intensity.detect``."""
    if intensity_levels(link.channel):
        raise ValueError("intensity-modulated links have no coherent receiver")
    rx_predsp = link.receive(received)
    scalar = link.polarizations == 1
    if receiver == "cdc":
        if isinstance(link.channel, OfdmChannelConfig):
            raise ValueError("OFDM links have no CDC receiver")
        rx = rx_predsp[:1] if scalar else rx_predsp
        return common_dsp(rx, tx_symbols, link.channel).symbols
    steps = receiver.removeprefix("dbp")
    if receiver == "dbp" or (steps != receiver and steps.isdecimal()):
        config = fixed_dbp(link.channel, link.launch_power_dbm)
        if steps:
            config = replace(config, steps_per_span=int(steps))
        if scalar:
            field = backpropagate(rx_predsp, link.channel, config, str(link.device))
            if isinstance(link.channel, OfdmChannelConfig):
                return ofdm.recover(field[:1], tx_symbols, link.channel)
            return recover_symbols(field[:1], tx_symbols, link.channel).symbols
        return dbp_equalize(rx_predsp, tx_symbols, link.channel, config, str(link.device)).symbols
    raise ValueError(f"unknown receiver {receiver!r}")


def polarization_snr(
    tx: np.ndarray, reference: np.ndarray, model: np.ndarray | None, guard: int = GUARD_SYMBOLS
) -> dict[str, Any]:
    """Pool [frame, polarization, symbol] energies before taking any logarithms.

    The polarizations are those of ``tx``: X and Y, or X only."""
    window = eval_positions(tx.shape[-1], guard)
    target = tx[:, :, window].astype(np.complex128)
    signal = np.sum(np.abs(target) ** 2, axis=(0, 2))
    results: dict[str, Any] = {name: {} for name in ("X", "Y")[: tx.shape[1]]}
    for system, recovered in (("reference", reference), ("model", model)):
        if recovered is None:
            for row in results.values():
                row[system] = {"sum_sq_signal": None, "sum_sq_error": None, "snr_db": None}
            continue
        error = np.sum(np.abs(recovered[:, :, window] - target) ** 2, axis=(0, 2))
        for pol, row in enumerate(results.values()):
            row[system] = {
                "sum_sq_signal": float(signal[pol]),
                "sum_sq_error": float(error[pol]),
                "snr_db": float(10 * np.log10(signal[pol] / error[pol]))
                if error[pol] > 0 and signal[pol] > 0
                else None,
            }
    for row in results.values():
        ref_db, model_db = row["reference"]["snr_db"], row["model"]["snr_db"]
        row["delta_snr_db"] = (
            model_db - ref_db if ref_db is not None and model_db is not None else None
        )
    return results


def _diverged(span: int, reason: str) -> dict[str, Any]:
    return {"status": "diverged", "first_diverged_span": span, "reason": reason}


class SpanErrors:
    """Compare pre-EDFA fields, optionally checking for divergence during paper evaluation."""

    def __init__(
        self, spans: Sequence[int], *, one_step: bool = False, checked: bool = True
    ) -> None:
        self.chained = {k: ErrorSums() for k in spans}
        self.one_step = {k: ErrorSums() for k in spans} if one_step else {}
        self.checked = checked
        self.first_diverged: int | None = None

    def advance(
        self,
        link: ForwardLink,
        span_fn: SpanFn,
        seed: np.random.SeedSequence,
        ref: torch.Tensor,
        model: torch.Tensor | None,
        first: int,
        stop: int,
        *,
        outputs: np.ndarray | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Continue through span stop. One-step comparisons always restart from the teacher.

        ``outputs`` are the stored ``y_k`` of this frame, ``[S, 2, n]``. They replace the precise
        SSFM where it is too expensive to repeat, at the rounding of complex64."""
        if self.checked and first == 0 and not torch.isfinite(ref).all():
            raise ValueError("non-finite launch field")
        linear = linear_span(link) if self.one_step else None
        for k in range(first, stop):
            span = k + 1
            if outputs is None:
                y = link.reference_span(ref, k)
            else:
                y = link.propagator.to_tensor(outputs[k].astype(np.complex128))
            if self.checked and not math.isfinite(_sum_sq(y)):
                raise ValueError(f"non-finite reference at span {span}")
            if linear is not None and span in self.one_step:
                self.one_step[span].add(
                    _sum_sq(span_fn(ref, k) - y), _sum_sq(y), _sum_sq(y - linear(ref, k))
                )
            ref = link.amplify(y, seed, k)
            if self.checked and not torch.isfinite(ref).all():
                raise ValueError(f"non-finite amplified reference at span {span}")
            prediction = None
            if model is not None:
                prediction = span_fn(model, k)
                if prediction.shape != y.shape:
                    raise ValueError("span function changed the field shape")
                model = link.amplify(prediction, seed, k)
                if self.checked and not math.isfinite(_sum_sq(model)):
                    # Do not feed a divergent field to another span or to the receiver.
                    self.first_diverged = min(span, self.first_diverged or span)
                    model = None
            if span in self.chained:
                if prediction is None or model is None:
                    self.chained[span].signal += _sum_sq(y)
                else:
                    self.chained[span].add(_sum_sq(prediction - y), _sum_sq(y))
        return ref, model

    def _row(self, span: int, sums: ErrorSums, one_step: bool) -> dict[str, Any]:
        row = {"span": span, **sums.report()}
        if not self.checked:
            return row
        if not math.isfinite(sums.signal) or not math.isfinite(sums.nonlinear):
            raise ValueError(f"non-finite reference energy at span {span}")
        if sums.signal == 0:
            raise ValueError(f"zero reference energy at span {span}")
        if not one_step:
            for key in ("nl_residual_nmse", "nl_residual_withheld", "sum_sq_nonlinear"):
                del row[key]
            row["nl_residual_skipped"] = "linear residual measured only for one-step comparisons"
        lost = not one_step and self.first_diverged is not None and self.first_diverged <= span
        if lost or any(
            v is not None and not math.isfinite(v)
            for v in (sums.error, row["nmse"], row.get("nl_residual_nmse"))
        ):
            first = self.first_diverged if lost else span
            row.update(_diverged(first, "non-finite model field or error energy"))
            row.update(nmse=None, sum_sq_error=None)
            if one_step:
                row["nl_residual_nmse"] = None
        return row

    def report(self) -> dict[str, Any]:
        return {
            name: [self._row(k, s, name == "one_step") for k, s in sums.items()]
            for name, sums in (("chained", self.chained), ("one_step", self.one_step))
            if sums
        }


@torch.no_grad()
def cdc_by_distance(
    factory: SpanFnFactory,
    split: SpanSplit,
    link: ForwardLink,
    spans: Sequence[int],
    *,
    errors: SpanErrors | None = None,
    receiver: str = "cdc",
    guard: int | None = None,  # GUARD_SYMBOLS by default
) -> list[dict[str, Any]]:
    """Continue both post-EDFA fields at each checkpoint. The receiver compensates only the
    distance so far."""
    guard = GUARD_SYMBOLS if guard is None else guard
    span_fn = factory(link)
    receivers = {
        k: replace(link, channel=link.channel.with_overrides({"fiber": {"n_spans": k}}))
        for k in spans
    }
    reference = {k: np.empty_like(split.tx_symbols) for k in spans}
    model = {k: np.empty_like(split.tx_symbols) for k in spans}
    # Replay the precise trajectory from x_0. Stored complex64 teachers would
    # leave a quantization floor even when evaluating the reference against itself.
    failures: dict[int, dict[str, Any]] = {}

    def fail(k: int, span: int, reason: str) -> None:
        # Frames can fail differently. Keep the earliest span with its own reason.
        if k not in failures or span < failures[k]["first_diverged_span"]:
            failures[k] = _diverged(span, reason)

    for frame, seed in enumerate(split.frame_seeds()):
        tx = split.tx_symbols[frame]
        x_ref = x_model = link.propagator.to_tensor(split.x[frame, 0].astype(np.complex128))
        first = 0
        for k, rx in receivers.items():
            if errors is None:
                # Preserve the published distance study's propagation and draw order.
                x_ref = link.propagate(x_ref, seed, n_spans=k - first, first_span=first)
                x_model = link.propagate(
                    x_model, seed, span_fn, n_spans=k - first, first_span=first
                )
            else:
                x_ref, x_model = errors.advance(link, span_fn, seed, x_ref, x_model, first, k)
            first = k
            reference[k][frame] = recovered_symbols(x_ref.cpu().numpy(), tx, rx, receiver)
            if errors is None:
                model[k][frame] = recovered_symbols(x_model.cpu().numpy(), tx, rx, receiver)
                continue
            if not np.isfinite(reference[k][frame]).all():
                raise ValueError(f"non-finite reference {receiver.upper()} at span {k}")
            if x_model is None:
                fail(k, errors.first_diverged or k, "non-finite model field or energy")
                continue
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    model[k][frame] = recovered_symbols(x_model.cpu().numpy(), tx, rx, receiver)
                    if not np.isfinite(model[k][frame]).all():
                        raise FloatingPointError
            except (FloatingPointError, OverflowError):
                fail(k, k, f"non-finite model receiver or {receiver.upper()} output")

    points = []
    for k, rx in receivers.items():
        # Compute the reference even when one frame invalidates the pooled model SNR.
        pols = polarization_snr(
            split.tx_symbols, reference[k], None if k in failures else model[k], guard=guard
        )
        points.append(
            {
                "span": k,
                "distance_km": rx.channel.link_length / 1000,
                "guard_symbols": guard,
                "polarizations": pols,
                **({"y_skipped": Y_SKIPPED} if link.polarizations == 1 else {}),
                **failures.get(k, {}),
            }
        )
    return points


def _qam_order(split: SpanSplit) -> int:
    """Constellation size of the labels. Intensities are real, square QAM symbols are not."""
    if not split.tx_symbols.imag.any():
        raise ValueError("real labels, as of intensity modulation, have no QAM decisions")
    return 2 ** split.tx_bits.shape[-1]


def symbol_metrics(
    symbols: Sequence[np.ndarray], split: SpanSplit, guard: int = GUARD_SYMBOLS
) -> dict[str, Any]:
    """BER/Q/SNR over the evaluation positions of all frames, with per-frame values."""
    order = _qam_order(split)
    window = eval_positions(split.n_symbols, guard)
    errors, bits, err_sq, sig_sq = [], [], 0.0, 0.0
    per_frame_snr = []
    for frame, y in enumerate(symbols):
        y = np.asarray(y)[:, window]
        x = split.tx_symbols[frame][:, window]
        decided = symbols_to_bits(y, order)
        wrong = decided != split.tx_bits[frame][:, window]
        errors.append(int(wrong.sum()))
        bits.append(int(wrong.size))
        err_sq += float(np.sum(np.abs(y - x) ** 2))
        sig_sq += float(np.sum(np.abs(x) ** 2))
        per_frame_snr.append(snr_db(y, x))
    report = ber_report(sum(errors), sum(bits))
    return {
        "ber": report,
        "q_db": report["q_db"],
        "q_is_lower_bound": report["q_is_lower_bound"],
        "snr_db": float(10 * np.log10(sig_sq / err_sq)) if err_sq > 0 else None,
        "per_frame": {"errors": errors, "bits": bits, "snr_db": per_frame_snr},
        "guard_symbols": guard,
    }


def paired_difference(model: dict[str, Any], reference: dict[str, Any]) -> dict[str, Any]:
    """Paired differences. Q can be a lower bound or undefined (BER >= 0.5)."""
    bound = bool(model["q_is_lower_bound"] or reference["q_is_lower_bound"])
    status = "zero_errors_lower_bound" if bound else "measured"
    if model["q_db"] is None or reference["q_db"] is None:
        status = "undefined_q"
    dq = float(model["q_db"] - reference["q_db"]) if status == "measured" else None
    ds = (
        None
        if model["snr_db"] is None or reference["snr_db"] is None
        else float(model["snr_db"] - reference["snr_db"])
    )
    return {
        "delta_q_db": dq,
        "abs_delta_q_db": None if dq is None else abs(dq),
        "delta_q_status": status,
        "delta_snr_db": ds,
    }


def loaded_noise_q_error(
    model: Sequence[np.ndarray],
    reference: Sequence[np.ndarray],
    split: SpanSplit,
    seed: int = 4,
    target_ber: float = PAPER_TARGET_BER,
    guard: int = GUARD_SYMBOLS,
) -> dict[str, Any]:
    """Shi et al.'s auxiliary metric: add the same complex Gaussian noise to both symbol sets
    so that the reference BER is ``target_ber``; report the Q difference at that loading."""
    window = eval_positions(split.n_symbols, guard)
    rng = np.random.default_rng(seed)
    unit = [
        (rng.standard_normal(r[:, window].shape) + 1j * rng.standard_normal(r[:, window].shape))
        / np.sqrt(2)
        for r in reference
    ]
    order = _qam_order(split)

    def ber(symbols: Sequence[np.ndarray], sigma: float) -> float:
        wrong = total = 0
        for frame, y in enumerate(symbols):
            noisy = np.asarray(y)[:, window] + sigma * unit[frame]
            w = symbols_to_bits(noisy, order) != split.tx_bits[frame][:, window]
            wrong += int(w.sum())
            total += int(w.size)
        return wrong / total

    lo, hi = 0.0, 1.0
    for _ in range(40):  # bisection on the reference BER (monotone in sigma)
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if ber(reference, mid) < target_ber else (lo, mid)
    sigma = 0.5 * (lo + hi)
    b_ref, b_model = ber(reference, sigma), ber(model, sigma)
    q_ref, q_model = q_from_ber(b_ref), q_from_ber(b_model)
    return {
        "target_ber": target_ber,
        "noise_sigma": sigma,
        "ber_reference": b_ref,
        "ber_model": b_model,
        "delta_q_db": None if q_ref is None or q_model is None else float(q_model - q_ref),
        "noise_seed": seed,
    }


def loaded_q_status(noise: dict[str, Any], reference: dict[str, Any]) -> str:
    """Whether ``loaded_noise_q_error`` compared both systems at its target BER.

    ``reference`` is the BER report of the same symbols without added noise. Above
    the target no noise is added and the difference is the direct one. Only
    ``target_met`` values belong in a noise-loaded comparison."""
    if reference["ber"] > noise["target_ber"]:
        return "reference_above_target"
    if abs(noise["ber_reference"] - noise["target_ber"]) > 1 / reference["bits"]:
        return "target_missed"
    return "undefined_q" if noise["delta_q_db"] is None else "target_met"
