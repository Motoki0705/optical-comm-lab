"""Bridge from normalized learned span maps to the physical link and F3 counting rules."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch import Tensor

from optical_comm.forward import complexity
from optical_comm.forward.link import ForwardLink, SpanFn
from optical_comm.forward.models.base import (
    FieldSpan,
    SpanSurrogate,
    cyclic_windows,
    field_to_steps,
    steps_to_field,
)
from optical_comm.forward.models.overall import CGAN
from optical_comm.forward.models.ssfm import span_parameters
from optical_comm.forward.physics import SpanFnFactory
from optical_comm.simulation.pipeline import stream_seed


def launch_powers_mw(powers_dbm: Sequence[float], device: torch.device) -> Tensor:
    """Nominal dual-polarization powers on the common single carrier."""
    return torch.tensor([10.0 ** (p / 10) for p in powers_dbm], dtype=torch.float32, device=device)


def _signal_rows(model: SpanSurrogate, link: ForwardLink) -> int:
    """Rows of the link field that the model sees. The empty Y stays outside of it."""
    if model.sps != link.channel.signal.sps_sim:
        raise ValueError("model and channel disagree on samples per symbol")
    if model.polarizations != link.polarizations:
        raise ValueError("model and channel disagree on the number of polarizations")
    return link.polarizations


def _both_rows(field: Tensor) -> Tensor:
    """The shared propagator needs two rows. Y of a single-polarization field is zero."""
    return field if len(field) == 2 else torch.cat((field, torch.zeros_like(field)))


def _blocks(n_symbols: int, out: int) -> int:
    if n_symbols < 1 or n_symbols % out:
        raise ValueError(f"frame length {n_symbols} must be a positive multiple of block {out}")
    return n_symbols // out


@torch.no_grad()
def predict_steps(
    model: SpanSurrogate, steps: Tensor, batch_positions: int, *, power_mw: Tensor | None = None
) -> Tensor:
    """Tile each sequence exactly once, batching by output symbols (at least one block)."""
    if batch_positions < 1:
        raise ValueError("batch_positions must be positive")
    predict = model.inference_map(steps.shape[1])
    if model.kind == "field":
        result = torch.empty_like(steps)
        for row, frame in enumerate(steps):
            predicted = predict(steps_to_field(frame, model.sps).to(model.input_dtype))
            result[row] = field_to_steps(predicted, model.sps)
        return result
    return _predict_windows(model, predict, steps, batch_positions, power_mw)


def _predict_windows(
    model: SpanSurrogate,
    predict: Callable[[Tensor], Tensor],
    steps: Tensor,
    batch_positions: int,
    power_mw: Tensor | None,
    *,
    latent: Tensor | None = None,
) -> Tensor:
    sequences, symbols, features = steps.shape
    ctx = model.context()
    per_sequence = _blocks(symbols, ctx.out)
    batch = max(1, batch_positions // ctx.out)
    result = steps.new_empty((sequences * per_sequence, ctx.out, features))
    for first in range(0, len(result), batch):
        ids = torch.arange(first, min(first + batch, len(result)), device=steps.device)
        starts = torch.stack((ids // per_sequence, ids % per_sequence * ctx.out), dim=1)
        windows = cyclic_windows(steps, starts, ctx, power_mw if model.requires_power else None)
        if isinstance(model, CGAN) and latent is not None:
            block = model(windows, latent[first : first + batch])
        else:
            block = predict(windows)
        if block.shape != (len(ids), ctx.out, features):
            raise ValueError(f"unexpected model output shape {block.shape}")
        result[first : first + batch] = block
    return result.reshape_as(steps)


def to_target(link: ForwardLink, y: Tensor, fdd: bool) -> Tensor:
    """Unscaled target. The inverse linear step already undoes the entire span loss."""
    if fdd:
        return link.propagator.run(y, [-link.channel.span_length], [])
    return y * link.amplitude_gain


def from_target(link: ForwardLink, target: Tensor, fdd: bool) -> Tensor:
    """Recover the physical pre-EDFA field from the unscaled target."""
    if fdd:
        return link.propagator.run(target, [link.channel.span_length], [])
    return target / link.amplitude_gain


def surrogate_factory(
    model: SpanSurrogate, scale: float, batch_positions: int = 4096
) -> SpanFnFactory:
    """Run each map at its declared precision and restore the channel dtype."""
    if model.kind == "link":
        raise ValueError("use LinkMap for whole-link models")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    if batch_positions < 1:
        raise ValueError("batch_positions must be positive")
    model.eval()

    return SpanMap(model, scale, batch_positions)


@dataclass(frozen=True)
class SpanMap:
    """Keep model metadata accessible to the same timer as whole-link maps."""

    model: SpanSurrogate
    scale: float
    batch_positions: int

    def __call__(self, link: ForwardLink) -> SpanFn:
        model, scale, batch_positions = self.model, self.scale, self.batch_positions
        rows = _signal_rows(model, link)
        if hasattr(model.config, "physics") and model.config.physics != span_parameters(
            link.channel, scale
        ):
            raise ValueError("model and link disagree on span physics or normalization")
        with torch.no_grad():
            rule = model.span_rules(link.n_symbols, link.n_spans)
        power_mw = None
        if model.requires_power:
            power_mw = launch_powers_mw([link.launch_power_dbm], link.device)
        output_scale = scale if model.fdd else scale / link.amplitude_gain

        @torch.no_grad()
        def span(field: Tensor, index: int) -> Tensor:
            predict = rule(index)
            x = (field[:rows] / scale).to(model.input_dtype)
            if model.kind == "field":
                target = predict(x)
            else:
                steps = field_to_steps(x, model.sps).unsqueeze(0)
                predicted = _predict_windows(model, predict, steps, batch_positions, power_mw)
                target = steps_to_field(predicted[0], model.sps)
            unscaled = _both_rows(target.to(field.dtype) * output_scale)
            return from_target(link, unscaled, True) if model.fdd else unscaled

        return span


def linear_ase(link: ForwardLink, draws: Sequence[Tensor]) -> Tensor:
    """Sum D^(S-1-k) n_k via a recurrence, D = sqrt(G) L. No step after the last EDFA."""
    if len(draws) != link.n_spans:
        raise ValueError("need one ASE draw per amplifier")
    noise = draws[0]
    for draw in draws[1:]:
        noise = (
            link.propagator.run(noise, [link.channel.span_length], []) * link.amplitude_gain + draw
        )
    return noise


@dataclass(frozen=True)
class LinkMap:
    """One launch-to-reception map. Random inputs can be drawn outside the timer."""

    model: SpanSurrogate
    scale: float
    batch_positions: int

    def __post_init__(self) -> None:
        if self.model.kind != "link" or self.batch_positions < 1 or not 0 < self.scale < math.inf:
            raise ValueError("expected a link model, positive batch size and finite positive scale")
        self.model.eval()

    @property
    def unpaired(self) -> bool:
        return isinstance(self.model, CGAN)

    def draw(self, link: ForwardLink, seed: np.random.SeedSequence) -> list[Tensor]:
        if self.unpaired:
            # Stream 3 is disjoint from bits, ASE and WDM. Draw once per frame
            # so batching, reloads and the q64 prefix all use the same z.
            rng = np.random.default_rng(stream_seed(seed, 3))
            z = rng.standard_normal((link.n_symbols, self.model.config.latent), dtype=np.float32)
            return [torch.as_tensor(z, device=link.device)]
        return [link.ase(seed, k) for k in range(link.n_spans)]

    @torch.no_grad()
    def predict(self, link: ForwardLink, field: Tensor, draws: list[Tensor]) -> Tensor:
        model = self.model
        rows = _signal_rows(model, link)
        steps = field_to_steps((field[:rows] / self.scale).to(model.input_dtype), model.sps)
        power = launch_powers_mw([link.launch_power_dbm], link.device) if self.unpaired else None
        predicted = _predict_windows(
            model,
            model,
            steps[None],
            self.batch_positions if self.unpaired else min(self.batch_positions, 512),
            power,
            latent=draws[0] if self.unpaired else None,
        )
        out = _both_rows(steps_to_field(predicted[0], model.sps).to(field.dtype) * self.scale)
        return out if self.unpaired else out + linear_ase(link, draws)


def chain_count(model: SpanSurrogate, n_symbols: int, sps: int, n_spans: int) -> dict[str, Any]:
    """Same per-polarization-symbol units as complexity.ssfm_link_count.

    A single-polarization model counts X only and divides by its N symbols.

    The pure model's inverse gain is a constant folded into the output scale.
    The EDFA gain of the outer propagation loop is always counted separately.
    """
    if sps != model.sps or min(n_symbols, sps, n_spans) < 1:
        raise ValueError("invalid link dimensions or model sps mismatch")
    n = n_symbols * sps
    training = model.training
    try:
        model.eval()
        ops = model.op_count(n_symbols) if isinstance(model, FieldSpan) else model.op_count()
    finally:
        model.train(training)
    windows = 1 if model.kind == "field" else _blocks(n_symbols, ops.out)
    pols = model.polarizations

    def per_symbol(value: float) -> float:
        return complexity.per_pol_symbol(value, n_symbols, pols)

    if model.kind == "link":
        # Direct BiLSTM restores the linear ASE sum. CGAN has no external EDFA.
        steps = 0 if isinstance(model, CGAN) else n_spans - 1
        noise = steps * complexity.ssfm_span_mults(n, 0, pols)["total"] if steps else 0.0
        parts = {
            "network": windows * ops.real_mults,
            "scaling": 2 * complexity.gain_mults(n, pols),
            "linear_ase": noise,
        }
        return {
            "unit": "real multiplications per polarization symbol, all spans",
            "n_symbols": n_symbols,
            "n_spans": n_spans,
            "window": ops.to_dict(),
            "windows_per_link": windows,
            "per_link": {k: per_symbol(v) for k, v in parts.items()},
            "total": per_symbol(sum(parts.values())),
            "nonlinear_evals": per_symbol(windows * ops.nonlinear_evals),
        }
    span = {
        "network": windows * ops.real_mults,
        "scaling": 2 * pols * complexity.REAL_TIMES_COMPLEX * n,
        "linear": pols * complexity.linear_operator_mults(n) if model.fdd else 0.0,
        "gain": complexity.gain_mults(n, pols),
    }
    span["total"] = sum(span.values())
    return {
        "unit": "real multiplications per polarization symbol, all spans",
        "n_symbols": n_symbols,
        "fft_length": n,
        "n_spans": n_spans,
        "window": ops.to_dict(),
        "windows_per_span": windows,
        "per_span": {k: per_symbol(v) for k, v in span.items()},
        "total": per_symbol(span["total"] * n_spans),
        "nonlinear_evals": per_symbol(windows * ops.nonlinear_evals * n_spans),
    }
