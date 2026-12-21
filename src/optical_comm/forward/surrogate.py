"""Bridge from normalized learned span maps to the physical link and F3 counting rules."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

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
from optical_comm.forward.models.ssfm import span_parameters
from optical_comm.forward.physics import SpanFnFactory


def launch_powers_mw(powers_dbm: Sequence[float], device: torch.device) -> Tensor:
    """Nominal dual-polarization powers on the common single carrier."""
    return torch.tensor([10.0 ** (p / 10) for p in powers_dbm], dtype=torch.float32, device=device)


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
) -> Tensor:
    sequences, symbols, features = steps.shape
    ctx = model.context()
    per_sequence = _blocks(symbols, ctx.out)
    batch = max(1, batch_positions // ctx.out)
    result = steps.new_empty((sequences * per_sequence, ctx.out, features))
    for first in range(0, len(result), batch):
        ids = torch.arange(first, min(first + batch, len(result)), device=steps.device)
        starts = torch.stack((ids // per_sequence, ids % per_sequence * ctx.out), dim=1)
        block = predict(
            cyclic_windows(steps, starts, ctx, power_mw if model.requires_power else None)
        )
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
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    if batch_positions < 1:
        raise ValueError("batch_positions must be positive")
    model.eval()

    def factory(link: ForwardLink) -> SpanFn:
        if model.sps != link.channel.signal.sps_sim:
            raise ValueError("model and channel disagree on samples per symbol")
        if hasattr(model.config, "physics") and model.config.physics != span_parameters(
            link.channel, scale
        ):
            raise ValueError("model and link disagree on span physics or normalization")
        with torch.no_grad():
            predict = model.inference_map(link.n_symbols)
        power_mw = None
        if model.requires_power:
            power_mw = launch_powers_mw([link.launch_power_dbm], link.device)
        output_scale = scale if model.fdd else scale / link.amplitude_gain

        @torch.no_grad()
        def span(field: Tensor, index: int) -> Tensor:
            del index
            x = (field / scale).to(model.input_dtype)
            if model.kind == "field":
                target = predict(x)
            else:
                steps = field_to_steps(x, model.sps).unsqueeze(0)
                predicted = _predict_windows(model, predict, steps, batch_positions, power_mw)
                target = steps_to_field(predicted[0], model.sps)
            unscaled = target.to(field.dtype) * output_scale
            return from_target(link, unscaled, True) if model.fdd else unscaled

        return span

    return factory


def chain_count(model: SpanSurrogate, n_symbols: int, sps: int, n_spans: int) -> dict[str, Any]:
    """Same per-polarization-symbol units as complexity.ssfm_link_count.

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
    span = {
        "network": windows * ops.real_mults,
        "scaling": 2 * 2 * complexity.REAL_TIMES_COMPLEX * n,
        "linear": 2 * complexity.linear_operator_mults(n) if model.fdd else 0.0,
        "gain": complexity.gain_mults(n),
    }
    span["total"] = sum(span.values())
    return {
        "unit": "real multiplications per polarization symbol, all spans",
        "n_symbols": n_symbols,
        "fft_length": n,
        "n_spans": n_spans,
        "window": ops.to_dict(),
        "windows_per_span": windows,
        "per_span": {k: complexity.per_pol_symbol(v, n_symbols) for k, v in span.items()},
        "total": complexity.per_pol_symbol(span["total"] * n_spans, n_symbols),
        "nonlinear_evals": complexity.per_pol_symbol(
            windows * ops.nonlinear_evals * n_spans, n_symbols
        ),
    }
