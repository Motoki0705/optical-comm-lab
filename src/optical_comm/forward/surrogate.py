"""Bridge from normalized learned span maps to the physical link and F3 counting rules."""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import Tensor

from optical_comm.forward import complexity
from optical_comm.forward.link import ForwardLink, SpanFn
from optical_comm.forward.models.base import (
    SpanSurrogate,
    cyclic_windows,
    field_to_steps,
    steps_to_field,
)
from optical_comm.forward.physics import SpanFnFactory


def _blocks(n_symbols: int, out: int) -> int:
    if n_symbols < 1 or n_symbols % out:
        raise ValueError(f"frame length {n_symbols} must be a positive multiple of block {out}")
    return n_symbols // out


@torch.no_grad()
def predict_steps(model: SpanSurrogate, steps: Tensor, batch_positions: int) -> Tensor:
    """Tile each sequence exactly once, batching by output symbols (at least one block)."""
    if batch_positions < 1:
        raise ValueError("batch_positions must be positive")
    sequences, symbols, features = steps.shape
    ctx = model.context()
    per_sequence = _blocks(symbols, ctx.out)
    batch = max(1, batch_positions // ctx.out)
    result = steps.new_empty((sequences * per_sequence, ctx.out, features))
    for first in range(0, len(result), batch):
        ids = torch.arange(first, min(first + batch, len(result)), device=steps.device)
        starts = torch.stack((ids // per_sequence, ids % per_sequence * ctx.out), dim=1)
        block = model(cyclic_windows(steps, starts, ctx))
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
    """Run the network in float32 and keep propagation in the precision of the channel."""
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("scale must be finite and positive")
    model.eval()

    def factory(link: ForwardLink) -> SpanFn:
        if model.sps != link.channel.signal.sps_sim:
            raise ValueError("model and channel disagree on samples per symbol")

        @torch.no_grad()
        def span(field: Tensor, index: int) -> Tensor:
            del index
            x = (field / scale).to(torch.complex64)
            if model.kind == "field":
                target = model(x)
            else:
                steps = field_to_steps(x, model.sps).unsqueeze(0)
                predicted = predict_steps(model, steps, batch_positions)
                target = steps_to_field(predicted[0], model.sps)
            return from_target(link, target.to(field.dtype) * scale, model.fdd)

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
    ops = model.op_count()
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
