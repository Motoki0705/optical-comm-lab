"""Physics-based span maps: the precise reference, linear only and coarse fixed-step SSFM.

All of them call the shared :class:`ManakovPropagator`; nothing is reimplemented.
A *factory* takes the :class:`ForwardLink` (channel, power, frame length,
device) and returns the span function ``(x_k, k) -> y_k``.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

from optical_comm.forward.link import ForwardLink, SpanFn
from optical_comm.simulation.fiber.ssfm import FiberSpan, equal_phase_steps

SpanFnFactory = Callable[[ForwardLink], SpanFn]


def precise(link: ForwardLink) -> SpanFn:
    """The reference: symmetric SSFM with the 0.05 deg / 1 km step rule of the channel."""
    return link.reference_span


def linear_span(link: ForwardLink) -> SpanFn:
    """``L(x)``: loss and dispersion of one span without Kerr effect (one exact linear step)."""
    length = link.channel.span_length

    def span(field: torch.Tensor, index: int) -> torch.Tensor:
        del index
        return link.propagator.run(field, [length], [])

    return span


def coarse_ssfm(n_steps: int) -> SpanFnFactory:
    """Factory of a symmetric SSFM with ``n_steps`` equal-nonlinear-phase steps per span."""
    if n_steps < 1:
        raise ValueError("n_steps must be >= 1")

    def factory(link: ForwardLink) -> SpanFn:
        steps = equal_phase_steps(FiberSpan.from_channel(link.channel), n_steps)

        def span(field: torch.Tensor, index: int) -> torch.Tensor:
            del index
            return link.propagator.forward(field, steps)

        return span

    return factory


def steps_per_span(method: str, link: ForwardLink) -> int:
    """Split steps per span of a physics method (0 for linear only)."""
    if method == "precise":
        return int(link.steps.size)
    if method == "linear":
        return 0
    if method.startswith("ssfm"):
        return int(method.removeprefix("ssfm"))
    raise ValueError(f"unknown physics method {method!r}")


def factory_for(method: str) -> SpanFnFactory:
    """``precise``, ``linear`` or ``ssfm<K>`` (K steps per span)."""
    if method == "precise":
        return precise
    if method == "linear":
        return linear_span
    if method.startswith("ssfm"):
        return coarse_ssfm(int(method.removeprefix("ssfm")))
    raise ValueError(f"unknown physics method {method!r}")
