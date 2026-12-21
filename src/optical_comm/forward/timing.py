"""GPU timing of 1,600 km forward propagation (docs/forward/README.md §7).

Two scopes on the same frame, device and precision:

* ``propagation``: the span maps, EDFA gain and the addition of ASE that was
  drawn beforehand and already sits on the device (what a surrogate replaces);
* ``chain``: :meth:`ForwardLink.propagate` including drawing every ASE
  realization on the host and copying it to the device.

Each scope is synchronized, warmed up and repeated a fixed number of times; the
median is the reported value. Peak memory is the device allocation above the
inputs during one propagation.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

from optical_comm.forward.link import ForwardLink
from optical_comm.forward.physics import SpanFnFactory
from optical_comm.forward.surrogate import LinkMap, SpanMap

WARMUP = 2
REPEATS = 5


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _timed(
    run: Callable[[], torch.Tensor], device: torch.device, warmup: int, repeats: int
) -> list[float]:
    times = []
    for index in range(warmup + repeats):
        _sync(device)
        start = time.perf_counter()
        out = run()
        _sync(device)
        if index >= warmup:
            times.append(time.perf_counter() - start)
        del out
    return times


def measure(
    factory: SpanFnFactory | LinkMap,
    link: ForwardLink,
    seed: np.random.SeedSequence,
    *,
    warmup: int = WARMUP,
    repeats: int = REPEATS,
) -> dict[str, Any]:
    """Median wall-clock of both scopes and the peak extra device memory."""
    device = link.device
    with torch.no_grad():
        _, _, x0 = link.launch(seed)
        if isinstance(factory, LinkMap):
            draws = factory.draw(link, seed)
            scope = (
                "propagation: one link map with pre-drawn latent or ASE, including "
                "linear ASE propagation if applicable. chain: including draws and copies"
            )

            def propagation() -> torch.Tensor:
                return factory.predict(link, x0, draws)

            def chain() -> torch.Tensor:
                return factory.predict(link, x0, factory.draw(link, seed))
        else:
            scope = (
                "propagation: span maps + gain + adding pre-drawn ASE on the device; "
                "chain: ForwardLink.propagate incl. host ASE draws and copies"
            )
            span_fn = factory(link)
            noise = [link.ase(seed, k) for k in range(link.n_spans)]
            gain = link.amplitude_gain

            def propagation() -> torch.Tensor:
                field = x0
                for k in range(link.n_spans):
                    field = span_fn(field, k) * gain + noise[k]
                return field

            def chain() -> torch.Tensor:
                return link.propagate(x0, seed, span_fn=span_fn)

        peak = None
        if device.type == "cuda":
            _sync(device)
            torch.cuda.reset_peak_memory_stats(device)
            base = torch.cuda.memory_allocated(device)
            propagation()
            _sync(device)
            peak = int(torch.cuda.max_memory_allocated(device) - base)
        t_prop = _timed(propagation, device, warmup, repeats)
        t_chain = _timed(chain, device, warmup, repeats)
    model = factory.model if isinstance(factory, (LinkMap, SpanMap)) else None
    parameter = next(model.parameters(), None) if model is not None else None
    return {
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "precision": str(link.propagator.dtype),
        "network_precision": str(parameter.dtype) if parameter is not None else None,
        "network_field_precision": (
            str(model.input_dtype) if model and model.kind == "field" else None
        ),
        "n_symbols": link.n_symbols,
        "n_spans": link.n_spans,
        "warmup": warmup,
        "repeats": repeats,
        "propagation_s": {"median": statistics.median(t_prop), "all": t_prop},
        "chain_s": {"median": statistics.median(t_chain), "all": t_chain},
        "peak_extra_memory_bytes": peak,
        "scope": scope + ". Neither scope includes the receiver or DSP.",
    }
