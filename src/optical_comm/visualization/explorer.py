"""One self-contained HTML page to move through distance, launch power and cause.

:func:`follow` propagates like the other views and keeps, after every span, what
the page shows. :func:`page` puts the numbers and the constellation images into
``explorer.html``; the result opens from disk without a server or a network.
"""

from __future__ import annotations

import base64
import io
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from optical_comm.forward.link import ForwardLink
from optical_comm.simulation.transmitter.modulation import constellation
from optical_comm.visualization.link import recover_at
from optical_comm.visualization.patterns import wrong_decisions
from optical_comm.visualization.signal import power_density

TEMPLATE = Path(__file__).with_name("explorer.html")
MARK = "/*DATA*/null"
DENSITY_LEVELS = 63  # enough steps for a colour ramp, few enough to compress


@dataclass(frozen=True)
class Follow:
    """One launch power and cause, after 1 .. S spans."""

    snr_db: np.ndarray  # [S]
    wrong: np.ndarray  # [S], wrong symbol decisions
    decided: int  # symbols behind every entry of ``wrong``
    density: np.ndarray  # [S, B, B], symbols per (Q, I) cell over -limit .. limit
    psd: np.ndarray  # [S + 1, F], W/Hz; row 0 is the launched field


def follow(
    link: ForwardLink,
    seeds: Sequence[np.random.SeedSequence],
    guard: int,
    limit: float,
    cells: int,
    bins: int,
) -> Follow:
    spans, order = link.n_spans, link.channel.signal.modulation_order
    window = slice(guard, link.n_symbols - guard)
    signal, error = 0.0, np.zeros(spans)
    wrong = np.zeros(spans, dtype=np.int64)
    density = np.zeros((spans, cells, cells), dtype=np.int64)
    psd = np.zeros((spans + 1, bins))
    for seed in seeds:
        _, tx, field = link.launch(seed)
        sent = tx[:, window]
        psd[0] += power_density(field, link.sample_rate, bins) / len(seeds)
        for k in range(spans):
            field = link.propagate(field, seed, first_span=k, n_spans=1)
            psd[k + 1] += power_density(field, link.sample_rate, bins) / len(seeds)
            received = recover_at(link, field, tx, k + 1)[:, window]
            error[k] += np.sum(np.abs(received - sent) ** 2)
            wrong[k] += np.sum(wrong_decisions(received, sent, order))
            points = received.ravel()
            counts, _, _ = np.histogram2d(
                points.imag, points.real, bins=cells, range=[[-limit, limit]] * 2
            )
            density[k] += counts.astype(np.int64)
        signal += float(np.sum(np.abs(sent) ** 2))
    decided = 2 * (window.stop - window.start) * len(seeds)
    return Follow(10 * np.log10(signal / error), wrong, decided, density, psd)


def density_sheet(density: np.ndarray) -> bytes:
    """Greyscale PNG with one tile per image of ``[rows, columns, B, B]``, I to the right, Q up.

    Grey is the square root of the count relative to the fullest cell of its tile.
    """
    peak = np.maximum(density.max(axis=(-2, -1), keepdims=True), 1)
    grey = np.rint(DENSITY_LEVELS * np.sqrt(density / peak)) * (255 // DENSITY_LEVELS)
    rows, columns, height, width = grey.shape
    sheet = grey[:, :, ::-1].transpose(0, 2, 1, 3).reshape(rows * height, columns * width)
    buffer = io.BytesIO()
    Image.fromarray(sheet.astype(np.uint8)).save(buffer, "PNG", optimize=True)
    return buffer.getvalue()


def embed(template: Path, data: Mapping[str, Any]) -> str:
    """The HTML template with ``data`` in place of its mark."""
    html = template.read_text(encoding="utf-8")
    if html.count(MARK) != 1:
        raise RuntimeError(f"{template.name} must contain {MARK} once")
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return html.replace(MARK, text.replace("<", "\\u003c"))


def page(
    results: Mapping[str, Mapping[float, Follow]],
    *,
    description: str,
    span_km: float,
    frequency_hz: np.ndarray,
    half_band_hz: float,
    limit: float,
    order: int,
) -> str:
    """The page for ``results[cause][power]``; every cause must hold the same powers."""
    powers = sorted(next(iter(results.values())))
    causes: dict[str, Any] = {}
    for cause, by_power in results.items():
        if sorted(by_power) != powers:
            raise ValueError("every cause needs the same launch powers")
        runs = [by_power[p] for p in powers]
        psd = 10 * np.log10(np.maximum(1e12 * np.array([r.psd for r in runs]), 1e-30))
        sheet = density_sheet(np.array([r.density for r in runs]))
        causes[cause] = {
            "snr": np.round([r.snr_db for r in runs], 3).tolist(),
            "wrong": [r.wrong.tolist() for r in runs],
            "psd": np.round(psd, 1).tolist(),  # dBm/GHz
            "sheet": "data:image/png;base64," + base64.b64encode(sheet).decode(),
        }
    first = next(iter(results.values()))[powers[0]]
    data = {
        "description": description,
        "powers": powers,
        "span_km": span_km,
        "spans": first.snr_db.size,
        "decided": first.decided,
        "cells": first.density.shape[-1],
        "limit": limit,
        "levels": np.unique(np.round(constellation(order).real, 9)).tolist(),
        "frequency": np.round(frequency_hz / 1e9, 3).tolist(),
        "half_band": half_band_hz / 1e9,
        "causes": causes,
    }
    return embed(TEMPLATE, data)
