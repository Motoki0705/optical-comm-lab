"""Where the forward models of docs/forward depart from the precise SSFM.

Every comparison uses the same launched frame and the same ASE draws on both
sides. Nothing is trained: weights are the pinned ones of the common comparison.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from optical_comm.forward import generalization, physics, summary
from optical_comm.forward.link import ForwardLink
from optical_comm.forward.physics import SpanFnFactory
from optical_comm.forward.surrogate import LinkMap, surrogate_factory

type Model = SpanFnFactory | LinkMap

# CGAN draws its own noise, so its field cannot be compared sample by sample.
PAIRED = tuple(m for m in generalization.METHODS if m != "cgan")
CHAINED = tuple(m for m in PAIRED if m not in summary.LINK)


def label(method: str) -> str:
    if method.startswith("ssfm") and method[4:].isdigit():
        return f"固定 SSFM {method[4:]}分割"
    return summary.METHOD_NAMES[method].replace("（単一キャリア版）", "")


def load_model(method: str, device: str) -> tuple[Model, str | None]:
    """The method and the SHA-256 of its pinned weights (``None`` for physics)."""
    if method not in PAIRED:
        raise ValueError(f"{method!r} is not one of {', '.join(PAIRED)}")
    source = generalization.checkpoint(method)
    if not source:
        return physics.factory_for(method), None
    model = generalization.load_frozen(source).to(device)
    build: Callable[..., Model] = LinkMap if model.kind == "link" else surrogate_factory
    return build(model, source["scale"], source["batch_positions"]), source["checkpoint_sha256"]


@torch.no_grad()
def fields_after(
    model: Model, link: ForwardLink, seed: np.random.SeedSequence, spans: Sequence[int]
) -> dict[int, np.ndarray]:
    """Fields ``[2, n]`` after the EDFA of each of ``spans``, fed with the model's own output."""
    wanted = set(spans)
    if not wanted or min(wanted) < 1 or max(wanted) > link.n_spans:
        raise ValueError(f"spans must lie in 1..{link.n_spans}, got {sorted(wanted)}")
    _, _, launched = link.launch(seed)
    if isinstance(model, LinkMap):
        if wanted != {link.n_spans}:
            raise ValueError("a whole-link model has no field inside the link")
        return {link.n_spans: model.predict(link, launched, model.draw(link, seed)).cpu().numpy()}
    out: dict[int, np.ndarray] = {}

    def keep(index: int, field: torch.Tensor, _: torch.Tensor) -> None:
        if index in wanted:  # the input of span ``index`` has travelled ``index`` spans
            out[index] = field.cpu().numpy()

    last = max(wanted)
    end = link.propagate(launched, seed, model(link), n_spans=last, on_span=keep)
    out[last] = end.cpu().numpy()
    return dict(sorted(out.items()))


@dataclass(frozen=True)
class Growth:
    """Error energy over signal energy after each span, from a stored evaluation."""

    one_step: np.ndarray  # every span fed with the precise field
    chained: np.ndarray  # every span fed with the model's own output
    chained_without_ase: float  # after the last span

    @property
    def amplification(self) -> float:
        """Chained error over the sum of the single-span errors.

        1: the errors of the spans add like independent noise. ``n_spans``: every
        span repeats the same error in phase. Above that the error feeds itself.
        """
        return float(self.chained[-1] / self.one_step.sum())

    @property
    def noise_factor(self) -> float:
        """Chained error with ASE over the one without."""
        return float(self.chained[-1] / self.chained_without_ase)


def growth(record: Mapping[str, Any]) -> Growth:
    """Read the waveform errors of ``metrics.json``; every span has to be there."""
    spans = record["n_spans"]
    for key in ("one_step", "chained"):
        if [row["span"] for row in record[key]] != list(range(1, spans + 1)):
            raise ValueError(f"{record['method']}: incomplete {key}")
    quiet = {row["span"]: row["nmse"] for row in record["chained_without_ase"]}
    return Growth(
        np.array([row["nmse"] for row in record["one_step"]]),
        np.array([row["nmse"] for row in record["chained"]]),
        quiet[spans],
    )


def band_errors(
    fields: np.ndarray, reference: np.ndarray, sample_rate: float, half_band_hz: float
) -> tuple[float, float]:
    """Error energy inside and outside the signal band, over the whole reference energy."""
    frequency = np.fft.fftfreq(reference.shape[-1], 1 / sample_rate)
    inside = np.abs(frequency) <= half_band_hz
    error = np.abs(np.fft.fft(fields - reference, axis=-1)) ** 2
    total = float(np.sum(np.abs(np.fft.fft(reference, axis=-1)) ** 2))
    return float(error[..., inside].sum()) / total, float(error[..., ~inside].sum()) / total


@dataclass(frozen=True)
class Agreement:
    """How well a model repeats the Kerr distortion of the precise SSFM symbol by symbol."""

    correlation: float  # magnitude, 1 = the same up to a complex factor
    missed: float  # energy of the difference over the energy of the true distortion


def agreement(model: np.ndarray, reference: np.ndarray, linear: np.ndarray) -> Agreement:
    """``linear`` holds the symbols of the same frames and ASE without the Kerr effect."""
    mine, true = model - linear, reference - linear
    energy, own = float(np.sum(np.abs(true) ** 2)), float(np.sum(np.abs(mine) ** 2))
    overlap = float(np.abs(np.vdot(true, mine)))
    return Agreement(
        overlap / np.sqrt(energy * own) if own > 0 else 0.0,
        float(np.sum(np.abs(mine - true) ** 2)) / energy,
    )
