"""Single-polarization channels for the scalar NLSE papers (studies 1, 2, 4, 5 and 6).

The shared propagator integrates the Manakov equation, whose Kerr term is
``(8/9) gamma (|X|² + |Y|²)``. With ``Y = 0`` and ``gamma = (9/8) gamma_SP`` this is
exactly ``gamma_SP |X|²``, the scalar NLSE. A channel of this kind therefore keeps
the shared simulator as it is and changes only what enters it:

* the whole launch power is in X, Y is zero;
* every amplifier adds ASE to X only, with the density per polarization that a
  scalar model uses, ``(F G - 1) h nu / 2``;
* bits, symbols and every receiver result cover X only (first axis of length 1).

``to_dict`` carries ``gamma_SP`` and the conversion next to the converted
``fiber.gamma_per_w_km``, so both are part of the manifest and the channel hash.

With ``intensity_levels`` the channel launches OOK or PAM4 from ``forward.intensity`` instead
of the X part of the shared QAM transmitter.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any, ClassVar

import numpy as np

from optical_comm.forward import intensity
from optical_comm.simulation.amplifier.edfa import ase_noise
from optical_comm.simulation.channels import AnyChannelConfig
from optical_comm.simulation.config import MANAKOV_FACTOR, SPEED_OF_LIGHT, ChannelConfig
from optical_comm.simulation.ofdm.config import OfdmChannelConfig
from optical_comm.simulation.pipeline import stream_seed

SECTION = "single_polarization"
CONVERSION = (
    "fiber.gamma_per_w_km = 9/8 gamma_sp_per_w_km. With Y = 0 the shared Manakov term "
    "(8/9) gamma (|X|^2 + |Y|^2) is then gamma_sp |X|^2"
)
Y_SKIPPED = "single-polarization channel: Y carries neither signal nor ASE and stays zero"
STREAM_LAUNCH_NOISE = 4  # 0 to 2 belong to the simulator, 3 is the CGAN latent
OSNR_BANDWIDTH_NM = 0.1


@dataclass(frozen=True)
class SinglePolarization:
    """What the scalar NLSE adds to a dual-polarization channel of the class ``base``."""

    base: ClassVar[type[ChannelConfig] | type[OfdmChannelConfig]]
    gamma_sp_per_w_km: float = 0.0
    launch_osnr_db: float | None = None  # signal over X-only noise in 0.1 nm at the transmitter
    intensity_levels: int | None = None  # 2 (OOK) or 4 (PAM4) instead of the shared QAM

    def __post_init__(self) -> None:
        if self.signal.n_channels != 1:
            raise ValueError("single-polarization channels have one carrier")
        if not math.isclose(MANAKOV_FACTOR * self.fiber.gamma_per_w_km, self.gamma_sp_per_w_km):
            raise ValueError("fiber.gamma_per_w_km must be 9/8 of gamma_sp_per_w_km")
        if self.launch_osnr_db is not None and not math.isfinite(self.launch_osnr_db):
            raise ValueError("launch_osnr_db must be finite or null")
        if self.intensity_levels is not None and (
            type(self.intensity_levels) is not int  # 4.0 == 4 would pass the next test
            or self.intensity_levels not in (2, 4)
            or self.launch_osnr_db is not None
            or self.base is not ChannelConfig
            or self.signal.precompensation_fraction != 0
        ):
            raise ValueError(
                "intensity_levels must be 2 or 4, an integer, on a single carrier without "
                "precompensation or launch noise"
            )

    @classmethod
    def wrap(cls, channel: AnyChannelConfig, values: Mapping[str, Any]) -> SinglePolarization:
        """Convert ``gamma_sp_per_w_km``. The fibre's own gamma is replaced."""
        known = {"gamma_sp_per_w_km", "launch_osnr_db", "intensity_levels"}
        if set(values) - known or "gamma_sp_per_w_km" not in values:
            raise ValueError(
                f"{SECTION} needs gamma_sp_per_w_km, and may only add launch_osnr_db or "
                "intensity_levels"
            )
        gamma, osnr = float(values["gamma_sp_per_w_km"]), values.get("launch_osnr_db")
        osnr = None if osnr is None else float(osnr)
        plain = cls._plain(channel).with_overrides(
            {"fiber": {"gamma_per_w_km": gamma / MANAKOV_FACTOR}}
        )
        return cls(
            **cls._parts(plain),
            gamma_sp_per_w_km=gamma,
            launch_osnr_db=osnr,
            intensity_levels=values.get("intensity_levels"),
        )

    @classmethod
    def _parts(cls, channel: AnyChannelConfig) -> dict[str, Any]:
        return {f.name: getattr(channel, f.name) for f in fields(cls.base)}

    @classmethod
    def _plain(cls, channel: AnyChannelConfig) -> AnyChannelConfig:
        """The dual-polarization channel. A channel of the other waveform has no such parts."""
        if not isinstance(channel, cls.base):
            raise ValueError(f"{cls.__name__} wraps {cls.base.__name__} only")
        return cls.base(**cls._parts(channel))

    def _section(self) -> dict[str, Any]:
        section: dict[str, Any] = {
            "gamma_sp_per_w_km": self.gamma_sp_per_w_km,
            "launch_osnr_db": self.launch_osnr_db,
        }
        if self.intensity_levels is not None:  # keep the hash of every other channel
            section["intensity_levels"] = self.intensity_levels
        return section

    def to_dict(self) -> dict[str, Any]:
        notes = {"conversion": CONVERSION}
        if self.intensity_levels is not None:
            notes["transmitter"] = intensity.TRANSMITTER
        return {**super().to_dict(), SECTION: {**self._section(), **notes}}

    def with_overrides(
        self, overrides: dict[str, dict[str, Any]], name: str | None = None
    ) -> SinglePolarization:
        if "gamma_per_w_km" in overrides.get("fiber", {}):
            raise ValueError("the fibre gamma of a single-polarization channel is derived")
        return self.wrap(self._plain(self).with_overrides(overrides, name), self._section())


@dataclass(frozen=True)
class SinglePolarizationChannel(SinglePolarization, ChannelConfig):
    base = ChannelConfig


@dataclass(frozen=True)
class SinglePolarizationOfdmChannel(SinglePolarization, OfdmChannelConfig):
    base = OfdmChannelConfig


SCALAR = {cls.base: cls for cls in (SinglePolarizationChannel, SinglePolarizationOfdmChannel)}


def channel_from_dict(values: Mapping[str, Any]) -> AnyChannelConfig:
    """The channel of a manifest, with or without the single-polarization section."""
    values = dict(values)
    section = values.pop(SECTION, None)
    base = OfdmChannelConfig if "ofdm" in values else ChannelConfig
    channel = base.from_dict(values)
    if section is None:
        return channel
    section = {k: v for k, v in section.items() if k not in ("conversion", "transmitter")}
    return SCALAR[base](**SCALAR[base]._parts(channel), **section)


def polarizations(channel: AnyChannelConfig) -> int:
    return 1 if isinstance(channel, SinglePolarization) else 2


def intensity_levels(channel: AnyChannelConfig) -> int | None:
    """Levels of an intensity-modulated channel, None for a coherent one."""
    return channel.intensity_levels if isinstance(channel, SinglePolarization) else None


def launch_noise_psd(channel: SinglePolarization, power_w: float) -> float:
    """Density [W/Hz] of the transmitter noise in X, zero without ``launch_osnr_db``."""
    if channel.launch_osnr_db is None:
        return 0.0
    bandwidth = SPEED_OF_LIGHT * OSNR_BANDWIDTH_NM * 1e-9 / (channel.wavelength_nm * 1e-9) ** 2
    return power_w / (10.0 ** (channel.launch_osnr_db / 10.0) * bandwidth)


def scalar_launch(
    channel: SinglePolarization,
    launch: tuple[np.ndarray, np.ndarray, np.ndarray],
    power_w: float,
    seed: np.random.SeedSequence,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Turn a dual-polarization launch into its X part at the whole power, with Y = 0."""
    bits, symbols, field = launch
    scalar = np.zeros_like(field)
    scalar[0] = math.sqrt(2.0) * field[0]  # the transmitter gave each polarization P/2
    psd = launch_noise_psd(channel, power_w)
    if psd:
        generator = np.random.default_rng(stream_seed(seed, STREAM_LAUNCH_NOISE))
        rate = channel.signal.sps_sim * channel.symbol_rate
        scalar[0] += ase_noise(field.shape[-1], rate, psd, [generator])[0]
    return bits[:1], symbols[:1], scalar
