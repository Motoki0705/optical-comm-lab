"""OFDM channel configuration: the ``ofdm`` section plus the common fibre, EDFA and SSFM.

``configs/channel/ofdm_<name>.yaml`` has the sections ``ofdm``, ``fiber``,
``amplifier`` and ``ssfm``; the last three are the single-carrier dataclasses of
``simulation.config`` and are validated by the same strict rules (every field
present, unknown keys and unmodelled impairments rejected).

Sampling convention: one OFDM time-domain sample at the DAC/ADC rate
``sample_rate_gsps`` plays the role of a symbol in the single-carrier
``sps`` conventions, so ``OfdmChannelConfig.symbol_rate`` is that sample rate,
``signal.sps_sim`` the simulation oversampling and ``signal.sps_store`` the
oversampling of the stored ``rx_predsp``. This lets the SSFM, the EDFA, the
coherent front-end and DBP operate on OFDM frames unchanged.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

from optical_comm.simulation.config import (
    AmplifierConfig,
    FiberConfig,
    LinkQuantities,
    SsfmConfig,
    _build_section,
    _reject_unmodelled,
    read_channel_mapping,
)


@dataclass(frozen=True)
class OfdmSignalConfig:
    """PDM CO-OFDM transmitter and receiver settings (per polarization).

    The IFFT has ``fft_size`` subcarriers at the spacing ``sample_rate / fft_size``;
    ``guard_subcarriers_low/high`` zero subcarriers sit at the negative/positive
    band edges, there is no DC null, and ``pilot_subcarriers`` of the remaining
    (used) subcarriers carry known symbols. Each frame starts with
    ``training_symbols`` OFDM symbols for the 2x2 channel estimate, which is
    averaged over ``2 * estimate_half_width + 1`` neighbouring used subcarriers.
    """

    modulation_order: int
    sample_rate_gsps: float
    fft_size: int
    guard_subcarriers_low: int
    guard_subcarriers_high: int
    pilot_subcarriers: int
    cyclic_prefix: int
    training_symbols: int
    estimate_half_width: int
    wavelength_nm: float
    oversampling_sim: int
    oversampling_store: int
    n_channels: int
    channel_spacing_ghz: float

    def __post_init__(self) -> None:
        side = math.isqrt(self.modulation_order)
        bits = self.modulation_order.bit_length() - 1
        if self.modulation_order < 4 or side * side != self.modulation_order or bits % 2:
            raise ValueError("modulation_order must be a square power of four (4, 16, 64, ...)")
        if self.sample_rate_gsps <= 0 or self.wavelength_nm <= 0:
            raise ValueError("sample_rate_gsps and wavelength_nm must be positive")
        if self.fft_size < 8:
            raise ValueError("fft_size must be >= 8")
        if min(self.guard_subcarriers_low, self.guard_subcarriers_high) < 0:
            raise ValueError("guard subcarrier counts must be >= 0")
        if self.pilot_subcarriers < 1 or self.n_data < 1:
            raise ValueError("need at least one pilot and one data subcarrier")
        if not 0 <= self.cyclic_prefix < self.fft_size:
            raise ValueError("cyclic_prefix must lie in [0, fft_size)")
        if self.training_symbols < 2 or self.training_symbols % 2:
            raise ValueError("training_symbols must be a positive even number (pairs)")
        if self.estimate_half_width < 0:
            raise ValueError("estimate_half_width must be >= 0")
        if self.oversampling_store < 2 or self.oversampling_sim < self.oversampling_store:
            raise ValueError("need 2 <= oversampling_store <= oversampling_sim")
        if self.n_channels < 1 or self.n_channels % 2 == 0:
            raise ValueError(
                "n_channels must be a positive odd number (centre = channel of interest)"
            )
        if self.n_channels > 1:
            if self.channel_spacing_ghz < self.sample_rate_gsps:
                raise ValueError("channel_spacing_ghz is smaller than the DAC bandwidth")
            occupied = (self.n_channels - 1) * self.channel_spacing_ghz + self.sample_rate_gsps
            if occupied >= self.oversampling_sim * self.sample_rate_gsps:
                raise ValueError("WDM grid does not fit in the simulation bandwidth")

    # ----- subcarrier plan ------------------------------------------------------
    @property
    def bits_per_symbol(self) -> int:
        return self.modulation_order.bit_length() - 1

    @property
    def n_used(self) -> int:
        """Subcarriers carrying power (pilots and data)."""
        return self.fft_size - self.guard_subcarriers_low - self.guard_subcarriers_high

    @property
    def n_data(self) -> int:
        """Data subcarriers K per OFDM symbol and polarization."""
        return self.n_used - self.pilot_subcarriers

    @property
    def symbol_samples(self) -> int:
        """Samples of one OFDM symbol including its cyclic prefix."""
        return self.fft_size + self.cyclic_prefix

    @property
    def sample_rate_hz(self) -> float:
        return self.sample_rate_gsps * 1e9

    @property
    def subcarrier_spacing_hz(self) -> float:
        return self.sample_rate_hz / self.fft_size

    @property
    def occupied_bandwidth_hz(self) -> float:
        """Used subcarriers times their spacing (the noise bandwidth of the SNR theory)."""
        return self.n_used * self.subcarrier_spacing_hz

    # ----- single-carrier names used by the shared link code -----------------------
    @property
    def symbol_rate_gbaud(self) -> float:
        """The DAC/ADC sample rate (one OFDM sample = one "symbol" of the sps convention)."""
        return self.sample_rate_gsps

    @property
    def sps_sim(self) -> int:
        return self.oversampling_sim

    @property
    def sps_store(self) -> int:
        return self.oversampling_store

    @property
    def precompensation_fraction(self) -> float:
        """No transmitter CD pre-compensation in the OFDM testbed."""
        return 0.0


_OFDM_SECTIONS: dict[str, type] = {
    "ofdm": OfdmSignalConfig,
    "fiber": FiberConfig,
    "amplifier": AmplifierConfig,
    "ssfm": SsfmConfig,
}


@dataclass(frozen=True)
class OfdmChannelConfig(LinkQuantities):
    """Complete physical description of one OFDM channel (engineering units)."""

    name: str
    ofdm: OfdmSignalConfig
    fiber: FiberConfig
    amplifier: AmplifierConfig
    ssfm: SsfmConfig
    description: str = ""

    @property
    def signal(self) -> OfdmSignalConfig:
        """The ``ofdm`` section under the single-carrier name used by shared code."""
        return self.ofdm

    @property
    def wavelength_nm(self) -> float:
        return self.ofdm.wavelength_nm

    @property
    def symbol_rate(self) -> float:
        """DAC/ADC sample rate [S/s] (see the module docstring)."""
        return self.ofdm.sample_rate_hz

    def cd_memory_samples(self, bandwidth_hz: float | None = None) -> float:
        """Dispersive spread |beta2| L 2 pi B in DAC samples (default B: occupied bandwidth)."""
        band = self.ofdm.occupied_bandwidth_hz if bandwidth_hz is None else bandwidth_hz
        return abs(self.beta2) * self.link_length * 2.0 * math.pi * band * self.symbol_rate

    # ----- serialisation --------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "description": self.description}
        for section in _OFDM_SECTIONS:
            value = getattr(self, section)
            out[section] = {f.name: getattr(value, f.name) for f in fields(value)}
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OfdmChannelConfig:
        data = copy.deepcopy(dict(data))
        _reject_unmodelled(data, path="")
        name = data.pop("name", None)
        if not isinstance(name, str) or not name:
            raise ValueError("channel config needs a non-empty 'name'")
        description = data.pop("description", "") or ""
        missing = sorted(set(_OFDM_SECTIONS) - set(data))
        unknown = sorted(set(data) - set(_OFDM_SECTIONS))
        if missing or unknown:
            raise ValueError(f"OFDM channel config sections: missing {missing}, unknown {unknown}")
        sections = {
            key: _build_section(_OFDM_SECTIONS[key], data[key], key) for key in _OFDM_SECTIONS
        }
        return cls(name=name, description=str(description), **sections)

    def with_overrides(
        self, overrides: dict[str, dict[str, Any]], name: str | None = None
    ) -> OfdmChannelConfig:
        """Validated copy with ``{section: {field: value}}`` replaced (e.g. for variants)."""
        data = self.to_dict()
        for section, values in overrides.items():
            if section not in _OFDM_SECTIONS:
                raise ValueError(f"unknown section {section!r}")
            unknown = sorted(set(values) - set(data[section]))
            if unknown:
                raise ValueError(f"section '{section}': unknown fields {unknown}")
            data[section].update(values)
        if name is not None:
            data["name"] = name
        return OfdmChannelConfig.from_dict(data)

    def config_hash(self) -> str:
        """SHA-256 of the canonical JSON of every simulation-relevant field.

        The payload contains the ``ofdm`` section, so it cannot coincide with a
        single-carrier hash; ``name`` and ``description`` are excluded.
        """
        payload = {k: v for k, v in self.to_dict().items() if k not in ("name", "description")}
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_ofdm_channel_config(path_or_name: str | Path) -> OfdmChannelConfig:
    """Load an OFDM channel from a YAML path or a name under ``configs/channel/``."""
    data, path = read_channel_mapping(path_or_name)
    if "ofdm" not in data:
        raise ValueError(f"{path} has no 'ofdm' section (single-carrier channel?)")
    return OfdmChannelConfig.from_dict(data)
