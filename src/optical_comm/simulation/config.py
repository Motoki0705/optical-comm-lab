"""Channel configuration: strict loading, derived SI quantities and a stable hash.

A channel is described by ``configs/channel/<name>.yaml`` in engineering units
(the unit is part of every key name). :func:`load_channel_config` validates the
file strictly: every field must be present, unknown keys are errors, and keys
that request impairments the testbed does not model (PMD, laser phase noise,
frequency offset) raise :class:`ValueError` unless their value is zero/null.
Conventions are documented in ``docs/physics/README.md``.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Literal, get_args

from omegaconf import OmegaConf

SPEED_OF_LIGHT = 299_792_458.0  # m/s
PLANCK_CONSTANT = 6.626_070_15e-34  # J s
MANAKOV_FACTOR = 8.0 / 9.0

CHANNEL_CONFIG_DIR = Path(__file__).resolve().parents[3] / "configs" / "channel"

Precision = Literal["complex128", "complex64"]

# Substrings of keys that request impairments outside the model.
_UNMODELLED_KEY_PARTS = ("pmd", "dgd", "linewidth", "phase_noise", "frequency_offset")


@dataclass(frozen=True)
class SignalConfig:
    """Transmitted signal and sampling.

    ``launch_power_dbm`` (an argument of ``simulate_frame``, not a config field)
    is the mean optical power summed over both polarizations, per WDM channel.
    """

    modulation_order: int
    symbol_rate_gbaud: float
    rolloff: float
    rrc_span_symbols: int | None  # None: exact (circular) frequency-domain RRC
    wavelength_nm: float
    sps_sim: int
    sps_store: int
    precompensation_fraction: float
    n_channels: int
    channel_spacing_ghz: float

    def __post_init__(self) -> None:
        side = math.isqrt(self.modulation_order)
        bits = self.modulation_order.bit_length() - 1
        if self.modulation_order < 4 or side * side != self.modulation_order or bits % 2:
            raise ValueError("modulation_order must be a square power of four (4, 16, 64, ...)")
        if self.symbol_rate_gbaud <= 0 or self.wavelength_nm <= 0:
            raise ValueError("symbol_rate_gbaud and wavelength_nm must be positive")
        if not 0.0 <= self.rolloff <= 1.0:
            raise ValueError("rolloff must lie in [0, 1]")
        if self.rrc_span_symbols is not None and self.rrc_span_symbols < 2:
            raise ValueError("rrc_span_symbols must be >= 2 or null (exact RRC)")
        if self.sps_store < 2 or self.sps_sim < self.sps_store:
            raise ValueError("need 2 <= sps_store <= sps_sim")
        if not 0.0 <= self.precompensation_fraction <= 1.0:
            raise ValueError("precompensation_fraction must lie in [0, 1]")
        if self.n_channels < 1 or self.n_channels % 2 == 0:
            raise ValueError(
                "n_channels must be a positive odd number (centre = channel of interest)"
            )
        if self.n_channels > 1:
            occupied = (self.n_channels - 1) * self.channel_spacing_ghz + (1 + self.rolloff) * (
                self.symbol_rate_gbaud
            )
            if occupied >= self.sps_sim * self.symbol_rate_gbaud:
                raise ValueError(
                    "WDM grid does not fit in the simulation bandwidth sps_sim * symbol_rate"
                )
            if self.channel_spacing_ghz < (1 + self.rolloff) * self.symbol_rate_gbaud:
                raise ValueError("channel_spacing_ghz is smaller than the signal bandwidth")

    @property
    def bits_per_symbol(self) -> int:
        return self.modulation_order.bit_length() - 1


@dataclass(frozen=True)
class FiberConfig:
    """Identical spans of standard fibre; an EDFA follows every span."""

    n_spans: int
    span_length_km: float
    alpha_db_per_km: float
    dispersion_ps_per_nm_km: float
    beta3_ps3_per_km: float
    gamma_per_w_km: float

    def __post_init__(self) -> None:
        if self.n_spans < 1 or self.span_length_km <= 0:
            raise ValueError("n_spans must be >= 1 and span_length_km > 0")
        if self.alpha_db_per_km < 0 or self.gamma_per_w_km < 0:
            raise ValueError("alpha_db_per_km and gamma_per_w_km must be non-negative")


@dataclass(frozen=True)
class AmplifierConfig:
    """EDFA after every span with gain equal to the span loss."""

    noise_figure_db: float
    ase: bool

    def __post_init__(self) -> None:
        if self.noise_figure_db < 0:
            raise ValueError("noise_figure_db must be >= 0 dB")


@dataclass(frozen=True)
class SsfmConfig:
    """Step rule of the split-step Fourier method (see ``fiber.ssfm``)."""

    max_nonlinear_phase_deg: float
    max_step_km: float | None
    precision: Precision

    def __post_init__(self) -> None:
        if self.max_nonlinear_phase_deg <= 0:
            raise ValueError("max_nonlinear_phase_deg must be positive")
        if self.max_step_km is not None and self.max_step_km <= 0:
            raise ValueError("max_step_km must be positive or null")
        if self.precision not in get_args(Precision):
            raise ValueError(f"precision must be one of {get_args(Precision)}")


_SECTIONS: dict[str, type] = {
    "signal": SignalConfig,
    "fiber": FiberConfig,
    "amplifier": AmplifierConfig,
    "ssfm": SsfmConfig,
}


class LinkQuantities:
    """Derived SI quantities of the fibre link (single-carrier and OFDM channels).

    Subclasses provide the ``fiber`` section and :attr:`wavelength_nm`.
    """

    fiber: FiberConfig

    @property
    def wavelength_nm(self) -> float:
        """Wavelength of the channel of interest [nm]."""
        raise NotImplementedError

    @property
    def carrier_frequency(self) -> float:
        """Optical carrier frequency of the channel of interest [Hz]."""
        return SPEED_OF_LIGHT / (self.wavelength_nm * 1e-9)

    @property
    def alpha(self) -> float:
        """Power attenuation coefficient [1/m]."""
        return self.fiber.alpha_db_per_km * math.log(10.0) / 10.0 / 1e3

    @property
    def beta2(self) -> float:
        """Group-velocity dispersion beta2 = -D lambda^2 / (2 pi c) [s^2/m]."""
        wavelength = self.wavelength_nm * 1e-9
        dispersion = self.fiber.dispersion_ps_per_nm_km * 1e-6  # ps/(nm km) -> s/m^2
        return -dispersion * wavelength**2 / (2.0 * math.pi * SPEED_OF_LIGHT)

    @property
    def beta3(self) -> float:
        """Third-order dispersion [s^3/m]."""
        return self.fiber.beta3_ps3_per_km * 1e-39

    @property
    def gamma(self) -> float:
        """Kerr nonlinear coefficient [1/(W m)] (before the Manakov 8/9 factor)."""
        return self.fiber.gamma_per_w_km * 1e-3

    @property
    def span_length(self) -> float:
        """Span length [m]."""
        return self.fiber.span_length_km * 1e3

    @property
    def link_length(self) -> float:
        """Total fibre length [m]."""
        return self.fiber.n_spans * self.span_length

    @property
    def span_gain(self) -> float:
        """Linear EDFA power gain, equal to the span loss."""
        return 10.0 ** (self.fiber.alpha_db_per_km * self.fiber.span_length_km / 10.0)

    @property
    def link_dispersion_ps_per_nm(self) -> float:
        """Accumulated dispersion of the whole link [ps/nm]."""
        return self.fiber.dispersion_ps_per_nm_km * self.fiber.span_length_km * self.fiber.n_spans


@dataclass(frozen=True)
class ChannelConfig(LinkQuantities):
    """Complete physical description of one channel (engineering units)."""

    name: str
    signal: SignalConfig
    fiber: FiberConfig
    amplifier: AmplifierConfig
    ssfm: SsfmConfig
    description: str = ""

    @property
    def wavelength_nm(self) -> float:
        return self.signal.wavelength_nm

    @property
    def symbol_rate(self) -> float:
        """Symbol rate [Bd]."""
        return self.signal.symbol_rate_gbaud * 1e9

    def cd_memory_symbols(self, bandwidth_hz: float | None = None) -> float:
        """Dispersive spread |beta2| L 2 pi B in symbol periods.

        ``bandwidth_hz`` defaults to the occupied bandwidth (1 + rolloff) * Rs.
        """
        band = (
            (1.0 + self.signal.rolloff) * self.symbol_rate if bandwidth_hz is None else bandwidth_hz
        )
        spread = abs(self.beta2) * self.link_length * 2.0 * math.pi * band
        return spread * self.symbol_rate

    # ----- serialisation --------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "description": self.description}
        for section in _SECTIONS:
            value = getattr(self, section)
            out[section] = {f.name: getattr(value, f.name) for f in fields(value)}
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ChannelConfig:
        data = copy.deepcopy(dict(data))
        _reject_unmodelled(data, path="")
        name = data.pop("name", None)
        if not isinstance(name, str) or not name:
            raise ValueError("channel config needs a non-empty 'name'")
        description = data.pop("description", "") or ""
        missing = sorted(set(_SECTIONS) - set(data))
        unknown = sorted(set(data) - set(_SECTIONS))
        if missing or unknown:
            raise ValueError(f"channel config sections: missing {missing}, unknown {unknown}")
        sections = {key: _build_section(_SECTIONS[key], data[key], key) for key in _SECTIONS}
        return cls(name=name, description=str(description), **sections)

    def with_overrides(
        self, overrides: dict[str, dict[str, Any]], name: str | None = None
    ) -> ChannelConfig:
        """Validated copy with ``{section: {field: value}}`` replaced (e.g. for variants)."""
        data = self.to_dict()
        for section, values in overrides.items():
            if section not in _SECTIONS:
                raise ValueError(f"unknown section {section!r}")
            unknown = sorted(set(values) - set(data[section]))
            if unknown:
                raise ValueError(f"section '{section}': unknown fields {unknown}")
            data[section].update(values)
        if name is not None:
            data["name"] = name
        return ChannelConfig.from_dict(data)

    def config_hash(self) -> str:
        """SHA-256 of the canonical JSON of every simulation-relevant field.

        ``name`` and ``description`` are excluded so renaming does not change
        the identity of the physics.
        """
        payload = {k: v for k, v in self.to_dict().items() if k not in ("name", "description")}
        text = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _reject_unmodelled(data: dict[str, Any], path: str) -> None:
    """Raise for unmodelled impairments; drop explicit zero/null requests."""
    for key in list(data):
        value = data[key]
        if isinstance(value, dict):
            _reject_unmodelled(value, f"{path}{key}.")
            continue
        if any(part in key.lower() for part in _UNMODELLED_KEY_PARTS):
            if value not in (None, 0, 0.0, False):
                raise ValueError(
                    f"{path}{key}={value!r}: PMD, laser phase noise and frequency offset are "
                    "not modelled by this testbed"
                )
            del data[key]


def _build_section(kind: type, values: Any, section: str) -> Any:
    if not isinstance(values, dict):
        raise ValueError(f"section '{section}' must be a mapping")
    names = {f.name: f for f in fields(kind)}
    missing = sorted(set(names) - set(values))
    unknown = sorted(set(values) - set(names))
    if missing or unknown:
        raise ValueError(f"section '{section}': missing {missing}, unknown {unknown}")
    coerced = {key: _coerce(values[key], str(names[key].type), f"{section}.{key}") for key in names}
    return kind(**coerced)


def _coerce(value: Any, annotation: str, where: str) -> Any:
    """Coerce YAML scalars to the annotated type so hashes do not depend on '80' vs '80.0'."""
    optional = "None" in annotation
    if value is None:
        if optional:
            return None
        raise ValueError(f"{where} must not be null")
    if annotation.startswith("bool"):
        if not isinstance(value, bool):
            raise ValueError(f"{where} must be a boolean")
        return value
    if isinstance(value, bool):
        raise ValueError(f"{where} must be numeric or a string, got a boolean")
    if annotation.startswith("int"):
        if isinstance(value, float) and not value.is_integer():
            raise ValueError(f"{where} must be an integer")
        return int(value)
    if annotation.startswith("float"):
        return float(value)
    return str(value)


def read_channel_mapping(path_or_name: str | Path) -> tuple[dict[str, Any], Path]:
    """Raw mapping of ``configs/channel/<name>.yaml`` (or an explicit YAML path) and its path."""
    path = Path(path_or_name)
    if not path.suffix:
        path = CHANNEL_CONFIG_DIR / f"{path_or_name}.yaml"
    if not path.is_file():
        raise FileNotFoundError(f"channel config not found: {path}")
    data = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not contain a mapping")
    return {str(k): v for k, v in data.items()}, path


def load_channel_config(path_or_name: str | Path) -> ChannelConfig:
    """Load a single-carrier channel from a YAML path or a name under ``configs/channel/``.

    OFDM channels (an ``ofdm`` section instead of ``signal``) are loaded with
    ``optical_comm.simulation.channels.load_channel``.
    """
    data, path = read_channel_mapping(path_or_name)
    if "ofdm" in data:
        raise ValueError(
            f"{path} is an OFDM channel; load it with optical_comm.simulation.channels.load_channel"
        )
    return ChannelConfig.from_dict(data)
