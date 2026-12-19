"""Configuration of the Performer equalizer (Choromanski et al., ICLR 2021)."""

from __future__ import annotations

from dataclasses import dataclass

from optical_comm.models.components.config import EncoderConfig


@dataclass(frozen=True)
class PerformerConfig(EncoderConfig):
    """Common backbone with FAVOR+ attention; ``n_features`` is the ablated ``m``."""

    n_features: int = 64
    redraw_interval: int = 1000
    orthogonal_features: bool = True
    feature_stabilizer: float = 1e-6

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.n_features < 1:
            raise ValueError("n_features must be positive")
        if self.redraw_interval < 0:
            raise ValueError("redraw_interval must be >= 0 (0 = never redraw)")
        if not float(self.feature_stabilizer) >= 0:
            raise ValueError("feature_stabilizer must be >= 0")
