"""Channel loading and simulator choice for single-carrier and OFDM channels.

``load_channel`` reads ``configs/channel/<name>.yaml`` once and returns a
``ChannelConfig`` (section ``signal``) or an ``OfdmChannelConfig`` (section
``ofdm``); ``simulator_for`` returns the matching frame simulator
(``simulate_frame`` or ``simulate_ofdm_frame``, same call signature).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

from optical_comm.simulation.config import ChannelConfig, read_channel_mapping
from optical_comm.simulation.ofdm.config import OfdmChannelConfig
from optical_comm.simulation.pipeline import FrameResult

AnyChannelConfig = ChannelConfig | OfdmChannelConfig


def load_channel(path_or_name: str | Path) -> AnyChannelConfig:
    """Load a single-carrier or OFDM channel from a YAML path or a name."""
    data, _ = read_channel_mapping(path_or_name)
    if "ofdm" in data:
        return OfdmChannelConfig.from_dict(data)
    return ChannelConfig.from_dict(data)


def simulator_for(channel: Any) -> Callable[..., FrameResult]:
    """Frame simulator of a channel: ``simulate_ofdm_frame`` for OFDM, else ``simulate_frame``."""
    if isinstance(channel, OfdmChannelConfig):
        from optical_comm.simulation.ofdm.pipeline import simulate_ofdm_frame

        return simulate_ofdm_frame
    from optical_comm.simulation.pipeline import simulate_frame

    return simulate_frame
