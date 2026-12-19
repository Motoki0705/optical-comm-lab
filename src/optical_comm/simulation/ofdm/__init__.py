"""PDM CO-OFDM transmitter, receiver DSP and frame pipeline (LTNE, paper 6).

The fibre, EDFA and SSFM are those of the single-carrier testbed; conventions,
paper conflicts and qualification are in ``docs/physics/README.md`` (OFDM section).
"""

from optical_comm.simulation.ofdm.config import (
    OfdmChannelConfig,
    OfdmSignalConfig,
    load_ofdm_channel_config,
)
from optical_comm.simulation.ofdm.pipeline import simulate_ofdm_frame
from optical_comm.simulation.ofdm.receiver import OfdmDspOutput, ofdm_dsp, ofdm_recover
from optical_comm.simulation.ofdm.transmitter import subcarrier_plan, transmit_ofdm

__all__ = [
    "OfdmChannelConfig",
    "OfdmDspOutput",
    "OfdmSignalConfig",
    "load_ofdm_channel_config",
    "ofdm_dsp",
    "ofdm_recover",
    "simulate_ofdm_frame",
    "subcarrier_plan",
    "transmit_ofdm",
]
