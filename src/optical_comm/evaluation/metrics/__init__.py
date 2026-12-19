"""Scalar metrics used by :mod:`optical_comm.evaluation.evaluator`."""

from optical_comm.evaluation.metrics.ber import ber_report, clopper_pearson, zero_error_upper_bound
from optical_comm.evaluation.metrics.gmi import gmi_bitwise
from optical_comm.evaluation.metrics.q import q_from_ber
from optical_comm.evaluation.metrics.snr import evm_rms_percent, mean_power, mse, snr_db

__all__ = [
    "ber_report",
    "clopper_pearson",
    "evm_rms_percent",
    "gmi_bitwise",
    "mean_power",
    "mse",
    "q_from_ber",
    "snr_db",
    "zero_error_upper_bound",
]
