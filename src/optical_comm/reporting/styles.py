"""One fixed style per method family, shared by every figure.

Colours are the Okabe-Ito palette (colour-blind safe). Its six chromatic colours
pass the adjacent-pair CVD check; some pairs are close for deuteranopes, so colour
is never the only cue: each learned family also has its own marker shape, figures
label points directly where space allows, and every figure has a legend.
Training-free references are black (DSP only), grey (linear) and sky-blue lines (all DBP
variants, told apart by line style and label). Yellow is not used (too light on white).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from optical_comm.reporting.records import RunRecord

OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "bluish_green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "reddish_purple": "#CC79A7",
}
GREY = "#7F7F7F"
TEXT = "#222222"
GRID = "#E0E0E0"


@dataclass(frozen=True)
class Style:
    color: str
    marker: str
    linestyle: str = "-"
    label: str = ""


_O = OKABE_ITO
STYLES: dict[str, Style] = {
    "dsp_only": Style(_O["black"], "o", "-", "DSP only"),
    "linear": Style(GREY, "o", "-", "Linear 2x2 FIR"),
    "dbp_multistep": Style(_O["sky_blue"], "o", "--", "DBP (multi-step)"),
    "dbp_1step_filtered": Style(_O["sky_blue"], "o", "-.", "DBP 1 step/span, filtered"),
    "dbp_1step_unfiltered": Style(_O["sky_blue"], "o", ":", "DBP 1 step/span"),
    "mlp": Style(_O["orange"], "o", "-", "MLP"),
    "triplet_nn": Style(_O["vermillion"], "o", "-", "Triplet NN"),
    "cnn": Style(_O["bluish_green"], "o", "-", "CNN"),
    "bilstm": Style(_O["reddish_purple"], "o", "-", "BiLSTM"),
    "gru": Style(_O["reddish_purple"], "X", "-", "GRU"),
    "cnn_bilstm": Style(_O["bluish_green"], "P", "-", "CNN+BiLSTM"),
    "transformer": Style(_O["blue"], "s", "-", "Transformer"),
    "masked_transformer": Style(_O["vermillion"], "s", "-", "Masked Transformer"),
    "nleformer": Style(_O["orange"], "s", "-", "NLEformer"),
    "ltne": Style(_O["sky_blue"], "s", "-", "LTNE"),
    "performer": Style(_O["reddish_purple"], "D", "-", "Performer"),
    "preformer": Style(_O["bluish_green"], "D", "-", "Preformer"),
}
FALLBACK = Style(GREY, "o", "-", "")

COMMON_LABELS = {
    "dsp_only": "DSP only",
    "linear": "Linear 2x2 FIR",
    "dbp_ideal": "DBP 32 steps/span",
    "dbp_1step_filtered": "DBP 1 step/span, filtered",
    "dbp_1step_unfiltered": "DBP 1 step/span",
    "ltne_sc_derived": "LTNE-derived (SC, not original LTNE)",
}


def style_key(record: RunRecord) -> str:
    """Family of a run: method for baselines, DBP variant, registry model for learned."""
    if record.method in ("dsp_only", "linear"):
        return record.method
    if record.method == "dbp":
        options = record.method_options
        if int(options.get("steps_per_span", 0)) == 1:
            filtered = options.get("bandwidth_grid_ghz") or options.get("intensity_bandwidth_ghz")
            return "dbp_1step_filtered" if filtered else "dbp_1step_unfiltered"
        return "dbp_multistep"
    config: dict[str, Any] = record.model_config or {}
    if config.get("cell") == "gru":
        return "gru"
    return record.model


def style_for(record: RunRecord) -> Style:
    return STYLES.get(style_key(record), FALLBACK)


def label_for(record: RunRecord) -> str:
    """Display name: pretty names for common-track entries, else the entry name."""
    entry = record.base_name
    if entry in COMMON_LABELS:
        return COMMON_LABELS[entry]
    if record.track == "common_comparison" and style_key(record) in STYLES:
        return STYLES[style_key(record)].label
    return entry
