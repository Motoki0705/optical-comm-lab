"""Check the proposed paper settings without constructing a model or a dataset."""

import math
from dataclasses import replace
from pathlib import Path

import pytest

from optical_comm.data.storage import load_config_mapping
from optical_comm.forward.complexity import linear_operator_mults
from optical_comm.forward.data import ForwardDatasetConfig, power_dir
from optical_comm.forward.link import reference_steps
from optical_comm.forward.models import MODELS
from optical_comm.forward.train import ModelSpec, load_training_config
from optical_comm.simulation.config import load_channel_config

PAPER = Path(__file__).resolve().parents[2] / "configs" / "forward" / "paper"
PLANS = sorted(PAPER.glob("*.yaml"))


def test_paper_inventory() -> None:
    assert {"co_lstm", "kno", "fdd_bilstm"} <= {file.stem for file in PLANS}
    plans = [load_config_mapping(file, "forward/paper")[0] for file in PLANS]
    assert len({plan["study"] for plan in plans}) == len(plans)
    assert len({plan["dataset"]["root_seed"] for plan in plans}) == len(plans)


@pytest.mark.parametrize("path", PLANS, ids=[file.stem for file in PLANS])
def test_paper_plan(path: Path) -> None:
    plan, _ = load_config_mapping(path, "forward/paper")
    assert set(plan) == {
        "study",
        "track",
        "channel",
        "dataset",
        "model",
        "training",
        "training_spans",
    }
    assert plan["track"] == "paper" and 1 <= plan["study"] <= 15
    name = f"paper_{path.stem}"
    channel = plan["channel"]
    training = plan["training"]
    assert set(channel) == set(training) == {"base", "overrides"}
    link = load_channel_config(channel["base"]).with_overrides(channel["overrides"], name)
    cfg = replace(load_training_config(training["base"]), **training["overrides"])
    data = ForwardDatasetConfig.from_mapping(plan["dataset"])
    assert data.channel == link.name and data.name == f"fwd_{name}"
    assert set(data.splits) == {"train", "val", "test"}
    assert len({power_dir(p) for p in cfg.powers_dbm}) == len(cfg.powers_dbm)
    for split in data.splits.values():
        assert split.powers_dbm == tuple(cfg.powers_dbm)
        if link.signal.n_channels > 1:
            bins = split.symbols * link.signal.channel_spacing_ghz / link.signal.symbol_rate_gbaud
            assert math.isclose(bins, round(bins), abs_tol=1e-9)

    spans = plan["training_spans"]
    if spans != "all":
        assert spans and all(0 <= i < link.fiber.n_spans for i in spans)
    spec = ModelSpec(**plan["model"])
    assert spec.name == path.stem
    for candidate in spec.candidates():
        MODELS[spec.model][1](**candidate)
    # A step cap alone need not give a uniform reference grid.
    step = link.ssfm.max_step_km
    assert step is not None
    for power in cfg.powers_dbm:
        steps = reference_steps(link, power)
        assert len(steps) == round(link.fiber.span_length_km / step)
        assert steps == pytest.approx(step * 1000)


@pytest.mark.parametrize(
    ("name", "study", "model", "powers_dbm", "scales_mw"),
    [
        ("co_lstm", 9, "co_lstm", [0.0], [1.0]),
        # Nominal normalization levels, not exact conversions from dBm.
        ("kno", 13, "kno", [-3.0, 0.0, 3.0, 6.0], [0.5, 1.0, 2.0, 4.0]),
        (
            "fdd_bilstm",
            3,
            "bilstm",
            [10 * math.log10(p) for p in (0.1, 0.25, 0.5, 1.0, 2.0)],
            [0.5, 1.25, 2.5, 5.0, 10.0],  # Sum over five WDM channels.
        ),
    ],
)
def test_paper_study_contract(
    name: str, study: int, model: str, powers_dbm: list[float], scales_mw: list[float]
) -> None:
    plan, _ = load_config_mapping(PAPER / f"{name}.yaml", "forward/paper")
    spec = ModelSpec(**plan["model"])
    assert (plan["study"], spec.name, spec.model) == (study, name, model)
    training = plan["training"]
    cfg = replace(load_training_config(training["base"]), **training["overrides"])
    assert cfg.powers_dbm == pytest.approx(powers_dbm, abs=1e-12)
    assert list(cfg.scale_powers_mw) == scales_mw
    assert cfg.scale == pytest.approx(math.sqrt(1e-3 * sum(scales_mw) / (2 * len(scales_mw))))
    assert plan["training_spans"] == ([0] if study == 3 else "all")


def test_paper_fdd_fft_counting_constraint() -> None:
    """Keep the current radix-2 limitation visible until the paper evaluation PR."""
    plan, _ = load_config_mapping(PAPER / "fdd_bilstm.yaml", "forward/paper")
    channel = plan["channel"]
    link = load_channel_config(channel["base"]).with_overrides(channel["overrides"])
    assert link.amplifier.ase is False
    assert plan["model"]["config"]["fdd"] is True
    assert link.signal.n_channels == link.fiber.n_spans == 5
    data = ForwardDatasetConfig.from_mapping(plan["dataset"])
    length = data.splits["test"].symbols * link.signal.sps_sim
    assert length == 81920
    with pytest.raises(ValueError, match="power-of-two FFT length"):
        linear_operator_mults(length)
