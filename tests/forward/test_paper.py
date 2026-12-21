"""Check the proposed paper settings without constructing a model or a dataset."""

import math
from dataclasses import replace
from pathlib import Path

import pytest

from optical_comm.data.storage import load_config_mapping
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
