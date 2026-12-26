"""The width check of study 8 (#78) uses the conditions of the plan and stays out of its report."""

from dataclasses import replace

import pytest

from optical_comm.data.storage import read_manifest, repo_root
from optical_comm.forward import paper, paper_summary, train
from optical_comm.simulation.config import load_channel_config

DIAGNOSIS = repo_root() / "configs/forward/diagnosis"
PLAN = paper.load_plan("fdd_transformer")


def test_width_check_differs_from_the_plan_only_where_it_says():
    channel = load_channel_config(PLAN.dataset.channel)
    manifest = read_manifest(repo_root() / "datasets" / PLAN.dataset_id)
    assert channel == PLAN.channel
    assert channel.config_hash() == manifest["channel_hash"]
    training = train.load_training_config(DIAGNOSIS / "study8_width_training.yaml")
    assert training == replace(PLAN.training, learning_rates=[3.0e-3], max_updates=2000)
    assert 3.0e-3 in PLAN.training.learning_rates and training.candidate_updates == 2000
    control, wide = (
        train.load_model_spec(DIAGNOSIS / f"study8_width{width}.yaml") for width in (80, 160)
    )
    assert control.candidates() == PLAN.model.candidates()
    assert [dict(c, width=80, ffn=320) for c in wide.candidates()] == control.candidates()
    assert {(c["width"], c["ffn"]) for c in wide.candidates()} == {(160, 640)}


def test_the_diagnosis_is_no_plan_of_the_report():
    listed = {name for study in paper_summary.STUDIES.values() for name in study.plans}
    assert not listed & {"width80", "width160"}
    for path in DIAGNOSIS.glob("*.yaml"):
        assert not (repo_root() / "configs/forward/paper" / path.name).exists()
        with pytest.raises((KeyError, TypeError, ValueError)):
            paper.load_plan(path)
