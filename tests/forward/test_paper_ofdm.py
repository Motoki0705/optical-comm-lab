"""Study 5: an attention-free Transformer on single-polarization CO-OFDM, on tiny CPU links."""

from dataclasses import replace

import pytest
import torch

from optical_comm.forward import train
from optical_comm.forward.models import build_model


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


# ------------------------------------------------------------------ model and training rules
def test_reported_multiplications_fit_exactly_two_projections():
    model = build_model("ofdm_transformer_sp", {}, 4)
    # Window 5 + 1 + 5 of four samples with I and Q: 88 reals in, 8 out.
    assert (model.context().length * model.features, model.features) == (88, 8)
    d, ffn = 256, 1024
    assert model.matrix_products() == 88 * d + 2 * d * d + 2 * d * ffn + d * 8 == 679_936
    link = 200 * 320 * 20  # DAC samples of the paper's count, times the spans of 1600 km
    assert link * model.matrix_products() == pytest.approx(8.701e11, rel=3e-4)
    for projections in (1, 3):
        other = model.matrix_products() + (projections - 2) * d * d
        assert abs(link * other / 8.701e11 - 1) > 0.09
    # The common dual-polarization adaptation keeps its single projection.
    common = build_model("ofdm_transformer", {}, 4)
    assert common.op_count().real_mults == 176 * d + d * d + 2 * d * ffn + d * 16 + 2 * (3 * d + 2)
    assert model.op_count().real_mults == model.matrix_products() + 2 * (3 * d + 2)
    biases = 4 * d + ffn + 8
    assert model.n_params() == model.op_count().params == 679_936 + biases + 2 * 2 * d

    x = torch.randn(3, 11, 8)
    assert model(x).shape == (3, 1, 8)
    target = torch.randn(5, 1, 8)
    assert float(model.loss(1.1 * target, target)) == pytest.approx(0.01, rel=1e-5)
    assert float(model.loss(0 * target, target)) == 1


def test_every_epoch_draws_from_one_training_span(tmp_path, monkeypatch):
    # Two frames of three spans. Every row holds the number of its span.
    marks = torch.arange(6)[:, None, None] % 3 + 1.0
    rows = (marks * torch.ones(6, 64, 8)).contiguous()
    pairs = train.Examples(rows, rows, [4.0], spans=3)
    seen = []
    sample = train.Examples.sample

    def watch(self, *args, **kwargs):
        x, y = sample(self, *args, **kwargs)
        seen.append(sorted(set(x.unique().tolist()) | set(y.unique().tolist())))
        return x, y

    monkeypatch.setattr(train.Examples, "sample", watch)
    spec = train.ModelSpec("small", "ofdm_transformer_sp", {"width": 8, "ffn": 8}, windows=[3])
    cfg = train.ScalarTrainingConfig(
        **{
            **vars(train.load_training_config()),
            "powers_dbm": [4.0],
            "scale_powers_mw": [1.0],
            "batch_positions": 32,  # four updates cover the 2 x 64 positions of one span
            "learning_rates": [1e-4],
            "candidate_updates": 1,
            "max_updates": 40,
            "validation_interval": 40,
        }
    )
    (tmp_path / "tmp").mkdir()
    summary = dict(sps=4, candidates=[], stages=[], updates=0)
    train._Trainer(spec, cfg, pairs, pairs, tmp_path, summary).fit()
    epochs = [seen[1 + i : 5 + i] for i in range(0, 40, 4)]  # after the only candidate update
    assert all(len(e) == 4 and e == [e[0]] * 4 and len(e[0]) == 1 for e in epochs)
    counts = [sum(e[0] == [span] for e in epochs) for span in (1.0, 2.0, 3.0)]
    (stage,) = summary["stages"]
    assert stage["epochs_by_span"] == counts and sum(counts) == 10 and min(counts) > 0

    # Other models still mix all rows in every update.
    seen.clear()
    generator = torch.Generator().manual_seed(0)
    pairs.sample(train.SpanContext(1, 1, 1), 32, generator)
    assert seen == [[1.0, 2.0, 3.0]] and replace(pairs, spans=1).positions == pairs.positions
