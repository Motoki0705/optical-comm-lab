"""Everything that shapes the output on whole frames must be reachable by the training loss.

Training sees windows or crops, evaluation sees whole frames. An element whose gradient is
always zero in training keeps its random start value. That is harmless only if the evaluation
does not use it either. All models of the common and paper plans are checked in tiny sizes.
"""

import pytest
import torch

from optical_comm.forward import train
from optical_comm.forward.models import MODELS, build_model
from optical_comm.forward.models.base import SpanSurrogate, steps_to_field
from optical_comm.forward.models.bilstm import Seq2SeqSpan
from optical_comm.forward.models.overall import CGAN
from optical_comm.forward.models.pino import PINOSpan
from optical_comm.forward.surrogate import predict_steps
from optical_comm.forward.terminal_training import TerminalFrames

SPS, SYMBOLS = 4, 96
CROP = dict(block=8, pad=4)
OPERATOR = dict(CROP, layers=2, width=3)
LSTM = dict(hidden=4, layers=2)
SEQ = dict(LSTM, pad=4, block=16)
STAGED = dict(SEQ, initial_pad=2, transfer_block=8, transfer_pad=3)
ENCODER = dict(width=8, ffn=8, heads=2)
SENO = dict(ENCODER, block=8, head_width=6, steps=2)
PINO = dict(pad=2, width=6, layers=2, basis=5, points=16)

TINY = {
    "bilstm": LSTM,
    "direct_bilstm": dict(LSTM, half_window=3),
    "direct_bilstm_sp": dict(LSTM, half_window=3),
    "cgan": dict(half_window=2, latent=2, width=6),
    "cgan_sp": dict(half_window=2, latent=2, widths=(6, 5, 4), discriminator_widths=(6, 5, 4)),
    "ofdm_transformer": dict(width=8, ffn=8),
    "ofdm_transformer_sp": dict(width=8, ffn=8),
    "param_seq2seq": SEQ,
    "coded_seq2seq": STAGED,
    "seno": SENO,
    "seno_samples": SENO,
    "seq2seq": SEQ,
    "staged_seq2seq": STAGED,
    "transformer": ENCODER,
    "learned_ssfm": dict(CROP, steps=2, taps=5),
    "learned_ssfm_link": dict(block=SYMBOLS, pad=0, taps=5, n_spans=2),
    "ssfm_fno": OPERATOR,
    "kno": OPERATOR,
    "fno": OPERATOR,
    "fno_sp": OPERATOR,
    "deeponet": dict(half_window=2, trunk_width=8),
    "pino": PINO,
    "pino_sp": PINO,
    "pino_link": dict(PINO, n_spans=2),
    "co_lstm": dict(LSTM, block=8),
}
# Batch normalization subtracts the mean of its batch, and with it the bias before it. The
# running mean that replaces it in evaluation contains the same bias.
CANCELLED = dict.fromkeys(("cgan", "cgan_sp"), {f"generator.{i}.bias" for i in (0, 3, 6)})


def _frames(model: SpanSurrogate, rows: int, generator: torch.Generator) -> torch.Tensor:
    return torch.randn(rows, SYMBOLS, model.features, dtype=torch.float64, generator=generator)


def _training_losses(model: SpanSurrogate, generator: torch.Generator):
    """The losses of the trainer on its own windows, crops or, for a whole link, frames."""
    x, y = _frames(model, 4, generator), _frames(model, 4, generator)
    power = torch.tensor([0.5, 1.0, 2.0, 4.0], dtype=torch.float64)
    if model.name == "learned_ssfm_link":
        u, v = (steps_to_field(a, SPS) for a in (x, y))
        yield TerminalFrames(u, 0.1 * u.flip(0)[:, None], v, [0], SPS).loss(
            model, 4 * SYMBOLS, generator
        )
        return
    for network in getattr(model, "spans", [model]):
        for transfer in (False, True) if isinstance(model, Seq2SeqSpan) else (False,):
            if isinstance(model, Seq2SeqSpan):
                model.start_stage(transfer, 4)
            ctx = network.context()
            code = power if model.requires_power else None
            windows, target = train.Examples(x, y, [0]).sample(
                ctx, 48 * ctx.out, generator, power_mw=code
            )
            if isinstance(network, PINOSpan):
                yield sum(network.losses(windows, generator))
            elif isinstance(network, CGAN):
                critic = network.discriminator().double()
                adam = torch.optim.Adam(critic.parameters())
                yield train._adversarial_loss(network, windows, target, critic, adam, 1.0)[0]
            elif network.kind == "link":
                yield network.loss(network(windows), target)
            else:
                yield network.loss(train._training_output(network, windows, ctx), target)


def _whole_frame(model: SpanSurrogate, x: torch.Tensor) -> torch.Tensor:
    torch.manual_seed(2)  # the latent draws of a CGAN
    if model.name == "learned_ssfm_link":
        rule = model.span_rules(SYMBOLS, 2)
        return torch.view_as_real(rule(1)(rule(0)(steps_to_field(x, SPS))))
    if model.name == "pino_link":
        return torch.stack([predict_steps(span, x, 32) for span in model.spans])
    power = torch.tensor([0.7, 3.0], dtype=torch.float64) if model.requires_power else None
    return predict_steps(model, x, 32, power_mw=power)


def untrained_elements(name: str) -> dict[str, int]:
    """Number of elements per parameter that never get a training gradient, for parameters where
    a small change of these elements alone changes the output on a whole frame."""
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(1)
    model = build_model(name, TINY[name], SPS).double()
    with torch.no_grad():  # leave special starting points such as a zero output layer
        for parameter in model.parameters():
            parameter.add_(0.1 * torch.randn_like(parameter))
    total = {key: torch.zeros_like(p) for key, p in model.named_parameters()}
    model.train()
    for _ in range(4):
        for loss in _training_losses(model, generator):
            model.zero_grad()
            loss.backward()
            for key, parameter in model.named_parameters():
                if parameter.grad is not None:
                    total[key] += parameter.grad.abs()
    rounding = 1e-12 * max(float(g.max()) for g in total.values())

    model.eval()
    found = {}
    with torch.no_grad():
        x = _frames(model, 2, generator)
        reference = _whole_frame(model, x)
        for key, parameter in model.named_parameters():
            untrained = total[key] <= rounding
            saved = parameter.clone()
            parameter.add_(1e-3 * untrained * torch.randn_like(parameter))
            change = (_whole_frame(model, x) - reference).abs().max()
            parameter.copy_(saved)
            if change > 1e-12 * reference.abs().max():
                found[key] = int(untrained.sum())
    return found


@pytest.mark.parametrize("name", MODELS)
def test_no_untrained_element_shapes_the_output_on_a_whole_frame(name):
    cancelled = CANCELLED.get(name, set())
    assert untrained_elements(name).keys() == cancelled
