"""Registry of learned span surrogates (``build_model(name, config, sps)``).

Add a model as ``forward/models/<file>.py`` with a frozen config dataclass and a
:class:`SpanSurrogate` subclass, then register it in ``MODELS``.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Any

from optical_comm.forward.models.base import SpanSurrogate
from optical_comm.forward.models.bilstm import (
    BiLSTMConfig,
    BiLSTMSpan,
    CodedSeq2SeqConfig,
    CodedSeq2SeqSpan,
    ParamSeq2SeqSpan,
    Seq2SeqConfig,
    Seq2SeqSpan,
    StagedSeq2SeqConfig,
    StagedSeq2SeqSpan,
)
from optical_comm.forward.models.co_lstm import CoLSTMConfig, CoLSTMSpan
from optical_comm.forward.models.deeponet import DeepONetConfig, DeepONetSpan
from optical_comm.forward.models.operators import (
    FNOConfig,
    FNOSpan,
    KNOConfig,
    KNOSpan,
    ScalarFNOSpan,
)
from optical_comm.forward.models.overall import (
    CGAN,
    CGANConfig,
    DirectBiLSTM,
    DirectConfig,
    ScalarCGAN,
    ScalarCGANConfig,
    ScalarDirectBiLSTM,
)
from optical_comm.forward.models.pino import (
    LinkPINOConfig,
    PINOConfig,
    PINOSpan,
    ScalarPINOLink,
    ScalarPINOSpan,
)
from optical_comm.forward.models.seno import SampleSENOConfig, SampleSENOSpan, SENOConfig, SENOSpan
from optical_comm.forward.models.ssfm import (
    LearnedSSFMConfig,
    LearnedSSFMSpan,
    LinkSSFMConfig,
    LinkSSFMSpan,
    SSFMFNOConfig,
    SSFMFNOSpan,
)
from optical_comm.forward.models.transformer import (
    OFDMTransformerConfig,
    OFDMTransformerSpan,
    ScalarOFDMTransformerSpan,
    TransformerConfig,
    TransformerSpan,
)

MODELS: dict[str, tuple[type[SpanSurrogate], type]] = {
    "bilstm": (BiLSTMSpan, BiLSTMConfig),
    "direct_bilstm": (DirectBiLSTM, DirectConfig),
    "direct_bilstm_sp": (ScalarDirectBiLSTM, DirectConfig),
    "cgan": (CGAN, CGANConfig),
    "cgan_sp": (ScalarCGAN, ScalarCGANConfig),
    "ofdm_transformer": (OFDMTransformerSpan, OFDMTransformerConfig),
    "ofdm_transformer_sp": (ScalarOFDMTransformerSpan, OFDMTransformerConfig),
    "param_seq2seq": (ParamSeq2SeqSpan, Seq2SeqConfig),
    "coded_seq2seq": (CodedSeq2SeqSpan, CodedSeq2SeqConfig),
    "seno": (SENOSpan, SENOConfig),
    "seno_samples": (SampleSENOSpan, SampleSENOConfig),
    "seq2seq": (Seq2SeqSpan, Seq2SeqConfig),
    "staged_seq2seq": (StagedSeq2SeqSpan, StagedSeq2SeqConfig),
    "transformer": (TransformerSpan, TransformerConfig),
    "learned_ssfm": (LearnedSSFMSpan, LearnedSSFMConfig),
    "learned_ssfm_link": (LinkSSFMSpan, LinkSSFMConfig),
    "ssfm_fno": (SSFMFNOSpan, SSFMFNOConfig),
    "kno": (KNOSpan, KNOConfig),
    "fno": (FNOSpan, FNOConfig),
    "fno_sp": (ScalarFNOSpan, FNOConfig),
    "deeponet": (DeepONetSpan, DeepONetConfig),
    "pino": (PINOSpan, PINOConfig),
    "pino_sp": (ScalarPINOSpan, PINOConfig),
    "pino_link": (ScalarPINOLink, LinkPINOConfig),
    "co_lstm": (CoLSTMSpan, CoLSTMConfig),
}


def build_model(name: str, config: Mapping[str, Any] | Any, sps: int) -> SpanSurrogate:
    if name not in MODELS:
        raise ValueError(f"unknown surrogate {name!r}; known: {sorted(MODELS)}")
    cls, cfg_cls = MODELS[name]
    if not dataclasses.is_dataclass(config):
        known = {f.name for f in dataclasses.fields(cfg_cls)}
        unknown = set(config) - known
        if unknown:
            raise ValueError(f"unknown {name} config keys: {sorted(unknown)}")
        config = cfg_cls(**dict(config))
    return cls(config, sps)
