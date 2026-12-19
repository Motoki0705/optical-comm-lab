"""Shared encoder backbone of the Transformer-family equalizers.

``tokens -> embedding -> [CLS] -> positional encoding -> N encoder layers ->
head``. A family subclasses :class:`EncoderEqualizer` and overrides only
:meth:`build_attention` and/or :meth:`build_ffn`, so each ablation changes
exactly one component; everything else (tokens, embedding, normalization
placement, head, polarization handling, output mode, operation counting) is
common.

Polarization:

- ``joint``: one network maps ``[B, L, 4]`` to ``[B, out, 4]``.
- ``swap``: one network with 2 outputs recovers X from ``(X, Y)`` and Y from
  the XY-swapped input ``(Y, X)`` (papers 1, 2, 3, 5); ``own_pol`` and
  ``float32_bits`` tokens then read only the first (own) polarization. Both
  passes run as one batch, so stateful layers (FAVOR+ redraw counter) see one
  call per training step.

Initialization draws from the global torch RNG (call ``torch.manual_seed`` or
``training.trainer.seed_everything`` before ``build_model`` for a
reproducible init): Xavier-uniform weights, zero biases, unit LayerNorm,
N(0, 0.02^2) for the CLS token and learned positional tables, zero
relative-position biases.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import torch
from torch import Tensor, nn

from optical_comm.models.base import ContextSpec, Equalizer, OpCount
from optical_comm.models.components.attention.base import SelfAttention
from optical_comm.models.components.attention.softmax import SoftmaxAttention
from optical_comm.models.components.config import EncoderConfig
from optical_comm.models.components.embedding import TokenEmbedding, float32_bit_tokens
from optical_comm.models.components.encoder import EncoderLayer
from optical_comm.models.components.feedforward import FeedForward, FeedForwardBlock
from optical_comm.models.components.heads import ClsHead, FlattenHead, PositionHead, WindowHead
from optical_comm.models.components.ops import CONVENTION, OpTally
from optical_comm.models.components.positional_encoding import (
    LearnedPositionalEncoding,
    SinusoidalPositionalEncoding,
)


class EncoderEqualizer[C: EncoderConfig](Equalizer):
    """Encoder-only Transformer equalizer; ``self.config`` is the only config attribute."""

    def __init__(self, config: C) -> None:
        super().__init__()
        self.config: C = config
        self.output_mode = config.output_mode  # per-config output mode (contract allows it)
        self._spec = ContextSpec(config.left, config.out, config.right)
        self.n_outputs = 2 if config.polarization == "swap" else 4
        self.embedding: TokenEmbedding | None
        self.center0: int | None
        if config.tokenizer == "float32_bits":
            self.embedding = None
            n_tokens = 2 * config.length
            self.center0 = None
        else:
            self.embedding = TokenEmbedding(
                config.embedding,
                config.token_features,
                config.d_model,
                kernel=config.embed_kernel,
                padding=config.embed_padding,
                activation=config.embed_activation,
            )
            n_tokens = self.embedding.n_tokens(config.length)
            if n_tokens < 1:
                raise ValueError(f"input length {config.length} leaves no token after embedding")
            self.center0 = None if config.cls_token else config.left - self.embedding.offset
        self.cls: nn.Parameter | None = None
        if config.cls_token:
            self.cls = nn.Parameter(torch.zeros(config.d_model))
            n_tokens += 1
        self.n_tokens = n_tokens
        self.pos_encoding: nn.Module | None
        if config.pos_encoding == "sinusoidal":
            self.pos_encoding = SinusoidalPositionalEncoding(n_tokens, config.d_model)
        elif config.pos_encoding == "learned":
            self.pos_encoding = LearnedPositionalEncoding(n_tokens, config.d_model)
        else:
            self.pos_encoding = None
        self.input_drop = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList(
            EncoderLayer(
                self.build_attention(i),
                self.build_ffn(i),
                config.d_model,
                norm_first=config.norm_first,
                dropout=config.dropout,
            )
            for i in range(config.n_layers)
        )
        self.final_norm = nn.LayerNorm(config.d_model) if config.norm_first else None
        self.head = self._build_head()
        self.reset_parameters()

    # ----------------------------------------------------------- extension
    def build_attention(self, layer: int) -> SelfAttention:
        """Exact softmax attention (with the optional relative-position bias)."""
        cfg = self.config
        return SoftmaxAttention(
            cfg.d_model,
            cfg.n_heads,
            cfg.head_dim,
            dropout=cfg.dropout,
            bias=cfg.attn_bias,
            rel_positions=self.n_tokens if cfg.rel_pos_bias else 0,
        )

    def build_ffn(self, layer: int) -> FeedForwardBlock:
        cfg = self.config
        return FeedForward(cfg.d_model, cfg.d_ff, cfg.ffn_activation, cfg.dropout)

    def require_plain_attention_options(self, kind: str) -> None:
        """Attention variants that cannot add a score bias reject ``rel_pos_bias``."""
        if self.config.rel_pos_bias:
            raise ValueError(f"{kind} attention has no score matrix for a relative-position bias")

    # ------------------------------------------------------------- pieces
    def _build_head(self) -> nn.Module:
        cfg = self.config
        if cfg.head == "cls":
            return ClsHead(cfg.d_model, self.n_outputs)
        if cfg.head == "flatten":
            return FlattenHead(cfg.d_model, self.n_outputs, out=cfg.out, n_tokens=self.n_tokens)
        if self.center0 is None:
            raise ValueError(f"head={cfg.head} needs position tokens")
        if cfg.head == "window":
            return WindowHead(
                cfg.d_model,
                self.n_outputs,
                window=cfg.head_window,
                hidden1=cfg.head_hidden1,
                hidden2=cfg.head_hidden2,
                center0=self.center0,
                out=cfg.out,
                n_tokens=self.n_tokens,
            )
        return PositionHead(
            cfg.d_model, self.n_outputs, center0=self.center0, out=cfg.out, n_tokens=self.n_tokens
        )

    @torch.no_grad()
    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear | nn.Conv1d):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, LearnedPositionalEncoding):
                module.reset_parameters()
        if self.cls is not None:
            nn.init.normal_(self.cls, std=0.02)

    # ------------------------------------------------------------ contract
    def context_spec(self) -> ContextSpec:
        return self._spec

    def tokens(self, x: Tensor) -> Tensor:
        """Encoder input tokens ``[B, N, d_model]`` for windows ``x [B, L_in, 4]``."""
        cfg = self.config
        if self.embedding is None:
            h = float32_bit_tokens(x[..., :2])
        else:
            h = self.embedding(x[..., :2] if cfg.tokenizer == "own_pol" else x)
        if self.cls is not None:
            h = torch.cat([self.cls.to(h.dtype).expand(h.shape[0], 1, -1), h], dim=1)
        if self.pos_encoding is not None:
            h = self.pos_encoding(h)
        return self.input_drop(h)

    def network(self, x: Tensor) -> Tensor:
        """One pass: ``[B, L_in, 4] -> [B, out, n_outputs]`` (own polarization first)."""
        h = self.tokens(x)
        for layer in self.layers:
            h = layer(h)
        if self.final_norm is not None:
            h = self.final_norm(h)
        out: Tensor = self.head(h)
        return out

    def forward_raw(self, x: Tensor) -> Tensor:
        if self.config.polarization == "joint":
            return self.network(x)
        swapped = torch.cat([x[..., 2:], x[..., :2]], dim=-1)
        y = self.network(torch.cat([x, swapped], dim=0))
        y_x, y_y = y.chunk(2, dim=0)
        return torch.cat([y_x, y_y], dim=-1)

    # ---------------------------------------------------------- counting
    def tally(self) -> OpTally:
        """Operations of one network pass on one window."""
        cfg = self.config
        tally = OpTally()
        if self.embedding is not None:
            self.embedding.count(tally, cfg.length)
        if self.pos_encoding is not None:
            tally.elementwise("positional_encoding", self.n_tokens * cfg.d_model)
        for layer in self.layers:
            assert isinstance(layer, EncoderLayer)
            layer.count(tally, self.n_tokens)
        if self.final_norm is not None:
            n, d = self.n_tokens, cfg.d_model
            needed = 1 if cfg.head == "cls" else n  # the CLS head reads one token
            tally.add("layer_norm", 3 * needed * d, executed=3 * n * d, flops=8 * n * d)
        head: Any = self.head
        head.count(tally)
        return tally

    def attention_kind(self) -> str:
        layer = self.layers[0]
        assert isinstance(layer, EncoderLayer)
        return layer.attention.kind

    def ffn_kind(self) -> str:
        layer = self.layers[0]
        assert isinstance(layer, EncoderLayer)
        return layer.ffn.kind

    def op_count_notes(self) -> list[str]:
        """Model-specific remarks appended to ``OpCount.notes``."""
        return []

    def op_count(self) -> OpCount:
        passes = 2 if self.config.polarization == "swap" else 1
        tally = self.tally().scaled(passes)
        notes = [CONVENTION, f"{passes} network pass(es) per window ({self.config.polarization})"]
        if self.config.tokenizer == "float32_bits":
            notes.append(
                f"float32 bit expansion: {self.n_tokens} scalars x 32 bits by shift/and "
                "per pass, 0 multiplications"
            )
        if self.config.head == "cls":
            notes.append("final LayerNorm: theoretical on the CLS token only, executed on all")
        notes.extend(self.op_count_notes())
        notes.append(tally.summary())
        return OpCount(
            real_mults_theoretical=float(tally.theoretical),
            real_mults_executed=float(tally.executed),
            flops=float(tally.flops),
            params=self.num_parameters(),
            out=self._spec.out,
            notes="; ".join(notes),
        )

    @torch.no_grad()
    def describe(self) -> dict[str, Any]:
        info = super().describe()
        info.update(
            registry_name=getattr(type(self), "registry_name", None),
            config=dataclasses.asdict(self.config),
            attention=self.attention_kind(),
            ffn=self.ffn_kind(),
            n_tokens=self.n_tokens,
            output_token_start=self.center0,
            polarization=self.config.polarization,
            op_count=self.op_count().to_dict(),
        )
        return info
