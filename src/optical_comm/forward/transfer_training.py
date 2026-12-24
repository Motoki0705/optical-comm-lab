"""One network per span, each trained from the previous one (study 4, Song 2022).

The first span has the usual candidates and main training on the launch signals. Every
later span starts from the weights of the span before it. Its training signals are the
amplified outputs of that network, with the ASE of the EDFA between them. No propagated
reference enters a loss. The validation teacher only ranks checkpoints, span by span.
"""

from __future__ import annotations

import time
from dataclasses import asdict, replace
from typing import Any

import torch

from optical_comm.forward.models.base import SpanSurrogate
from optical_comm.forward.models.pino import PINOSpan, ScalarPINOLink
from optical_comm.forward.pino_training import Launches
from optical_comm.forward.train import Examples, _Trainer


class LinkTrainer(_Trainer):
    """``summary["spans"]`` has the updates, the time and the validation of each span."""

    def _spans(self) -> int:
        return int(self.spec.config["n_spans"])

    def _validation(self, span: int) -> Examples:
        """The rows of one span: ``Examples`` orders them by power, frame and span."""
        assert isinstance(self.val, Examples)
        rows = slice(span, None, self._spans())
        return replace(self.val, inputs=self.val.inputs[rows], targets=self.val.targets[rows])

    def score(self, model: SpanSurrogate) -> dict[str, Any]:
        """One-step errors of every span, with the teacher's field at its input."""
        assert isinstance(model, ScalarPINOLink)
        rows = [self._trainer(k).score(span) for k, span in enumerate(model.spans)]
        return {
            "score": sum(r["score"] for r in rows) / len(rows),
            **{f"nmse_span{k + 1}": r["nmse"] for k, r in enumerate(rows)},
        }

    def _trainer(self, span: int, launches: Launches | None = None) -> _Trainer:
        """An independent trainer of one span with its own checkpoints and log."""
        train = self.train if launches is None else launches
        spec = replace(self.spec, name=f"{self.spec.name}_span{span + 1}", model="pino_sp")
        shared = {"n_spans", "launch_symbols"}
        spec = replace(spec, config={k: v for k, v in spec.config.items() if k not in shared})
        summary = dict(span=span + 1, sps=self.summary["sps"], candidates=[], stages=[], updates=0)
        directory = self.directory / f"span{span + 1}"
        return _Trainer(spec, self.cfg, train, self._validation(span), directory, summary)

    def fit(self) -> SpanSurrogate:
        cfg = self.cfg
        records = self.summary["spans"] = []
        launches = self.train
        spans: list[SpanSurrogate] = []
        for k in range(self._spans()):
            assert isinstance(launches, Launches)
            trainer = self._trainer(k, launches)
            records.append(trainer.summary)
            (trainer.directory / "tmp").mkdir(parents=True)
            started = time.perf_counter()
            if not spans:
                spans.append(trainer.fit())
                rate = trainer.summary["selected"]["learning_rate"] * cfg.transfer_lr_ratio
                updates = cfg.transfer_updates(trainer.summary["updates"])
            else:
                model = trainer.new_model(asdict(spans[-1].config))
                model.load_state_dict(spans[-1].state_dict())
                generator = torch.Generator(device=launches.inputs.device).manual_seed(cfg.seed)
                limit = cfg.time_limit_s * cfg.transfer_fraction
                trainer.stage(model, "transfer", rate, updates, generator, started + limit)
                spans.append(trainer.reload())
            trainer.summary["wall_time_s"] = time.perf_counter() - started
            assert isinstance(spans[-1], PINOSpan)
            if k + 1 < self._spans():
                launches = launches.advance(spans[-1], cfg.batch_positions, k)
        return self._assemble(spans, rate)

    def _assemble(self, spans: list[SpanSurrogate], rate: float) -> SpanSurrogate:
        """Store all networks in one checkpoint and check it like any other."""
        parts = self.summary["spans"]
        pad = spans[0].config.pad
        link = self.new_model(dict(self.spec.config, pad=pad))
        assert isinstance(link, ScalarPINOLink)
        for own, span in zip(link.spans, spans, strict=True):
            own.load_state_dict(span.state_dict())
        stops = [part["stages"][-1]["stop_reason"] for part in parts]
        self.summary.update(
            updates=sum(part["updates"] for part in parts),
            stop_reason="time_limit" if "time_limit" in stops else stops[-1],
            possibly_unconverged=any(stop != "early_stopping" for stop in stops),
        )
        self.checkpoint(link, "transfer", rate, self.score(link))
        return self.reload()
