# 共通の作業手順

担当・委任・検証・報告・引き継ぎは、Claude と Codex 共通の `lead-session` に従う。作業を引き受ける前に `lead guide` と `lead list` で手順と既存担当を確認する。オーケストレーターはユーザーの依頼範囲で担当間を調整する。

# Research repository rules

## Scope and scientific integrity

This repository studies software equalization of nonlinear (Kerr) impairments in long-haul coherent optical links on one common, fixed simulation testbed. Read `docs/requirements.md`, `docs/architecture/README.md` and `docs/papers/README.md` before changing scientific assumptions. Report measured outcomes, including negative results. Never manufacture, smooth away, or select test results to claim an improvement. Distinguish exploratory runs, numerical verification, validation, and held-out testing.

## Directory and extension policy

Keep this `AGENTS.md` at the repository root; do not proliferate nested copies. Directory READMEs explain local responsibilities and extension points, without duplicating these rules.

| Directory | Responsibility and place for extensions |
| --- | --- |
| `src/optical_comm/` | Reusable simulation (transmitter, fiber, amplifier, receiver, OFDM), DSP, fixed-data, model, baseline, training, evaluation, visualization, experiment-runner and CLI packages. Add a model as `models/<name>/` with its own model, config, registration and tests; shared numerical mechanisms are not duplicated. |
| `configs/` | Named channel, dataset, model, training and evaluation settings, and experiment settings under `configs/experiment/{paper_reproduction,common_comparison,common_extended,ablation}/`. |
| `datasets/` | Generated fixed datasets. HDF5 payloads are ignored; manifests with seeds, content hashes and regeneration commands are tracked. |
| `outputs/` | Named run directories: resolved config, provenance, logs, selected checkpoint, metrics, complexity and compact samples. Bulk traces and `last` checkpoints are ignored. |
| `tests/` | Analytic limits, data isolation, reproducibility, and substantive regression tests. Do not mirror implementation internals. |
| `docs/` | Requirements, architecture contracts, physics, dataset, evaluation, paper sources, and research decisions. Consolidate related investigation notes. Pre-rebuild method documents are kept as historical references. |
| `reports/` | Reader-facing reports and figures; the rebuild report lives in its own subdirectory. Explain axes, units, uncertainty, and the scope of each conclusion. Existing reports are preserved historical results. |
| `artifacts/`, `experiments/` | Historical (pre-rebuild) run directories and study documents, preserved read-only. Their code is at commit 04cdd1d. Do not add new runs here. |
| `notebooks/` | Exploratory notebooks only; never a source of reported numbers. |
| `.work/` | Ignored scratch files, temporary logs, downloaded references, and isolated validation outputs. |

Create a directory or document when it has a stable responsibility and a reader, not merely because a new subtask exists.
