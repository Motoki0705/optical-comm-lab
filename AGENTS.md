# Research repository rules

## Scope and scientific integrity

This repository studies software equalization of nonlinear (Kerr) impairments in long-haul coherent optical links on one common, fixed simulation testbed. Read `docs/requirements.md`, `docs/architecture/README.md` and `docs/papers/README.md` before changing scientific assumptions. Report measured outcomes, including negative results. Never manufacture, smooth away, or select test results to claim an improvement. Distinguish exploratory runs, numerical verification, validation, and held-out testing.

## GitHub workflow

- Track work and material defects in GitHub Issues before implementing them. Sub-agents may create scoped issues; check existing issues to avoid duplicates. Link issues to the controlling PR.
- Scope each Issue to one coherent task, feature, or problem and record its acceptance criteria. Keep parent tracking Issues separate from actionable child Issues.
- Open a separate PR for each coherent feature or change. Keep directly necessary supporting changes together; do not bundle unrelated work into an omnibus PR.
- Link each PR to its scoped Issues, using closing keywords such as `Closes #123` only for Issues it fully resolves. Verify completion against the acceptance criteria and close resolved Issues; keep partial or unresolved work open, including parent tracking Issues with outstanding children.
- Work on a feature branch and use a draft PR while implementation is in progress. Do not push to the default branch or merge without the coordinating agent's explicit task authorization; merge authorization must follow the user's explicit instruction for the task.
- In a shared checkout, only the coordinating agent changes branches, stages, commits, and pushes. Workers edit only their assigned files and must not revert others' changes.
- Keep generated, reproducible research artifacts together. Commit compact result tables, model checkpoints where reasonably sized, report figures, and provenance. Ignore environments, caches, raw bulk traces, and temporary work.

## Agent roles

- Spawn all sub-agents with `fork_turns="none"` and a self-contained brief: purpose, question, directory, ownership, exclusions, inputs, acceptance criteria, issue, and return format.
- Independent read-only investigations use the `scout` role. Suitable uses include literature checks, module/API tracing, numerical-method questions, experimental-design questions, and locating causes of a concrete failure. A scout does not edit files, execute heavy experiments, write GitHub state, or act as an uncounted final validator.
- Implementation, experiment execution, visualization code, and saved report artifacts use `gpt-6.1-sol` with `reasoning_effort="max"`. If that setting cannot be requested, report the limitation rather than silently substituting a model.
- Every worker is sharing the codebase. Honor file ownership, coordinate interface changes, and preserve other workers' edits. Do not spawn further agents unless the coordinating task explicitly permits it.
- Read `$CODEX_HOME/agents/common.md` and the applicable role settings. Research conclusions should return evidence and uncertainty, not full exploration logs.

## Directory and extension policy

Keep this `AGENTS.md` at the repository root; do not proliferate nested copies. Directory READMEs explain local responsibilities and extension points, without duplicating these rules.

| Directory | Responsibility and place for extensions |
| --- | --- |
| `src/optical_comm/` | Reusable simulation (transmitter, fiber, amplifier, receiver, OFDM), DSP, fixed-data, model, baseline, training, evaluation, visualization, experiment-runner and CLI packages. Add a model as `models/<name>/` with its own model, config, registration and tests; shared numerical mechanisms are not duplicated. |
| `configs/` | Named channel, dataset, model, training and evaluation settings, and experiment settings under `configs/experiment/{paper_reproduction,common_comparison,ablation}/`. |
| `datasets/` | Generated fixed datasets. HDF5 payloads are ignored; manifests with seeds, content hashes and regeneration commands are tracked. |
| `outputs/` | Named run directories: resolved config, provenance, logs, selected checkpoint, metrics, complexity and compact samples. Bulk traces and `last` checkpoints are ignored. |
| `tests/` | Analytic limits, data isolation, reproducibility, and substantive regression tests. Do not mirror implementation internals. |
| `docs/` | Requirements, architecture contracts, physics, dataset, evaluation, paper sources, and research decisions. Consolidate related investigation notes. Pre-rebuild method documents are kept as historical references. |
| `reports/` | Reader-facing reports and figures; the rebuild report lives in its own subdirectory. Explain axes, units, uncertainty, and the scope of each conclusion. Existing reports are preserved historical results. |
| `artifacts/`, `experiments/` | Historical (pre-rebuild) run directories and study documents, preserved read-only. Their code is at commit 04cdd1d. Do not add new runs here. |
| `notebooks/` | Exploratory notebooks only; never a source of reported numbers. |
| `.work/` | Ignored scratch files, temporary logs, downloaded references, and isolated validation outputs. |

Create a directory or document when it has a stable responsibility and a reader, not merely because a new subtask exists. Assign scouts to these responsibilities without scattering their intermediate output into the tree.

## Repository maintenance checkpoints

- The coordinating agent must arrange a scoped, read-only `scout` scan at the start of development, after significant structural changes reach a stable checkpoint, and before the PR becomes ready for review or the independent-validator snapshot is frozen. Structural changes include new modules/scripts/directories, moves/removals, and changed entry points or configuration/artifact paths. Reuse a recorded scan when its scope and commit/dirty-file snapshot still cover the work; repeat the affected scope if later structural changes invalidate it.
- Follow [docs/repository-maintenance.md](docs/repository-maintenance.md) for the self-contained scout brief, scope, evidence, deduplication, and scan record. Inspect tracked and nonignored untracked paths; exclude dependencies, caches, ignored scratch work, and bulk traces. Account for other workers' ownership and unfinished work.
- Check placement, unused-source candidates, abandoned one-off source code, duplicate mechanisms, orphan configurations, and missing artifact regeneration/provenance. Missing search hits alone do not prove nonuse: inspect imports, public exports/APIs, CLI entry points, tests, documented commands, CI, configuration paths, dynamic loading, and artifact manifests. Preserve intentionally saved models, metrics, and figure/export formats.
- The scout reports evidence and uncertainty without editing files, running heavy experiments, writing GitHub state, or deleting anything. The coordinating agent or an authorized implementation worker triages findings, reads open and closed issues, and creates or updates issues only for supported findings with concrete impact. Deduplicate by category, normalized repository path, and root cause; retain a visible `hygiene:<category>:<path>` fingerprint and link the controlling PR. A recurrence updates or reopens the matching issue rather than creating a duplicate.
- Record every scan, including no findings and deferred work, as a comment on the controlling PR or maintenance issue with its checkpoint, time, commit, dirty scope, exclusions, evidence, and issue links. Keep run records there rather than creating per-scan documents. Uncertain candidates prompt focused follow-up and do not block progress without evidence of a material defect. These scans are maintenance investigations and do not consume, replace, or bypass the independent-validator evaluation.

## Validation and final review

Run normal verification appropriate to the change before requesting independent evaluation. Use a validator only when the user explicitly authorizes a count for the current task; an unspecified count is zero, and do not carry an earlier task's count into later work. For the initial implementation recorded in `docs/requirements.md`, the user authorized exactly **one** evaluation; its consumption is recorded in `artifacts/verification/independent_review.json`. Attempts consume the count. Do not add or replace it with scout reviews.

Before that attempt, confirm the validator inherits the parent's model, provider, and reasoning effort; the validator role must not override them. Report any unavailable effective-runtime verification. Freeze the commit, hashes of uncommitted/untracked deliverables, configurations, and input artifacts. Pass original requirements and acceptance criteria; put parent test logs in a separate supplement. No evaluated files may change during evaluation, and validator scratch output must be isolated.

Retain the original result and record the parent's evidence-based disposition of each finding. Run ordinary verification after fixes. Changes made after the sole evaluation are not independently re-evaluated. The final report must state the requested/attempted/completed review counts, findings and dispositions, test results, and limitations.
