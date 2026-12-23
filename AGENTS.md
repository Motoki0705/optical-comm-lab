# 共通の作業手順

- 作業は自分で行う。サブエージェントは、独立した作業を並行できるときか、大量の読み取りを任せたいときだけ使う。
- コードの変更は専用の worktree で行い、関係するテストを通してから PR を出す。
- レビューは、データの削除、本番環境、公表する数値の計算に関わる変更だけ、マージ前に、実装に関わっていないサブエージェントが差分を1回読む。指摘は直すか、直さない理由を PR に書く。再レビューは人間が指示したときだけ行う。
- PR の HEAD で CI（`tests`）が成功し、衝突も未対応の指摘もなければ `gh pr merge <PR> --merge --match-head-commit <SHA>` で取り込む。

# Research repository rules

## Scope and scientific integrity

This repository studies software equalization of nonlinear (Kerr) impairments in long-haul coherent optical links on one common, fixed simulation testbed. Read `docs/requirements.md`, `docs/architecture/README.md` and `docs/papers/README.md` before changing scientific assumptions. Report measured outcomes, including negative results. Never manufacture, smooth away, or select test results to claim an improvement. Distinguish exploratory runs, numerical verification, validation, and held-out testing.

## Worktrees, runs and outputs

Keep `/home/kamimura/projects/optical-comm-lab` on `main`. Never switch branches, develop features or commit feature work there. Update `main` only by merging verified branches.

Develop only in `<main checkout>/.worktrees/<name>/`. From the main checkout, create a dedicated branch and worktree with `git worktree add -b <branch> .worktrees/<name> main`. After merging the branch, run `git worktree remove .worktrees/<name>` from the main checkout.

Run experiments that produce results from the main checkout on `main`. Keep all results, run logs and queue records under its `outputs/` on D: with an [hourly mirror to E:](.agents/ops/storage_mirror/README.md). Store standalone logs and queue records directly in `outputs/logs/` (e.g. `<job>.log` and `<job>.json`). The mirror expects a run status in per-job subdirectories. Use the system temporary directory for scratch files and delete them after use. Do not recreate the old scratch directory in the repository.

For tests and smoke runs, start at the worktree root. Use the main environment with this worktree's source and share the main checkout's `outputs/.gpu.lock` and fixed `datasets/`. Run the following in a worktree-only shell and check that the printed path is under `$PWD/src/`.

```bash
main=/home/kamimura/projects/optical-comm-lab
python="$main/.venv-nlc/bin/python"
export PYTHONPATH="$PWD/src"
export NLC_OUTPUTS_ROOT="$main/outputs" NLC_DATASET_ROOT="$main/datasets"
"$python" -c 'import optical_comm; print(optical_comm.__file__)'
CUDA_VISIBLE_DEVICES="" "$python" -m pytest -m "not gpu"
```

The pytest filter `-m "not gpu"` skips CUDA tests. Use `-m "not slow"` for the quick suite.

Use unique smoke run names. For tools with independent output paths, pass an explicit destination such as `--out "$NLC_OUTPUTS_ROOT/qualification/<job>"`.

## Directory and extension policy

Keep this `AGENTS.md` at the repository root; do not proliferate nested copies. Directory READMEs explain local responsibilities and extension points, without duplicating these rules.

| Directory | Responsibility and place for extensions |
| --- | --- |
| `src/optical_comm/` | Reusable simulation (transmitter, fiber, amplifier, receiver, OFDM), DSP, fixed-data, model, baseline, training, evaluation, visualization, experiment-runner and CLI packages. Add a model as `models/<name>/` with its own model, config, registration and tests; shared numerical mechanisms are not duplicated. |
| `configs/` | Named channel, dataset, model, training and evaluation settings, and experiment settings under `configs/experiment/{paper_reproduction,common_comparison,common_extended,ablation}/`. |
| `datasets/` | 固定データは D: に生成し、E: にミラーする。seed・ハッシュ・再生成コマンドを含む manifest は Git で追跡し、HDF5・NPZ・ロックは除外する。 |
| `outputs/` | 実行ごとの設定・由来・ログ・重み・評価値・計算量・標本と進捗表は全て Git 管理外。D: に保持し、[毎時のミラー](.agents/ops/storage_mirror/README.md)で E: に複製する。ジョブのログとキューの記録は `outputs/logs/` に置く。 |
| `tests/` | Analytic limits, data isolation, reproducibility, and substantive regression tests. Do not mirror implementation internals. |
| `docs/` | Requirements, architecture contracts, physics, dataset, evaluation, paper sources, and research decisions. Consolidate related investigation notes. Pre-rebuild method documents are kept as historical references. |
| `reports/` | Reader-facing reports and figures; the rebuild report lives in its own subdirectory. Explain axes, units, uncertainty, and the scope of each conclusion. Existing reports are preserved historical results. |
| `artifacts/`, `experiments/` | Historical (pre-rebuild) run directories and study documents, preserved read-only. Their code is at commit 04cdd1d. Do not add new runs here. |
| `notebooks/` | Exploratory notebooks only; never a source of reported numbers. |
| `.worktrees/` | Development worktrees, one per branch, under the main checkout. |

Create a directory or document when it has a stable responsibility and a reader, not merely because a new subtask exists.
