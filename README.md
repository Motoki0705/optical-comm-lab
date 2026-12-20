# optical-comm-lab

長距離コヒーレント光伝送の非線形（Kerr）歪みを、ソフトウェアの等化器で補償する研究リポジトリです。一つの共通伝送路シミュレーションで固定データを作り、9本の論文のモデルと比較手法を**同じ受信信号・同じ正解・同じ評価位置**で学習し、検証データで選んだ重みを固定して独立なテストデータで評価します。改善が得られない結果もそのまま報告します。

- 対象論文と比較案: [docs/papers/](docs/papers/README.md)
- 共通契約（伝送 → データ → モデル → 学習 → 評価）と所有範囲: [docs/architecture/](docs/architecture/README.md)
- 依頼と採用した構成の原文: [docs/requirements.md](docs/requirements.md)、[docs/architecture/adopted-plan.md](docs/architecture/adopted-plan.md)

> 再構築は進行中です（Issue [#65](https://github.com/Motoki0705/optical-comm-lab/issues/65)）。結果と報告書は完成した時点でここに追記します。

## 環境

Python 3.12 と [uv](https://docs.astral.sh/uv/) を使います。メインのチェックアウトに共有環境 `.venv-nlc` を用意します。RTX 50 系 GPU では CUDA 12.8 版の PyTorch が必要で、`pyproject.toml` の uv 設定がそれを選びます。

```bash
UV_PROJECT_ENVIRONMENT=.venv-nlc uv sync --python 3.12 --locked --group dev
```

開発とテストは [AGENTS.md の手順](AGENTS.md#worktrees-runs-and-outputs) に従い、専用の worktree から共有環境を使います。

## ディレクトリ

| パス | 役割 |
| --- | --- |
| `src/optical_comm/` | 伝送シミュレーション、DSP、固定データ、モデル、学習、評価、可視化、実験実行、CLI |
| `configs/` | 伝送路・データ・モデル・学習・評価の設定と、3系統の実験設定 |
| `datasets/` | 生成済みデータ（HDF5 は Git 管理外）と manifest |
| `outputs/` | 実行ごとの設定・ログ・checkpoint・評価値・図 |
| `reports/nlc-rebuild-20261219/` | 今回の研究レポート、比較表、グラフ |
| `docs/` | 要件、アーキテクチャ、物理、データ、評価、論文 |
| `tests/` | 解析極限、データ分離、再現性、回帰テスト |

## 再構築前の研究（過去の参考）

2026-12-19 の再構築で、旧実装（ESN 研究、Transformer-NLC 主2条件再現、Kerr 映像の生成コード）は現在のブランチの追跡対象から外しました。旧コード・設定・コマンドは再構築前の main **04cdd1d62232174341563f82bff9c16596e696f4**（ローカルタグ `legacy/pre-nlc-rebuild-20261219`）にあります。保存済みの結果・報告書・映像は削除せず、旧結果として区別して残します。数値を新しい結果と混ぜないでください。

- ESN 研究の [日本語レポート](reports/final_report.md)・[HTML](reports/final_report.html)、成果物 [artifacts/](artifacts/README.md)。厳密な監査・再生成は 8a14756 の隔離 worktree で行います（[手順](experiments/esn_longhaul/README.md)）。
- Transformer-NLC 主2条件の [レポート](reports/transformer-nlc/principal-20261025/report.md)、[結果索引と再生成手順](experiments/transformer_nlc/README.md)、学習退化の診断 Issue [#64](https://github.com/Motoki0705/optical-comm-lab/issues/64)。
- Kerr 効果の [物理シミュレーション映像](reports/animations/kerr_physics/index.html)、[空間 Kerr の解説](reports/animations/spatial_kerr/index.html)。
- 旧研究の文書は [experiments/](experiments/README.md) と `docs/` の旧方法文書（[docs/README.md](docs/README.md) に一覧）。

旧版の参照用には、メインのチェックアウトから `git worktree add --detach .worktrees/legacy-04cdd1d 04cdd1d` で隔離した worktree を作ります。保存済み成果物を上書きせず、参照後は `git worktree remove .worktrees/legacy-04cdd1d` で片付けてください。

## 開発

作業は [AGENTS.md](AGENTS.md) に従い、Issue を先に作り、feature branch と draft PR で管理します。開発の節目には [保守点検](docs/repository-maintenance.md) を行います。
