# 旧研究の文書（コードなし・過去の参考）

このディレクトリには、2026-12-19 の再構築より前の研究（ESN 長距離補償、Transformer-NLC 主2条件再現）の**方法・仕様・結果索引の文書だけ**を元の位置のまま残しています。保存済みの報告書や成果物の README がこれらの文書へ直接リンクしているため、移動していません。

- 文書が参照するコード・設定・コマンドは、再構築前の main **04cdd1d62232174341563f82bff9c16596e696f4**（ローカルタグ `legacy/pre-nlc-rebuild-20261219`）にあります。現在のブランチにはありません。
- ESN の厳密な監査は 8a14756 を使います（[esn_longhaul/README.md](esn_longhaul/README.md)）。
- 旧版を取り出すときは、成果物を上書きしないよう `.work/` に別の作業ツリーを作ります: `git worktree add --detach .work/legacy-04cdd1d 04cdd1d`。
- 旧結果の数値は新しい共通伝送路の結果と混ぜません。新しい実装は `src/optical_comm/`、新しい実験設定は `configs/experiment/`、新しい結果は `outputs/` と `reports/nlc-rebuild-20261219/` です。

| 文書 | 内容 |
| --- | --- |
| [esn_longhaul/README.md](esn_longhaul/README.md) | ESN 研究の実行・監査手順（旧コード前提） |
| [esn_longhaul/docs/experiment-plan.md](esn_longhaul/docs/experiment-plan.md) | ESN 研究の実験計画と受入条件 |
| [esn_longhaul/docs/learning-methods.md](esn_longhaul/docs/learning-methods.md) | ESN 研究の学習・評価方法 |
| [esn_longhaul/configs/README.md](esn_longhaul/configs/README.md) | 旧設定の説明（設定ファイル自体は旧版にのみ存在） |
| [transformer_nlc/README.md](transformer_nlc/README.md) | Transformer-NLC 主2条件の保存結果・生成元 SHA・再生成手順の索引 |
| [transformer_nlc/docs/reproduction-spec.md](transformer_nlc/docs/reproduction-spec.md) | Hamgini et al. 再現の仕様台帳 |
| [transformer_nlc/docs/data-pipeline.md](transformer_nlc/docs/data-pipeline.md) | 旧データ生成の説明 |
