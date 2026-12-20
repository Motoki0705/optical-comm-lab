# 研究仕様と方法

このディレクトリは、研究要件、共通契約、物理・データ・評価の方法、出典、研究上の判断を説明します。関連する調査の結論は該当文書に統合し、作業担当ごとの中間メモを並べません。共通の作業規則はリポジトリ直下の `AGENTS.md` にあり、ここに複製しません。

## 再構築（2026-12-19〜）の文書

| 文書 | 担当する内容 |
| --- | --- |
| [requirements.md](requirements.md) | ユーザーの依頼の原文と確認済みの判断 |
| [architecture/](architecture/README.md) | 伝送 → データ → モデル → 学習 → 評価の共通契約と所有範囲。[採用した構成の原文](architecture/adopted-plan.md) |
| [papers/](papers/README.md) | 9論文の原文メモ、条件・構成の出典台帳、報告値 |
| [physics/](physics/README.md) | 伝送路モデル、数値検証、共通条件の決定根拠 |
| [dataset/](dataset/README.md) | 固定データの形式、seed、分割、manifest |
| [evaluation/](evaluation/README.md) | 指標の定義、Q 換算、不確かさ、計算量と速度の計測規約 |
| [repository-maintenance.md](repository-maintenance.md) | 開発の節目の保守点検の手順と依頼文 |

## 再構築前の研究の文書（過去の参考）

次の文書は旧実装（再構築前の main 04cdd1d、ローカルタグ `legacy/pre-nlc-rebuild-20261219`）を説明します。保存済みの報告書・映像からリンクされているため、元の位置のまま変更せずに残します。文中のコード・設定・コマンドは現在のブランチにはありません。旧一時領域の削除日と旧ブランチの一覧は [成果物の注記](../artifacts/README.md) を参照してください。

- ESN 研究: [channel-methods.md](channel-methods.md)、[numerical-qualification.md](numerical-qualification.md)、[experiment-plan.md](experiment-plan.md)・[learning-methods.md](learning-methods.md)（正本は [experiments/esn_longhaul/docs/](../experiments/README.md)）
- Kerr 映像: [kerr-physics.md](kerr-physics.md)、[kerr-rendering.md](kerr-rendering.md)、[spatial-kerr.md](spatial-kerr.md)、[spatial-kerr-rendering.md](spatial-kerr-rendering.md)
