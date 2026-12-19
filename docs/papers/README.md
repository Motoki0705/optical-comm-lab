# 対象論文

[source-papers.md](source-papers.md) はユーザー提供の9論文メモの原文（2026-12-19）で、比較案を含みます。報告値は論文の値で、今回の測定値ではありません。

一次資料で確認した条件・構成の出典台帳は [ledger.md](ledger.md)、論文の報告値は [reported_values.csv](reported_values.csv) です（2026-12-19 確認）。原論文から確認できない条件は「仮定」と明記し、実測値と論文報告値は別の列に保存します。

| No. | 論文 | 種別 | 実装するモデル |
| --- | --- | --- | --- |
| 1 | Zhang et al., Nat. Commun. 2019 | 光伝送 | Triplet 特徴の全結合NN（＋比較用の直接窓 MLP） |
| 2 | Freire et al., 2022（Caveats and Pitfalls） | 光伝送 | BiLSTM、MLP |
| 3 | Freire et al., OFC 2022（Domain Adaptation） | 光伝送 | CNN+BiLSTM（＋CNN 単体） |
| 4 | Gautam et al., 2023 | 光伝送 | 標準 Transformer |
| 5 | Behinaein Hamgini et al., 2023/2024 | 光伝送 | 物理マスク・ブロック処理 Transformer |
| 6 | Fang et al., 2026（LTNE） | 光伝送（CO-OFDM） | LTNE |
| 7 | Shi et al., 2026（NLEformer） | 光伝送 | NLEformer（GQA、EfficientFFN） |
| 8 | Choromanski et al., ICLR 2021（Performer） | 汎用 | FAVOR+ Attention の Transformer |
| 9 | Du et al., 2022（Preformer） | 汎用 | 区間単位相関 Attention |
