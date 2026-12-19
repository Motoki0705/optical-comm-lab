# cnn — CNN 単体の窓等化器（CNN+biLSTM の比較対象）

## 論文と構成

- **論文 3**: Freire et al., "Domain Adaptation: the Key Enabler of Neural Network Equalizers in Coherent Optical Systems", arXiv:2202.12689v1（OFC 2022）。Sec. 3 の CNN 部分（224 フィルタ、カーネル 10）と、構成の参照論文 [11] の Conv1D（valid、stride 1、LeakyReLU(0.2)）。
- **CNN 単体は今回の比較モデル**: 論文が評価するのは CNN+biLSTM（`cnn_bilstm`）だけ。CNN 単体は [source-papers.md](../../../../docs/papers/source-papers.md) §3 の比較案で、`cnn_bilstm` から biLSTM を除いたもの。

```text
窓 [B, L_in, 4] → Conv1d(4 → 224, kernel 10, valid, stride 1) → LeakyReLU(0.2) → flatten（(L_in − 9)·224）→ Linear（2 または 4）
```

乗算数（1 パス）: `n_i·n_f·n_k·(n_s − n_k + 1) + (n_s − n_k + 1)·n_f·n_o`。論文条件（n_s = 51）では 395136。LeakyReLU は活性化関数として乗算に数えない。

## 光シンボル復元への適用

- 畳み込みは窓内の時刻方向に行い、入力チャネルは両偏波の 4 実数。valid なので出力位置は `L_in − kernel + 1` 個。全位置の特徴を flatten して中央の DP 時刻を出力する。
- `swap`（論文条件）/ `joint`（共通条件）、`symbol` / `distortion` は `mlp` と同じ（[../mlp/README.md](../mlp/README.md)）。

## 設定ファイル

| ファイル | 窓 | 偏波・出力 | パラメータ | 理論乗算/窓 |
| --- | --- | --- | --- | --- |
| `cnn_freire.yaml` | 51 → 42 位置 | swap・symbol | 28002 | 790272（1 パス 395136） |
| `cnn.yaml`（共通条件） | 129 → 120 位置 | joint・distortion | 116708 | 1182720 |

## 原論文からの変更と仮定

- 「25 入力タップ」は N = 25、M = 51 と読む（同じ著者の論文 2 の規約）。M = 25 の読み方は使わない。
- フィルタ数は本文の 224。参照論文 [11] の最良構成は 244 フィルタ・n_s = 41 で、不一致は未解決（台帳 §3）。
- 初期化は記載なし: Xavier 一様、バイアス 0。学習は [実験手順](../../../../docs/architecture/experiment-protocol.md) に従う。

`ConvStem`（畳み込みと演算数）は `cnn_bilstm` と共有する。
