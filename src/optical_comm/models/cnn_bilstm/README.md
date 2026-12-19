# cnn_bilstm — CNN+biLSTM の窓等化器

## 論文と構成

- **論文 3**: Freire et al., arXiv:2202.12689v1（OFC 2022）。Sec. 3 の CNN+biLSTM（224 フィルタ、カーネル 10、隠れ 226、「25 入力タップ」）。層の順序・活性化・padding は参照論文 [11]（Conv1D valid、stride 1、LeakyReLU(0.2) → biLSTM → flatten → dense 2）。
- 乗算数（[11] の式、1 パス）: `C = n_i·n_f·n_k·(n_s − n_k + 1) + (n_s − n_k + 1)·2n_h·[4n_f + 4n_h + 3 + n_o]`。論文条件（n_s = 51）で 34642440。

```text
窓 [B, L_in, 4] → Conv1d(4 → 224, k = 10, valid) → LeakyReLU(0.2) → biLSTM 226/方向（L_in − 9 時刻）→ flatten → Linear（2 または 4）
```

## 光シンボル復元への適用

- 畳み込みで窓内の局所特徴（224 チャネル）を作り、その系列を biLSTM が読む。全時刻の出力を flatten して中央の DP 時刻を出力する。
- `swap`（論文条件）/ `joint`（共通条件）、`symbol` / `distortion` は `mlp` と同じ。

## 設定ファイル

| ファイル | 窓 | 偏波・出力 | パラメータ | 理論乗算/窓 |
| --- | --- | --- | --- | --- |
| `cnn_bilstm_freire.yaml` | 51 → 42 時刻 | swap・symbol | 864370 | 69284880（1 パス 34642440） |
| `cnn_bilstm.yaml`（共通条件） | 129 → 120 時刻 | joint・distortion | 1043364 | 99086880 |

## 原論文からの変更と仮定

- 「25 入力タップ」は N = 25、M = 51 と読む。フィルタ数は本文の 224（[11] の最良構成 244・n_s = 41 との不一致は未解決、台帳 §3）。
- **再現しないもの**: ランダム化した合成リンクでの事前学習、CNN を固定して LSTM を再学習する実測データへの転移。実測データがないため未検証（[実験手順](../../../../docs/architecture/experiment-protocol.md)）。論文の指標は MI の下限で、共通の評価器は GMI を併記する。
- PyTorch の LSTM はゲートごとにバイアスを2つ持つ（Keras の規約より 1808 多い）。初期化は再帰層が PyTorch 既定、畳み込み・出力層が Xavier 一様・バイアス 0。
- 共通条件 `cnn_bilstm.yaml` の負荷: 4096 窓の1更新に 0.37 s、ピークメモリは 14.6 GiB。1024 窓では 0.076 s、3.7 GiB（RTX 5060 Ti、fp32、GPU 共有時）。
