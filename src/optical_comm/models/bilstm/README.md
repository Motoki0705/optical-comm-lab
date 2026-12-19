# bilstm — 再帰型（biLSTM / GRU）の窓等化器

## 論文と構成

- **論文 2**: Freire et al., arXiv:2109.14942v3。Fig. 2 の biLSTM（N_h = 226 → flatten → dense 2、many-to-one）、Eq. 10 の `C_biLSTM = 2·n_s·n_h·(4n_i + 4n_h + 3 + n_o)`（n_s = 51 で 21323100）。
- **論文 7 の比較手法**: Shi et al., Opt. Express 34(19) 35272 (2026)。Table 2 の BiLSTM（100/方向）と GRU（100）。Table 3 のパラメータ数は BiLSTM 84402、GRU 32002、FLOPs/復元シンボルは約 3.846M、約 1.445M。

```text
窓 [B, L_in, 4] → LSTM または GRU 1 層（双方向/単方向、hidden h）→ head → Linear（2 または 4）
head: flatten = 全時刻の出力を連結（Fig. 2）
      centre  = 復元位置（index left）の出力
      last    = 順方向の最終状態 + 逆方向の最終状態（index 0）＝ Keras の many-to-one
```

時刻・方向あたりの乗算: LSTM は `4h(i + h)`（ゲート）+ `3h`（f⊙c、i⊙g、o⊙tanh c。Eq. 10 の「+3」）。GRU は `3h(i + h)` + `3h`（r⊙(W h + b)、(1 − z)⊙n、z⊙h）。

## パラメータ数の比較（PyTorch と Keras の規約）

PyTorch の LSTM はゲートごとに 2 つのバイアス（`b_ih`、`b_hh`）を持つ。数学的には1つで足りる。Keras の LSTM は1つ、GRU（`reset_after=True`）は2つ持つ。

| 設定 | PyTorch（実装） | Keras の規約 | 論文 |
| --- | --- | --- | --- |
| `bilstm_shi`（BiLSTM 100、T = 23、head last または centre） | 85202 | 84402 | 84402（Table 3） |
| `gru_shi`（GRU 100、単方向、head last） | 32002 | 32002 | 32002（Table 3） |
| `bilstm_freire`（biLSTM 226、M = 51、flatten） | 465562 | 463754 | 記載なし |

Table 3 の値は Keras 型の数え方で、head が centre か last（Linear(200 → 2) または Linear(100 → 2)）の場合に再現される。BiLSTM の差 800 は「2 方向 × 4 ゲート × 100」の冗長な `b_hh` による。FLOPs（2/積和 + 要素ごとの演算）は BiLSTM 3.925M（Table 3 比 +2.0 %、積和だけなら 3.828M）、GRU 1.475M（+2.1 %、積和だけなら 1.436M）。

## 光シンボル復元への適用

- 系列は窓内の時刻（シンボル）で、各時刻の入力は両偏波の 4 実数。1 窓から中央の DP 時刻を復元する。
- `swap`（論文条件）: X を `(X, Y)`、Y を入れ替えた窓から同じ重みで復元する。論文 7 は「x または y」の1偏波を出力する。`joint`（共通条件）: 4 出力。
- 先読みの検証用に `left ≠ right` を指定できる（`centre` は index `left` を読む）。
- 単方向 GRU の `centre` は未来側のシンボルを読まないため、`gru_shi` は `last` を使う。

## 設定ファイル

| ファイル | 窓 | 構成 | 偏波・出力 | パラメータ | 理論乗算/窓 |
| --- | --- | --- | --- | --- | --- |
| `bilstm_freire.yaml` | 51 | biLSTM 226、flatten | swap・symbol | 465562 | 42646200（1 パス 21323100） |
| `bilstm_shi.yaml` | 23 | BiLSTM 100、last | swap・symbol | 85202 | 3855600 |
| `gru_shi.yaml` | 23 | GRU 100 単方向、last | swap・symbol | 32002 | 1449400 |
| `bilstm.yaml`（共通条件） | 129 | biLSTM 226、flatten（58308 → 4） | joint・distortion | 652692 | 54051516 |

## 原論文からの変更と仮定

- 層数は記載なし。1 層（論文 7 は Table 3 のパラメータ数から）。
- 論文 7 の head は記載なし。`last` を採用し、`centre` でも数は同じ。
- 初期化は記載なし: 再帰層は PyTorch 既定、出力層は Xavier 一様・バイアス 0。
- 学習は [実験手順](../../../../docs/architecture/experiment-protocol.md) に従う。論文 7 の test 監視・GMI 損失は採らない。論文 2 の学習設定も使わない。
- 共通条件 `bilstm.yaml` の負荷: 4096 窓（L_in = 129）の1更新に 0.20 s、ピークメモリは 13.5 GiB。1024 窓では 0.045 s、3.4 GiB（RTX 5060 Ti、fp32、他のジョブと GPU を共有した状態で計測）。

`Recurrent`（再帰層と演算数）と `recurrent_parameters`（PyTorch/Keras のパラメータ数）は `cnn_bilstm` と共有する。
