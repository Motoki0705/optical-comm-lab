# nleformer — GQA と EfficientFFN による軽量 Transformer（論文7）

Shi et al., Opt. Express 34(19), 35272 (2026) の Sec. 2（Eqs. 1–16）、Table 2、Table 3、Fig. 11 を、本文（ユーザーが入手した PDF、Git 管理外）で確認して実装しました。抄録だけから立てた以前の仮定は、本文の事実で置き換えています。

## 本文で確認した構成

- **入力**: 連続する T = 2k + 1 = 23 個の DP シンボル（k = 11）、F = 4 特徴（x・y 偏波の I/Q）（Eq. 1）。
- **stem**: 「軽量な畳み込み stem」で D = 128 次元に写します（Eq. 2）。カーネル長は**記載なし**です。
- **CLS**: 学習可能な CLS トークンを先頭に付け、系列長は L = T + 1 = 24 です（Eq. 3）。
- **encoder**: 2ブロック、pre-norm（Eqs. 4–5）。
- **GQA**: h_q = 8 個の query head と h_kv = 2 個の key/value head、d_k = D/h_q = 16（Eqs. 6–9）。
  - query head i は group g(i) = ⌈i·h_kv/h_q⌉ を参照します（Eq. 7）。実装では 0 始まりの j // (h_q/h_kv) で、テストで確認しています。
  - head ごとに相対位置バイアス B_rel_i を足します（Eq. 8）。出力射影は W_O ∈ R^{D×D} です。
- **EfficientFFN**（Eqs. 11–14）: U = ĤW_u + b_u（D → 2M）を U = [A, G] に分け、F = A ⊙ GELU(G) とし、Dropout(F)W_d + b_d（M → D）を出力します。NLEformer は M = 2D です。
- **出力**: 最終 CLS → LayerNorm → Linear(D → 2) で、x 偏波（「または y」）の中央シンボルの I/Q を出します（Eqs. 15–16）。
- **従来 Transformer（比較基準）**: MHSA と FFN を除けば同じ構造です（Sec. 4）。h_kv = h_q = 8、M = 4D です（Table 2、Sec. 4.5）。

### Table 3 との照合

- **パラメータ差**: Table 3 の差 537,374 − 290,590 = **246,784** は、次の2点を両方満たすときだけ正確に再現できます。
  1. 従来 Transformer も **gated FFN（M = 4D）** を使い、b_u と b_d がある。
  2. K/V 射影に**バイアスがない**。

  非 gated の FFN（M = 4D）と仮定すると差は 114,688 で、合いません。
- **パラメータの絶対値**: 本実装は 283,890 / 530,674 で、Table 3 との差はどちらも 6,700 です（stem・B_rel・Q/O バイアスなど記載のない部分）。
- **FLOPs**: Table 3 の値（6.975M / 12.873M）は積和（MAC）の数に相当します。本実装の 1偏波シンボルあたりの MAC（= `flops` / 2 / 2パス）は 7.14M / 13.06M で、差は 3% 以内です。本リポジトリの `flops` は積和を 2 と数えるので、Table 3 の約2倍の値になります。

## 実装上の仮定（本文に記載なし）

1. **stem**: Conv1d(4 → 128, kernel 3, `same`)、バイアスあり、活性化なし。
2. **B_rel の形**: 相対オフセット j − i の学習表（head・ブロックごとに 2L − 1 個、初期値 0）から作る Toeplitz 行列とします。head ごとの自由な L×L 行列（全体で 9,216 個）は、Table 3 のパラメータ数と両立しません。
3. **バイアス**: Attention の射影はすべてバイアスなしです。K/V は Table 3 から導出した事実、Q/O は仮定です。
4. **位置符号**: B_rel 以外は使いません（記載なし）。
5. **dropout**: 率は記載がないため 0.1 とします。Attention 重み、残差枝、FFN のゲート出力に掛けます。
6. **y 偏波**: XY を入れ替えた入力に同じネットワークを適用します（`swap`）。
7. **学習（論文）**: AdamW lr 1e-3、batch 200、最大 100 epoch、GMI 損失（Eq. 25）です。ReduceLROnPlateau（×0.5 / 5 epoch）と early stopping（patience 50）の監視は**test 集合**で行っています（70/30 分割で validation がない）。本実装は共通の手順（validation だけで選択）に従います。
   - 論文条件の run は `TrainingConfig.loss: gmi` を指定できます（`training/losses.py`）。
   - 選択・早期終了・学習成立の判定は、常に validation MSE です。

## 設定ファイル

| ファイル | 条件 | params | RMPS 理論 / 実行（DP 時刻あたり） | 先読み |
| --- | --- | ---: | ---: | ---: |
| `nleformer_standard.yaml` | h_kv = h_q = 4、M = 4D = 256 | 135,876 | 412,888 / 412,928 | 64 |
| `nleformer_gqa.yaml` | GQA のみ（h_kv = 2）、M = 256 | 127,556 | 396,504 / 396,544 | 64 |
| `nleformer_effn.yaml` | EfficientFFN のみ、M = 2D = 128 | 86,212 | 314,072 / 314,112 | 64 |
| `nleformer.yaml` | 両方（NLEformer） | 77,892 | 297,688 / 297,728 | 64 |
| `nleformer_shi.yaml` | 論文構成（Table 2 の NLEformer） | 283,890 | 14,182,656 / 14,202,368 | 11 |
| `nleformer_shi_transformer.yaml` | 論文の従来 Transformer | 530,674 | 26,003,712 / 26,023,424 | 11 |

共通条件の4条件は、`use_gqa` と `use_efficient_ffn` の切り替えだけが違います。その他は共通の骨格（ContextSpec(64,128,64)、conv k9、正弦波位置符号、Post-LN、位置ごとヘッド、distortion モード）です。

- FFN はどの条件でも論文の gated FFN（GELU）で、M = 4D（標準）または 2D（Efficient）とします。
- **h_kv の値**: 共通条件は query head が4個なので、GQA には論文の値 h_kv = 2 をそのまま使います。比 h_q/h_kv は 2 で、論文は 4 です。
- **`transformer` との関係**: 「standard」条件は `transformer` の共通構成とは**一致しません**。`transformer` の FFN は ReLU・d_ff = 128 ですが、ここでは論文の定義（gated FFN、M = 4D）に従うためです。Attention 部分（`SoftmaxAttention` と射影の名前）は同じです。

GQA の後でも、全位置間のスコアは系列長の2乗に比例します。

## 光シンボル復元への適用

- **論文構成**: 1窓（23 DP シンボル）から中央の1シンボルを復元します（symbol モード）。
- **共通条件**: 256 位置の窓から中央の128位置の歪みを推定します。
