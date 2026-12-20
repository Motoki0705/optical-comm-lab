# transformer — 標準 Transformer（論文4と共通基準）

全トークンに softmax Attention を向ける encoder 専用の Transformer です。共通条件では、マスク・FAVOR+・MSSC・GQA の各アブレーションの基準になります。

## 出典

Gautam et al., arXiv:2308.12262v1 の Eq. 2、Table 2、Fig. 1。台帳は [docs/papers/ledger.md](../../../../docs/papers/ledger.md) の No. 4 です。

## 設定ファイル（`configs/model/`）

| ファイル | 内容 | params | RMPS 理論 / 実行（DP 時刻あたり） | 先読み |
| --- | --- | ---: | ---: | ---: |
| `transformer.yaml` | 共通条件 | 69,572 | 280,792 / 280,832 | 64 |
| `transformer_swiglu_rope.yaml` | 共通伝送路での派生実験 | 25,239,044 | 53,675,712 / 53,676,032 | 64 |
| `transformer_l128.yaml`, `transformer_l512.yaml` | Performer の窓長比較の相手。ContextSpec(L/4, L/2, L/4) | 69,572 | 209,072 / 209,152、424,172 / 424,192 | 32、128 |
| `transformer_gautam.yaml` | 論文4の構成 | 71,586 | 1,415,360 / 1,415,360 | 2 |
| `transformer_ofdm.yaml` | 論文6の「標準 Transformer」（**仮定**） | 108,482 | 552,704 / 552,704 | 32 |

共通条件は次のとおりです。

- 入力: ContextSpec(64, 128, 64)、`L_in = 256`。
- 埋め込み: conv1d、k = 9、`same`。正弦波位置符号。
- 構造: d_model 64、4 heads、d_k 16、2層、FFN 128（ReLU）、dropout 0、Post-LN。
- 出力: 位置ごと線形ヘッド、distortion モード、joint 偏波。

## SwiGLU と RoPE を使う派生実験

[実験設定](../../../../configs/experiment/ablation/transformer_swiglu_rope.yaml)は利用者指定の構成で、寸法に論文由来の根拠はありません。各層の Q・K に窓内位置 0〜255 の RoPE（底 10000、各ヘッドの前半と後半を対にして回転）を使い、入力への位置符号の加算を外します。SwiGLU の2本の入力射影は各 2048 次元で、同じ中間幅の通常の FFN に対して重み数は 1.5 倍です。

利用者の指定（2026-12-20）により、この派生実験では学習時間に上限を設けません。本学習は最大 100 epoch とし、検証 MSE が 15 epoch 連続で改善しなければ早期終了します。1 epoch を 23〜102 秒、学習率の選択を 6〜26 分と見積もると、100 epoch までの所要時間は 1 電力あたり約 44 分〜3 時間 16 分（最長の見積もりは 102 秒 × 100 ＋ 26 分）です。

0・+3・+6 dBm で同じ電力の `common_comparison/transformer` とテスト Q を比べます。標準 Transformer には 30 分の制限がありましたが、3 電力とも [100 epoch 到達で終了](../../../../reports/nlc-rebuild-20261219/page/data/runs.csv)しました。実行待ちの `common_extended/transformer`（最大 400 epoch、上限 8 時間）も完了後に比較します。

SwiGLU、RoPE、幅（512 次元、8 ヘッド）、深さ（6 層）を同時に変えるため、差を個々の変更には帰属できません。GPU メモリを抑えるため、1,024 位置ずつ勾配を累積し、従来どおり 4,096 位置で更新します。

### 過学習対策と学習期間の延長（2026-12-21）

[transformer_swiglu_rope_reg400](../../../../configs/experiment/ablation/transformer_swiglu_rope_reg400.yaml) では、100 epoch 版で見られた学習と検証の MSE の開きを抑えられるか調べます。同じデータと seed 0 を使い、0・+3・+6 dBm でそれぞれ 100 epoch 版と共通 Transformer を比較対象にします。最大 epoch 数と正則化を同時に変えるため、テスト Q の差を両者に分けて評価することはできません。

- 学習時のみ dropout を 0.1 とします。AdamW の weight decay 0.1 はバイアスや LayerNorm を含む全学習パラメータに一律に適用します。
- FP32 で 1,024 位置ずつ 4 回の勾配を累積し、勾配ノルムを 1.0 でクリップして 4,096 位置ごとに更新します。
- 最初の 1 epoch で学習率を上げ、400 epoch までコサイン減衰させます。学習率は 3e-3、1e-3、3e-4 を同じスケジュールの最初の 5 epoch ずつ試し、検証 MSE で選び直します。

予備試行と本学習に時間制限はありません。検証 MSE が 15 epoch 連続で改善しなければ 400 epoch より前に終了します。従来の GPU 共有時の速度で最後まで学習した場合の見積もりは、1 電力あたり 32 秒 × 400 ＋ 165 秒 × 3 試行 ＝ 13,295 秒（約 3 時間 42 分）です。実際の時間は GPU の負荷や dropout の処理で変わります。

#### 0 dBm の発散と再試行（2026-12-21 利用者決定）

0 dBm の予備試行で、各 5 epoch 中の最小検証 MSE 比（補償なしを 1 とする）は、学習率 3e-3 で 0.872、1e-3 で 1.075、3e-4 で 1.158 でした。最良の 3e-3 で本学習を始めると、比は epoch 15 で最小の 0.1026 に達し、epoch 16〜18 に 0.1146、1.0713、1.0021 と急上昇しました。その後も約 1 のまま epoch 30 で早期終了しました。epoch 15 の重みでのテスト Q は 10.38 dB（DSP のみで 10.66 dB）でした。+3 dBm と +6 dBm はともに 1e-3 を選び、それぞれ 147、281 epoch で早期終了しました。

今回は、本学習の検証 MSE 比が一度 0.5 未満になった後に 0.99 以上に戻り、早期終了まで回復しなかった場合を発散と定義します。該当する 0 dBm に限り、元の `ablation/transformer_swiglu_rope_reg400__p+0.0dBm/lr_selection.json` で検証 MSE が次点だった 1e-3 に固定し、`transformer_swiglu_rope_reg400_retry` として 1 回だけ再試行します。学習率の決定にテスト結果は使っていません。予備試行は繰り返さず、他の学習条件は同じです。自動再試行は行わず、発散した元の実行も記録と比較表に残します。

## 論文4（Gautam et al.）の再現構成と仮定

- **窓**: 2n+1 = 5 シンボル（n = 2）なので ContextSpec(2, 1, 2) です。出力は中央シンボルの I/Q（FC 2）です。
- **トークン**: 1偏波の10個のスカラー [I_{t−2}, Q_{t−2}, …, I_{t+2}, Q_{t+2}] です（Eq. 2）。
  - 各スカラーは RMS 正規化後の float32 で、符号ビットから順に32ビットへ展開します。特徴次元は32、埋め込み層はありません。d_model = 32 は推定です。
  - 偏波の扱いは n/s です。もう一方の偏波には、XY を入れ替えた入力に同じネットワークを使います（`swap`）。
- **構造**: 8 heads（d_k 4）、1層、FFN 1024、ReLU、dropout 0.1（Table 2）。
- **出力への集約は n/s**: 10×32 の encoder 出力を平坦化し、`Linear(320, 2)` で写します（仮定）。
- **位置符号と正規化の位置は n/s**: 正弦波位置符号と Post-LN（PyTorch の既定）を仮定します。
- **出力モード**: symbol です（送信シンボルに対する MSE 学習）。
- **計算量**: ビット展開はシフトとマスクだけなので、乗算は 0 と数え、`op_count` の notes に明記します。論文は計算量を報告していません。
- **原論文からの変更点**: 伝送条件（10 GBd、VPI、DBP 10 ステップ/スパン）は伝送担当の設定で扱います。学習の手順は共通の手順（[experiment-protocol.md](../../../../docs/architecture/experiment-protocol.md)）に従います。

## OFDM の標準 Transformer（`transformer_ofdm.yaml`、仮定）

論文6の比較対象「標準 Transformer」は系列全体への大域自己注意（O(T²d)）としか書かれておらず、構成は不明です。そこで次の仮定を置きます。

- 1つの OFDM シンボルのデータサブキャリア K = 196 個すべてに注意を向け、すべてを復元します（ContextSpec(0, 196, 0)。1行 = 1 OFDM シンボル。64 個の出力ブロックでは 196 個の行を割り切れないため、親が 2026-12-19 に変更）。
- 幅は LTNE の Table 2 に揃えます。線形埋め込み 2→64、学習位置符号、8 heads、FFN 256、2層、Post-LN、symbol モード、1偏波 I/Q のトークンです。大域と局所の違いだけを比べるためです。
- 論文の「窓付き Transformer（Transformer+SW、decoder あり）」は別の方式で、このモデルではありません。
