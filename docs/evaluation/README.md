# 評価規約（`optical_comm.evaluation`）

全方式（共通 DSP のみ、DBP、線形、11の学習型）を**同じ評価位置・同じ判定・同じ式**で測るための規約です。共通契約は [architecture/README.md](../architecture/README.md) の第5節、手順の宣言は [experiment-protocol.md](../architecture/experiment-protocol.md)、データ形式は [dataset/README.md](../dataset/README.md) にあります。

## 入口

```python
recovered = predict_split(model, split.inputs(), normalization=norm)   # または dsp_only.recover(...)
metrics = evaluate(recovered, split, confidence=0.95)                   # JSON 化できる dict
```

`evaluate` は最初に整合を確かめ、次の場合は `ValueError` で止まります: `dataset_id`・分割・電力の不一致、形状の不一致、`recovered.coverage` が `split.eval_mask` と1位置でも違う場合、評価位置に非有限値がある場合。評価に使うのは `eval_mask` の位置だけで、K をその位置数とすると、評価シンボルは 2K 個（両偏波）、評価ビットは 2K·log₂M 個です。

## 判定

復元シンボル ŷ を、送信側と共有する Gray 写像の正方 M-QAM（`simulation.transmitter.modulation`、平均エネルギー1）で**最小距離の硬判定**にかけ、そのビットを送信ビットと比べます。正解を使った振幅・位相の補正は**一切しません**（尺度は学習・推論側の責任です）。

## 指標と式

| 指標 | 式・定義 | キー |
| --- | --- | --- |
| BER | 誤りビット数 / 総ビット数。全体と偏波別（X, Y）に誤り数・ビット数を併記 | `ber.total/X/Y.{errors,bits,ber}` |
| Q | Q = 20·log₁₀(√2·erfcinv(2·BER)) [dB]。BER ≤ 0 または ≥ 0.5 では未定義（`null`） | `q_db` |
| BER 区間 | Clopper–Pearson 95%: 下限 = Beta⁻¹(α/2; k, n−k+1)、上限 = Beta⁻¹(1−α/2; k+1, n−k) | `ber_ci_low/high` |
| Q 区間 | BER 区間の端点を Q に換算（Q は BER の減少関数なので上限 BER → Q 下限） | `q_db_ci_low/high` |
| SER | シンボル誤り率。Gray 写像は全単射なので「そのシンボルのビットが1つでも違う」と同値。全体・偏波別 | `ser` |
| EVM | EVM_rms = 100·√(E\|ŷ−x\|² / E\|x\|²) [%] | `evm_rms_percent` |
| SNR | 10·log₁₀(E\|x\|² / E\|ŷ−x\|²) [dB]（データ支援、ŷ の再スケーリングなし）。全体・偏波別 | `snr_db` |
| GMI | 下記。偏波ごとに計算し、平均を偏波あたりシンボルあたりのビット数で報告。NGMI = GMI / log₂M | `gmi_bits_per_symbol`, `ngmi` |
| MSE | E\|ŷ−x\|²（両偏波平均の複素 MSE）。学習損失と同じ定義 | `mse` |
| 補償なし MSE | E\|rx−x\|²（DSP 出力をそのまま使った場合） | `zero_comp_mse` |
| MSE 比 | MSE / 補償なし MSE。1 未満なら補償で誤差が減った | `mse_ratio` |
| フレーム別 BER | `row_frame` でフレームごとに集計した誤り数・ビット数・BER と、その平均・標準偏差・最小・最大 | `per_frame` |

### 誤り0の扱い

誤りが0のとき、BER の点推定は0ですが、Q は無限大になってしまうため、**片側95%上限** BER_up = 1 − 0.05^{1/n}（≈ 3/n、「3の法則」）で表し、Q = Q(BER_up) を**下限値**として報告します（`zero_errors = true`、`ci_kind = "one_sided_upper"`、`q_is_lower_bound = true`、Q 区間の上端は `null`）。表や図では「≥」として扱い、点推定と混ぜません。

### 区間の前提と注意

Clopper–Pearson 区間はビットを独立なベルヌーイ試行とみなした区間です。実際には1シンボル内のビット、チャネルの記憶（分散・非線形）、フレーム単位の雑音系列のため誤りは相関し、**真の不確かさはこの区間より大きい**可能性があります。経験的な目安として、独立なフレーム間の BER のばらつき（`per_frame`）を併記します。

### GMI

ガウス補助チャネル q(y|s) = exp(−\|y−s\|²/σ²)、一様な事前分布、σ² = その偏波の MSE として、

GMI = m − (1/K) Σ_k Σ_i log₂( Σ_{s∈𝒳} q(y_k|s) / Σ_{s∈𝒳_i^{b_{k,i}}} q(y_k|s) )

を、全 M 点の log-sum-exp で厳密に計算します（m = log₂M、𝒳_i^b は i 番目のビットが b の点）。無雑音で ŷ = x なら GMI = m（16QAM で 4 ビット）です。Gray QPSK では2つの BPSK 容量の和に一致することをテストで確かめています。

### ΔQ

ΔQ = Q(方式) − Q(共通 DSP のみ)。**同じ `dataset_id`・同じ電力・同じ test 分割**の `dsp_only` 行との差です（`evaluation.comparison`）。種類を `delta_q_kind` に記録します:

| 種類 | 意味 |
| --- | --- |
| `exact` | 両方の Q が点推定 |
| `lower_bound` | 方式側が誤り0（Q が下限）なので ΔQ も下限 |
| `undetermined (reference Q is a bound)` | 基準側が誤り0で、差が定まらない |
| `no_reference` | 同じデータの `dsp_only` 行がない |

同じデータの `dsp_only` 行が複数あって値が違う場合は `ValueError`（同じ恒等写像なので一致するはずです）。

## 学習成立の判定（Trainer）

毎 epoch、validation の MSE と補償なし MSE の比を `train_log.jsonl` に記録します。最終的に `learned = best_val_ratio < 1 − learned_tolerance`（既定 `learned_tolerance = 1e-3`）とし、`learned_margin = 1 − best_val_ratio` を併記します（`train_summary.json`）。許容幅は、恒等写像の出力が正規化の往復（`rx/scale·scale`、float32）だけで比 0.99999999 になり「学習成立」と誤判定されるのを防ぐためのもので、MSE 0.1% ≈ 0.004 dB 未満の改善は「学習不成立」として扱います。

### 学習損失（`TrainingConfig.loss`）

既定は `mse`（復元シンボルの複素 MSE）で、共通条件の全 run はこれを使います。`gmi` は NLEformer の論文条件（Shi et al. Eq. 25）用で、ビットごとの GMI 損失 mean_k log2(1 + exp((2b−1)·LLR)) です。

- LLR は M-QAM の全点について、log-sum-exp で厳密に計算します。
- 雑音分散 σ² はバッチの残差 MSE（両偏波、複素シンボルあたり）とし、勾配を切ります。σ² を大きくして損失を下げる経路を断つためです。
- 送信ビットは目標シンボル（星座点）の Gray ラベルから求めます。
- 1 − 損失 は、評価器の `gmi_bitwise` と同じ規約による1ビットあたりの GMI です（テストで照合）。
- `loss: gmi` でも、best の選択・早期終了・学習率の予備選択・学習成立の判定は validation MSE で行います（事前宣言どおり）。
- ログには `train_loss`、`train_mse`、`val_gmi`（ビット/シンボル、両偏波の平均）を記録します。

### 勾配の累積（`TrainingConfig.micro_batch_positions`）

既定は `null` で、累積しません。整数を与えると、1回の更新は事前宣言どおり `batch_positions` 個の復元位置を使ったまま、窓単位で最大 `micro_batch_positions` 位置の小バッチに分けて順に逆伝播します。

- 各小バッチの損失は、更新バッチに占める位置数の割合で重み付けします。これで累積勾配は全バッチの勾配と一致します（float32 の丸めと dropout のマスクを除く）。
- 勾配クリップ、optimizer の更新、学習率スケジュールは、更新ごとに1回だけ行います。
- 一致はテストで確認しています（4×1024 と 4096、端数のある 1500+1500+1096）。
- `eval_batch_positions` を指定しなければ、validation と予測も小バッチの大きさで行います。
- 値は `out` の倍数でなければなりません。
- `loss: gmi` では σ² を小バッチごとに推定します。
- FAVOR+ の `redraw_interval` は forward の呼び出し回数（小バッチ数）で数えます。更新の途中で再抽選しないよう、更新あたりの小バッチ数の倍数にしてください。
- 用途: 16 GB の GPU で 4096 窓の BiLSTM 系が 13.5–14.6 GiB を使う問題（伝送担当の測定）への対処です。
- 再開の互換性: 新しい設定項目を持たない古い `last.pt` は、その項目を既定値として照合します。

## 計算量（`complexity.summarize(model)`）

各モデルの `op_count()`（1窓あたり、特徴抽出込み）から次を出します。

- **数える単位**: 復元する**位置**（両偏波のシンボル2個）あたり。RMPS = 1窓の実数乗算回数 / `out`。論文が偏波あたりのシンボルで数える場合と比べるため、その半分を `*_per_pol_symbol` に併記します。
- **複素乗算 = 実数乗算4回**（論文の RMPS 規約）。別の数え方をしたモデルは `OpCount.notes` に書きます。
- `rmps_theoretical`: 論文の規約による理論値。`rmps_executed`: 実装が実際に行う乗算（例: 密な注意行列を計算してからマスクする場合）。理論上の削減と実測を分けて示すためです。
- `flops_per_symbol`: 加算を含む浮動小数点演算（実数の積和 = 2 FLOPs、複素の積和 = 8 FLOPs）。
- `params`（`OpCount.params`）と実際のパラメータ数 `params_counted`、両者の一致 `params_consistent`。
- `lookahead_positions` = `ContextSpec.right`（出力ブロックより先に必要な位置数）、`input_length` = left + out + right。

基準手法: `dsp_only` は 0（共通 DSP の費用は全方式共通なので数えません）。線形 2×2 FIR（タップ T）は位置あたり 4T 回の複素積和 = 16T 実数乗算、32T FLOPs、パラメータ 8T 実数です。

## 速度とメモリ（`benchmark.measure`）

手順: `model.eval()`、`torch.inference_mode`、1バッチ = `batch_positions` 位置（= `batch_positions / out` 窓）の乱数入力をあらかじめデバイスに置く（ホスト転送と窓の切り出しは含めない）。`warmup` 回の計測しない実行の後、`iters` 回それぞれをデバイス同期を挟んで `time.perf_counter` で計ります。報告: バッチあたり遅延（中央値・平均・最小・最大）、スループット（位置/s と、その2倍のシンボル/s、中央値から計算）、CUDA ではタイミング前にリセットした後の `torch.cuda.max_memory_allocated`。機器名、torch/CUDA/cuDNN 版、CPU スレッド数、精度（fp32 / bf16 / fp16 の autocast）、バッチ、手順を同じ記録に残します。既定値は `configs/evaluation/default.yaml`（cuda、fp32、4096 位置、warmup 20、iters 100）です。他のジョブと GPU を共有しているときの値は比較に使いません。

## 実行結果の集計（`comparison.collect`）

`outputs/<track>/<run>/`（track は `paper_reproduction`、`common_comparison`、`ablation`。`outputs/qualification/` などは対象外）の `config.yaml`、`provenance.json`、`metrics/val.json`、`metrics/test.json`、`complexity.json`（と、あれば Trainer の `train_summary.json`）を読み、1 run 1行の表にします。`metrics/*.json` は `evaluate` の出力そのもの、`complexity.json` は `summarize` の出力（または `dsp_only.complexity()`）を想定しています。ファイルが欠けた run は落とさず `status = "incomplete"` と欠けたファイル名を残し、`expected_runs` に挙げたのにディレクトリがない run は `status = "not_run"` の行になります。`export_csv` で CSV に書き出します。原論文の報告値はこの表に混ぜません（`docs/papers/` に別保存）。

## 基準手法

- **共通 DSP のみ**（`baselines/dsp_only.py`）: `InputView` の `rx` を評価位置でそのまま返します。全 ΔQ の基準です。
- **線形等化**（`baselines/linear.py`）: 中心を揃えた 2×2 複素 FIR（タップ数は奇数、既定 31）。train の評価位置で正規方程式 W = (ΦᴴΦ/K + λI)⁻¹ ΦᴴT/K を閉形式で解き、λ（既定候補 0, 1e−6, 1e−4, 1e−2, 1）を **validation MSE だけ**で選びます。test は受け取りません。係数・正規化・選択記録は `.npz` に保存し、推論は共通の `predict_split` で行います。
