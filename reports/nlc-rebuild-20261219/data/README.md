# 共通比較のレポート用データ

対象は `outputs/common_comparison/` の完了済み88件。学習型11方式は 0、+3、+6 dBm の33件、基準5方式は −3〜+7 dBm の1 dB刻みで55件。電力は1チャネルの両偏波の合計。原論文条件の再現と要素別検証は含めない。

## 再生成と出典のたどり方

本文中の `reporting/`、`evaluation/`、`experiments/` から始まるコードパスは `src/optical_comm/` 基準。保存済みの実行記録があるチェックアウトのルートで、プロジェクトの Python 3.12 環境から実行する。

```sh
CUDA_VISIBLE_DEVICES="" python -m optical_comm.reporting.export_common --out reports/nlc-rebuild-20261219/data
python -m pytest -q tests/reporting/test_export_common.py
```

書き換えるのは出力先の7組のCSVとJSON。学習・伝搬・推論計測は実行しない。
`configs/experiment/common_comparison/{baselines,learned}.yaml` の宣言から対象を決め、保存済み設定・データセットID・分割・電力・評価ビット数・利得の適合先を確認する。必要な記録や基準runの不足時は出力前に停止する。

| ファイル名（各 .csv / .json） | 行数 | 内容と照合先 |
| --- | ---: | --- |
| runs | 88 | 1行1実行。`run_dir` 以下の設定・評価・学習・計算量の記録 |
| curves | 2,563 | 本学習の1行1 epoch。`run` で runs と結合し、`train_log.jsonl` と照合 |
| models | 16 | 1行1方式。`method` で runs と結合。全電力で共通の情報を代表runの `source` と同じディレクトリの `complexity.json` から取得 |
| link | 69 | 全実行で共有する伝送路・データ生成・評価設定と導出量 |
| link_profile | 1,621 | 伝送路設定から導いた距離別の信号電力、分散、非線形位相 |
| dsp_chain | 9 | 共通受信処理。`order` 順の `key`、工程名 `label_ja`、処理条件 `parameters`、実装の `source`（ファイルと行番号） |
| protocol | 35 | 共通学習・評価規則。方式ごとの例外は models を参照 |

CSVはUTF-8。配列とオブジェクトのセルはJSON表記で、真偽値は `true` / `false`。欠測・適用外・非有限値はCSVの空欄、JSONの `null`。設定上の `null` の意味は項目名と設定ファイルを参照する。
JSONの `rows` はCSVと同じ順序の行配列。`meta` は生成時にディスクから読んだエクスポーター全文と入力一覧（Git HEADを含む）。実行時の版は各runの `provenance.json` にある `git_commit`。同ファイルの `git_dirty_paths` が空でない場合に `git_dirty=true` とした。今回の88件は全て該当するため、実行時の設定と測定結果は各runの保存ファイルで確認する。

`method` は実験YAMLの方式名。`run` はその末尾に `__p`、符号付き小数1桁の `power_dbm`、`dBm` を付けたディレクトリ名。
例えば `preformer__p+3.0dBm` の `run_dir` は `outputs/common_comparison/preformer__p+3.0dBm`。
`reference_run` の先頭には `outputs/` を付ける。方式間で `dataset_id` と電力をそろえ、各分割で同じ位置を比較する。

## runs と curves の読み方

- `test_q_db` と `val_q_db` は判定前に利得補正したQ（dB）。`metrics/{test,val}.json` の `q_db` を使う。`*_q_db_raw` は `metrics/{test,val}_raw.json` の補正前の値。偏波別の複素利得 a = Σyx*/Σ|x|² をvalで推定し、valとtestの出力をaで割る。`gain_x_abs`、`gain_y_abs` はその絶対値、同じ接頭辞の `phase_deg` は角度（度）。`gain_q_change_db` はtestの補正後Qから補正前Qを引いた値。
- `delta_q_db`、`delta_q_raw_db` はtestで各方式のQから同じ補正条件のDSPのみのQを引いた差（dB）。`val_` 付きはval内の差。`delta_q_kind` と `delta_q_kind_raw` は差の種類で、`exact` は両者のQが点推定、`lower_bound` / `upper_bound` は下限 / 上限。両方のQが下限なら差は未定。`reporting/tables.py:152-197,234-296` の規則を使う。
- `delta_q_claim` と `delta_q_claim_raw` はtestで +0.1 dB以上の改善を `gain`、−0.1 dB以下の悪化を `loss`、小さい差を `below 0.1 dB`、判定不能を `undetermined` とする。上下限の場合は確定できる方向のみ主張する。`delta_q_ge_0p1_db` は補正後の差の絶対値が0.1 dB以上か、`delta_q_sign_differs` は補正前後で厳密に逆符号か、`delta_q_claim_differs` は判定が変わるかを示す。丸める前に判定する。
- `ber` は補正後testの両偏波の `bit_errors / n_bits`。誤り0ならBERの観測値は0で、Qには片側95%のBER上限から得た下限を使う。`q_is_lower_bound` と、その `val_` / `_raw` 付きの列が該当点を示す。多段DBPの +1〜+7 dBm は全て誤り0で、同じ下限（約13.3944 dB）になる。信頼区間はビット独立を仮定する。
- `snr_db` は両偏波合算のSNR（dB）、`evm` はRMS EVM（%）、`gmi` は偏波平均（bit/偏波シンボル）、`ngmi` はGMIを変調のビット数で割った値。`mse_ratio` は復元MSEと無補償の受信信号のMSEの比。いずれも補正後test。`dbp_xi` は非線形係数の倍率、`dbp_bandwidth_ghz` は強度フィルタ帯域（GHz）、`selected_ridge` は線形等化の正則化係数。各実行の `config.yaml` に記録している。
- `selected_lr` は `lr_selection.json` の採用学習率。`train_summary.json` から本学習の `stop_reason`、完了epoch数 `epochs_completed`、更新回数 `optimizer_steps`、検証MSE最小の `best_epoch`（1起点）と `best_val_mse_ratio` を読む。`learned` はこの比が0.999未満かを表す。補償効果はΔQで判断する。`reload_ok` は最良重み再読込後の検証MSE一致。`budget_capped` は `max_epochs` または `time_limit` で終了、`best_at_end` は最終または直前のepochが最良だったことを示す。`wall_time_s` は本学習、`run_wall_time_s` は `provenance.json` に記録した実行全体の秒数。
- curves は学習率選択の予備試行を除く。`epoch` は1起点、`lr` はその最終更新の学習率。`train_mse_ratio`、`val_mse_ratio` は各分割の無補償MSEに対する比で、判定前利得補正を行う前の値。`train_positions` は実際の学習位置数。ブロック方式は行ごとの開始位置をずらし、端の不完全ブロックを除く。`improved` はその時点で最良を更新したログの `is_best`、表の `is_best` は最終採用点のみ（`reporting/figures.py:262-274`）。`epoch_time_s` はその回、`wall_time_s` は開始からの累計（秒）。

## models と計算量

`label_ja` は表示名、`kind` は基準方式（baseline）か学習型（learned）か、`family` は方式群。`track` は共通条件内での区分で、単一搬送波に移した `ltne_sc_derived` のみ `derived`。`origin` の番号は `docs/papers/README.md:9-17` に対応。`architecture_ja` は構成の要約、`model_config` は設定名、`hyperparameters` は実行時の設定や探索候補、`declared_exception` は事前に宣言した例外（`reporting/focus.py:222-240`）。

`context_left` / `context_out` / `context_right` は入力窓の左文脈・復元範囲・右文脈の位置数。1位置は両偏波の同一時刻。`lookahead_positions` は復元範囲の末尾から必要な先読み位置数。`params` は実パラメータ数。DBPの先読みは数値の記録がないので空欄。

**RMPSは出力の1偏波シンボル当たりの実数乗算回数**。共通受信DSPは除き、DSPのみは0。`rmps_theoretical_per_pol_symbol` は理論値、`rmps_executed_per_pol_symbol` は実装が行う乗算の計数値。ハードウェアで実測した時間とは区別する。個別の前提は `counting_notes` と `complexity.json` にある。

- 学習型と線形等化は特徴生成を含め、両偏波1位置の乗算数を2で割る（`evaluation/complexity.py:28-35`）。複素乗算1回は実数乗算4回。例えばマスク付き注意の理論値ではマスク外を除き、実行値では密行列の乗算を含める。
- DBPは Hamgini らの式（9）に基づき、偏波ごとにFFT・逆FFT・分散・非線形位相の乗算を数える。式は `4 × スパン数 × 1スパンの段数 × sps × [2(log₂ NFFT + 1) + 1]`。4は複素乗算の換算で、両偏波を足す係数は含まない。NFFT=1024、20スパンで32段・4 sps は235,520、単段・2 sps は3,680。どちらもそのまま使う（`experiments/runner.py:399-401,441-465`、`reporting/tables.py:211-231`、`docs/architecture/experiment-protocol.md:53-57`）。CDC置換分を引かず、非線形位相の指数関数と強度フィルタは除く。理論値はoverlap-saveを想定し、実装はフレーム全体のFFTを使うため、未記録の実行値は空欄。
- runs の推論実測は `complexity.json:benchmark` がある学習型33件と線形11件。`inference_time_s` は1バッチの中央値（秒、`latency_s.median`）、`peak_memory_bytes` は計測時のピーク割当量（byte）。`bench_device_name`、`bench_precision`、`bench_batch_positions` は機器、精度、バッチ内の復元位置数。デバイス上の乱数入力を使い、転送と窓切出しを除く（`evaluation/benchmark.py:60-95`）。DSPのみとDBPは未計測。

## link、link_profile、dsp_chain、protocol

link と protocol は `group` が分類、`key` が項目ID、`label_ja` が意味、`symbol` が式中の記号、`value` が値、`unit` が単位、`source` がファイルとキーまたは行番号。`derived=true` の値には `formula` を付けた。分散長は基準時間幅を1シンボル周期とし、非線形長はManakov係数を含めた公称電力で定義。評価範囲は `eval_mask` の左端を含み、右端を除く。dsp_chain は受信フロントエンドから振幅正規化まで。補償後の判定前利得補正は protocol にある。

link_profile は全方式が共有する設定に基づく計算値。対応する実行は runs の `power_dbm` が列名の電力と等しい行。1 km刻みの `distance_km` に対し、`span` は1起点、`point` は送信点 `launch`、スパン内 `fiber`、増幅直前 `pre_edfa`、直後 `post_edfa`。各EDFAで同じ距離の2行を順に描く。

- `power_{0,3,6}_dbm` はスパン内距離 z（km）で入射電力（dBm）から αdB × z を引き、増幅直後に入射電力へ戻す。ASEを除く信号電力。
- `dispersion_ps_per_nm` は D × 送信点からの距離（ps/nm）。増幅時は連続。
- `nonlinear_phase_{0,3,6}_rad` は平均電力に基づく累積位相の目安（rad）。完了したスパン数を i、スパン長を L とすると、(8/9) γ P₀ [i Leff(L) + Leff(z)]。P₀ は両偏波合計のW値。振幅変動やASEとの相互作用を含む瞬時位相は表していない。実効長と刻み規則は `src/optical_comm/simulation/fiber/ssfm.py:54-61,77-106` に従う。
