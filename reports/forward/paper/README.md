# 論文条件での順方向伝搬（部分再現）

> **研究12・13の値は、不具合のあったコードによる。** 学習で更新されない係数が、フレーム全体の
> 評価で周波数0の近くの成分に掛かっていた。コードは修正した。再学習と再評価はこれから行う
> （[総合報告の注記](../README.md#spectral-fix)）。

| 研究 | run ID | 状態 | 主な測定値 ／ 原報・総説の値 | 主な制約 |
| --- | --- | --- | --- | --- |
| 1 Wang 2020 BiLSTM | `direct_bilstm`、`direct_bilstm_ook_20km`、`direct_bilstm_ook_d32`、`direct_bilstm_pam4`、`direct_bilstm_pam4_20km`、`direct_bilstm_pam4_d32` | 未実施（run・キュー記録なし） | OOK 振幅nMSE ― ／ <0.008<br>PAM4 振幅nMSE ― ／ <0.005 | 原報は未入手。nMSEの定義・電力・パルス形状が未確認 |
| 2 Yang 2021 CGAN | `cgan`、`cgan_1000km` | 未実施（run・キュー記録なし） | 200 km 正規化MSE（電力） ― ／ 0.0009〜0.0021<br>1000 km 正規化MSE（電力） ― ／ 0.00925 | 式(7)が電力か振幅かは未確定。モデルと基準のASEは別の実現値 |
| 3 Yang 2022 FDD-BiLSTM | `fdd_bilstm` | 完了。学習は収束未確認 | 400 km 全帯域NMSE 0.000567〜0.00717 ／ 0.000132〜0.00699（比が1以下 0/5点） | ASEなし。波長間隔を近似、PMDを省略、損失と学習量を変更 |
| 4 Song 2022 PINO | `pino` | 未実施（run・キュー記録なし） | 5×10⁻⁴未満の割合（増幅後） ― ／ >95 % | シンボル誤差の正規化とスパン損失の扱いが未確認 |
| 5 N. Zhang 2022 OFDM Transformer | `ofdm_transformer` | 未実施（run・キュー記録なし） | 1600 km EVM（ASEなし） ― ／ 2.06 %<br>1600 km EVM（ASEあり） ― ／ 3.97 % | EVMの観測点、SNR差の副搬送波数と受信処理が未記録 |
| 6 He 2023 FNO | `fno` | 未実施（run・キュー記録なし） | 1200 km 累積NMSE ― ／ <0.002<br>SNR差（CDC後） ― ／ ≤1 dB | 正規化と受信処理が未確認。16QAMだけを評価 |
| 7 X. Zhang 2023 DeepONet | `deeponet` | 完了。学習は収束未確認 | 800 km 累積NMSE 0.0329〜0.0446 ／ <0.001（比が1以下 0/3点）<br>800 km SNR差 4.34 dB ／ 0.2 dB（比が1以下 0/1点） | MSEの定義が未確認。SNRは総説の値 |
| 8 Shi 2023 FDD-Transformer | `fdd_transformer`、`fdd_transformer_bilstm`、`fdd_transformer_bilstm_span1` | 未実施（run・キュー記録なし） | NMSE改善率（BiLSTM 全15段で学習） ― ／ 34 %<br>NMSE改善率（BiLSTM 第1段だけで学習） ― ／ 34 % | 総説は定義・距離・比較相手の学習スパンを示さない |
| 9 Zheng 2024 Co-LSTM | `co_lstm` | 完了 | CDC後のSNR差 −0.819〜−0.470 dB ／ <0.5 dB（比が1以下 2/4点） | 総説の複数変調の目安に対し、16QAMだけを評価 |
| 10 Shi 2025 Seq2Seq-FDD | `seq2seq_fdd` | 完了。学習は収束未確認 | 1200 km 全帯域NMSE 0.00927 ／ 0.0037（比が1以下 0/1点） | ASEの扱い・余白・学習スパンが未確認 |
| 11 Zheng 2025 Learned SSFM | `learned_ssfm` | 完了。学習は収束未確認 | SNR差（学習後） 0.129 dB ／ <0.5 dB（比が1以下 1/1点）<br>同（粗1段のみ） 0.527 dB ／ <0.5 dB（比が1以下 0/1点） | 伝送条件とSNRの定義が未確認。7波は対象外 |
| 12 T. Zhang 2025 S-SSFM+FNO | `ssfm_fno` | 完了 | SNR誤差（FNO補正後） 0.727〜0.753 dB ／ <0.1 dB（比が1以下 0/3点）<br>同（粗1段のみ） 0.727〜0.750 dB ／ <0.1 dB（比が1以下 0/3点） | 変調・電力・SNRの定義が未確認。21波は対象外 |
| 13 Yi 2025 KNO | `kno` | 完了。学習は収束未確認 | 1600 km 累積NMSE 4.68〜65,150 ／ <0.0035（比が1以下 0/4点） | MSEの分母・観測点・ASEの扱いが未確認 |
| 14 Shi 2025 パラメータ符号化 | `param_seq2seq` | 未実施（run・キュー記録なし） | 平均直接Q誤差 ― ／ 0.04〜0.06 dB<br>平均雑音負荷Q誤差 ― ／ 0.04〜0.06 dB | Qの求め方と平均の取り方が未確認 |
| 15 Teng 2026 SENO | `seno`、`seno_p10`、`seno_d120` | 完了。学習は収束未確認 | 80 km超の最悪NMSE 5.66 dB ／ −58.83 dB（比が1以下 0/1点）<br>400 kmの最悪NMSE −1.82 dB ／ −32.05 dB（比が1以下 0/1点） | 変調・速度・ASEの扱いが未確認 |

![測定値と原報・総説の値の比](comparison.svg)

点は1つの test 条件での測定値を、対応する原報・総説の値または上限で割った比。
破線（1）より左なら誤差は原報の値以下。dB の NMSE と相対劣化は電力比に直した。
割合・計算量・改善率は図に載せず、[CSV](summary.csv) に残した。
SNR 差・SNR 誤差・Q 誤差は、どの研究もモデルと精密 SSFM の差の絶対値で比べる。
偏波ごとに1つの差を持つ研究9だけは、表と CSV の値に符号（モデル − 精密 SSFM）を残す。
研究14の Q 誤差の平均は、誤りが少ない電力や目標 BER に届かない電力を除く。一部の電力
だけの平均には、使えた電力数／試験した電力数を図と表に添え、除いた理由を CSV に残した。
NMSE は全フレーム・両偏波（単一偏波の研究は X だけ）の誤差エネルギーの和を、
精密 SSFM の電界エネルギーの和で割った値。

## 比較の限界

伝送・教師・構成・学習・評価がすべて原報と一致した研究はない。仮定と変更は
[再現計画](../../../docs/forward/paper.md)に記した。測定値のある比較はすべて参考で、
範囲内でも原報の再現とは言わない。学習 seed は0だけなので、ばらつきは不明。
研究ごとに条件が違うため、この図や表で方式の順位を付けない。
次の研究の詳しい結果と、原報に届かなかった点の診断または原報との違いは、再現計画の各節にある。

- [研究12と7の結果と診断](../../../docs/forward/paper.md#研究12と7の結果と診断)
- [研究15の結果と診断](../../../docs/forward/paper.md#研究15の結果と診断)
- [研究11と10の結果](../../../docs/forward/paper.md#研究11と10の結果)

## CSV と再生成

[原報値](../../../docs/forward/reported_values.csv)の全行を保持し、
対応点ごとに point と measured を追記。numeric_range は数値だけの照合で、
「<」は厳密な未満、「=」は記載値との一致、「≈」は許容幅不明として判定を保留する。
条件差や未確認事項があれば judgment は「参考」、発散したモデルは数値なしの「発散」、
対応する測定がなければ「比較不可」。理由は reason にある。ratio は図の値。
run もキュー記録もなければ未実施、生成中・実行中・失敗・記録欠落は未完了、不整合は除外。
キュー記録があれば最新の行で決め、キューを通さない直接実行は run_status.json が complete
なら同じ検査で採否を決めて run_reason に「キュー記録なし」と残す。読めないキュー記録が
あるときは、他に学習完了の行がない研究だけを未完了とし、ファイル名を示す。
run_reason に理由を残し、run の全検査を通るまで測定値を空欄にする。
run_id と dataset_id は計画上の識別子、git_commit は採用した実行の版。

リポジトリ直下で実行する。日本語フォント（Noto Sans CJK JP 等）が必要。
集計は全候補・全検証時点の指標から選択スコアを再計算し、
[追跡した manifest](../../../datasets/) と実行側の全分割・全電力の配列ハッシュを照合する。
基準エネルギーは、test の HDF5 に電界がある研究では保存した電界から、送信電力を掃引する
研究では電力比から、研究5では test の seed で作り直した送信場から確認する。
CDC 後の SNR は、保存した精密 SSFM の電界を CDC に通し直し、基準側の値と照合する。
電力を掃引する研究2・4・6・14が電界を残すのは1電力だけなので、残りの電力どうしの
受信記録の取り違えは検出できない（同じ記録の重複だけを除く）。研究2の波形誤差も同様。
Q とその差は記録された誤り数と BER から計算し直すが、誤り数そのものは数え直さない。
学習の各段の予算は計画から計算し、停止理由は検証の履歴と経過時間から確かめる。
重みの読込や推論は行わない。
別ディレクトリに出し、キューの進行や版の違いを確認する。掲載後に加わった run やキューの
行は、その研究の行だけを変える。

```bash
main=/home/kamimura/projects/optical-comm-lab
out=$(mktemp -d)
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/src"
export NLC_OUTPUTS_ROOT="$main/outputs" NLC_DATASET_ROOT="$main/datasets"
"$main/.venv-nlc/bin/python" -m optical_comm.forward.paper_summary --out "$out"
diff -ru reports/forward/paper "$out"
```

完了した教師の manifest を追跡していない研究は、理由を付けて未完了とする。
`$main/datasets/<dataset_id>/manifest.json` を `datasets/<dataset_id>/` へ写してから集計する。
