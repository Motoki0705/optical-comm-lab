# 論文条件での順方向伝搬（部分再現）

| 研究・run ID | 状態 | 終端電界 NMSE（研究9は CDC 後の ΔSNR、dB） |
| --- | --- | --- |
| 13 kno | 完了 | -3 dBm 4.6764、0 dBm 38.134、3 dBm 1256、6 dBm 65150（0.0035 未満 0/4 点）。上限停止、収束未確認 |
| 9 co_lstm | 完了 | 800 km X -0.47045、800 km Y -0.46956、1600 km X -0.79698、1600 km Y -0.81883（ΔSNR の絶対値が 0.5 未満 2/4 点） |
| 3 fdd_bilstm | 完了 | 0.1 mW/ch 0.00056725、0.25 mW/ch 0.00058379、0.5 mW/ch 0.00081851、1 mW/ch 0.0019713、2 mW/ch 0.0071683。上限停止、収束未確認 |

![原報・総説の値と独立 test での測定値](comparison.svg)

青丸が測定値、橙は原報・総説の上限または図3(b)の値。NMSE は無次元で、
全フレーム・両偏波の誤差エネルギーの和を精密 SSFM の電界エネルギーの和で割った。
左右は対数軸（ゼロを含む場合は線形）、中央は差の絶対値で、表と
[CSV](summary.csv) には符号付きのモデル − 精密 SSFM を残した。

## 比較の限界

[再現計画](../../../docs/forward/paper.md)に沿って伝送・教師・構成・学習・評価が
すべて一致した場合だけを条件一致と呼ぶ。今回は一部を復元して差を明記した部分再現。
全件で共通の Adam と正規化 MSE、学習 seed 0 を使用。validation の1段誤差で選んだ
重みで各電力2フレームの独立 test を評価する。ばらつきや差の原因は特定できない。
共通条件での順位付けには使わない。

- **13 KNO** は 28 GBd・16QAM、80 km × 20。単波・4 sps・全段共有を仮定し、
  分散傾斜を省略。共通の核・損失・学習率探索を用いた。抄録の正規化 MSE < 0.0035 に
  同一 ASE での累積電界 NMSE を併記。表Vの MSE 0.0033 は分母不明で比較不可。
  表IVの全段実乗算と表Vのパラメータ数は計数範囲・構成に差があり参考。
- **9 Co-LSTM** は 32 GBd・16QAM、0 dBm。系列長を 13000 から 16384 に変更。
  幅80、窓5または13、512出力ごとの状態リセットと共通 ASE 注入を仮定した。
  各距離で両端各1024シンボルを除外。総説 R §5.1.2 の SNR 差 < 0.5 dB は複数変調の目安。
  図4の無 ASE 累積 NMSE は原報の数値がなく、総説の nMSE < 0.02 と分けた。
- **3 FDD-BiLSTM** は図3(b)の5波・400 km・無 ASE、波長当たり5電力で全帯域を評価。
  第1段だけで学習。間隔を 49.998779296875 GHz に近似し PMD を省略。
  10 sps、幅80、γ=1.3 W⁻¹ km⁻¹ を仮定し、Smooth L1・300 epoch から共通の学習条件に変更。

## CSV と再生成

[原報値](../../../docs/forward/reported_values.csv)の全行を保持し、
対応点ごとに point と measured を追記。numeric_range は数値だけの照合で、
「<」は厳密な未満、「=」は記載値との一致、「≈」は許容幅不明として判定を保留する。
条件差や未確認事項があれば judgment は「参考」。機器差などは reason を参照。
対象外や記録なしは未実施、生成中・実行中・失敗・記録欠落は未完了、不整合は除外。
run_reason に理由を残し、全電力の検査を通るまで測定値を空欄にする。
run_id と dataset_id は計画上の識別子、git_commit は採用した実行の版。

リポジトリ直下で実行する。日本語フォント（Noto Sans CJK JP 等）が必要。
集計は全候補・全検証時点の電力別 NMSE から選択スコアを再計算する。
[追跡した manifest](../../../datasets/) と実行側の全分割・全電力の配列ハッシュを照合し、
test の HDF5 から分母の確認に使う配列だけを読み、ハッシュを検証する。
研究13は各段の教師出力 y と1段・累積の両記録、研究3・9は送信場 x と
スパン損失から求めた無 ASE の基準エネルギーを照合する。重みの読込や推論は行わない。
別ディレクトリに出し、キューの進行や版の違いを確認する。

```bash
main=/home/kamimura/projects/optical-comm-lab
out=$(mktemp -d)
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/src"
export NLC_OUTPUTS_ROOT="$main/outputs" NLC_DATASET_ROOT="$main/datasets"
"$main/.venv-nlc/bin/python" -m optical_comm.forward.paper_summary --out "$out"
diff -ru reports/forward/paper "$out"
```
