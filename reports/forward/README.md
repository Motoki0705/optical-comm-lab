# 光ファイバーの順方向伝搬をどこまで速く、正確に近似できるか

本報告は、共通条件の比較、未学習条件への汎化、論文条件の部分再現 13 件（[研究](#ledger) 2・3・4・6・7・8・9・10・11・12・13・14・15）をまとめた #78 の中間報告である。初版は PR #112 で、研究 2・4・6・7・8・10・11・12・14・15 は後から加えた。残る 2 件（研究 1・5）は計画と実装までを終え、掲載できる結果はまだない。

<a id="spectral-fix"></a>
> **FNO・KNO・S-SSFM＋FNO（K・L・T）は、層の不具合を修正したコードで計算し直した（2026-12-26）。** これらの方式は 640 シンボルの切り出しで学習し、評価では長いフレーム全体に適用する。初めの掲載値では、学習で一度も更新されない係数（周波数 0 の行列の虚部）が、評価のときだけ周波数 0 の近くの成分に掛かっていた（[#129](https://github.com/Motoki0705/optical-comm-lab/pull/129)）。共通条件と[未学習条件](#generalization)の K・L・T、論文条件の研究 6・12・13 は、すべて修正後の値である。初めの値は[修正前後の値](fourier_fix.md)に残した。残る誤差の一部は、原報の方式ではなく、最も近い周波数の行列を使うという本実装の決まりから生じる（[大きさ](../../docs/forward/README.md#モデル-b-の実装条件)）。

| 依頼書の「最終成果物」 | 掲載先 |
|---|---|
| 同じ距離・全電力の費用対精度図、同一 GPU 時間の図、下限と欠測 | [§1 結論と図](#figures)・[図の読み方](common/README.md) |
| 入力、設定、選択と独立 test、点の由来と CSV | [§2 試験系](#protocol)・[§3 全方式](#results)・[§4 負の結果](#errors) |
| 原論文条件の別集計、各研究の再現度と限界 | [§5 部分再現](#papers)・[§6 研究別の差](#ledger) |
| 誤差の累積と未学習条件への汎化 | [§4 連結誤差](#errors)・[§7 電力と距離](#generalization)・[§8 限界](#limits) |
| run ID、再生成、テスト結果、GitHub 統合状況 | [§9 再生成と検証](#verify)・[§10 統合](#github) |

<a id="figures"></a>
## 1. 結論と比較図

送信した光の複素電界から、1,600 km 先の両偏波の電界を予測した。基準は精密な分割ステップ・フーリエ法（SSFM）。受信処理に同じデジタル逆伝搬（DBP）を使い、基準とのずれを比べた。

**共通条件の固定 SSFM 8分割（F）は、3 電力のいずれでも学習型 17 方式すべてより固定 DBP 後の主指標の絶対誤差が小さかった。**
0 dBm の |ΔQ|、+3、+6 dBm の |ΔSNR| は順に **0.00615、0.0435、0.341 dB**。学習型で最小の電力符号付き Seq2Seq-FDD（R）は **0.00926、0.0605、0.462 dB** だった。

0 dBm の符号付き ΔQ の95%区間は F が [−0.158, +0.170]、R が [−0.155, +0.173] dB。どちらもゼロを含む。これは各方式と基準の差の区間であり、F と R の有意差は判断できない。順位は学習 seed 0 の点推定に限る。

[未学習条件](#generalization)でも 4 電力と 30 スパンの各点で F の主指標の絶対誤差は評価できた全学習型を下回り、+7.5 dBm の |ΔSNR| は F が 0.927 dB、学習型で最小の Seq2Seq-FDD（O）が 2.19 dB だった。

![全方式の実数乗算数と固定 DBP 後の絶対誤差。左は Q、右は SNR](common/complexity.svg)

左下ほど少ない乗算で基準に近い。横軸は対数で、FFT・特徴抽出を含む 1,600 km 全体の計算値。F は偏波シンボル当たり 59,040 回、R はその約 64.2 倍。○・△・□ は 0・+3・+6 dBm。左の × は Q が下限で差を決められない点を示す。

![同じ距離を同じ GPU で伝搬した時間と固定 DBP 後の絶対誤差](common/gpu.svg)

**同一 GPU で測った精密 SSFM 比の高速化率**は、電力順に F が 8.16、10.0、14.9 倍、R が 1.81、2.21、3.31 倍。Learned SSFM（S）は 0 dBm で 27.0 倍だが、+6 dBm の |ΔSNR| は 6.87 dB に達した。[共通 CSV](common/summary.csv) の A は 2–4 行、F は 17–19 行、R は 53–55 行、S は 47–49 行。計時範囲と測定日の差は §8 に示す。

![基準 BER を 4% に合わせたときの Q の絶対誤差。左は固定 DBP、右は CDC](common/loaded.svg)

追加雑音を使う補助試験でも、固定 DBP 後の |ΔQ| は全電力で F が R を下回った。CDC の +6 dBm は基準 BER が負荷前に目標を超え、比較できない。[図の読み方と区間の求め方](common/README.md)を参照。

K・L・T は、どれも F に及ばない。固定 DBP 後の主指標では、K は 3 電力とも、L は 0・+3 dBm で、非線形を計算しない線形（B）よりも基準から遠い。T は、補正する前の粗い 1 分割（C）より 3 電力とも基準に近い（0 dBm の |ΔQ| が 1.36 → 1.12 dB、+3・+6 dBm の |ΔSNR| が 6.03 → 4.88、13.9 → 12.4 dB）が、実数乗算は C の約 21 倍、F の約 4.6 倍である。

学習型のうち、20 段連結後の電界誤差エネルギーが基準の電界エネルギーを超えたのは、全電力の PINO（U）と 0 dBm だけの FNO（K）である。学習しない線形（B）も、+3 dBm で 1.78 倍、+6 dBm で 3.83 倍になる。K の誤差の大部分（検証フレームの 0 dBm で約 9 割）は、偏波ごとに一定の位相の回転である（[§4](#errors)）。一定の回転は受信処理で戻るので、K の電界 NMSE と受信後の差は対応しない。

K の +6 dBm は、固定 DBP 後の ΔSNR が −16.5 dB なのに、CDC 後では +2.43 dB になる。これは改善ではない。検証フレームの CDC 後では、K の非線形歪みのエネルギーは精密 SSFM の 0.57 倍と小さく、形も合わない（相関 0.26）。K と精密 SSFM の歪みの差は、エネルギーで精密 SSFM の歪みの 1.19 倍あり、非線形を全く計算しない場合（1 倍）より大きい。その B も、同じ +6 dBm の CDC 後の ΔSNR は +16.4 dB になる。

Transformer は学習途中に発散した。論文条件では、累積電界 NMSE が、KNO では全点で抄録の上限を、FNO では全点で抄録の上限（定義は未確認）と総説の目安の両方を超え、Co-LSTM は短い距離だけ目安内、FDD-BiLSTM は全点で原報値より誤差が大きかった。後から加えた S-SSFM＋FNO と DeepONet も、比較した全点で原報や総説の値に届かなかった。SENO も届かず、5 dBm の単一ファイバでは、学習した 80 km 以外の距離で誤差の電力が信号の 2〜4 倍になった。Seq2Seq-FDD の全帯域 NMSE は原報の 2.5 倍だった。Learned SSFM は CDC 後の SNR 差が 0.129 dB で原報の 0.5 dB 未満に入ったが、条件の多くは仮定で、学習しない 1 刻みの SSFM でも 0.527 dB だった。パラメータ符号化の平均 Q 誤差は、2 つの求め方のどちらでも原報の値を超えた。DBP 後の超過は、両系に同じ雑音を加えて求めた Q では主に学習範囲より低い電力によるが、受信した誤りから直接求めた Q では学習範囲内の 4.5〜6.0 dBm による（差は 0.10〜0.20 dB）。範囲内なら誤差が小さいとは言えない。CGAN の正規化 MSE は、原報の式が電力か振幅かが未確定である。200 km ではどちらで読んでも原報の値を超え、1,000 km では電力なら 1.24 倍、振幅なら 0.60 倍だった。PINO の 80 km 後のシンボル誤差は、増幅後の読み方では原報の基準（5×10⁻⁴ 未満が 95% 超）に入るシンボルが 0.1% 未満で、増幅前の読み方では 95.6〜99.9% だった。増幅前の基準は、検証フレームでは、−3・0 dBm なら非線形を計算しない線形伝搬でも満たせる。21 波の FDD-Transformer は、1,200 km の全帯域 NMSE が 0.527 で、同じ教師で学習した FDD-BiLSTM の 0.149 より大きく、総説が伝える 34% の改善とは逆の向きになった。主な理由は、5 波用の設定から借りた層の幅が 21 波には足りないことだと読め、2 つの方式の優劣は示さない。この 13 件は[部分再現](#papers)である。

<a id="protocol"></a>
## 2. 試験系と選択手順

- **伝送路**　[単一波長 DP-16QAM](../../configs/channel/sc_dp16qam_32gbd_20x80km.yaml)、32 GBd、4 サンプル/シンボル、80 km × 20。電力は両偏波合計。精密 SSFM は非線形位相上限 0.05°、距離上限 1 km。固定 DBP も電力順に各スパン 81、95、137 分割とした。
- **教師と分割**　精密 SSFM の各スパン入力と増幅器直前の出力を保存した。新たな増幅器雑音（ASE）はその後に足す。先にフレームを分け、窓はフレーム内で巡回させた。各電力で学習用に 8 フレーム、検証用に 2 フレームを使った。いずれも 16,384 シンボル。波形 test は 65,536 シンボルの 4 フレーム。受信評価はこれを含む 64 フレームで両端各 1,024 シンボルを除いた。
- **学習**　[事前規約 §5](../../docs/forward/README.md)と[設定](../../configs/forward/training/common.yaml)に従い、3 電力を混ぜ、方式ごとに重みを共有した。Adam で 1 更新当たり 4,096 シンボルを出力。学習率 0.003、0.001、0.0003 と窓・段数等の候補を各 2,000 更新で比較した。本学習は最大 40,000 更新または 45 分。1,000 更新ごとと各学習段階の終了時に検証し、8 回連続で改善しなければ停止した。
- **選択**　候補と最良の重み（best）は validation だけで選んだ。スパン型は電力別の 1 段 NMSE の常用対数の平均を最小化した。全区間の V は受信場 NMSE で同様に選び、W は固定 DBP 後の |ΔSNR| の平均で選んだ。best を読み直し、検証値の一致を確認してから独立 test を評価した。
- **主指標**　固定 DBP 後の精密 SSFM の誤りは各 32,505,856 ビット中、電力順に 137、0、0。基準だけでフレーム数を決めた。上限でも 100 誤りに届かなかった +3、+6 dBm は Q が下限のため、SNR 差を主に読む。ΔQ の区間はビット独立を仮定し、相関があると狭すぎる可能性がある。
- **時間**　GeForce RTX 5060 Ti で同期・ウォームアップ後の 5 回の中央値。`propagation_s` は送信場から最終増幅器後まで。乱数生成・転送、送受信処理と DBP を除く。`chain_s` は乱数生成・転送も含む。`propagation_speedup` は同電力の精密 SSFM の秒数を各方式の秒数で割った値。

<a id="results"></a>
## 3. 方式別の独立 test

[共通 CSV](common/summary.csv) は見出しを 1 行目と数える。Δ は方式 − 精密 SSFM（固定 DBP、追加雑音なし、dB）。秒数は 1 フレームの実測。複数値は 0 / +3 / +6 dBm 順。実数乗算は復元位置当たりの計算値で、全電力で同じ値は一つにまとめた。誤差と時間は有効数字 3 桁まで示す。

研究番号は §6 の一覧に対応する。H の「比較」は [Shi らの比較論文](../../docs/forward/ledger.md)の非分離版。G も同論文の構成を使う。学習型は全て派生版。更新・時間上限では収束を確認できず、早期停止も収束を保証しない。A〜F は学習を伴わない。

| 図 | 方式 | 研究 | 実数乗算（回） | ΔQ 0 | ΔSNR +3 | ΔSNR +6 | 伝搬（秒） | 停止・収束 | CSV 行 |
|---|---|---|---:|---:|---:|---:|---:|---|---:|
| A | 精密 SSFM | — | 540,840 / 633,240 / 910,440 | 0 | -1.31e-09 | +7.9e-11 | 1.29 / 1.57 / 2.34 | — | 2–4 |
| B | 線形 | — | 6,240 | -2.28 | -7.75 | -15.9 | 0.0144 / 0.0138 / 0.0144 | — | 5–7 |
| C | 固定 SSFM 1分割 | — | 12,840 | -1.36 | -6.03 | -13.9 | 0.0307 / 0.0292 / 0.0294 | — | 8–10 |
| D | 固定 SSFM 2分割 | — | 19,440 | -0.314 | -1.98 | -7.52 | 0.0517 / 0.0511 / 0.0515 | — | 11–13 |
| E | 固定 SSFM 4分割 | — | 32,640 | -0.0324 | -0.375 | -2.38 | 0.0869 / 0.0865 / 0.0869 | — | 14–16 |
| F | 固定 SSFM 8分割 | — | 59,040 | +0.00615 | -0.0435 | -0.341 | 0.158 / 0.157 / 0.157 | — | 17–19 |
| G | 非分離 BiLSTM | 1・比較 | 93,160,480 | -0.453 | -0.642 | -1.11 | 6.21 / 6.21 / 6.21 | 更新上限・未確認 | 20–22 |
| H | Transformer | 比較 | 61,753,480 | -10.6 | -11.4 | -11.5 | 9.28 / 9.29 / 9.28 | 早期停止・発散後に復元 | 68–70 |
| I | DeepONet | 7 | 1,070,180 | -7.17 | -10.1 | -12.6 | 0.203 / 0.218 / 0.191 | 更新上限・未確認 | 29–31 |
| J | SENO | 15 | 68,808,400 | -1.03 | -1.82 | -4.54 | 8.39 / 8.38 / 8.37 | 時間上限・未確認 | 59–61 |
| K | FNO | 6 | 253,408.125 | -8.43 | -11.2 | -16.5 | 0.187 / 0.218 / 0.184 | 更新上限・未確認 | 41–43 |
| L | KNO | 13 | 510,432.5 | -6.25 | -9.07 | -13.2 | 0.366 / 0.365 / 0.365 | 更新上限・未確認 | 44–46 |
| M | FDD-BiLSTM | 3 | 18,638,560 | -0.0437 | -0.428 | -1.71 | 2.21 / 2.22 / 2.22 | 更新上限・未確認 | 35–37 |
| N | FDD-Transformer | 8 | 11,853,160 | -3.94 | -5.56 | -6.76 | 1.38 / 1.39 / 1.38 | 早期停止・発散後に復元 | 38–40 |
| O | Seq2Seq-FDD | 10 | 3,819,697.5 | +0.0449 | -0.0618 | -0.534 | 0.706 / 0.71 / 0.697 | 転移込み上限・未確認 | 62–64 |
| P | Co-LSTM | 9 | 1,699,472.5 | -2.83 | -4.71 | -7.42 | 0.542 / 0.538 / 0.532 | 早期停止・未保証 | 26–28 |
| Q | OFDM Transformer（単一キャリア版） | 5 | 6,165,960 | -0.182 | -0.551 | -1.82 | 0.469 / 0.474 / 0.471 | 更新上限・未確認 | 50–52 |
| R | 電力符号付き Seq2Seq-FDD | 14 | 3,787,672.578125 | +0.00926 | -0.0605 | -0.462 | 0.714 / 0.711 / 0.707 | 転移込み上限・未確認 | 53–55 |
| S | Learned SSFM | 11 | 21,120 | -0.216 | -1.76 | -6.87 | 0.0478 / 0.048 / 0.0478 | 早期停止・未保証 | 47–49 |
| T | S-SSFM＋FNO | 12 | 272,168.125 | -1.12 | -4.88 | -12.4 | 0.222 / 0.226 / 0.229 | 更新上限・未確認 | 65–67 |
| U | PINO | 4 | 236,000 | -30.4 | -32.3 | -37.5 | 0.232 / 0.231 / 0.224 | 早期停止・非収束 | 56–58 |
| V | 直接 BiLSTM | 1 | 57,578,824 | -2.03 | -6.19 | -13.7 | 3.18 / 3.19 / 3.19 | 時間上限・未確認 | 32–34 |
| W | CGAN | 2 | 550,816 | -4.72 | -10.6 | -18.3 | 0.0655 / 0.066 / 0.0657 | 早期停止・未保証 | 23–25 |

[run ID と選択設定](common/README.md)から各点を追える。CSV には受信器別の ΔQ の区間・欠測理由、転送込みの時間、学習時間、追加 GPU メモリのピークも残した。

<a id="errors"></a>
## 4. 連結時の誤差と学習の停止

**正解を毎回入力したときの誤差だけでは、長距離の精度を予測できなかった。** 矢印の左は各段に正しい入力を与えた全段合算の正規化平均二乗誤差（NMSE）。右は推定出力を次段へ渡し、基準と同じ ASE を加えた 20 段目の NMSE。両方とも電界の誤差エネルギーを基準エネルギーで割った無次元量である。

| 方式 | 0 dBm | +3 dBm | +6 dBm |
|---|---:|---:|---:|
| K FNO | 0.0176 → 1.05 | 0.00971 → 0.319 | 0.0101 → 0.412 |
| L KNO | 0.0141 → 0.0739 | 0.00774 → 0.055 | 0.00612 → 0.0699 |
| U PINO | 0.256 → 1.01 | 0.243 → 1.03 | 0.235 → 1.41 |

出典は §3 の該当行の `one_step_nmse` と `chained_nmse_20`。U は正しい入力でも誤差が大きい。K・L の内訳は、学習後の重みで検証用の 1 フレームを計算して調べた（独立 test は使わない）。

- **左の値**　多くは、信号帯域（±0.55 Rs）の外の成分を出力しないことによる。K・L は、入力に含まれる前段までの ASE のうち帯域外の分を、毎段ほとんど落とす。周波数ごとの行列は帯域内だけにある。帯域内の誤差だけなら、0、+3、+6 dBm の順に K が 0.0036、0.0022、0.0047、L が 0.0002、0.0003、0.0009 である。
- **右の値、K**　0 dBm で約 9 割、+3・+6 dBm で 7〜8 割が、偏波ごとに一定の位相の回転（+6 dBm では振幅の縮小も含む）である。同じ向きの回転が段ごとに積み重なり、20 段目で X・Y 偏波が 0 dBm で 61°・54°、+3 dBm で 30°・27°、+6 dBm で −34°・−30° になる。偏波ごとに 1 つの複素係数を除くと、NMSE は 1.05、0.314、0.402 から 0.113、0.079、0.119 に下がる。一定の回転は受信処理で除かれるので、受信後の差を生むのはこの残りである。
- **右の値、L**　回転は 5° 以下で、同じ補正をしても 0.066、0.052、0.063 が残る。
- **最も近い行列を使う決まりの寄与**　学習と同じ長さの切り出しで計算すると、固定 DBP 後の ΔSNR は、L が −6.62、−9.05、−13.1 dB から −2.12、−3.62、−9.78 dB に、K が −9.05、−11.3、−16.5 dB から −7.03、−8.92、−15.2 dB に縮む。L では 0・+3 dBm の差の半分以上がこの決まりから生じるが、K では差の大部分が残る。T では変わらない。

- **PINO（U）**　Manakov 方程式の残差と入力境界誤差で学習した。validation の 1 段 NMSE は 26,000 更新で 0.255、0.242、0.235。3 電力の幾何平均が約 0.24 で頭打ちになり、34,000 更新で停止した。[解析解・位相符号・減衰のテスト](../../tests/forward/test_pino.py)で明確な実装誤りは見つからなかった。検証フレームの第 1 スパンでは、誤差が周波数で大きく違い、0 dBm の NMSE は |f| が 0〜0.1 Rs で 3%、0.1〜0.2 Rs で 37%、0.5〜0.55 Rs で 95% である。入力境界でも窓全体の 15% を復元できていない。この窓と 64 個の基底でも、正確な線形伝搬は表せる（窓の制限による NMSE は 0.014）。それらが学習を難しくしたかは試していない。論文条件の PINO（研究 4）は分散を学べたが、どの違いによるかは確かめていない（[比較](../../docs/forward/paper.md#研究4の結果と診断)）。非収束の原因は未特定。
- **Transformer（H・N）**　0 dBm の validation の 1 段 NMSE が、H は 5,000 → 6,000 更新で 0.00913 → 38.1、N は 11,000 → 12,000 更新で 0.000121 → 1.00 に急増した。いずれも最良値に戻らず、13,000、19,000 更新で停止した。評価には発散前の 5,000、11,000 更新の重みを読み直した。
- **SENO（J）と直接 BiLSTM（V）**　45 分に達し、それぞれ 35,302、4,982 更新で停止した。最後の検証が最良だった。追加学習による変化は不明。
- **Seq2Seq-FDD（O・R）**　第 1 段 38,277 更新に、その 4.5% を丸めた転移 1,722 更新を加え、39,999 更新となった。第 1 段を 1 回増やすと転移も 1 回増え、合計 40,001 回で上限を超える。

検証経過は `outputs/forward/common/<run ID>/train_log.jsonl` の `validation`、採用時点と再読込は `train_summary.json` の `best` と `reload_check` で確認できる。

<a id="papers"></a>
## 5. 論文条件の部分再現

![論文条件の測定値を原報・総説の値で割った比。15 研究を縦に並べ、横軸は対数。測定のある研究 2・3・6・7・9・10・11・12・13・14・15 に点がある。研究 4 は割合、研究 8 は改善率の比較で比を示せないと記し、ほかは未実施と記す](paper/comparison.svg)

点は独立 test の測定値を原報・総説の値（または上限）で割った比で、破線の 1 が原報・総説の値、左ほど誤差が小さい。以下の数値は、断りのない限り[論文条件 CSV](paper/summary.csv)の `study_id`（研究番号）と `point`（各項の括弧内）で引ける。各電力 2 フレーム（研究 4・14 は 4 フレーム）、学習 seed 0。原報の伝送・教師・構成・学習・評価条件が全て一致した例はない。条件は研究ごとに違い、図から方式の順位は付けられない。

- **研究13 KNO（`-3 dBm`、`0 dBm`、`3 dBm`、`6 dBm`）**　28 GBd、1,600 km。−3、0、+3、+6 dBm の終端電界 NMSE は 0.0720、0.0474、0.0374、0.0658。抄録の正規化 MSE < 0.0035 に入ったのは 0/4 点で、上限の 11〜21 倍だった。モデルの SNR は精密 SSFM より、CDC 後で 2.96、3.18、1.71、1.09 dB、固定 DBP 後で 3.24、5.02、7.55、13.3 dB 低い（SNR は CSV になく、下記の別掲にある）。単波と全段の重み共有を仮定し、分散傾斜を省略した。改良損失の式と分母は未確認。更新上限で停止した。
- **研究6 FNO（`学習電力の最大NMSE`、`学習電力の最大 CDC後`、`学習電力の最大 10段DBP後`。内挿・外挿も同様）**　単一偏波 16QAM、28 GBd、1,200 km、ASE あり。−3・0・+3 dBm で学習し、−5〜+5 dBm の 11 電力で試験した。終端電界 NMSE は 0.0216〜0.0877 である。抄録の MSE < 0.002（正規化の定義と ASE の有無は未確認）に入った点はない。総説は ASE ありを含む条件で 0.02 を十分下回ると書くが、これに入った点もなく、最小の +1・+2 dBm でも 0.02 を 8% 超える。SNR の差の絶対値は、CDC 後では +2〜+5 dBm の 4 点だけが抄録の 1 dB 以内（0.11〜0.86 dB）で、ほかの 7 点は 1.29〜2.98 dB。1 スパン 10 段の DBP 後では 3.05〜15.0 dB で、1 dB 以内の点はない。CDC 後の差は高い電力で小さくなるが、DBP 後の差は電力とともに広がるので、高い電力ほど正確とは言えない。層の幅・モード数・重みの共有は仮定で、原報の MSE と実効 SNR の定義は未確認。更新上限で停止した。
- **研究4 PINO（`-3 dBm 増幅後`・`-3 dBm 増幅前`、`0 dBm`・`3 dBm` も同様）**　単一偏波 16QAM、14 GBd、送信 OSNR 30 dB、80 km × 4。教師を使わず、方程式の残差と入力だけでスパンごとに学習した。80 km 後のシンボル誤差が 5×10⁻⁴ 未満の割合は、−3、0、+3 dBm の順に、増幅後で 0.058、0.058、0.012%、増幅前で 99.86、99.87、95.57%。原報は 95% 超で、スパン損失を戻すかを書いていない。図の振幅から増幅後を近い読み方とした。320 km の累積電界 NMSE は 0.0330、0.0193、0.0461。モデルの SNR は精密 SSFM より、CDC 後で 7.30、2.70、0.11 dB、1 スパン 10 段の DBP 後で 9.29、9.44、13.4 dB 低い（80 km の割合以外は CSV になく、下記の別掲にある）。網の大きさ、損失の重み、更新数は仮定。4 スパンとも更新上限で停止した。
- **研究9 Co-LSTM（`800 km X` など距離と偏波の 4 点）**　0 dBm、16QAM。CDC 後の ΔSNR は X、Y 順に 800 km で −0.4704、−0.4696 dB、1,600 km で −0.7970、−0.8188 dB。総説が複数変調で示す絶対差 0.5 dB 未満は 2/4 点。系列長を 13,000 から 16,384 シンボルに延ばした。原報の ASE 追跡式は未確認で、共通の ASE 注入を使った。無 ASE の NMSE（`800 km ASEなし`、`1600 km ASEなし`）は原報側の数値がなく比較できない。
- **研究3 FDD-BiLSTM（`0.1 mW/ch` から `2 mW/ch` の 5 点）**　5 波、400 km、ASE なし。全帯域 NMSE は全 5 電力で図3(b)の値を上回った。例えば 2 mW/波長では実測 0.00717、原報 0.00699。波長間隔を近似し、PMD を省略した。損失と予算を変更し、更新上限で停止した。
- **研究8 FDD-Transformer（`BiLSTM（全15段で学習）比`・`BiLSTM（第1段だけで学習）比`、Q 誤差は `CDC後 直接Q BiLSTM（全15段で学習）比` など）**　21 波、30 GBd、+2.5 dBm/波、1,200 km、ASE あり。同じ教師で学習した FDD-BiLSTM と比べた。1,200 km の全帯域の累積 NMSE は、Transformer が 0.527、全 15 スパンで学習した BiLSTM が 0.149、第 1 スパンだけで学習した BiLSTM が 0.323。Transformer の改善率は −253% と −63% で、総説が伝える 34% とは逆の向きになった。受信した誤りから直接求めた中央波の Q の誤差も、2 つの BiLSTM より、CDC 後で 9.53、5.90 dB、1 スパン 10 段の DBP 後で 9.05、5.74 dB 大きい（総説は 1.44 dB の改善）。モデルの SNR は精密 SSFM より、Transformer、BiLSTM（全 15）、BiLSTM（第 1）の順に、CDC 後で 15.93、4.56、9.04 dB、10 段の DBP 後で 18.32、7.39、11.47 dB 低い（NMSE の値と SNR は CSV になく、下記の別掲にある）。総説は改善率の定義、距離、受信方法、比較相手の学習スパンを書いていない。波長間隔、窓、層の幅は仮定。3 計画とも早期停止し、BiLSTM の 2 件は学習の途中で検証誤差が急増したため、その前の重みで評価した。
- **研究12 S-SSFM＋FNO（`800 km`、`1600 km`、`2400 km`。補正なしは `800 km 粗1段のみ` など）**　単波 64 GBd、0 dBm。各スパンを粗い SSFM 1 刻みで計算し、FNO で補正する。CDC 後の SNR 誤差は 800、1,600、2,400 km の順に 0.727、0.741、0.753 dB で、抄録の 0.1 dB 未満に入ったのは 0/3 点。補正なしの粗い 1 刻みは 0.727、0.740、0.750 dB で、補正の効果は見られなかった。変調は DP-16QAM と仮定した。原報の SNR の定義は未確認。早期停止した。
- **研究7 DeepONet（`-3 dBm`、`0 dBm`、`3 dBm`。1 スパンは `-3 dBm 80 km` など、SNR 差は `0 dBmの差`）**　単波 28 GBd（仮定）、800 km。−3、0、+3 dBm の累積電界 NMSE は 0.0446、0.0362、0.0329。最初の 1 スパンだけでも全電力で約 0.008 あり、抄録の MSE < 0.001 に入った点はない。0 dBm の CDC 後の SNR は精密 SSFM より 4.34 dB 低く、総説の差は 0.2 dB。原報の MSE の定義は未確認。更新上限で停止した。
- **研究15 SENO（`100・120 kmの最大`、`20 km`・`40 km`・`60 km`、`0〜10 dBmの最大`、相対劣化は `120 km`・`10 dBm`）**　単波 30 GBd、ASE なし。5 dBm・80 km で学習した重みを、別の距離と電力で評価した。80 km 超の最悪 NMSE は +5.66 dB（原報 −58.83 dB）、80 km 未満は +3.04〜+5.76 dB（原報 −65.05 dB 未満）、400 km の最悪値は 10 dBm の −1.82 dB（原報 −32.05 dB）。別に学習した基準に対する相対劣化は 120 km で 31.1 dB（原報は最大 2.70 dB）、10 dBm で 8.78 dB（原報 4.24 dB）。ただし基準自体の NMSE が −28.07 dB と −10.60 dB で原報から遠く、相対劣化の大小だけでは汎化の良し悪しを判断できない。3 計画とも 45 分の時間上限で停止し、収束は確認できていない。10 dBm の基準は学習中に出力が一定値になって戻らず、その前の更新 7,000 の重みを使った。
- **研究11 Learned SSFM（`800 km`。学習なしは `800 km 粗1段のみ`）**　単波 DP-16QAM、32 GBd、0 dBm（いずれも仮定）、800 km。1 スパン 1 刻みの SSFM の係数を、終端の電界だけを教師にして学習した。CDC 後の SNR と精密 SSFM の差は 0.129 dB で、原報の 0.5 dB 未満の範囲内だった。ただし学習しない同じ刻みの SSFM でも 0.527 dB で、0.5 dB との比較だけでは学習の効果をほとんど見分けられない。CDC 後の SNR 差が 0.5 dB 未満でも、電界の誤差が小さいとは限らない。共通条件の C（0 dBm）と S（+6 dBm）は、CDC 後の ΔSNR が −0.470、−0.458 dB でも、固定 DBP 後では −1.41、−6.87 dB だった（[共通 CSV](common/summary.csv) の 8、49 行）。今回の学習の効果は終端の電界 NMSE に表れ、学習なしの −24.5 dB から −30.2 dB に下がった。変調・速度・電力・スパン長と、SNR 差の距離・定義は原報で確認できていない。45 分の時間上限で停止した。約 20 倍の高速化は、比較相手の SSFM の設定が違い計時機器も未確認のため比べない。7 波は速度・間隔・電力が未確認のため実施していない。
- **研究10 Seq2Seq-FDD（`1200 km`）**　5 波、140 GBd、+8.5 dBm/波、ASE あり。1,200 km の全帯域 NMSE は 0.00927 で、原報 0.0037 の 2.5 倍だった。誤差は距離にほぼ比例して増え、途中で急に大きくなるスパンはない。中央波の CDC 後の SNR は精密 SSFM より 0.55 dB 低い（参考値）。差の原因は分かっていない。教師の刻み（10 m と原報の 5 m）で変わるのは約 11% までで、この差を説明しない。ほかに結果に影響しうる違いには、損失や学習率などの学習条件、訓練シンボル数、採取スパン、窓の余白、ASE の扱い、試験フレームの長さ（原報 250,000 シンボルに対し 16,800）がある。2 段の学習はどちらも更新数の上限で終わり、収束は確認できていない。
- **研究14 パラメータ符号化（`CDC後 雑音負荷Q`・`CDC後 直接Q`、`3段DBP後`・`10段DBP後` も同様）**　5 波、30 GBd、800 km、ASE あり。1.5〜6.05 dBm の 6 電力で学習し、−2〜+7 dBm の 19 電力で試験した。CDC 後、1 スパン 3 段 DBP 後、10 段 DBP 後の平均 Q 誤差は、原報が 0.06、0.04、0.04 dB。両系に同じ雑音を加えて求めた Q では 0.149、0.068、0.067 dB（平均に使えた電力は 16、19、19 点）、受信した誤りから直接求めた Q では 0.319、0.126、0.113 dB（11、6、6 点）だった。原報の Q の求め方と平均の取り方は未確認で、どちらも同じ量とは言えない。直接 Q は誤りが少ない低電力を除くため、最も悪い電力を含まない。雑音を加えた Q の差は、DBP 後は学習した電力の範囲で最大 0.053 dB で、平均の約 75% を範囲より低い −2.0〜−0.5 dBm の 4 点が占める。CDC 後は範囲内でも電力とともに増え、5.5 dBm で 0.389 dB になる。ただし、加えた雑音は範囲内でもモデルの誤差を小さく見せる。直接求めた Q の差は、範囲内の 4.5〜6.0 dBm の平均で 3 段 DBP 後 0.181 dB、10 段 DBP 後 0.152 dB あり、CDC 後は 5.5 dBm で 0.475 dB になる。低電力で雑音を加えた Q と SNR の差が大きい理由も、CDC 後に Q の差が大きい理由も分かっていない。教師の刻みの影響は SNR で最大 0.0003 dB と小さい。ほかの違いには、損失、学習量、変調の仮定、ASE の扱いがある。2 段の学習はどちらも更新数の上限で終わり、収束は確認できていない。
- **研究2 CGAN（`200 km −2 dBm 電力`・`200 km −2 dBm 振幅`など 8 電力、`1000 km 0 dBm 電力`・`1000 km 0 dBm 振幅`）**　単一偏波 16QAM、30 GBd、ASE あり。全区間を 1 回で写す。原報の正規化 MSE は、本文と図の軸が電力、図の説明が振幅で、どちらを計算したかは確定できない。200 km の 8 電力（−2〜+4.5 dBm）では、電力の正規化 MSE が 0.00227〜0.00617 で原報の 2.39〜2.98 倍、振幅が 0.00102〜0.00259 で 1.05〜1.37 倍だった。1,000 km・0 dBm では、原報 0.00925 に対して電力が 0.01144（1.24 倍）、振幅が 0.00551（0.60 倍）。精密 SSFM どうしで ASE だけを引き直しても、1,000 km では電力で 0.00942、振幅で 0.00468 の差が出る。これは雑音の寄与の目安で、誤差の下限ではない。SNR は精密 SSFM に対して、1,000 km の CDC 後で 1.66 dB 高く、固定 DBP 後で 7.06 dB 低い（SNR は CSV になく、下記の別掲にある）。CDC 後の SNR が高く出る主な理由は条件で違う（検証フレームでの内訳）。モデルの出力は ASE をほとんど含まず、200 km・−2 dBm では差のすべて、0 dBm では約 4 分の 3 がこれによる。200 km の +2・+4 dBm と 1,000 km では、CDC 後の非線形歪みのエネルギーが精密 SSFM の 0.91・0.73・0.73 倍と小さいことが主な理由である。固定 DBP は精密 SSFM の歪みを取り除くが、モデルのずれは残す。モデル自身の SNR も固定 DBP で上がる（1,000 km で 17.26 → 22.07 dB）が、精密 SSFM はそれ以上に上がる（15.60 → 29.13 dB）。更新上限で停止し、1,000 km の検証誤差は最後まで下がっていた。

研究 12・7 は、訓練フレームと検証フレームの誤差がほぼ等しく、どちらでも大きい。過学習の兆候はなく、学習不足の可能性が高い。その原因は分かっていない。原報の方式の限界を示す結果でもない。[診断の手順と数値](../../docs/forward/paper.md#研究12と7の結果と診断)を別掲した。

研究 6 と 13 は、訓練フレームと検証フレームの 1 スパンの誤差がほぼ等しく、過学習の兆候はない。検証フレームの終端電界 NMSE では、信号帯域の外の成分（主に ASE）だけで抄録の上限（研究 6 は 0.002、研究 13 は 0.0035）を超える。帯域内の誤差だけでも抄録の上限を超え（研究 6 は 0.0139〜0.0196、研究 13 は 0.0233〜0.0499）、その 35〜78% は、最も近い周波数の行列を使う本実装の決まりから生じる。研究 6 の帯域内の誤差は、総説の 0.02 は下回る。原報の方式の限界を示す結果ではない。[電力ごとの値、誤差の内訳、原報との違い](../../docs/forward/paper.md#研究6と13の結果と診断)を別掲した。

研究 4 は、0・+3 dBm では学習に使った 808 シンボルに合わせすぎている。第 1 スパンの帯域内 NMSE は、学習に使った信号の 0.0012、0.0018 に対し、使っていない信号では 0.0022、0.0048 だった。非線形歪みのうち信号のパターンで変わる分を精密 SSFM に回帰した係数（実部）は、第 1 スパンで、学習に使った信号の 0.52、0.64 に対し、検証フレームでは 0.09、0.08 である。ただし、この分の誤差は、学習に使った信号でも歪みそのものの 4.4 倍、1.3 倍あり、再現できたとは言えない。−3 dBm は歪みが小さく、判定できない。検証フレームの 10 段 DBP 後の SNR は、3 電力とも、非線形を計算しない線形伝搬より低い。+3 dBm の CDC 後の差が 0.11 dB と小さいのは、モデルの出力に含まれる歪みのエネルギーが精密 SSFM の歪みと同じくらい（検証フレームで 1.04 倍）だからである。歪みの形は合わず（相関 0.12）、モデルと精密 SSFM の差は、エネルギーで精密 SSFM の歪みの 1.90 倍ある。原報の方式の限界を示す結果ではない。[2 つの読み方、誤差の内訳、共通条件の PINO との違い](../../docs/forward/paper.md#研究4の結果と診断)を別掲した。

研究 8 が逆の向きになった主な理由は、仮定した層の幅だと読める。Transformer の幅 80 は、比較論文が 5 波に使った値である。21 波では 1 シンボルが 84 個の実数を持ち、最初の層を通るときに信号の一部が失われる。検証フレームの 3 スパン（第 1・8・15）で、最初の層の出力から入力を全スパン共通の係数で線形に復元したときに残る誤差は 0.080〜0.085 で、Transformer の 1 スパンの電界 NMSE 0.088〜0.093 に近い。学習率と窓を変えた 2,000 更新の候補でも、検証の 1 スパンの電界 NMSE は 0.086 より下がらなかった。ただし、最良の学習率 0.003 は、試した中で最大の値である。幅を広げた学習は試していない。3 つの網はどれも、非線形による平均の回転は学んだが、信号のパターンで変わる歪みは学んでいない。検証フレームでは、線形伝搬に一定の位相の回転を足しただけの、学習を含まない計算のほうが、1 スパンでも 1,200 km の累積でも電界 NMSE が小さい（1,200 km で 0.052。Transformer は 0.525、BiLSTM は 0.147 と 0.329）。Transformer と BiLSTM の優劣も、原報の方式の限界も示さない。[誤差の内訳、学習の経過、窓の影響](../../docs/forward/paper.md#研究8の結果と診断)を別掲した。

研究 15 は再現できなかった。検証フレームでは、4 段で学習した 2 計画の誤差は 4 段の倍数だけで小さく、6 段で学習した計画では 6 段の倍数だけで小さい。偶数段の誤差は、偏波と位相の固定した回転を 1 つ除くと大きく減る（6 段の計画の 40 km で 2.92 → 0.0011）。最後の段だけに教師を置くと、その段数で 1 に戻る回転が各段に残っても損失に表れない、と読める。1 段だけの誤差は計画によって違い、周波数で変わる回転や、回転以外のずれも含む。400 km での電力による違いは、この読み方では説明できず、調べていない。主論文の全文は未入手で、20 km の段、最後の段だけの教師、位置を知らない損失補償済みの共有段はいずれも仮定である。原報の方式の限界を示す結果ではない。[診断の手順と数値](../../docs/forward/paper.md#研究15の結果と診断)を別掲した。

研究 11 は原報の数値の範囲に入ったが、条件の多くが仮定なので「再現（条件一致）」ではない。研究 10 は原報の値に届かなかったが、原報の方式の限界を示す結果ではない。どちらも 1 電力だけの試験である。[学習の経過、スパン別の誤差、原報との違い](../../docs/forward/paper.md#研究11と10の結果)を別掲した。

研究 14 も原報の値に届かなかったが、原報の方式の限界を示す結果ではない。訓練と検証の 1 段 NMSE はほぼ同じで、過学習の兆候はない。[2 つの Q の意味、電力の区分ごとの誤差、原報との違い](../../docs/forward/paper.md#研究14の結果)を別掲した。

研究 2 は、訓練フレームと検証フレームの電力の正規化 MSE がほぼ等しく、過学習の兆候はない。200 km・−2 dBm では、電力の正規化 MSE の半分以上が精密 SSFM 側の ASE によるもので、検証フレームでは非線形を省いた線形伝搬のほうが小さい値になった。200 km の +2・+4 dBm と 1,000 km で非線形歪みが小さくなる理由は確かめていない。原報の方式の限界を示す結果ではない。[2 つの読み方、電力ごとの値、受信後の内訳、原報との違い](../../docs/forward/paper.md#研究2の結果)を別掲した。

「範囲内」は記載された数値条件を満たすことだけを示す。条件差のある点は「参考」とし、差の原因や原報の成否は断定しない。[個々の値、仮定と判定方法](paper/README.md)を別掲した。

<a id="ledger"></a>
## 6. 研究別の再現度と未確認事項

番号は[台帳の一覧](../../docs/forward/ledger.md)に従う。2026年12月24日の[合意](../../docs/forward/paper.md)により、論文条件での再現は全 15 研究を対象とする。研究 2・3・4・6・7・8・9・10・11・12・13・14・15 は実施済みで、残る 2 件の完了まで #78 は開いたままとする。共通欄の英字は全て派生版。表の差は各方式を共通条件へ移した際の主な変更を示す。

| 研究 | 共通（派生） | 論文条件 | 原報からの主な変更 | 未確認事項 |
|---|---|---|---|---|
| 1 Wang 直接 BiLSTM | G・V | 未実施 | OOK・PAM4 直接検波から両偏波コヒーレントへ。G はスパン単位、V は全区間 | 窓と層幅、ASE 処理 |
| 2 Yang CGAN | W | 部分再現 | 単偏波から両偏波へ。雑音込みの受信場を生成 | 条件ごとの訓練量の換算 |
| 3 Yang FDD-BiLSTM | M | 部分再現 | WDM から単波へ。入力次元を縮小 | 全構成の隠れ幅と学習量 |
| 4 Song PINO | U | 部分再現 | 単偏波 NLSE と段間転移から両偏波 Manakov と重み共有へ | 基準の刻み、最適化の詳細 |
| 5 N. Zhang OFDM Transformer | Q | 未実施 | 単偏波 CO-OFDM から両偏波単一キャリアへ | 原報の図と本文で Encoder／Decoder が不一致 |
| 6 He FNO | K | 部分再現 | 単偏波 28 GBd から両偏波 32 GBd へ | モード数、幅、教師の採取段 |
| 7 X. Zhang DeepONet | I | 部分再現 | 単波・固定距離の構成に限定 | 会議版と論文版の対応、出力結合 |
| 8 Shi FDD-Transformer | N | 部分再現 | 21 波の系から単波へ。比較論文の構成を移植 | 波長間隔、採取段、層の幅、ヘッド数 |
| 9 Zheng Co-LSTM | P | 部分再現 | 8 から 4 サンプル/シンボルへ。電力を混合 | 局所窓と幅、ASE 追跡式 |
| 10 Shi Seq2Seq-FDD | O | 部分再現 | 多波長 140 GBd から単波へ。窓を短縮 | 転移時の余白、損失と学習量 |
| 11 Zheng Learned SSFM | S | 部分再現 | 終端教師による全段一括学習からスパン教師へ | 学習係数の共有則と近傍長 |
| 12 T. Zhang S-SSFM＋FNO | T | 部分再現 | 単波 32 GBd で粗い SSFM を補正 | 元の分割数、FNO が出力する量 |
| 13 Yi KNO | L | 部分再現 | 28 から 32 GBd へ。共通の核と損失を使用 | 入力配置、モード数、改良損失 |
| 14 Shi パラメータ符号化 | R | 部分再現 | 多変数から電力のみの符号化へ | 統合版の条件の組合せ |
| 15 Teng SENO | J | 部分再現 | スパン教師で局所写像を学習 | 局所段長、窓の単位と出力数 |

<a id="generalization"></a>
## 7. 未学習条件への汎化

[共通条件の学習](../../configs/forward/training/common.yaml)は 20 スパン、0・+3・+6 dBm に限定した。best を固定し、汎化用の 4 フレームで学習電力も測り直した。§3 の 64 フレームと混ぜない。以下は固定 DBP 後、追加雑音なしの点推定である。

### 未学習の電力と距離での受信誤差

精密 SSFM からの絶対差（dB）。C〜F は固定 SSFM の各スパンの分割数。各条件で誤差が小さい学習型 2 方式を併記した。[全方式の表と図](generalization/README.md)には学習電力を含む全点を載せた。

| スパン・電力 | 指標 | C 1分割 | D 2分割 | E 4分割 | F 8分割 | 学習型の上位 2 方式 | CSV 行 |
|---|---|---:|---:|---:|---:|---|---:|
| 20・−3 dBm | ΔQ | 0.216 | 0.0449 | 0 | 0.0034 | M 0.0186、S 0.0236 | 2–23 |
| 20・+1.5 dBm | ΔSNR | 3.16 | 0.807 | 0.138 | 0.0161 | O 0.0262、R 0.0303 | 46–67 |
| 20・+4.5 dBm | ΔSNR | 9.75 | 4.21 | 0.99 | 0.124 | R 0.155、O 0.173 | 90–111 |
| 20・+7.5 dBm | ΔSNR | 18.2 | 11.5 | 4.91 | 0.927 | O 2.19、R 2.21 | 134–155 |
| 30・+3 dBm | ΔSNR | 6.06 | 2 | 0.385 | 0.0472 | R 0.0858、O 0.103 | 156–177 |

出典は [summary.csv](generalization/summary.csv)。見出しを 1 行目とし、`n_spans`、`power_dbm`、`method` で引ける。`dbp_delta_q_status` が `measured` なら `dbp_delta_q_db`、ゼロ誤りで Q が下限なら `dbp_delta_snr_db` を使った。−3 dBm の E は ΔQ が 0 でも ΔSNR は −0.00657 dB。学習型で最小の FDD-BiLSTM（M）を含め、E・F・M の ΔQ の 95% 区間は全てゼロを含む。

- **内挿**　+1.5、+4.5 dBm では、学習型 17 方式の |ΔSNR| はいずれも隣り合う学習電力での値の間にあった。4 分割より小さかったのは+1.5 dBm で O・R、+4.5 dBm で G・M・O・Q・R。8 分割を下回った方式はなかった。
- **低電力への外挿**　0 → −3 dBm で |ΔQ| が増えたのは J・O・R。SENO（J）は 1.08 → 23.0 dB と悪化した。O・R は 0 dBm で同じ誤り数から ΔQ が 0 となり、−3 dBm では絶対差が 0.0324、0.0307 dB だった。|ΔSNR| も増えたのは J・O だけである。
- **高電力への外挿**　+6 → +7.5 dBm で全学習型の |ΔSNR| が増えた。Seq2Seq-FDD（O）は 0.532 → 2.19 dB、電力符号付き（R）は 0.461 → 2.21 dB。4 分割より小さかったのは G・M・O・R。電力符号による一貫した優位は見られなかった。
- **FNO（K）・KNO（L）・S-SSFM＋FNO（T）**　非線形を計算しない線形（B）と比べると、K は −3〜+6 dBm の 20 スパンと 30 スパンで基準から遠く、+7.5 dBm だけ近い（19.3 と 20.0 dB）。L は −3〜+3 dBm の 20 スパンと 30 スパンで遠く、+4.5〜+7.5 dBm で近い。L の |ΔSNR| は、隣り合う電力の間では +6 → +7.5 dBm で最も大きく増えた（13.2 → 19.5 dB）。T を補正前の 1 分割（C）と比べると、−3 dBm だけ遠く（|ΔQ| 0.296 と 0.216 dB）、ほかの条件では全て近い。

### 20 スパンから 30 スパンへの延長

![+3 dBm のスパン別連結電界 NMSE。縦軸は対数、点線は学習距離](generalization/distance.svg)

+3 dBm で全区間型 V・W を除く 20 方式を比較した。**ASE ありの連結電界 NMSE は全方式で 20 段目から 30 段目まで毎段増えた。** 30 スパンで固定 4 分割より |ΔSNR| が小さい学習型は R と O だけだった。R は終端の電界で F より小さい誤差を示したが、固定 DBP 後の |ΔSNR| では F が小さかった。波形誤差と受信誤差の順位は一致しない。

| 方式 | 20 段 | 25 段 | 30 段 | 20〜30 段の CSV 行 |
|---|---:|---:|---:|---:|
| F | 0.0003245 | 0.0004189 | 0.0005188 | 2941–2951 |
| O | 0.000244 | 0.000354 | 0.0005595 | 3211–3221 |
| R | 0.0001924 | 0.000279 | 0.0004102 | 3301–3311 |
| K | 0.3201 | 0.4717 | 0.6427 | 3091–3101 |
| L | 0.05493 | 0.07906 | 0.1071 | 3121–3131 |
| T | 0.02111 | 0.0271 | 0.03336 | 3361–3371 |
| U | 1.028 | 1.137 | 1.241 | 3391–3401 |

[spans.csv](generalization/spans.csv) の `n_spans=30`、`power_dbm=3` から、各 `method` の `span` ごとの `nmse` を読んだ。表は受信誤差が小さかった F・O・R、計算し直した K・L・T、学習型で誤差が最大の U。20 段より 30 段の |ΔSNR| が小さいのは U だけで、30 段でも 30.5 dB ある。K・L・T の |ΔSNR| は 20 段の 11.2、9.06、4.87 dB から、30 段で 12.5、10.5、4.91 dB に増えた。初めの掲載値で L に見えた 30 段までの急増は、層の不具合によるもので、修正後の評価では起きない（[比較](fourier_fix.md#未学習条件)）。

<a id="limits"></a>
## 8. 既知の限界と残課題

- **結論の範囲**　共通条件は学習 seed 0 のみ。収束を確認できない方式があり、PINO の非収束の原因も不明。現時点で論文条件の結果があるのは研究 2・3・4・6・7・8・9・10・11・12・13・14・15 の 13 件のみで、これも学習 seed 0 だけである。研究 8・10・11 は 1 電力・1 距離、研究 14 は 1 距離の比較に限り、研究 2 の 1,000 km は 1 電力だけである。汎化の評価は各条件 4 フレームに限る。初期値や標本を変えた場合の順位は未確認。
- **雑音の対比較**　原則として同じ送信系列と同じ ASE を使う。例外は CGAN（W）。独立な潜在乱数から雑音込みの受信場を生成するため非対比較となる。受信場 NMSE は参考値。線形伝搬からの残差分布は `metrics.json` の `linear_residual_quantiles` にある。[潜在乱数](../../src/optical_comm/forward/surrogate.py)のストリーム番号 3 は直接記述され、[共通の乱数定数](../../src/optical_comm/simulation/pipeline.py)に今後加える番号との重複に注意を要する。
- **計時**　[固定 SSFM](../../src/optical_comm/simulation/fiber/ssfm.py)は直前の長さの線形伝達関数だけを保存し、長さが変わるたびに計時中に作り直す。[Learned SSFM](../../src/optical_comm/forward/models/ssfm.py)は[計時前](../../src/optical_comm/forward/timing.py)に生成する。実測の差にはこの実装差も含まれる。K・L・T の秒数は、修正後の再計算（2026-12-26）で測り直したので、他の方式とは測定日が違う。実数乗算数は変わらない。K の +3 dBm は 5 回の値が 0.195〜0.232 秒と散らばり、中央値は初めの掲載値 0.178 秒より 23% 長い。ASE の生成と転送を含む `chain_s` も 0.743 秒から 1.00 秒に延びた。原因は不明である。約 30 秒ごとの GPU の記録で他のプロセスが見えたのは、K の再計算が 44 回中 3 回、L が 41 回中 16 回、T が 37 回中 0 回で、K の +3 dBm の計時の近くにはない。残る 8 点の違いは、`propagation_s` で 5% 以内、`chain_s` で 1.5〜18% である。
- **物理基準の実行 ID**　[runner](../../src/optical_comm/forward/runner.py) の `metrics.json` だけからはホストの Invocation ID を復元できない。§9 の手順で実行時に記録する。実行表か物理基準 CSV が欠けると、精密 SSFM を参照する学習型も含めて全 69 行が除外される。
- **再生成時の由来**　[教師生成](../../src/optical_comm/forward/data.py)は HDF5 が欠けた場合、再生成して配列ハッシュを照合した後、manifest の該当ファイルの生成日時と生成環境を更新する。既存ファイルの照合だけなら更新しない。[基準受信シンボルのキャッシュ](../../src/optical_comm/forward/runner.py)の鍵はデータセット ID・電力・受信器。コード版を含まないため、受信処理を変更する際は旧版の再利用に注意が要る。
- **PINO の学習時間**　学習版 `616e925` は #94（F8d）の異常終了時の部分計時修正を含まない。修正後の[学習器](../../src/optical_comm/forward/train.py)も例外処理中に CUDA イベントの同期や経過時間取得が失敗すると、元の例外をそのまま再送出できない可能性がある。これはコード上の懸念で、今回の実行は早期停止で完了した。

<a id="verify"></a>
## 9. 入力、再生成と検証

**保存済みの結果を比較する場合**はリポジトリ直下から次の手順を使う。各手順は `mktemp -d` で別の出力先を作る。集計先に収録済みのディレクトリを指定しない。

| 系統 | 集計 CLI（`python -m optical_comm.forward.` に続く部分） | 比較対象と手順 |
|---|---|---|
| 共通 | `summary --out "$out"` | [summary.csv と正規化した SVG](common/README.md) |
| 論文 | `paper_summary --out "$out"` | [summary.csv、比較図、生成される README](paper/README.md) |
| 汎化 | `generalization summarize --out "$out"` | [電力別・段別 CSV と SVG を比較](generalization/README.md) |

**生成・学習・評価の記録**は main チェックアウトの `outputs/forward/` 以下にある。共通の物理基準は `d4ded33`、学習型は `616e925`（計算し直した K・L・T は `b80fdab`）、論文条件は研究 3・9 が `26ea59a`、研究 7・15 が `3c5de7a`、研究 6・12・13 が `b80fdab`、研究 2・4・10・11・14 が `650ade9`、研究 8 が `7aaa424`。データは [datasets](../../datasets/) の `<dataset_id>/manifest.json` で seed、配列ハッシュ、生成条件を追える。共通の受信評価には `q_dataset_id` も使う。

- **共通**　[方式別の run ID](common/README.md) と [設定](../../configs/forward/model/) を参照。物理基準は `invocation` から `common/run_log.md` の単位名を引ける。新規実行の手順を下に示す。
- **論文**　[実行手順](../../docs/forward/paper.md)の `forward.paper --plan <run_id>` に `generate`、`train` を順に指定する。`train` は独立評価まで含む。[設定](../../configs/forward/paper/)と `paper/<run_id>/config.json` を照合する。
- **汎化**　`generalization/<方式>/<条件>/metrics.json` に記録した。実行コマンドは下記に示す。以上のモジュール名には `python -m optical_comm.` を付ける。
- **点の確認**　共通・論文の電力別記録は各 run の `p*dBm/metrics.json`。波形、非線形残差、ASE 有無別の連結誤差、受信器別 BER・Q・SNR、計時のうち各方式に該当する指標を保存した。基準のフレーム数の決定は `common/q_frames.json` に残る。

**照合結果（`c278d7d`）**　保存記録から再集計し、共通 CSV の 69 行は改行コードをそろえて一致し、論文 CSV の 74 行は収録版と完全に一致した。共通図は日時・描画 ID・行末空白を正規化して一致し、論文図と論文 README も一致した。§3 の全方式の計算量・差・秒数・停止理由、§4 の NMSE と停止時点、§5 の比較点を CSV と学習記録に照合した。`CUDA_VISIBLE_DEVICES="" python -m pytest -m "not gpu"` は 806 件合格、5 件選択外。K・L・T の 9 行を更新した共通 CSV と 3 つの図も、同じ手順で収録版（`7bd371e`）と一致した。

全 15 研究の比較点を並べた現在の論文 CSV は 261 行で、うち 128 行は結果を載せていない 2 件の比較点である。掲載した 18 計画の保存記録とキュー記録だけから再集計した CSV・図・README は、収録版（`ed6fdcb`）と完全に一致した。研究 6・12・13 の古い run は `outputs/forward/superseded/paper/` の `fno-650ade9`・`ssfm_fno-3c5de7a`・`kno-26ea59a` にある。研究 12・13 の初めの掲載版を再集計するには、`56add2e` のチェックアウトで、[共通条件の手順](common/README.md#old-runs)と同様に、これらを元のパスに見せ、古いキュー記録だけを使う。実行中の研究があると、その研究の行の状態は集計した時刻で変わる。

### 共通条件を空の出力先から実行する場合

掲載時はリードが systemd の 18 個の Invocation ID を `common/run_log.md` に記録した。同ログの「物理基準 18 組の完了」と「集計表と再生成」によると、当時は Git 管理外の `common/tmp/summarize_physics.py` でこの表と `q_frames.json`、各組の `metrics.json` を照合し、`physics_summary.csv` を作った。

以下は新規実行の手順。main で [手順 §3](../../docs/forward/README.md) の環境設定と教師・Q 用データの生成を先に済ませる。Q は本報告で決定済みの 64 フレームを使う。物理基準は 1 方式・1 電力ずつ実行する。systemd のユーザーサービス内で実際の ID を読み、成功時に単位名と対にして記録する。既存の結果がある場合は上の再集計手順を使う。

```bash
(
set -eu
wave=fwd_sc_dp16qam_32gbd_20x80km-b0a21cf13978
q=fwd_sc_dp16qam_32gbd_20x80km_q64-438f34ab7fb0
root="$NLC_OUTPUTS_ROOT/forward/common"
mkdir -p "$root"
test ! -e "$root/run_log.md" && test ! -e "$root/physics_summary.csv" || exit 1
printf '| 単位名 | Invocation ID |\n|---|---|\n' > "$root/run_log.md"
for method in precise linear ssfm1 ssfm2 ssfm4 ssfm8; do
    for p in 0 3 6; do
        unit="fwd78-physics-$method-p$p"
        systemd-run --user --wait --pipe --collect --unit="$unit" --working-directory="$M" \
            /bin/bash -seu -- "$unit" "$method" "$p" "$wave" "$q" \
            >> "$NLC_OUTPUTS_ROOT/logs/$unit.log" 2>&1 <<'JOB'
export PYTHONPATH="$PWD/src" NLC_OUTPUTS_ROOT="$PWD/outputs" NLC_DATASET_ROOT="$PWD/datasets"
[[ $INVOCATION_ID =~ ^[0-9a-f]{32}$ ]]
"$PWD/.venv-nlc/bin/python" -m optical_comm.forward.runner --dataset "$4" \
    --methods "$2" --powers "$3" --track common/physics --q-dataset "$5" --device cuda
printf '| `%s` | `%s` |\n' "$1" "$INVOCATION_ID" >> "$NLC_OUTPUTS_ROOT/forward/common/run_log.md"
JOB
    done
done
CUDA_VISIBLE_DEVICES="" "$python" -m optical_comm.forward.summary --index-physics
for spec in configs/forward/model/*.yaml; do
    method=$(basename "$spec" .yaml)
    "$python" -m optical_comm.forward.train --config "$method" --dataset "$wave" \
        --track common --device cuda --evaluate --q-dataset "$q" \
        >> "$NLC_OUTPUTS_ROOT/logs/fwd78-train-$method.log" 2>&1
done
out=$(mktemp -d)
CUDA_VISIBLE_DEVICES="" "$python" -m optical_comm.forward.summary --out "$out"
echo "$out"
)
```

[`--index-physics`](../../src/optical_comm/forward/summary.py) は 18 組の ID の過不足・重複と、評価記録の伝送条件・乗算数・受信指標・計時を検査し、`physics_summary.csv` を新規作成する。最後の集計で CSV・実行 ID・評価記録を再照合する。`$out/summary.csv` の 69 行すべてで `exclusion_reason` が空であることを確認する。新規実行では ID、計時や時間上限までの更新数が変わり得る。

### 汎化の実行記録

実行版は `3314732`。FNO・KNO・S-SSFM＋FNO は、同じデータを使い、`4ff5d4f` で 2026-12-26 に評価し直した（`outputs/logs/fwd78-generalization-rerun.json`、24 条件、671 秒、終了コード 0）。このとき精密 SSFM の結果は、初めの評価のものと全て一致した。20 スパンの [`fwd_generalization_20x80km-64c3d4c02869`](../../datasets/fwd_generalization_20x80km-64c3d4c02869/manifest.json) と 30 スパンの [`fwd_generalization_30x80km-b80025f9e328`](../../datasets/fwd_generalization_30x80km-b80025f9e328/manifest.json) の各 manifest に配列別の SHA-256 を収録した。評価時は HDF5 の配列を検証し、集計時は収録版と実行側の manifest を照合する。`outputs/logs/fwd78-generalization.json` の `command_seconds` は生成 333 秒、評価 7,683 秒。ともに終了コード 0。評価はホストメモリ確保のため 1 回再試行し、待ち時間は 121 秒だった。伝搬単体の計時とは区別する。

以下は main での GPU 実行時のコマンド。`lead memory` の指定はホストメモリ（生成 4 GiB、評価 5 GiB）。GPU の排他は各 CLI が共有の `outputs/.gpu.lock` で行う。評価と集計は、[重みの一覧](../../configs/forward/generalization_checkpoints.yaml)にある方式ごとの学習の版・評価の版と一致しない記録があると停止する。保存済みの結果を読む場合は最後の CPU 集計だけを使う。

```bash
M=/home/kamimura/projects/optical-comm-lab
cd "$M" && test "$(git branch --show-current)" = main || exit 1
export PYTHONPATH="$M/src" NLC_OUTPUTS_ROOT="$M/outputs" NLC_DATASET_ROOT="$M/datasets"
py="$M/.venv-nlc/bin/python"
lead memory --gib 4 -- "$py" -m optical_comm.forward.generalization generate --device cuda &&
lead memory --gib 5 -- "$py" -m optical_comm.forward.generalization evaluate --device cuda
```

[CPU 集計と図の再生成](generalization/README.md)は、作業ツリーのルートで環境を設定し、`CUDA_VISIBLE_DEVICES="" "$py" -m optical_comm.forward.generalization summarize --out "$out"` で CSV・SVG・PNG を新しい一時ディレクトリに出す。`--methods` で一部だけを集計する場合は、掲載先と異なる `--out` を必ず指定する。

**汎化の照合結果（`5efae81`）**　集計器の重み・検証値・実行版・受信基準・誤差エネルギーの検査を通過した。条件別 176 行（完了 174、対象外 2）とスパン別 3,400 行を実行記録と照合した。§7 の順位・内挿と外挿の比較・段ごとの増加は丸め前の値で確認した。CPU テストは 806 件合格、GPU 対象 5 件は選択外。3 方式を更新した現在の CSV と図も、上の手順で収録版と一致した。初めの掲載版は、[古い記録を見せるシェル](generalization/README.md#old-runs)の中で、`56add2e` のコードから同じファイルを再生成できることを確かめた。

<a id="github"></a>
## 10. GitHub への統合

[親 #78](https://github.com/Motoki0705/optical-comm-lab/issues/78) と[学習モデル #82](https://github.com/Motoki0705/optical-comm-lab/issues/82) を含む #78〜#82 は全件 OPEN（2026-12-25 確認）。
[基盤 #79](https://github.com/Motoki0705/optical-comm-lab/issues/79) は #83、[教師 #80](https://github.com/Motoki0705/optical-comm-lab/issues/80) は #84、[評価 #81](https://github.com/Motoki0705/optical-comm-lab/issues/81) は #85、学習モデル #82 の実装は #86 で統合済み。

順方向と関連運用の PR を示す。`gh pr list` と Git のマージ履歴を照合した。日付は日本時間。

| PR | マージ日 | 題名 | マージ版 |
|---|---|---|---|
| [#83](https://github.com/Motoki0705/optical-comm-lab/pull/83) | 2026-12-20 | 順方向 F1: スパンを差し替えられる基準伝搬と15研究の台帳 | `6f51473` |
| [#84](https://github.com/Motoki0705/optical-comm-lab/pull/84) | 2026-12-20 | 順方向 F2: 各スパンの入力と EDFA 前出力の固定教師データ | `6a6295a` |
| [#85](https://github.com/Motoki0705/optical-comm-lab/pull/85) | 2026-12-20 | 順方向 F3: 物理基準・精密 SSFM との比較評価・計数・計時 | `f10e37e` |
| [#86](https://github.com/Motoki0705/optical-comm-lab/pull/86) | 2026-12-20 | 順方向 F4a: 学習型スパン代理（BiLSTM・Transformer・Seq2Seq-FDD）と学習器 | `b84368b` |
| [#87](https://github.com/Motoki0705/optical-comm-lab/pull/87) | 2026-12-20 | 順方向 F4b: Learned SSFM・S-SSFM＋FNO・KNO・FNO・DeepONet・Co-LSTM | `633f07f` |
| [#88](https://github.com/Motoki0705/optical-comm-lab/pull/88) | 2026-12-20 | 順方向 F5: 教師生成の完了と Q 評価フレーム数の決定 | `1fd32ce` |
| [#89](https://github.com/Motoki0705/optical-comm-lab/pull/89) | 2026-12-21 | forward: datasets and outputs in the main checkout; tracked manifests | `7ad34de` |
| [#90](https://github.com/Motoki0705/optical-comm-lab/pull/90) | 2026-12-21 | ops: mirror the forward datasets and results to E: | `114ad8c` |
| [#91](https://github.com/Motoki0705/optical-comm-lab/pull/91) | 2026-12-21 | forward: OFDM Transformer, power-coded Seq2Seq-FDD and SENO span surrogates | `6f1f377` |
| [#92](https://github.com/Motoki0705/optical-comm-lab/pull/92) | 2026-12-21 | forward: whole-link direct BiLSTM and CGAN, with their evaluation path | `1ef4cb3` |
| [#93](https://github.com/Motoki0705/optical-comm-lab/pull/93) | 2026-12-21 | forward: PINO trained on the Manakov residual alone | `616e925` |
| [#94](https://github.com/Motoki0705/optical-comm-lab/pull/94) | 2026-12-21 | forward: PINO cost on divergence, attenuation test, ledger wording | `a28cee4` |
| [#95](https://github.com/Motoki0705/optical-comm-lab/pull/95) | 2026-12-21 | forward: summary table and comparison figures for the common track | `593136d` |
| [#96](https://github.com/Motoki0705/optical-comm-lab/pull/96) | 2026-12-21 | forward: plan for the paper-condition reproductions | `882b781` |
| [#97](https://github.com/Motoki0705/optical-comm-lab/pull/97) | 2026-12-21 | forward: paper track from plan to independent test | `77d9450` |
| [#98](https://github.com/Motoki0705/optical-comm-lab/pull/98) | 2026-12-21 | forward: full-band NMSE evaluation for paper study 3 | `5d50e2c` |
| [#99](https://github.com/Motoki0705/optical-comm-lab/pull/99) | 2026-12-21 | forward: distance-matched CDC and per-polarization SNR for study 9 | `b0fab29` |
| [#100](https://github.com/Motoki0705/optical-comm-lab/pull/100) | 2026-12-21 | forward: reject unsupported paper studies and off-condition study 9 | `90d5d77` |
| [#101](https://github.com/Motoki0705/optical-comm-lab/pull/101) | 2026-12-21 | forward: one list of paper studies with an evaluation | `3a2f025` |
| [#102](https://github.com/Motoki0705/optical-comm-lab/pull/102) | 2026-12-21 | forward: label every point of the summary figures by method | `4a0660a` |
| [#103](https://github.com/Motoki0705/optical-comm-lab/pull/103) | 2026-12-21 | forward: fix the figure letters and keep leaders off other labels | `4b5703b` |
| [#105](https://github.com/Motoki0705/optical-comm-lab/pull/105) | 2026-12-22 | forward: 共通条件 17 方式＋物理基準 6 方式の本学習結果（seed 0） | `50c837e` |
| [#106](https://github.com/Motoki0705/optical-comm-lab/pull/106) | 2026-12-22 | forward: 共通 checkpoint の未学習電力・30 スパンへの汎化評価 | `f7bb3dd` |
| [#108](https://github.com/Motoki0705/optical-comm-lab/pull/108) | 2026-12-22 | forward: 論文条件の再現結果と原報値の対応集計 | `c278d7d` |
| [#112](https://github.com/Motoki0705/optical-comm-lab/pull/112) | 2026-12-24 | forward: Japanese report and generalization results (#78) | `d24713a` |
| [#114](https://github.com/Motoki0705/optical-comm-lab/pull/114) | 2026-12-24 | forward: paper-condition plans for studies 12, 7 and 15 (#78) | `66dffd4` |
| [#115](https://github.com/Motoki0705/optical-comm-lab/pull/115) | 2026-12-24 | forward: study 11, Learned SSFM trained through the whole link (#78) | `3c5de7a` |
| [#117](https://github.com/Motoki0705/optical-comm-lab/pull/117) | 2026-12-24 | forward: studies 10 and 14, five-channel Seq2Seq-FDD plans (#78) | `4e252be` |
| [#122](https://github.com/Motoki0705/optical-comm-lab/pull/122) | 2026-12-25 | forward: studies 6, 2 and 4, single-polarization plans (#78) | `650ade9` |
| [#123](https://github.com/Motoki0705/optical-comm-lab/pull/123) | 2026-12-25 | forward: study 8, FDD-Transformer on 21 WDM channels with its baselines (#78) | `de6b9c4` |
| [#124](https://github.com/Motoki0705/optical-comm-lab/pull/124) | 2026-12-25 | Forward: paper-condition plan for study 5 (single-polarization CO-OFDM) | `deb9d62` |
| [#125](https://github.com/Motoki0705/optical-comm-lab/pull/125) | 2026-12-25 | Forward: paper-condition plans for study 1 (OOK and PAM4 with direct detection) | `31c68a3` |
| [#126](https://github.com/Motoki0705/optical-comm-lab/pull/126) | 2026-12-25 | Forward: paper-condition results of all 15 studies in one report, with studies 12 and 7 | `427c2b8` |
| [#127](https://github.com/Motoki0705/optical-comm-lab/pull/127) | 2026-12-25 | Forward: paper-condition results and diagnosis of study 15 (SENO) | `30cec25` |
| [#128](https://github.com/Motoki0705/optical-comm-lab/pull/128) | 2026-12-25 | Forward: paper-condition results of studies 11 (Learned SSFM) and 10 (Seq2Seq-FDD) | `56add2e` |
| [#129](https://github.com/Motoki0705/optical-comm-lab/pull/129) | 2026-12-25 | Forward: Fourier layers no longer use an untrained part of the DC matrix | `b80fdab` |
| [#130](https://github.com/Motoki0705/optical-comm-lab/pull/130) | 2026-12-25 | Forward: paper-condition results of study 14 (Seq2Seq-FDD with coded parameters) | `5d95c9c` |
| [#131](https://github.com/Motoki0705/optical-comm-lab/pull/131) | 2026-12-25 | Forward: paper-condition results of study 2 (CGAN for the whole link) | `c32983e` |
| [#132](https://github.com/Motoki0705/optical-comm-lab/pull/132) | 2026-12-26 | Forward: FNO, KNO and S-SSFM+FNO after the fix of the Fourier layer, and paper-condition results of study 6 (FNO) | `be9bc2b` |
| [#133](https://github.com/Motoki0705/optical-comm-lab/pull/133) | 2026-12-26 | Forward: paper-condition results of study 4 (PINO per span) | `d060c0b` |
| [#134](https://github.com/Motoki0705/optical-comm-lab/pull/134) | 未マージ | Forward: paper-condition results of study 8 (FDD-Transformer against FDD-BiLSTM, 21 channels) | — |
