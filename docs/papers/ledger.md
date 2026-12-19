# 論文の条件・構成の出典台帳

2026-12-19 に一次資料を確認した結果です（読み取り専用の調査担当: Claude Opus・xhigh）。表記は次のとおりです。

- `n/s` — 原典に記載なし
- `推定` — 原典の記載からの推論
- `導出` — 原典の式からの計算
- `未確認` — 原典を読めず確認できない

今回の採用値と変更点は、各実験設定（`configs/experiment/`）とモデルの README に記録します。論文の報告値は [reported_values.csv](reported_values.csv) にあり、実測値とは混ぜません。

## 原典へのアクセス

| No. | 確認できた範囲 |
| --- | --- |
| 1, 2, 3, 4, 5, 8, 9 | 全文（3 は構成の参照論文 arXiv:2104.05081、2103.08212 も）。8 と 9 は著者コードも確認 |
| 6（LTNE） | SSRN プレプリントの全文（ユーザー提供の PDF）。掲載版は抄録のみ（ユーザー側 Codex の補足調査） |
| 7（NLEformer） | 掲載版の全文（ユーザー提供の PDF） |

## 1. Zhang et al., Nat. Commun. 10:3033 (2019) — Triplet 特徴 NN

| 項目 | 原典の記載 |
| --- | --- |
| データ | 実験の周回ループと、活性化関数の検討用のシミュレーション（Figs. 2, 5）。フィールド試験（Fig. 10）もある |
| 信号 | 単一チャネル 32 GBd DP-16QAM、RRC roll-off 0.01（Fig. 2） |
| リンク | 実験: 5×80 km SSMF のループ（α=0.2 dB/km、D=17 ps/nm/km）、計 2800 km（35 スパン・7 周、推定）。シミュレーション: 40×80 km、Tx 側で 50% の CD 事前補償、最適電力 1 dBm（Fig. 5）。γ・NF・PMD は n/s |
| 受信 DSP | CDC → 偏波分離 → CPR → NN-NLC（Fig. 1a）。Tx 側で 50% CDC |
| 学習電力 | 最適電力の約 2 dB 上（Fig. 3 本文）。他の電力へは α=10^{0.1(P−P_ref)} で尺度変換（Eq. 5） |
| データ量 | 互いに相関の低い train / CV / test 各約 115k シンボル。学習用の波形は同一パターンの複数回取得を平均（雑音低減。Fig. 3） |
| 特徴量 | X 偏波: T_{m,n} = H_{n+k} H*_{m+n+k} H_{m+k} + V_{n+k} V*_{m+n+k} H_{m+k}（Eq. 2）。選択規則 \|n\| ≤ min(ρ⌈L/2⌉/\|m\|, L/2)（Eq. 4）。L・ρ の数値は n/s（Fig. 6 の軸から \|m\|,\|n\| ≲ 75、推定）。入力重みの大きさで間引き: κ=−22 dB で Nt 1929 → 615（Fig. 6） |
| モデル | 入力 2Nt → 隠れ層 2 → 10 → 出力 2（歪みの実部・虚部）、Leaky ReLU、第2隠れ層の後に dropout 0.5（Fig. 4）。X 偏波で学習し Y 偏波に同じ重みを使用 |
| 学習 | Adam、lr 1e-3、batch 100、MSE（Eq. 3）。epoch 数は n/s |
| 結果 | CDC 比 約 0.6 dB（Tx 側 NN-NLC、要旨）。2800 km で単段フィルタ付き DBP 比 約 0.35 dB（Fig. 9b、**Tx 側** NN-NLC）。Rx 側は κ<−15 dB で CDC 比 >0.5 dB（Fig. 7） |
| フィルタ付き DBP | 1, 5, 7, 35 スパン/ステップ、ガウス LPF 帯域 5 / 1 / 1 / 0.5 GHz、ξ≈0.7 |
| 計算量 | RMPS = 4Nt + 42（Eq. 6）。Triplet の生成と活性化関数は LUT とみなして**数えない**。Nt=615 で 2502（導出） |
| Q の定義 | n/s |
| コード | 例示コードのページは 404 |

再現上の注意: 0.35 dB の比較は Tx 側の前置補償です。受信側だけの今回の testbed では Rx 側の変種だけを再現でき、その旨を明記します。

## 2. Freire et al., arXiv:2109.14942v3 — Caveats and Pitfalls

| 項目 | 原典の記載 |
| --- | --- |
| シミュレーション | 理想送受信器、ファイバと ASE のみ。Manakov SSFM、**1 km 刻み**、NF 4.5 dB、損失を全補償、単一チャネル、RRC 0.1、**8 sps**。全 CDC、間引き後に送信シンボルへ正規化（Sec. II、脚注2） |
| 条件（Table I） | 電力は NN なしの最適より +3 dB。(i) 20×80 km 8QAM 34.4 GBd 5 dBm、(ii) 15×100 km 16QAM 28 GBd 4 dBm、(iii) 30×50 km 16QAM 64 GBd 5 dBm、(iv) 10×60 km 64QAM 30 GBd 3 dBm |
| 実験 | 34.4 GBd DP-16QAM、5×50 km SSMF（α=0.21 dB/km、D=16.8 ps/(nm·km)、γ=1.2 /W/km）、NF 4.5–5 dB |
| データ | train / validation（早期終了）/ test 各 2^18、別々の Mersenne Twister seed（相互相関 <0.004）。epoch ごとにシャッフル |
| PRBS の警告 | 学習系列が PRBS の周期を超えると biLSTM が PRBS を学習してしまう（Table II、Fig. 5） |
| 入力 | (B, M, 4)、M = 2N+1。**標準 N=25、M=51 シンボル**（「25 タップ」は N を指す） |
| 出力 | 1 偏波の I/Q、(B, 2) |
| モデル（Fig. 2） | biLSTM Nh=226 → flatten → dense 2。MLP 隠れ層 3 層 481/31/263、tanh |
| 学習 | MSE、Adam lr 1e-3、最大 1000 epoch、batch 2048 |
| Q | Q = 20log10(√2·erfc⁻¹(2BER))、BER は直接計数（Eq. 3） |
| 結果（Table I、dB） | 参照 / biLSTM / MLP: (i) 7.82/10.72/8.37、(ii) 7.42/10.48/7.89、(iii) 7.48/9.15/7.65、(iv) 7.1/12.75/8.95 |
| 計算量 | RMpS（Eq. 10）: C_MLP = n_s·n_i·n1 + n1·n2 + n2·n3 + n3·n_o、C_biLSTM = 2·n_s·n_h·(4n_i + 4n_h + 3 + n_o)。既定 biLSTM で約 2.13e7、MLP で約 1.22e5（導出） |
| コード | 見つからず |

## 3. Freire et al., arXiv:2202.12689v1（OFC 2022）— ドメイン適応

| 項目 | 原典の記載 |
| --- | --- |
| 実験 | A: DP-64QAM 28 GBd 4×100 km SSMF 7 dBm、B: DP-16QAM 34.4 GBd 5×50 km SSMF 9 dBm、C: DP-16QAM 34.4 GBd 9×50 km TWC 3 dBm。いずれも単一チャネル、RRC 0.1 |
| 合成データでの事前学習 | 2^19 シンボルのデータ 20 組。α・D・γ を run ごとにランダムに選ぶ（SSMF: α 0.19–0.22、D 16.5–17.5、γ 1.1–1.5）。シミュレータは 1 km 刻み・NF 4.5 dB・8 sps（参照論文から、推定） |
| モデル | CNN+biLSTM: **224 フィルタ**、カーネル 10、隠れ 226、「25 入力タップ」（N か M か不明）。参照論文 [11]: Conv1D valid padding・stride 1・LeakyReLU(0.2) → biLSTM → flatten → dense 2。[11] の最良構成は nf=244、n_s=41 で、224 との不一致は未解決 |
| 学習 | MSE、Adam lr 1e-3、batch 1000。転移学習は **CNN を固定して LSTM 部分を再学習**、最大 200 epoch |
| 指標 | **MI の下限**（Q ではない）。合成データのみのモデルの NN なし比: +0.23 / +0.21 / +0.22 bit/symbol（A/B/C）。転移学習はデータ 1% で同じ最大 MI に達する |
| 計算量の式（[11]） | C = n_i·n_f·n_k·(n_s−n_k+1) + (n_s−n_k+1)·2n_h·[4n_f + 4n_h + 3 + n_o] |
| コード | 見つからず |

実測データがないため、実測への転移効果は**未検証**です。

## 4. Gautam et al., arXiv:2308.12262v1 — 標準 Transformer

| 項目 | 原典の記載 |
| --- | --- |
| データ | VPItransmissionMaker のシミュレーション。単一チャネル **10 GBd** DP-16QAM。PRBS から train 2^19、test は別 seed で同数 |
| 信号・リンク（Table 1） | ナイキスト整形 roll-off 0.18、8 sps、1550 nm、線幅 100 kHz、80 km スパン、α=0.2 dB/km、D=17 ps/(nm·km)、Aeff=80 µm²、n2=2.6e-20 m²/W（γ≈1.32 /W/km、導出）、EDFA NF 4.5 dB。電力 −4〜3 dBm |
| 受信 DSP（Fig. 1） | CDC または DBP（**10 ステップ/スパン**）→ MIMO → 周波数オフセット推定 → CPR → NN |
| 条件 | 電力スイープは **640 km**（Fig. 6）、距離スイープは 0 dBm で約 600–1600 km（Fig. 5） |
| 入力 | 2n+1 シンボルの窓、n=2（5 シンボル）。トークンは [I_{t−n}, Q_{t−n}, …]（Eq. 2）で 10 トークン、各スカラーを float32 の**ビット展開で 32 特徴**にする。偏波の扱いは n/s（1 偏波の I/Q と推定） |
| モデル（Table 2） | encoder のみ、埋め込み層なし、8 heads、1 層、FFN 1024、dropout 0.1、出力 FC 2（中央シンボルの I/Q）。d_model = 32（推定） |
| 学習 | MSE、Adam lr 1e-3、batch 1024、ReLU |
| Q | Q = 20log10[√2·erfc⁻¹(2BER)]（Eq. 4） |
| 結果 | 1120 km で LE / DBP / FCNN / BiLSTM 比 +1.51 / 1.41 / 1.07 / 0.88 dB。640 km・3 dBm で LE / DBP / BiLSTM 比 +1.94 / 1.65 / 1.01 dB |
| 計算量 | 報告なし |
| コード | 見つからず |

## 5. Behinaein Hamgini et al., arXiv:2304.13119v3 — 物理マスク・ブロック処理

既存の旧仕様（[experiments/transformer_nlc/docs/reproduction-spec.md](../../experiments/transformer_nlc/docs/reproduction-spec.md)）と矛盾はありませんでした。

| 項目 | 原典の記載 |
| --- | --- |
| リンク（IV-A） | シミュレーション、単一キャリア。32 GBd 16QAM 40×80 km、42 GBd 64QAM 12×80 km。NF 6 dB、RRC 1/16、CD の半分を Tx で事前補償、適応 SSFM（1 ステップの非線形位相 ≤ 0.05°）。α・D・γ・sps は n/s。学習電力 2 / 3 dBm |
| DSP（Fig. 6） | リサンプリング → 同期 → 周波数オフセット除去 → CDC → 整合フィルタ → 線形等化 → CR → NLC |
| データ（IV-B） | train 2^19、評価 2^18、PCG64 の別 seed。validation の記載なし |
| 学習 | Adam、warm-up スケジューラ（LR 値は n/s）、MSE、batch 512、100 epoch 改善なしで停止。1 偏波のモデルを XY 入れ替えで他方にも使用 |
| 埋め込み | Conv1D 4→d_model、カーネル 9、stride 1、LeakyReLU(0.2)。出力系列長 b+ℓ、ℓ = 2t−k+1 |
| encoder | Post-LN、正弦波位置符号、d_k = d_v = d/h |
| 出力 | W·d_model → 2 → 10 → 2、LeakyReLU(0.2) |
| マスク | Eq. 8: \|n\| ≤ min(ρ⌈ℓ/2⌉/\|m\|, ℓ/2)。ブロックのマスクは個別マスクの和集合（Algorithm 2） |
| RMPS | Attention のみ Eq. 6: [2h(b+ℓ)²·d_k + 3h(b+ℓ)²]/b。モデル全体の式はない |
| Table VI | FFN 64、hidden 64、key 64、W=15、h=4、t=96（層数 2 は Fig. 15 から推定）。b=128: **8.71 dB / 511K → マスクありで 8.68 dB / 307K**。b=16: 8.70/2039K → 8.73/1216K、b=32: 8.77/1141K → 8.70/711K、b=64: 8.71/708K → 8.69/451K |
| その他 | 16QAM で 6.7 → >8.8 dB、64QAM で 6.5 → 8.17 dB |
| Q の定義 | n/s |
| コード | 見つからず（arXiv の source は TeX と図のみ） |

## 6. Fang et al. — LTNE（SSRN プレプリント全文）

ユーザーが入手した全文 PDF で確認しました（2026-12-19。SSRN 5525077、38 ページのプレプリント。Git 管理外の `.work/optical-nlc-20261219/papers/ssrn-5525077.pdf`）。掲載版（Optics Communications 607, 132837）の全文は未入手です。掲載版の抄録は、ユーザー側 Codex の補足調査（`.work/optical-nlc-20261219/ltne-nleformer-sources.md`）で確認しました。**版によって報告値が異なる**ため区別します。

| 項目 | 原典の記載（SSRN 版） |
| --- | --- |
| データ | VPI Transmission Maker 11.4 のシミュレーション、MATLAB で変復調（Sec. 3.2） |
| 系 | WDM PDM CO-OFDM。中心 193.1 THz と ±50・±100 GHz の5チャネル（Sec. 3.2、Fig. 3） |
| OFDM | FFT/IFFT 256、パイロット 20、null サブキャリアなし、guard 40（Sec. 3.2、Table 1）。CP は本文 32 シンボル、Table 1 では 16（**不一致**）。7% FEC |
| 主条件（Sec. 4.1、Fig. 4） | 16-QAM、20 GBaud、50 GHz 間隔、5×100 km SSMF（スパン損失 20 dB）、線幅 500 kHz、周波数オフセット 100 MHz |
| ファイバ等（Table 1） | D=17 ps/(nm·km)、Aeff 80 µm²、n2 2.6e-20 m²/W（γ≈1.32 /W/km、導出）、NF 5 dB、PMD 0.2 ps/√km、最大刻み 1000 m。線幅は Table 1 で 2×10⁵ Hz（本文の 500 kHz と**不一致**） |
| 受信 | 周波数オフセット補償、1 次 Volterra による分散補償、初期位相雑音補償の後をデータとする（Sec. 3.2） |
| データ量 | train+validation 約 4.8M IQ 点（80% / 20%）、test は別（Sec. 3.2） |
| モデル（Sec. 3.1、Eqs. 2–14、Table 2） | 周波数領域の受信 IQ 系列を長さ w の窓で切り、窓の**中央**だけを予測。入力次元 **2**（1 偏波の I/Q）→ 線形埋め込み d_model 64 → 位置符号（SinPE・LearnedPE・なしを比較し LearnedPE が最良、Fig. 8）→ **Post-LN** の encoder（Eqs. 7–8）2 層、8 heads、FFN 256（ReLU）→ 中央トークンを線形層で 2 出力。デコーダなし |
| 学習（Table 2） | Adam、lr 1e-4、batch 256、早期終了 patience 10、窓長 29、MSE（送信 IQ を教師） |
| 比較手法 | 1 次・3 次 Volterra、標準 Transformer（系列全体への自己注意、構成は n/s）、Performer、Transformer+SW（窓付き、デコーダあり）、CNN（Table 3）、Bi-LSTM（Table 4） |
| 結果（SSRN 版） | 4 dBm（最適）で LTNE の BER 3.8×10⁻³、標準 Transformer 比 76%・Performer 比 77% 低い（Sec. 4.1）。推論は標準 Transformer より**約 2.5 倍**速い（Sec. 4.4）。Transformer+SW とほぼ同じ BER（Fig. 5）。推奨窓長 19–39（Fig. 6） |
| 結果（掲載版の抄録） | 推論 10 倍、パラメータ 55.6% 削減。版による差の理由は未確認 |
| 未確認 | 標準 Transformer の構成、偏波ごとの重み共有、dropout 率、速度の計測手順 |
| コード | 非公開（Data availability） |

## 7. Shi et al., Opt. Express 34(19) 35272 (2026) — NLEformer（掲載版全文）

ユーザーが入手した全文 PDF で確認しました（2026-12-19。20 ページ。Git 管理外の `.work/optical-nlc-20261219/papers/oe-34-19-35272.pdf`）。

| 項目 | 原典の記載 |
| --- | --- |
| データ | オープンソースの IFTS プラットフォームによるシミュレーション（Sec. 3） |
| 伝送（Table 1） | 単一チャネル 100 GBd DP-16QAM、1550 nm、RRC 0.1、5×100 km SSMF（一部 10×100 km）、α 0.2 dB/km、D 17 ps/nm/km、n2 2.6e-20 m²/W、EDFA NF 5 dB、DAC 256 GS/s。送信電力 1–11 dBm |
| 受信 DSP | 振幅正規化、LPF、リサンプリング、GSOP、CDC、CMA、同期、FOE、CPR の後に NLE。DBP は CDC を置き換える（Sec. 3、Fig. 2） |
| 入出力（Fig. 1(b)） | T = 2k+1 の連続 DP シンボル、F=4（x・y の I/Q）。出力は**中央シンボルの 1 偏波（x、または y）の I/Q** |
| 構造（Sec. 2、Eqs. 1–16） | 軽量な畳み込み stem で D=128（カーネルは n/s）→ 学習可能な CLS トークンを先頭に追加 → **Pre-LN** の encoder を N 層 → CLS を LN → 線形で 2 出力 |
| GQA（Eqs. 6–10） | query 8 heads、key/value 2 heads、d_k = D/h_q、head i は g(i)=⌈i·h_kv/h_q⌉ の kv を使う。softmax(QKᵀ/√d_k + B_rel)V（head ごとの学習される相対位置バイアス L×L）。QKV のパラメータ 3D² → 1.5D² |
| EfficientFFN（Eqs. 11–14） | D→2M の上方射影、[A, G] に分割、F = A ⊙ GELU(G)、dropout、M→D の下方射影。NLEformer は M=2D、従来は M=4D |
| 比較（Table 2） | DBP 8・32 ステップ/スパン（2 sps）、3 次 Volterra（T=23、18423 係数）、GRU 100、BiLSTM 100/方向、Transformer（T=23、2 blocks、D=128、h_q=h_kv=8、M=4D）、NLEformer（T=23、2 blocks、D=128、h_q=8、h_kv=2、M=2D） |
| 従来 Transformer | NLEformer と同じ構成で GQA と EfficientFFN を標準の MHSA と FFN に置き換えたもの（Sec. 4）。パラメータ数（Table 3）から、FFN もゲート形式で M=4D と推定 |
| 学習（Sec. 3–4） | PyTorch、AdamW、lr 1e-3、最大 100 epoch、batch 200、**GMI 損失**（Eq. 25）。学習率の減衰（5 epoch 改善なしで ×0.5）と早期終了（patience 50）は **test の損失を監視**（train 70% / test 30%、validation なし） |
| ビット列 | 規則性を壊すためビット列を 5 回シャッフル（Fig. 4(a)） |
| 結果 | 最適電力は NLE なしの 5 dBm から 7 dBm へ。3–10 dBm で HD-FEC の閾値（Q 8.52 dB）を上回る。送信電力平均の Q の利得は BiLSTM 比 0.62±0.05 dB、Transformer 比 0.84±0.04 dB。n2 スイープ平均で Transformer・BiLSTM・GRU・Volterra・DBP-32・DBP-8 比 0.63・0.82・1.12・2.19・2.67・3.59 dB |
| アブレーション（Fig. 11） | h_kv ∈ {8, 4, 2, 1} × M ∈ {4D, 2D, D}、10 dBm |
| 計算量（Table 3） | パラメータ: GRU 32002、BiLSTM 84402、Transformer 537374、NLEformer 290590。FLOPs/復元シンボル: 約 1.445M、3.846M、12.873M、6.975M。消費電力・学習時間も記載（CPU i9-14900HX、HWiNFO） |
| Q の定義 | Q = 20log10(√2·erfc⁻¹(2BER))（Eq. 17） |
| コード | 非公開（Data availability） |

## 8. Choromanski et al., ICLR 2021 — Performer（FAVOR+）

- 近似の対象は softmax カーネル SM(x, y) = exp(xᵀy)（Eq. 6）です。1/√d は q と k を d^{-1/4} 倍して吸収します（公式コードの `data_normalizer`）。
- 正のランダム特徴（Lemma 1）: φ⁺(x) = m^{-1/2}·exp(−‖x‖²/2)·[exp(ω₁ᵀx), …, exp(ω_mᵀx)]、ω ~ N(0, I_d)。
- 双方向 Attention（Eq. 4）: Att = D̂⁻¹·(Q′((K′)ᵀV))、D̂ = diag(Q′((K′)ᵀ1_L))。
- ω は d×d のブロックで厳密に直交化し、行のノルムを iid ガウスベクトルのノルムで尺度合わせします（Sec. 2.4、App. B.2）。
- 公式 JAX コード（google-research/performer/fast_attention、Apache-2.0）は、数値安定のため exp の中で最大値を引き、eps を足します。
- 既定値（App. A.3、Performer-SOFTMAX）: m=256、直交特徴あり、stabilizer 1e-6。理論上は m = Θ(d·log d) で、L によりません。
- 特徴の再抽選: 論文は「定期的に」とだけ書きます。公式コードは呼び出しごと、lucidrains の非公式実装は 1000 回の学習呼び出しごとです。
- 学習（App. A.2）: Adam β=(0.9, 0.98)、lr 1e-3、勾配クリップ 0.5、weight decay 0.1、dropout 0.1。
- 光伝送への適用:
  - 標準 Transformer の self-attention だけを置き換えます（非因果）。
  - 評価時はランダム特徴の行列を固定して checkpoint に保存し、BER を再現可能にします。
  - 物理マスクは FAVOR+ の中では表現できないので、両者は組み合わせずに別案として扱います。
  - ヘッドあたりの乗算は約 4·L·m·d + 3·L·m + L·d、厳密な Attention は約 2L²d + 3L² です（導出）。L ≈ 2m が損益分岐で、m=256 だと数十〜数百シンボルの窓ではかえって重くなります。そのため m を振って測ります。

## 9. Du et al., arXiv:2202.11356v1 — Preformer

著者コードは github.com/ddz16/Preformer（commit 6836905e、MIT）です。

- **Segment-Correlation**（Sec. 3.3）:
  - Q, K, V を長さ L_seg の区間に切り、区間どうしのスコア c_ij = ⟨Q_i, K_j⟩_F / (d·L_seg) を計算します（Eq. 2。コードは 1/√(L_seg·d_head)）。
  - j 方向に softmax をとり、Y_i = Σ_j ĉ_ij·V_j とします。
- **多重スケール（MSSC）**:
  - 区間長は L_l = 2^l·L₀、l = 0…⌊log2(L/L₀)⌋ です。
  - 重みはコードで 2^{−l}/Σ2^{−l} です（論文 Eq. 6 の 2^l は誤植）。
  - Q/K/V の射影は全スケールで共有します。
- **予測型（PreMSSC）**: decoder の cross-attention だけが、1 区間ずらした Y_i = Σ_j ĉ(Q_{i−1}, K_j)·V_{j+1} を使います（Eq. 8）。
- **全体構成**: Autoformer の系列分解（移動平均 25）、位置埋め込みなし、encoder 2 層・decoder 1 層、MSE。Adam lr 1e-4、10 epoch、batch 32。データセットごとに d_model 8–512、L₀ 3–16。
- **光伝送への適用**:
  - 予測対象は受信窓内の送信シンボルで、入力と位置が揃います。そこで、位置ごとの出力層を持つ encoder だけの MSSC にします（推定）。
  - 予測型の1区間ずらしはアブレーションに限ります。
  - 系列分解と時間共変量は外します。
  - L = L₀·2^K にして端数を出しません。
  - Y_i[k] は V_j[k] だけを混ぜるため、L₀>1 だと任意のシンボル間隔の相互作用は埋め込みを通してしか表せません。局所畳み込みの埋め込みを使い、区間境界での誤差を調べます。

## 横断表（原論文条件）

| No. | データ | 変調・速度 | リンク | α / D / γ | NF | sps | SSFM | 学習電力 | DBP |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 実験（＋シミュ） | DP-16QAM 32 GBd、RRC 0.01 | 35×80 km（シミュ 40×80 km）、50% 事前 CDC | 0.2 / 17 / n/s | n/s | n/s | n/s | 最適+2 dB | フィルタ付き、1–35 スパン/ステップ |
| 2 | シミュ＋実験 | 8–128QAM、28–64 GBd、RRC 0.1 | 例 15×100、20×80 km | 0.21 / 16.8 / 1.2（実験） | 4.5 | 8 | 1 km 固定 | 最適+3 dB | なし |
| 3 | 実験＋ランダム化シミュ | 64QAM 28 GBd / 16QAM 34.4 GBd | 4×100 SSMF / 5×50 SSMF / 9×50 TWC | 範囲あり | 4.5（推定） | 8（推定） | 1 km（推定） | 7 / 9 / 3 dBm | なし |
| 4 | シミュ（VPI） | DP-16QAM 10 GBd、roll-off 0.18 | 640 km（8×80） | 0.2 / 17 / ≈1.32 | 4.5 | 8 | n/s | n/s | 10 ステップ/スパン |
| 5 | シミュ | DP-16QAM 32 GBd / DP-64QAM 42 GBd、RRC 1/16 | 40×80 / 12×80 km、50% 事前 CDC | n/s | 6 | n/s | 適応、0.05° | 2 / 3 dBm | 2 sps |
| 6 | シミュ（VPI） | 5 波長 WDM PDM CO-OFDM、16-QAM、20 GBaud、50 GHz 間隔 | 5×100 km | 0.2 / 17 / ≈1.32 | 5 | n/s | 最大 1 km | 最適 4 dBm | なし |
| 7 | シミュ（IFTS） | DP-16QAM 100 GBd、RRC 0.1 | 5×100 km SSMF | 0.2 / 17 / n2 2.6e-20 | 5 | DAC 256 GS/s | n/s | 1–11 dBm（最適 5→7） | 8・32 ステップ/スパン |

## 記載がない場合の採用値（仮定）

1. **ファイバ**: 「SSMF」とだけある場合は α=0.2 dB/km、D=17 ps/(nm·km)、γ=1.3 /W/km（1550 nm）とします。
2. **PMD とレーザ線幅**: 0 です（論文4の線幅 100 kHz、論文5の PMD 検討は再現しない変更点として記録します）。
3. **電力と増幅器**: 送信電力は両偏波の合計（チャネルあたり）です。各スパンに損失を補う EDFA を置き、NF が n/s のときは 5 dB とします。
4. **Q**: 全論文で、直接計数した BER から Q = 20log10(√2·erfcinv(2BER)) とします。誤り 0 は上限・下限として表します。論文3は MI 下限（GMI）も併記します。
5. **データ**: 分割ごとに独立した seed を使い、PRBS は使いません。窓は分割後に切ります。validation がない論文にも validation を追加します。
6. **窓**: N と M の表記を区別します（論文2の N=25 は M=51）。1 偏波の出力を XY 入れ替えで両偏波に使う論文（1, 2, 3, 5）は、その方式を再現条件で守ります。
7. **RMPS**: 特徴の生成（論文1の Triplet、論文4のビット展開）と softmax・除算（論文5の Eq. 6 の規約）を含めます。活性化関数は除きます（論文2・5の規約）。分母は復元シンボル（1偏波）か DP 時刻かを明記します。
8. **事前補償**: 50% の Tx 側 CDC は論文1と5の再現条件だけに適用します。論文1の Tx 側 NN-NLC は再現できず、Rx 側の変種だけを評価します。
9. **論文6と7**: 全文で確認した値を使います。論文6は SSRN 版と掲載版の値を区別します。記載のない構成（論文6の標準 Transformer、論文7の stem のカーネル、dropout 率など）は仮定として記録します。論文6の PMD・線幅・周波数オフセットは今回の伝送モデルにないため、その条件は再現しない変更点です。
