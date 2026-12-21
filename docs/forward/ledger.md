# 先行研究15本の台帳

順方向伝搬の代理モデル研究（#78）の対象です。原報の値は**原報の条件での報告値**で、共通条件の実測値と同じ列に混ぜません。確認範囲は「本文」（公開原稿を含む）、「抜粋」（論文の一部）、「抄録」（公開書誌・抄録のみ）、「比較論文経由」（Shi et al. 2026 の記述）に分けます。PDF と本文抽出はメインのチェックアウトの `outputs/forward/inputs/` 配下（`references/` と `text/`）に置き、Git 管理外とします。優先度は実施の順序で、後の方式を省く理由にはしません。

## 手本と参照

| 文献 | 版・出典 | 使い方 |
| --- | --- | --- |
| Shi, Yang, Niu, et al., "Deep Learning Waveform Channel Modeling for Wideband Optical Fiber Transmission: Model Comparisons, Challenges and Potential Solutions", JLT 44, 3357 (2026) | [arXiv:2501.07830v3](https://arxiv.org/abs/2501.07830v3)（2025-11-03） | 検証の手本。表 III（従来手法）、図 2（データ生成）、式 (8)–(11)（窓と入力次元）、図 5（誤差の相殺）、表 VI・図 8（7方式の比較、5 波長・50 GBd・+4 dBm/ch・800 km）、付録 C・図 15（1 スパンの推論時間）。図 7 周辺は本文の 320 km と表 V 見出しの 800 km が一致しないため、比較には図 8 を使う |
| Wang et al., Optics Communications 591, 132099 (2025) | [公開総説](https://wrap.warwick.ac.uk/id/eprint/191859/1/1-s2.0-S0030401825006273-main.pdf) | 分類（直接学習、物理＋学習、物理損失）と、原報を確認できない研究の補助情報 |
| Shi et al., 光学学報 45(14), 1420016 (2025) | [著者研究室の公開版](https://en.olife.sjtu.edu.cn/public/upload/20251226/30284597da0065f1640371e5c67e94a1.pdf) | 同グループの招待総説。FDD-Transformer・S-SSFM＋FNO の補助情報 |

比較論文から読み取った値（5 波長、50 GBd、DP-16QAM、+4 dBm/ch）は `outputs/forward/inputs/fiber-surrogate-comparison.csv` にあります（図からの概算を含む）。共通条件の速度・精度の予測には使いません。

## 一覧

| # | 研究 | 確認範囲 | 原報の条件（要旨） | 方式の要点 | 共通条件での扱い | 優先度 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Wang ほか 2020、直接学習 BiLSTM（[JLT 38(17) 4730](https://opg.optica.org/jlt/abstract.cfm?uri=jlt-38-17-4730)） | 抄録、比較論文経由 | 直接検波、PAM4、10 GBd、80 km、0〜15 dBm（比較論文 表 III） | 全区間を1つの BiLSTM で学習（overall） | 原論文条件は直接検波で別枠。共通条件で全区間の `direct_bilstm` とスパン単位の `bilstm` を別の派生版として実装 | 中 |
| 2 | Yang ほか 2021、条件付き GAN（[arXiv:2002.12648](https://arxiv.org/abs/2002.12648)） | 本文 | 単一偏波 16QAM、30 GBd、50 km スパン、基準 SSFM 刻み 0.01 km、最長 1000 km、−2〜10 dBm | 条件ベクトル（送信サンプルと周辺、送信電力）から出力分布を生成。全区間（overall） | 両偏波・全区間の派生版 `cgan` を実装。固定 DBP 後の SNR 差で選択し、非対比較・受信場の残差分布を記録 | 中 |
| 3 | Yang ほか 2022、FDD-BiLSTM（[arXiv:2201.05502](https://arxiv.org/abs/2201.05502)） | 本文 | WDM 最大 41 波長、30 GBd/ch、50 GHz 間隔、最長 1040 km、−1〜5 dBm/ch | 1 スパンの線形（分散・損失）を物理で1ステップ計算し、残る非線形を BiLSTM（3 層、時間 13、全時刻の出力を連結 → 活性化なしの線形1層）で学習。第1スパンの入出力のみ、式 (9) の固定正規化、smooth L1、300 epoch、学習率 1e-3 cosine | **最優先**。共通条件へ移植（単一波長、入力 16 次元） | 1 |
| 4 | Song ほか 2022、PINO（[arXiv:2208.08868](https://arxiv.org/abs/2208.08868)） | 本文 | 単一偏波 16QAM、14 GBd、80 km × 4、−3/0/+3 dBm | NLSE と境界条件を損失に入れた DeepONet 型作用素。入出力ペアなしで学習し、スパン間は転移学習 | Manakov 方程式（両偏波）への変更は独自の派生。train 用の教師（SSFM の出力）の作成は不要。選択には validation、評価には test の教師を使う | 中 |
| 5 | N. Zhang ほか 2022、OFDM の Transformer（JLT、10.1109/JLT.2022.3205158、[著者公開採択稿](https://en.olife.sjtu.edu.cn/public/upload/20230418/d5a44fed8c03de27e7fb3c9d52b5a0d2.pdf)） | 本文（採択稿） | 単一偏波 CO-OFDM 16QAM、30 GBd（追加 160・500 GBd）、4 sps、+4 dBm、80 km × 1–20、固定 0.01 km | 自己注意・位置符号を除いた Encoder 1 層（幅 256、8 ヘッド、FFN 1024）、窓 5+1+5、出力を CD 補償した座標で学習、ASE なしの第 2・4・6・8・10 スパンから学習 | 単一キャリアへの FDD 派生版（`ofdm_transformer`）を実装。CO-OFDM 条件は別枠 | 低 |
| 6 | He ほか 2023、FNO（[10.1109/JLT.2022.3229015](https://doi.org/10.1109/JLT.2022.3229015)） | 抄録、比較論文経由 | 単一波長、28 GBd、64QAM、1,200 km、−5〜+5 dBm、実効 SNR の差 1 dB 以内 | フーリエ空間の作用素で波形写像を学習（分離なし、distributed） | 比較論文 表 VI の構成（4 層、幅 16、モード 6600 は 5 波長の値）を移植 | 2 |
| 7 | X. Zhang ほか 2023、DeepONet（[JLT 41(22) 6908](https://opg.optica.org/jlt/abstract.cfm?uri=jlt-41-22-6908)） | 抄録、比較論文経由 | C+L 帯 WDM、96 波長、100 GBd、800 km、0 dBm/ch | branch（窓の波形）と trunk（距離・時刻）の作用素。波長の使用状況を考慮 | 比較論文 表 VI の構成を単一波長へ移植 | 2 |
| 8 | Shi ほか 2023、FDD-Transformer（[10.1109/ACP/POEM59049.2023.10368835](https://doi.org/10.1109/ACP/POEM59049.2023.10368835)） | 比較論文経由 | 21 波長、30 GBd、2.5 dBm/ch、1,200 km | FDD の非線形部分を Transformer エンコーダで学習。複数スパンのデータで学習 | **優先**。比較論文 表 VI（3 層、80/320、窓 45）を移植 | 1 |
| 9 | Zheng ほか 2024、Co-LSTM（[OL 49, 1848](https://doi.org/10.1364/OL.517041)） | 抄録・表 1・図の説明文 | 単一波長、DP-16QAM、32 GBd、0 dBm、8 sps、RRC 0.1、80 km、基準 SSFM 0.1 km、γ = 1.3、D = 17、α = 0.2、NF 5 dB（原報表 1）。最大距離は資料により 1600/2400/2800 km | 2 層。左右の単方向 LSTM の最終状態を連結 → 全結合。学習は単一出力、推論は多出力で隣接計算を再利用。各スパンの CD と非線形を分離し出力の ASE を追跡 | 32 GBd・長距離で条件が近い。FDD 上で実施 | 2 |
| 10 | Shi ほか 2025、Seq2Seq-FDD（[OL 50, 2286](https://doi.org/10.1364/OL.555880)、[著者公開掲載版](https://en.olife.sjtu.edu.cn/public/upload/20251226/2b2c0b04ff503ed5d131a5a5e58bc718.pdf)） | 本文（掲載版）、補足資料は取得不能 | 5–40 波長、DP-16QAM、140 GBd、150 GHz 間隔、RRC 0.05、+8.5 dBm/ch、80 km 単位、基準 0.005 rad / 0.005 km | 線形は物理、3 層 BiLSTM（入力 80、隠れ 240）。窓 m+k+m の中央 k 個を出力。第 1 段 20+20+20 → 第 2 段 k = 600 へ転移。比較論文 表 VI の 22+500+200（= 722）と窓 544 は不一致 | **最優先**。窓を N_NL の比で縮めて移植（README §4） | 1 |
| 11 | Zheng ほか 2025、Learned SSFM（[Opt. Commun. 591, 132116](https://doi.org/10.1016/j.optcom.2025.132116)） | 出版社公開の抜粋 | 単一波長は学習刻み 80 km（教師 0.1 km）、7 波 WDM は 10 km（教師 0.01 km）。640 km 超で約 20 倍高速、星座 SNR 差 < 0.5 dB | 対称 SSFM の各段のパラメータと、時間相関を考慮した並列の重み付き和の非線形演算を、**最終スパンの出力を教師に全段一括で**逆伝播学習。ASE を追跡 | **優先**。必ず同じ刻み数の固定 SSFM と並べる。詳細式は要確認 | 1 |
| 12 | Zhang ほか 2025、S-SSFM＋FNO（[10.1109/JLT.2025.3529043](https://doi.org/10.1109/JLT.2025.3529043)） | 抄録 | 単一波長、最長 2,400 km、SNR 誤差 0.1 dB 未満、最大位相 0.05° の可変刻み基準の 17.5% の時間 | 簡略 SSFM と FNO の組み合わせ | **優先**。基準の刻み規則が本研究と同じ 0.05°。簡略の刻み数・FNO の位置は要確認 | 1 |
| 13 | Yi ほか 2025、Koopman Neural Operator（[JLT 43, 10107](https://doi.org/10.1109/JLT.2025.3606506)） | 抄録・表 I/II/IV/V | PDM-16QAM、28 GBd、80 km × 20、D = 16、γ = 1.32、NF 5 dB、−3〜+6 dBm、正規化 MSE < 0.0035 | Koopman 作用素 4 層、h = 32、GELU、Adam 0.005。実乗算/偏波シンボル KNO 18,031 対 0.1 km SSFM 1,989,026（原報表 IV） | **優先**。距離・変調が近い。28 GBd と 32 GBd を分けて扱う | 1 |
| 14 | Shi ほか 2025、パラメータ符号化（[Opt. Express 33, 40851](https://doi.org/10.1364/OE.573803)、[著者公開掲載版](https://en.olife.sjtu.edu.cn/public/upload/20251226/5fc77dedcf99f8b392c521a0bb8957f8.pdf)） | 本文（掲載版） | DP、5 波、30 GBd/50 GHz、+3.5 dBm、80 km、20 sps。学習電力 1.5〜6.05、試験 −2〜+7 dBm | Seq2Seq-FDD に平均電力・スパン長・サンプル間隔・速度/間隔の符号を連結。3 層・幅 80、Smooth L1、500 epoch | 電力だけを符号化する派生版（`param_seq2seq`）を実装。未学習電力・距離は別枠 | 3 |
| 15 | Teng ほか 2026、SENO（[10.1364/OL.622936](https://doi.org/10.1364/OL.622936)、[補足資料](https://doi.org/10.6084/m9.figshare.35075971)） | 主論文は抄録、補足資料は本文 | 補足資料 表 S2: 400 km、RTX 3060 Ti、2¹⁷ サンプル、batch 512 | 局所的な伝搬則（CNN カーネル 3/5/7/9 ＋ Transformer 2 層、d 128、4 ヘッド、FFN 512）を繰り返す。窓は SENO 40・スパン単位 80・全区間 96+32(N−1)。3 方式とも 404,260 パラメータ。AdamW、最大学習率 5e-4、warm-up 20、最大 1000 epoch、patience 50（表 S1） | 1・4 段をスパン教師で学ぶ派生版（`seno`）を実装。未学習距離は別枠。SSFM 比 約 3.4 倍の高速化（抄録） | 2 |

## 原論文条件の再現の方針

- 原報ごとに、伝送条件・入力表現・SSFM の刻み・比較機器を `docs/forward/` の各節と `configs/forward/paper/` に記録します。確認できない仕様は**仮定**として明記します。
- 単一偏波と両偏波、単一波長と WDM、直接検波とコヒーレントの結果は混ぜません。WDM（3・8・10・12）の原論文条件は、共通シミュレーターの WDM 設定（`n_channels`、`channel_spacing_ghz`）で、計算量の許す波長数まで再現します。
- 別物を「完全再現」とは呼びません。各原報の再現度は、報告書の表で「再現（条件一致）」「部分再現（条件の一部を変更）」「派生（共通条件への移植）」「未実施（理由）」に分けて示します。

## 研究ごとの確認事項

以下は、Codex ワーカー（`ledger-sources`、gpt-6.3-astra、読み取り専用、2026-12-19）が公開原典で確かめた値を、リードが統合したものです。CGAN の窓（左右 5 シンボル、1 回に 4 サンプル）と PINO の窓（4+8+4、T = 808）は、リードが手元の本文でも照合しました。値ごとの出典記号は次の表のとおりです。「未確認」は推測で埋めません。

### 出典の略記

以下の略記は各節の値に対応する。比較論文・総説の記載は原報の確認値と区別した。

| 略記 | 出典・確認範囲 |
|---|---|
| W | [Shi et al., arXiv:2501.07830v3、2025-11-03](https://arxiv.org/pdf/2501.07830v3) 。比較論文本文。表IIIは先行研究の整理、表VIは比較実装 |
| R | [Wang et al., Optics Communications 591, 132099 (2025)](https://wrap.warwick.ac.uk/id/eprint/191859/1/1-s2.0-S0030401825006273-main.pdf) 。公開総説本文 |
| C | [Shi et al., 光学学報 45(14), 1420016 (2025)](https://en.olife.sjtu.edu.cn/public/upload/20251226/30284597da0065f1640371e5c67e94a1.pdf) 。著者研究室公開の招待総説本文。今回追加発見 |

以下、電力は特記しない限りdBm/波長。窓は「左＋中央出力＋右」で表記する。未記載の学習・計時・物理定数は未確認として扱う。

---

### 1. Wang 2020 — 直接学習BiLSTM

- **確認済み**　[原報抄録、JLT 38, 4730–4743](https://opg.optica.org/jlt/abstract.cfm?uri=jlt-38-17-4730)。IM/DDのOOK・PAM4。光電界の振幅・位相、スペクトル、検波後のアイパターン、MSEを比較。物理分離なし。
- **総説経由**　R §3.1、図2、表2・7・8。単一偏波・単一波長、10 Gbps OOK／20 Gbps PAM4、20–80 km、0–15 dBm、分散16–32 ps/(nm·km)。前後方向の状態を時刻ごとに結合して全結合1層で出力。50 km・200 epochの結果を原報図6として紹介。振幅nMSEはOOKで0.008未満、PAM4で0.005未満。80 km・\(2^{15}\) bitで時間はSSFMの約20%。W 表III・§III-Aでは10 GBd、距離10–80 km。
- **未確認・曖昧**　図2の連続3時刻は構成例。固定窓3とは断定できない。層幅、sps、SSFM刻み、損失・最適化、ASE、計時機器。距離下限は総説間で異なる。
- **移植候補**　両偏波I/Qの4成分入力・出力へ変更。80 km単位の反復版と全リンク直接学習版を区別する。

### 2. N. Zhang 2022 — OFDM Transformer

[著者公開採択稿、DOI 10.1109/JLT.2022.3205158](https://en.olife.sjtu.edu.cn/public/upload/20230418/d5a44fed8c03de27e7fb3c9d52b5a0d2.pdf) の本文を確認。

- **伝送**　§II-A、表I、§III。単一偏波はR表7でも確認。CO-OFDM 16QAM、30 GBd、追加試験160・500 GBd、4 sps、+4 dBm、80 km×1–20、固定0.01 km、EDFA NF 5 dB。訓練256副搬送波、CP込み320点、12,000 OFDM symbols、PN 128点。512・1024・2048副搬送波も評価。
- **構成**　図1–3、式(2)–(6)、表II。教師出力をCD補償して単位電力正規化。窓5＋1＋5、I/Qで88入力・8出力。Encoder 1層、幅256、8ヘッド、FFN 1024、ReLU、残差・LayerNorm。自己注意、位置符号、Embeddingを除去し、複数の線形射影を使用。推論ではNN後にCD・損失・増幅を適用しASEを追加。
- **学習**　§II-C、式(8)。ASEなしの第2・4・6・8・10スパンから収集。各epochで5セットの1つを無作為選択。相対二乗誤差 \(\sum|\hat y-y|^2/\sum|y|^2\)、Adam、200 epoch、batch 1000、初期LR \(10^{-4}\) を減衰。速度別に再学習。
- **評価**　§III-A–D、式(12)–(14)、(22)、図4–9。EVMは上記誤差の平方根×100%、補償前・同一ASE。2048副搬送波・1600 kmでASEなし2.06%、あり3.97%。DBP後SNR差0.60–1.02 dB。CPU複数回平均、256副搬送波・200 OFDM symbols・1600 kmで98秒、BiLSTM 163秒、SSFM 12,502秒。行列積中心の乗算数は各 \(8.701\times10^{11},1.576\times10^{12},3.032\times10^{12}\)。
- **未確認・矛盾**　CPU型番。図2説明の「Decoderのみ」と本文・結論の「Encoderのみ」が不一致。本文と式を採用するのが妥当。
- **移植候補**　単一キャリアDP用に4 spsなら176入力・16出力へ変更。通常の自己注意Transformerとは別方式として扱う。

### 3. He 2023 — FNO

- **確認済み**　[IEEE原報抄録、JLT 41, 2301–2311](https://ieeexplore.ieee.org/abstract/document/9999671)。28 GBd、4/16/64QAM、1200 km、−5～+5 dBm。シミュレーションMSE <0.002、実効SNR差1 dB以内。実験は−3～+5 dBmでQを比較。
- **総説経由**　R §3.6、式(5)–(8)、図9(a)、表7・8。単一偏波・1波、80 km×15、ASEあり／なし。入力を高次元化し、時間領域の線形変換とFFT・低域モード重み・IFFTを加算、活性化後に低次元化。物理分離なし。学習条件は①−3/0/+3と3変調、②−5～+5と16QAM、③−5～+5と3変調。C §3.3、図6・表1では計算時間がSSFMの25%。
- **未確認・曖昧**　原報の層数、幅、モード数、窓、sps、SSFM刻み、学習スパン、最適化、機器。R式(5)は一般的なFNO損失の説明。原報抄録のMSEと総説のnMSEを同一視しない。
- **移植候補**　DP結合を学習する作用素、32 GBd・20スパン・+6 dBmへ拡張。W表VIの4層・幅16・6600 modesは別の比較構成。

### 4. X. Zhang 2023 — DeepONet

- **確認済み**　[原報抄録、JLT 41, 6908–6922](https://opg.optica.org/jlt/abstract.cfm?uri=jlt-41-22-6908)。単一波長に通常DeepONet、全負荷C+L帯にstacked DeepONet、ランダム負荷にLCA-DeepONet。各適用条件でMSE <\(10^{-3}\)と報告。
- **総説経由**　R §3.7、図9(b)、表6・7。単一波長PDM-16QAM、80 km×10、−3/0/+3 dBm、最終720→800 km区間も評価。波形をbranch、距離・時間をtrunkへ入力。800 km・0 dBmのSNRはSSFM 26.1、モデル25.9 dB。汎化試験では0 dBm・16QAM・740/760/780/800 kmで学習し、±1/±3 dBm、32QAM・PS-16QAM、730–800 kmでも評価。W表IIIは96波・100 GBd・DP-16QAM・0 dBm・800 km。C表1は5波・28 GBd・800 kmも紹介。
- **未確認・曖昧**　Rは会議版と論文版を併記。原報の各条件への正確な対応、窓、層幅、出力結合、sps、刻み、ASE処理、損失・最適化、時間。R記載のMSE上限 \(1.4\times10^{-3}\) と抄録の上限には差がある。
- **移植候補**　単一波長向けunstacked版を採用。距離座標の定義とスパン別の重み共有を明示する。

### 5. Shi 2023 — FDD-Transformer

- **確認済み**　[ACP/POEM公式プログラム、ACPPOEM-0731-101](https://acpconf.com/public/upload/ueditor/file/20231030/1698642330978841593.pdf#page=2)、[著者研究室の書誌](https://en.olife.sjtu.edu.cn/conference/)。Encoder-only TransformerとFDDによるWDM光ファイバー伝送モデル。
- **比較・総説経由**　W 表III、§III-A、原報参照[42]。21波・30 GBd・DP-16QAM・+2.5 dBm・1200 km、線形効果を物理モデルで分離し、複数スパンのデータで学習。C §3.3.3 p.10、表1、参照[68]では、FDD-BiLSTM比でNMSE 34%改善、Q誤差1.44 dB改善、時間はC-SSFMの0.3%・FDD-BiLSTMの4.7%・NP-SSFMの1.3%。
- **未確認**　[原報 DOI](https://doi.org/10.1109/ACP/POEM59049.2023.10368835) の全文、窓、層・ヘッド、具体的な採取スパン、sps、刻み、学習設定、機器。C表1の最大位相0.05は単位未確認。
- **移植候補**　W表VIの窓22＋1＋22、3層・幅80・FFN 320を比較実装として使用。21波の原報再現とは区別する。

### 6. Zheng 2024 — Co-LSTM

- **確認済み**　[原報抄録・表1、OL 49, 1848–1851](https://opg.optica.org/ol/abstract.cfm?uri=ol-49-7-1848)。学習条件は単一波長、2偏波16QAM、32 GBd、0 dBm、8 sps、RRC 0.1、80 km、SSFM 0.1 km、\(\gamma=1.3,D=17,\alpha=0.2\)、NF 5 dB。2層、入力13,000 symbols、TITAN V。各スパンのCDと非線形を分離し、出力ASEを追跡。
- **追加確認**　出版社提供の公開キャプションで[図3](https://www.researchgate.net/figure/Calculation-time-versus-the-transmission-distance-of-01km-step-size-C-SSFM-channel_fig3_378815048)は固定0.1 km／最大0.05°の比較、[図4](https://www.researchgate.net/figure/Comparison-of-NMSE-with-different-training-methods-at-a-launch-power-of-0dBm-while-the_fig4_378815048)はASEなし検証を基準、[図6](https://www.researchgate.net/figure/a-SNR-of-the-constellations-obtained-through-the-subsequent-DSP-process-at-different_fig6_378815048)はX/Y偏波の800・1600 kmの星座図。
- **総説経由**　R §5.1、W §III-A。左右の単方向LSTMの最終状態を連結して全結合。訓練単一出力、簡略版は推論時に複数出力。QPSK・16/64QAMのSNR差 <0.5 dB、時間はSSFMの約1/10。
- **未確認・矛盾**　距離はW表IIIで2800 km、R表7で2400 km、C表1で1600 km。R表7の単一偏波表記は原報表1と不一致。13,000は入力系列長であり局所窓とは未確定。隠れ幅、窓、微調整手順、学習量、ASE追跡の詳細式も未確認。
- **移植候補**　0 dBm・8 spsを部分再現後、4 sps・3電力に対応。16 sps相当の実数次元と混同しない。

### 7. Shi 2025 — Seq2Seq-FDD

[著者研究室公開の掲載版、OL 50, 2286–2289](https://en.olife.sjtu.edu.cn/public/upload/20251226/2b2c0b04ff503ed5d131a5a5e58bc718.pdf) の本文を確認。

- **伝送**　図1(a)、Principle節。5–40波、DP-16QAM、140 GBd、150 GHz間隔、RRC 0.05、+8.5 dBm、80 km単位、NF 5 dB、4×波長数 sps。NP-SSFM最大位相0.005、C-SSFM 0.005 km。W表IIIの5波試験は+3.5～+8.5 dBm・1200 km。
- **構成・学習**　図1–2、4。線形物理モデル、3層BiLSTM、Gaussian ASE。入力幅80・隠れ240。窓 \(m+k+m\) の中央 \(k\) 個を出力。第1段20＋20＋20、第2段は \(k=600\) へ転移。第2段の反復は第1段の4.5%。推論では \(k=200,500,2000,5000,10000\) を評価。
- **評価**　式(1)、図3–5、表1。NMSEは全電界誤差エネルギーをSSFM出力エネルギーで正規化。5波・各25万symbols・1200 kmで \(3.7\times10^{-3}\)。RTX 3090 24 GB、各100万symbols・80 kmで0.66秒、vanilla 120秒、簡略Co-LSTM 0.96秒、NP-SSFM 145秒、C-SSFM 1265秒。40波ではNP-SSFMの0.22%。
- **未確認・矛盾**　試験時400 padding symbolsの左右内訳、第2段の \(m\)、損失・LR・epoch・採取スパンは未確認。[Supplement 1](https://opg.optica.org/ol/viewmedia.cfm?seq=s001&uri=ol-50-7-2286) は取得不能。図4周辺の本文は120 km、図5は1200 km。表1によるvanilla比短縮率は \(1-0.66/120=99.45\%\) で、抄録の99.88%と不一致。
- **移植候補**　32 GBd用に左右の必要長を再評価。学習時 \(k\) と推論時 \(k\) を別々に記録する。

### 8. Zheng 2025 — Learned SSFM

- **確認済み**　[出版社公開抜粋、Optics Communications 591, 132116](https://www.sciencedirect.com/science/article/abs/pii/S0030401825006443)、Introduction、Principle図1(a)、Simulation results図2–3。対称SSFMを教師とし、単一波長は学習刻み80 km／教師0.1 km、7波WDMは10 km／0.01 km。非線形演算で時間相関を考慮した並列重み付き和を使用する。
- **学習・評価**　距離を固定して最終スパンの出力から全段を勾配逆伝播で学習。ASE追跡あり。640 km超の単一波長ではC-SSFMおよび最大0.05°のNP-SSFM比で約20倍高速。両シナリオで星座SNR差 <0.5 dB。未学習SSFMよりNMSEを低減。
- **未確認**　[SSRN著者稿5230658、2025-04-25](https://doi.org/10.2139/ssrn.5230658) は書誌・抄録のみ。偏波、変調、速度、電力、実際のスパン長、学習パラメータの列挙、係数共有、近傍長、最適化、ASE更新方法、NMSE式(1)全文、計時機器。
- **移植候補**　共通80 kmスパンなら80 km刻みで1段、10 kmで8段。固定粗SSFMと同じ分割数で比較。全20段の終端教師による学習を独立した条件として扱う。

### 9. T. Zhang 2025 — S-SSFM＋FNO

- **確認済み**　[原報抄録、JLT 43, 3592–3604](https://opg.optica.org/jlt/abstract.cfm?uri=jlt-43-8-3592)。単一波長・最長2400 kmでSNR誤差 <0.1 dB。時間は固定0.1 km SSFMの7.5%、最大位相0.05°のNP-SSFMの17.5%。21波・800 kmではNMSE <0.0039、計算量削減99.6%／98.5%。
- **総説経由**　C §3.3.3、表1、図10、参照[82]。64 GBd、80 km単位。S-SSFMで線形と非線形の一部を処理し、正規化→FNO→逆正規化→ASE付加を各スパンで繰り返す。21波・2400 kmでNMSE \(1.37\times10^{-2}\)。
- **未確認**　偏波・変調の明示値、電力範囲、sps、**S-SSFM自体の刻み数**、FNO窓・幅・モード数、学習設定、SNR定義、機器。0.1 kmと0.05°は比較対象SSFMの設定。
- **移植候補**　単一波長・32 GBdで粗SSFMの分割数を探索し、同一粗SSFM単体との改善量を測定する。FNOが出力電界か加算残差を返すかは原報確認まで保留。

### 10. Yi 2025 — Koopman Neural Operator

[原報抄録・公開表I、II、IV、V、JLT 43, 10107–10118](https://opg.optica.org/jlt/abstract.cfm?uri=jlt-43-22-10107) を確認。

- **伝送**　28 GBd、PDM-16/32/64QAMをそれぞれ1600/800/400 kmで評価。表Iは80 km×20、1550 nm、損失0.2 dB/km、分散16、分散傾斜0.08、\(\gamma=1.32\)、EDFA NF 5 dB・利得16 dB。
- **構成・学習**　表II。Koopman作用素4層、\(h=32\)、GELU、Adam、LR 0.005、weight decay \(10^{-5}\)。偏波入力ベクトルと損失を改良。表Vで9,839,908パラメータ、訓練3906.76秒。
- **評価**　抄録・表IV–V。−3～+6 dBm、1600 kmで正規化MSE <0.0035、+6 dBmで0.0033。実乗算数は1 symbol・1偏波当たりKNO 18,031、0.1 km SSFM 1,989,026。CPU時間3.64対130.77秒、GPU時間0.01対9.82秒。表VのFNO \(h=32\) は29,541,285パラメータ、MSE 0.0045。
- **未確認**　チャネル数、sps、入力窓・配置、モード数、改良損失式、学習電力・データ量・epoch、スパン間の共有、ASE処理、CPU/GPU型番、計時系列長。表IIの \(h\) の原表記はHidden Layers。
- **移植候補**　28→32 GBdで入力長・周波数表現を再設計。原報の0.1 km固定基準と共通可変刻み基準を併記する。

### 11. Shi 2025 — パラメータ符号化

[著者研究室公開掲載版、Optics Express 33, 40851–](https://en.olife.sjtu.edu.cn/public/upload/20251226/5fc77dedcf99f8b392c521a0bb8957f8.pdf) の本文を確認。

- **伝送**　§2.1、表1、式(2)–(3)。DP、5波、基本30 GBd／50 GHz間隔、+3.5 dBm、80 km、RRC 0.1、20 sps、NF 5 dB。対称SSFM固定0.01 kmまたは最大位相0.005。EDFAでASEを付加。
- **構成**　§2.2–2.3、図1、表2。Seq2Seq-FDD。訓練20＋20＋20→40＋300＋40、推論40＋1000＋40。WDM平均電力mW、スパン長/80、サンプル間隔ps、速度/波長間隔を全結合で4倍に拡張し波形と連結。BiLSTM入力96。
- **学習**　§3、表3。比較実験は3層・幅80、条件当たり61,440 symbols・4 seeds、Smooth L1、Adam、500 epoch、初期LR 0.002 cosine。学習電力1.5/3.54/4.68/5.19/5.64/6.05、試験−2～+7を0.5刻み。学習スパン長30/50/80 km。速度・間隔組は20/25、25/30、30/35、40/45、50/60。§4.1の統合モデルは3層・幅240、61,440 symbols・2 seeds、1000 epoch、初期LR 0.002。教師生成はRTX 3090で約220分。
- **評価**　式(6)–(8)、図8–10、表4。電界NMSE、BER由来のQ誤差、時間削減率 \(1-T_{\rm NN}/T_{\rm SSFM}\)。800 km・RTX 3090 24 GBでNN 6.02秒、NP-SSFM 148／812秒（−1.5／+6）、固定SSFM 6339秒。CDC・3/10段DBP後の平均Q誤差0.06／0.04／0.04 dB。
- **未確認・矛盾**　データ採取スパン、統合モデルの条件全組合せ、計時系列長の上付き指数。§3.2と表3で試験スパン下限30／10 km。§4.3本文と図10(a)キャプションで40／30 GBd。
- **移植候補**　単一波長では波長間隔の比が未定義になるため除去か固定値を明記。電力のみの符号化と、波形のみの対照を置く。

### 12. Teng 2026 — SENO

- **主論文確認済み**　[原報抄録・表1、OL 51, 6751–6754、2026-12-03](https://opg.optica.org/ol/abstract.cfm?uri=ol-51-24-6751)。再利用可能な局所伝搬則を学習。従来NN比で最大96.8%誤差削減。未学習距離の最悪NMSE −58.83 dB（\(1.31\times10^{-6}\)）、最大相対劣化2.70 dB。400 kmの推論はSSFM 21.51秒、Full-link 1.20秒、Span-wise 4.12秒、SENO 6.32秒。SSFM比約3.4倍。確率整形実験のGMI改善0.21 bit/sym./pol.
- **補足資料**　[Supplement 1、表S1–S3、式(S1)、図S1–S3](https://doi.org/10.6084/m9.figshare.35075971)。入力窓40、CNN kernel 3/5/7/9、Transformer 2層・幅128・4ヘッド・FFN 512、出力ヘッド幅32、404,260パラメータ。AdamW、batch 512、最大1000 epoch、warm-up 20、最大LR \(5\times10^{-4}\) cosine。RTX 3060 Ti、\(2^{17}\) samples。距離汎化は80 km・5 dBm学習から5–120 kmへ無再学習、電力汎化は400 km、5 dBmから0–10 dBmへ評価。相対劣化は \(10\log_{10}(\mathrm{NMSE}_{gen}/\mathrm{NMSE}_{base})\)。
- **未確認**　主論文全文、局所ステップ長、1スパンの反復回数、学習可能な物理係数、窓40の左右内訳・出力数、シミュレーションの偏波・変調・sps・SSFM刻み・ASE。補足§3の30 GBd DP-16QAM・320/400 kmはオフライン実験条件。
- **移植候補**　局所ステップの仕様確認を優先。80 km反復と任意距離の外挿を分離し、共通3電力と5 dBm固定学習による汎化を別試験にする。

---

### 13. Yang 2021 — CGAN（既確認分）

- **確認済み**　[arXiv:2002.12648v2、§II–IV、表I、図5–6、11、14–18](https://arxiv.org/pdf/2002.12648v2)。単一偏波16QAM・30 GBd・4 sps・50 kmスパン・固定0.01 km。全リンク直接生成、周辺窓は1スパン当たり左右5 symbols、1 symbol出力。条件に電力mW、潜在変数10。敵対損失＋式(5)のL1、Adam 0.0005、batch 500。200 km学習は−2/0/2/4 dBm。1000 km・0 dBmで振幅正規化MSE 0.00925。図17–18は実乗算とRTX 2080 Ti上の計時。
- **未確認**　今回の追加調査対象外。条件別の全学習量は未整理。
- **移植候補**　DP化し、ASEを含む出力分布を評価。決定論モデルと別枠にする。

### 14. Yang 2022 — FDD-BiLSTM（既確認分）

- **確認済み**　[arXiv:2201.05502v3、表1、図1、式(9)、図3–5](https://arxiv.org/pdf/2201.05502v3)。30 GBd、50 GHz間隔、80 kmスパン、最大41波・1040 km。第1スパンのみ学習、固定正規化、窓6＋1＋6、3層BiLSTM全時刻連結→線形。Smooth L1、Adam、300 epoch、初期LR 0.001 cosine。図3(b)の5波学習電力は0.1/0.25/0.5/1/2 mW。NMSE記録ではASEを除外。計時基準は固定0.01 km／最大0.005 rad、RTX 3090、各偏波・各波16,384 symbols。
- **未確認**　今回の追加調査対象外。全構成の隠れ幅・学習量は未整理。
- **移植候補**　第1スパン学習および固定正規化を保ち、単一波長4 spsと20スパン累積誤差を評価。

### 15. Song 2022 — PINO（既確認分）

- **確認済み**　[arXiv:2208.08868v1、式(3)、図1–5](https://arxiv.org/pdf/2208.08868v1)。単一偏波16QAM、14 GBd、80 km×4、−3/0/+3 dBm、各808 symbols、OSNR 30 dB。窓4＋8＋4。I/Q別branchと距離・時間trunk、NLSE残差＋入力境界損失、教師ペア不要。各段EDFA NF 5 dB、ASE込みで後段へ転移。80 kmで95%以上のsymbol MSE <\(5\times10^{-4}\)。320 km・\(2^{17}\) symbolsで約1013倍高速と報告。
- **未確認**　SSFM基準刻み、最適化詳細、計時機器・学習費込みかどうか。
- **移植候補**　DP-Manakov残差への変更、20スパン転移に要する再学習費を分離する。

---

### 台帳への統合時に残す注意点

1. **Wの再実装条件**　§III-B/C、式(6)–(12)では第1・3・5・7・9スパンから教師生成、EDFA前出力、4×波長数 sps、7680 symbols/偏波、8:2:1分割、batch 512、Smooth L1、Adam、1000 epoch、初期LR \(5\times10^{-4}\) cosine。各原報の未確認値に転記しない。
2. **Wの評価定義**　式(13)–(17)のNMSEは全電界基準。Q誤差は \(Q_{\rm SSFM}-Q_{\rm DL}\) の符号付き。BER \(4\times10^{-2}\) を基準に受信側追加雑音を使用。共通比較で絶対誤差を採用する場合は別定義として明示する。
3. **Wの不整合**　既知の図7・表Vの320/800 km差に加え、表VIおよびp.15本文のSeq2Seq窓544は、本文内訳22＋500＋200＝722と一致しない。左右22なら544になるが、これは算術上の修正候補であり原文未確認。DeepONetも表VIのhidden layer 4に対し、hidden sizeが5個列挙される。
4. **評価漏洩**　W §III-Cは最適パラメータをtest setの結果で選ぶと記述。共通比較ではvalidationで選択し、testは最終評価用に保持する。
5. **計時**　原報間で系列長・波長数・CPU/GPU・刻み規則が異なる。0.005 rad、単位未記載0.005、0.05°を別項目として保存する。

## 状態

Song 2022 の PINO は[両偏波 Manakov 方程式を使う派生版](README.md)を実装しました。20 スパンで重みを共有し、学習時の入力は送信場と自己展開から作ります。教師は validation の選択・照合と test の評価に使います。CPU の少数更新で経路を確認し、本学習と精度の判定は未実施です。

全区間型の `direct_bilstm`（Wang 2020）と `cgan`（Yang 2021）は[共通条件への派生版](README.md)を実装しました。CPU の少数更新による経路確認までで、本学習と精度の判定は未実施です。

研究ごとの実施状況は #78 のチェックリストと、報告書（`reports/forward/`）の表で更新します。
