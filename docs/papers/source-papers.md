# 光ファイバー非線形補償の9論文と共通伝送路での再現方針

2026年12月19日整理。以下の数値は各論文の報告値で、今回の実験は未実施。各節の「比較案」は今後の実験設計を示す。

**全モデルに同じ受信信号と正解シンボルを渡す。** 光伝送を扱う7本のうち、LTNEは周波数領域のOFDM信号を対象とする。PerformerとPreformerの2本は汎用モデルで、光伝送への適用自体が検証課題になる。共通条件に合わせて原論文から変更した点は結果と一緒に記録する。

## 共通伝送路を再利用するための設計案

- **送信と伝搬**　変調方式、偏波、ボーレート、パルス整形、スパン長・数、損失、分散、非線形係数、増幅器雑音、伝搬計算の刻み幅を共通設定にまとめる。具体値は未決定。候補はDP-16QAMと標準シングルモードファイバーの組み合わせ。
- **データの固定**　送信電力・乱数シードごとに伝搬を一度実行し、共通の受信DSPを通した両偏波の複素信号、正解系列、時刻対応、設定とデータIDを保存する。学習・検証・テストには独立した系列を用い、分割後に窓を切り出す。
- **モデルの交換**　モデル側で入力窓、Triplet特徴量、セグメント化を処理する。歪みを予測するモデルは受信信号から予測値を引き、全方式で同じ位置の復元シンボルを返す。新モデルを追加しても伝搬計算は再実行しない。
- **評価**　共通DSPのみの結果を基準に、送信電力ごとのBERとQ値を記録する。Q値の算出法、評価区間、未来側の参照長を統一または明記する。計算量は特徴抽出込みで復元シンボルあたりの実数乗算回数（RMPS）とFLOPsを区別し、推論時間には機器・精度・バッチサイズを添える。

## 光伝送を対象にした7本

### 1. 全結合型NNによる歪み推定

S. Zhang et al.（2019）[Field and lab experimental demonstration of nonlinear impairment compensation using neural networks](https://doi.org/10.1038/s41467-019-10911-9)

Fig. 4では3シンボルの積から作るTriplet特徴量を入力し、2ユニットと10ユニットの隠れ層で非線形歪みの実部・虚部を推定する。2,800 km伝送で単一ステップのフィルタ付きDBPに対しQ値が約0.35 dB向上した。

**比較案**　特徴量生成の乗算も集計する。受信窓を直接入力するMLPを別に用意すると、物理知識を入れた効果を調べられる。

### 2. BiLSTMとMLPの比較

P. J. Freire et al.（2022年改訂版）[Neural Networks-based Equalizers for Coherent Optical Transmission: Caveats and Pitfalls](https://arxiv.org/abs/2109.14942)

Fig. 2にBiLSTMとMLPの構成がある。BiLSTMの隠れユニット数は226、標準入力は25タップ。系列の繰り返しなどによって評価が過大になる危険を論じる。

**比較案**　同じ入力窓と独立したテスト系列を使って両モデルを比較し、双方向処理で必要な先読み量も記録する。

### 3. CNN＋BiLSTMの実測データへの適応

P. J. Freire et al.（OFC 2022）[Domain Adaptation: the Key Enabler of Neural Network Equalizers in Coherent Optical Systems](https://arxiv.org/abs/2202.12689)

CNNは224フィルタ、カーネル幅10。BiLSTMは226隠れユニット。シミュレーションで事前学習し、CNNを固定して実測データでLSTMを再学習する。3種類の伝送実験で校正に必要な学習資源を最大99%削減した。

**比較案**　共通データで複合モデルを評価する。CNN単体は追加の比較対象とする。実測データがない段階では、実測への転移効果は未検証と記す。

### 4. 通常のTransformer

N. Gautam et al.（2023）[Transformer-based Nonlinear Equalization for DP-16QAM Coherent Optical Communication Systems](https://arxiv.org/abs/2308.12262)

DP-16QAM伝送で距離と送信電力を変え、DBP、全結合NN、BiLSTMと比較した。

**比較案**　軽量化の基準として、全位置に注意を向けるTransformerを共通条件で評価する。入力窓と一度に復元するシンボル数を記録する。

### 5. 物理モデルに基づくAttentionマスク

B. Behinaein Hamgini et al.（2023年公開、2024年改訂）[Application of Transformers for Nonlinear Channel Compensation in Optical Systems](https://arxiv.org/html/2304.13119v3)

摂動理論に基づくマスクとブロック処理を導入した。Table VIのブロック長128では、マスクによりRMPSが511,000から307,000に減少し、Q値は8.71から8.68 dBに変化した。

**比較案**　ブロック長ごとにマスクの有無だけを変える。通常の密行列を計算してからマスクする実装では、理論上省略できる乗算と実際の速度を分けて報告する。

### 6. LTNEによるOFDMのIQ復元

X. Fang et al.（2026年6月）[Lightweight Transformer-based nonlinear equalization for robust IQ recovery in WDM PDM CO-OFDM systems](https://doi.org/10.1016/j.optcom.2025.132837)

周波数領域の近接サブキャリアから窓の中央を復元する。著者らは標準Transformer比で推論速度10倍、パラメータ数55.6%削減を報告した。

**比較案**　共通の単一キャリア信号に時間方向の局所Attentionを適用する場合は「LTNEを参考にした派生実験」と明記する。原方式の検証にはOFDMの送受信処理が必要になる。

### 7. NLEformerによる軽量化

J. Shi et al.（2026年9月）[NLEformer: a lightweight Transformer-based nonlinear equalizer for high-speed coherent optical communication systems](https://doi.org/10.1364/OE.605918)

Grouped-Query Attention（GQA）とEfficientFFNを採用。100 Gbaud DP-16QAMで、従来のTransformerに対しパラメータ数45.9%削減、復元シンボルあたりのFLOPs 45.8%削減、最大Q値0.84 dB向上を報告した。[著者所属大学の抄録](https://kyushu-u.elsevierpure.com/en/publications/nleformer-a-lightweight-transformer-based-nonlinear-equalizer-for-2/)

**比較案**　通常構成、GQAのみ、EfficientFFNのみ、両方の4条件で各変更の寄与を測る。GQAでも全位置間の相関計算は系列長の二乗に比例する。

## 光伝送への応用を検証する2本

### 8. Performerによる線形Attention

K. Choromanski et al.（ICLR 2021）[Rethinking Attention with Performers](https://arxiv.org/abs/2009.14794)

FAVOR+でSoftmax Attentionを近似する。特徴次元とランダム特徴数を固定すると、Attentionの計算時間とメモリは系列長に対して線形に増える。

**比較案**　通常のTransformerのAttentionを置き換え、窓長とランダム特徴数を変えてQ値、推論時間、ピークメモリを測る。短い窓での近似処理の負担も確認する。

### 9. Preformerによる区間単位の相関学習

D. Du et al.（2022年公開）[Preformer: Predictive Transformer with Multi-Scale Segment-wise Correlations for Long-Term Time Series Forecasting](https://arxiv.org/abs/2202.11356)

長期時系列予測のため、複数の長さに分割した区間どうしの相関を学ぶ。Performerとは異なる手法。

**比較案**　予測対象を受信窓内の送信シンボルに変更する。区間長を変え、区間の境界付近で復元誤差が増えるか調べる。

## Claudeで実装する際の記録項目

各実験には論文番号、参照した図表、原論文からの変更点、共通データID、モデル設定、乱数シード、実行コマンド、評価結果を残す。原論文の条件を確認できない設定には「仮定」と記す。共通データでの比較結果と原論文の報告値は別の列に保存する。
