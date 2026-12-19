# components — Transformer 系等化器の共通部品

`components` はモデルパッケージではありません（registry の自動探索から除外）。`transformer`・`masked_transformer`・`nleformer`・`performer`・`preformer`・`ltne` の6系統が、ここにある1つの encoder 骨格を共有します。各系統は `EncoderEqualizer` を継承し、`build_attention` か `build_ffn` だけを差し替えます。したがって、アブレーションで変わる部品は常に1つです。

| ファイル | 役割 |
| --- | --- |
| `config.py` | 全系統共通の平坦な設定 `EncoderConfig`。共通条件の既定値と入力検証を持つ |
| `backbone.py` | `EncoderEqualizer`: トークン化、埋め込み、CLS、位置符号、N 層、ヘッド、偏波の扱い、出力モード、演算数 |
| `embedding.py` | `linear`・`conv1d`（`same`/`valid`）・`none` の埋め込みと、float32 のビット展開（Gautam et al.） |
| `positional_encoding.py` | 固定の正弦波、または学習可能な表 |
| `encoder.py` | Post-LN（既定）／Pre-LN の encoder 層 |
| `feedforward.py` | 標準 FFN（ReLU 等）と gated FFN（NLEformer Eqs. 11–14） |
| `heads.py` | 位置ごと線形、Hamgini の窓ヘッド、flatten、CLS |
| `attention/` | `softmax`（相対位置バイアスは任意）、`masked`（Hamgini マスク）、`gqa`、`favor`（FAVOR+）、`segment`（MSSC） |
| `ops.py` | 演算数の集計規約 |

## 入出力と偏波

入力窓は `[B, L_in, 4]` で、チャネルは `(Re X, Im X, Re Y, Im Y)` です。出力は `[B, out, 4]` です。

- `polarization: joint`: 1つのネットワークが4出力を返します。
- `polarization: swap`: 1偏波用のネットワーク（2出力）を、X 用には `(X, Y)`、Y 用には XY を入れ替えた `(Y, X)` に適用します（論文 1・2・3・5）。2回の適用は1つのバッチにまとめて実行します。このため、FAVOR+ の再抽選カウンタは学習1ステップで1回だけ進みます。

トークンの種類は3つです。

- `symbols`: 1位置 = 1トークン、4特徴。
- `own_pol`: 1位置 = 1トークン。自偏波の I/Q の2特徴だけを使います（LTNE）。
- `float32_bits`: 自偏波の各スカラーを1トークンとし、IEEE-754 の32ビットに展開します（Gautam et al.）。

出力ヘッドは `head` で選びます。`position` は出力ブロックの各位置の中心トークンを読みます。トークン番号は `left − offset` から始まり、`valid` 畳み込みでは `offset = (k−1)/2`、それ以外は 0 です。

`output_mode` は設定で選びます。`distortion`（既定）は、受信シンボルから推定歪みを引きます。`symbol` は、ネットワークの出力をそのまま復元シンボルとします。契約 `models.base.Equalizer.output_mode` は ClassVar ですが、この系統ではインスタンス属性で上書きします（親への報告事項）。

## 初期化と再現性

初期値は torch の大域 RNG から引きます。`build_model` の前に `torch.manual_seed`（または `training.trainer.seed_everything`）を呼べば、初期値は決定的です。

- 重み: Xavier-uniform。
- バイアス: 0。
- LayerNorm: gain 1、bias 0。
- CLS と学習位置符号: N(0, 0.02²)。
- 相対位置バイアス: 0。

設定 dataclass の実体は `self.config` の1つだけです。`best.pt` から `registry.build_model(name, config)` で再構築できます。

## 演算数の規約（`ops.py`）

1窓・1パスあたりで数え、`swap` では2倍します。`OpCount.per_symbol()` は `out`（DP 時刻）あたりの値で、1偏波シンボルあたりはその半分です。

- `real_mults_theoretical`: 論文の RMPS 規約に従います。
  - 密な積はすべて数えます。特徴生成も含みますが、ビット展開は乗算 0 です。
  - softmax は 1スコアあたり3（Hamgini Eq. 6 の規約）です。
  - LayerNorm は1要素あたり3、活性化関数は数えません。
  - マスクで不要になったスコア・値の積と、`same` 畳み込みのゼロ詰めタップは除きます。
- `real_mults_executed`: 実装が実際に行う乗算です。密行列を計算してからマスクする場合や、FAVOR+ の d^{-1/4}・m^{-1/2} の尺度合わせを含みます。
- `flops`: 積和を 2、要素ごとの演算（バイアス、残差、活性化、softmax の各段）を 1 と数えます。

## 拡張点

新しい Attention を加えるときは、`attention/base.SelfAttention` を継承して `forward` と `count(tally, n_tokens)` を実装し、モデル側では `build_attention` を上書きします。射影の名前（`q_proj`・`k_proj`・`v_proj`・`out_proj`）は全変種で共通です。
