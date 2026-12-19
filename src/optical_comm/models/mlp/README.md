# mlp — 受信窓を直接入力する MLP

## 論文と構成

- **論文 2**: P. J. Freire et al., "Neural Networks-based Equalizers for Coherent Optical Transmission: Caveats and Pitfalls", arXiv:2109.14942v3。Fig. 2 の MLP、Sec. II の入出力、Eq. 10 の乗算数。
- **論文 1 の比較対象**: Zhang et al. の Triplet 特徴 NN（`triplet_nn`）に対し、受信窓をそのまま入力する比較モデルとして使う（[docs/papers/source-papers.md](../../../../docs/papers/source-papers.md) §1 の比較案）。

```text
窓 [B, L_in, 4] → flatten（L_in·4）→ Linear 481 → tanh → Linear 31 → tanh → Linear 263 → tanh → Linear（2 または 4）
```

乗算数（1 パス）は Eq. 10 の `C_MLP = n_s·n_i·n1 + n1·n2 + n2·n3 + n3·n_o`。論文条件（n_s = 51、n_i = 4、n_o = 2）では 121714。

## 光シンボル復元への適用

- 入力は共通 DSP 後の両偏波シンボルの窓（`Re X, Im X, Re Y, Im Y`）で、1 窓から1つの DP 時刻を復元する（`ContextSpec(left, 1, right)`）。
- `polarization: swap`: 2 出力の同じネットワークで、X は `(X, Y)` から、Y は XY を入れ替えた窓 `(Y, X)` から復元する。論文は1偏波の出力を示す。入れ替えで同じ重みを Y にも使うのは、今回の読み方（台帳の採用仮定 6）。`joint`: 4 出力で両偏波を同時に復元する。
- `output_mode: symbol` はネットワーク出力を送信シンボルとする（論文）。`distortion` は受信した中央シンボルからネットワーク出力を引く（共通条件）。

## 設定ファイル

| ファイル | 窓 | 偏波・出力 | パラメータ | 理論乗算/窓（DP 時刻あたり） |
| --- | --- | --- | --- | --- |
| `configs/model/mlp_freire.yaml` | M = 51（`ContextSpec(25, 1, 25)`） | swap・symbol | 122491 | 243428（1 パス 121714） |
| `configs/model/mlp.yaml`（共通条件） | `ContextSpec(64, 1, 64)`、L_in = 129 | joint・distortion | 273091 | 272312 |

## 原論文からの変更と仮定

- 「25 タップ」は N = 25、窓は M = 2N + 1 = 51（論文の記載どおり）。
- 初期化は記載なし: 重みは Xavier 一様、バイアス 0（Transformer 系と同じ規約）。
- 学習は論文（Adam lr 1e-3、batch 2048、最大 1000 epoch）ではなく [実験手順](../../../../docs/architecture/experiment-protocol.md) に従う。
- 共通条件では窓を前後 64 シンボルに広げ、joint・distortion にする（構造の大きさは論文のまま）。

## 共通の基盤（`window.py`）

`mlp`、`triplet_nn`、`bilstm`、`cnn`、`cnn_bilstm` が共有する基底クラス `WindowEqualizer` をこのパッケージに置く。内容は次のとおり。

- 1 窓から 1 時刻を復元する契約、`joint`/`swap` の偏波処理（swap の 2 パスは1つのバッチで実行）
- `output_mode` の設定、演算数の集計（`Tally`）と `OpCount` の組み立て、初期化
- 演算数の規約: 1 窓 = 1 DP 時刻、swap では 2 パス分。活性化関数は乗算に数えない（Freire et al. Eq. 10）。FLOPs は積和を 2、要素ごとの演算を 1 とする

新しい単一出力の窓モデルは `network()`（`[B, L_in, 4] → [B, 2 or 4]`）と `count()` を実装する。
