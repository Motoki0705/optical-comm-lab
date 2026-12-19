# triplet_nn — Triplet 特徴の全結合 NN（受信側）

## 論文と構成

- **論文 1**: S. Zhang et al., "Field and lab experimental demonstration of nonlinear impairment compensation using neural networks", Nat. Commun. 10:3033 (2019)。
  - Eq. 2: Triplet の定義
  - Eq. 4: 選択規則
  - Fig. 4: ネットワーク
  - Fig. 6: Nt と間引き
  - Eq. 6: RMPS

X 偏波、位置 k の Triplet（Eq. 2）:

```text
T_mn = H_{n+k} H*_{m+n+k} H_{m+k} + V_{n+k} V*_{m+n+k} H_{m+k}
     = (H_{n+k} H*_{m+n+k} + V_{n+k} V*_{m+n+k}) · H_{m+k}
```

選択規則（Eq. 4）: `|m| ≤ L/2`、`|n| ≤ min(ρ⌈L/2⌉/|m|, L/2)`。実部と虚部の `2Nt` 入力をネットワークに通す。

```text
2Nt → Linear 2 → LeakyReLU → Linear 10 → LeakyReLU → Dropout 0.5 → Linear 2（X シンボルの歪みの実部・虚部）
```

Y 偏波は、XY を入れ替えた窓に同じ重みを使う（論文の方式）。Triplet はモデルのデバイス上で、添字の gather による複素テンソル演算で一括して作る（位置のループなし）。

## 光シンボル復元への適用

- 入力は共通 DSP 後の両偏波の窓。中央 k の Triplet は窓内の位置 `k + n`、`k + m + n`、`k + m` から作る。
- 出力は歪みの推定値で、受信した中央シンボルから引く（`distortion` 固定）。偏波は `swap` 固定（特徴が偏波ごとに定義されるため）。
- 窓の大きさは選ばれた (m, n) の最大の `|m|`、`|n|`、`|m + n|` で決まる。L = 150、ρ = 1.27 では `ContextSpec(76, 1, 76)`。

## Nt と ρ の選び方、m = 0 の扱い

- L と ρ の値は論文に記載がない。Fig. 6 の軸（|m|、|n| ≲ 75）から L = 150 とした。間引き前の Nt = 1929 に一致する ρ = 1.27 を採用した（ρ⌈L/2⌉ = 95.25、すなわち m ≠ 0 では |m|·|n| ≤ 95）。
- m = 0 では上限 ρ⌈L/2⌉/|m| を極限の ∞ とみなし、|n| ≤ L/2 の 151 個を残す。n = 0 もすべての m で残る。選ばれる集合は m と n について対称で、(0, 0)（SPM 型の項）を含む。T_mn と T_nm は別々の特徴にする（対称性によるまとめはしない）。

## 計算量

- 論文 Eq. 6 の RMPS は `4Nt + 42` で、Triplet の生成と活性化は LUT とみなして数えない。Nt = 1929 では 7758。全結合層だけなら `2Nt·2 + 2·10 + 10·2 = 4Nt + 40` で、残りの 2 の内訳は記載なし。
- 今回の `real_mults_theoretical` は、Triplet の生成を含める（台帳の採用仮定 7）。因数分解した形で、複素積 3 回 = 実数乗算 12 回/Triplet とし、窓をまたいだ再利用はしない。
  - 1 パス: 16Nt + 40 = 30904
  - 1 DP 時刻（swap の 2 パス）: 61808
  - Eq. 6 の値は `OpCount.notes` に記録する

## 設定ファイル

| ファイル | 用途 | Nt | 窓 | パラメータ | 理論乗算/窓 |
| --- | --- | --- | --- | --- | --- |
| `triplet_nn_zhang.yaml` | 論文条件 | 1929 | `ContextSpec(76, 1, 76)` | 7770 | 61808 |
| `triplet_nn.yaml` | 共通条件（同じ構成） | 1929 | 同上（前後 64 以上） | 7770 | 61808 |

## 原論文からの変更と仮定

- **受信側だけ**: testbed に送信側 NN がないため、論文の Tx 側 NN-NLC（0.35 dB）は再現しない。
- **間引きをしない（変更）**: 入力重みの大きさによる間引き（κ = −22 dB で Nt 1929 → 615）は、学習・間引き・再学習の2段階が必要で、共通の runner では行わない。1929 個すべてを使う。
- Leaky ReLU の傾きは記載なし: 0.01（PyTorch 既定）。初期化は Xavier 一様、バイアス 0。
- 学習用波形の複数回取得の平均（雑音低減）と、Eq. 5 の電力による尺度変換は使わない（電力ごとに学習する）。
- 学習は [実験手順](../../../../docs/architecture/experiment-protocol.md) に従う（論文は Adam lr 1e-3、batch 100）。
