# performer — FAVOR+ による線形 Attention（論文8）

Choromanski et al., ICLR 2021（Lemma 1、Eq. 4、Sec. 2.4、App. A.2–A.3、B.2）の FAVOR+ で、共通 Transformer の softmax Attention だけを置き換えたモデルです。公式実装 google-research/performer `fast_attention` の数値処理に合わせています。光伝送の原論文条件はないため、`paper_reproduction` は「該当なし」で、`common_comparison` と `ablation` で評価します。

## 実装

- **正のランダム特徴**:

  φ⁺(x) = m^{-1/2}·(exp(ωᵢᵀx̃ − ‖x̃‖²/2 − max) + 1e-6)、x̃ = d^{-1/4}·x

  1/√d の尺度は q と k に分けて吸収します。数値安定のための max の引き算は、query ではトークンごと、key ではトークンと特徴の全体で行います。この max は勾配から切り離します。
- **双方向 Attention**: Att = D̂⁻¹ Q′((K′)ᵀV)、D̂ = diag(Q′((K′)ᵀ1)) です。
- **ω の生成**: d×d のブロックを厳密に直交化し、各行を iid ガウスベクトルのノルムで尺度合わせします（`orthogonal_features: false` で iid ガウス）。
- **特徴の再抽選**: 学習モードの forward 呼び出し `redraw_interval` 回（既定 1000。lucidrains 実装の既定値、論文は「定期的に」）ごとに再抽選します。
  - 乱数は大域の CPU 生成器を使うので、デバイスによりません。
  - 呼び出しカウンタは persistent buffer なので、完全な再開でも同じ予定で再抽選されます。
- **評価時の固定**: 評価時は ω を固定し、buffer として state dict に保存します。test の BER は `best.pt` から再現できます。
- **Attention 重みの dropout**: 明示的な重み行列がないため使いません。
- **併用しないもの**: 物理マスクと相対位置バイアスは FAVOR+ の中で表せないため、組み合わせません（設定で拒否します）。

## 計算量

head あたりの理論乗算数は 4Nmd + 3Nm + 3Nd で、N に比例します。

- 4Nmd: 特徴への射影、(K′)ᵀV、Q′(·)。
- 3Nm: exp と分母。
- 3Nd: ノルムと除算。台帳 No. 8 の近似式 4Nmd + 3Nm + Nd に、二乗ノルム 2Nd を加えたものです。

実行値には d^{-1/4} と m^{-1/2} の尺度合わせ（2Nd + 2Nm）も含めます。厳密な Attention は 2N²d + 3N² で、N ≈ 2m が損益分岐です。

| ファイル | 条件 | params | RMPS 理論 / 実行（DP 時刻あたり） | 先読み |
| --- | --- | ---: | ---: | ---: |
| `performer.yaml` | 共通、m = 64、L_in = 256 | 69,572 | 206,808 / 209,408 | 64 |
| `performer_m16.yaml` | m = 16 | 69,572 | 155,352 / 156,416 | 64 |
| `performer_m256.yaml` | m = 256（論文の既定値） | 69,572 | 412,632 / 421,376 | 64 |
| `performer_l128.yaml` | L_in = 128 | 69,572 | 206,768 / 209,408 | 32 |
| `performer_l512.yaml` | L_in = 512 | 69,572 | 206,828 / 209,408 | 128 |

厳密な Attention の相手は `transformer_l128.yaml`・`transformer.yaml`・`transformer_l512.yaml`（209,072 / 280,792 / 424,172）です。m = 256 は L_in = 256 の厳密な Attention より重くなります。

## メモリと速度の測定（学習なし）

`analysis.attention_scaling(lengths=(128, …, 4096), n_features=64, windows=8, device="cuda")` は、各 L で ContextSpec(L/4, L/2, L/4) の厳密版と FAVOR+ 版を作り、`evaluation.benchmark.measure` で遅延とピークメモリ（CUDA のみ）を記録します。窓の数はすべての L で同じです。

コマンド: `python -m optical_comm.models.performer.analysis --device cuda --out <path>.json`

厳密版のスコア行列は窓数 × heads × L² の float32 です。L = 4096、8窓では約 2 GB/層になるので、GPU を共有している場合は注意してください。

## 原論文からの変更点

- 学習は共通の手順に従います（論文 App. A.2: Adam β = (0.9, 0.98)、lr 1e-3、clip 0.5、weight decay 0.1、dropout 0.1 は採用しません）。
- 共通条件の m は 64 です（論文の既定は 256）。
