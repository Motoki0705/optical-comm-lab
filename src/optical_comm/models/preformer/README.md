# preformer — 多重スケールの区間相関 Attention（論文9）

Du et al., arXiv:2202.11356v1 の Sec. 3.3（Eqs. 2–8）と著者コード github.com/ddz16/Preformer（commit 6836905e、MIT）に基づき、Multi-Scale Segment-Correlation（MSSC）を共通の encoder に入れたモデルです。原論文は長期の時系列予測が対象で、光伝送の原論文条件はありません。`paper_reproduction` は「該当なし」とし、`common_comparison` と `ablation` で評価します。

## 実装（著者コードに従う点）

- **区間相関**: Q, K, V（head あたり [N, d_head]）を長さ L_s の区間に切り、区間どうしのスコアを c_ij = ⟨Q_i, K_j⟩_F / √(L_s·d_head) とします。j 方向の softmax で Y_i = Σ_j ĉ_ij V_j です。尺度は論文 Eq. 2 の 1/(d·L_seg) ではなく、コードの値を使います。
- **多重スケール**: L_l = 2^l·L₀、l = 0 … ⌊log2(N/L₀)⌋ です（`max_scales` で上限を設定可能）。
  - 重みは 2^{−l}/Σ2^{−l} です（論文 Eq. 6 の 2^l は誤植で、コードに合わせます）。
  - Q/K/V の射影は全スケールで共有します。
- **トークン数の制約**: N = L₀·2^K でなければ構築時に拒否します。共通条件は N = 256、L₀ = 4 で、7スケール（4…256）です。

## 光シンボル復元への適用（変更点）

- **予測対象**: 受信窓の中の送信シンボルです。入力と出力の位置が揃うので、decoder を使わず、encoder だけの MSSC と位置ごとの出力ヘッドにします（推定）。
- **外した要素**: 系列分解（移動平均）と時間共変量は使いません。
- **埋め込み**: Y_i[k] は V_j[k]（区間内の同じ位置）だけを混ぜます。L₀ > 1 では、任意のシンボル間隔の相互作用は埋め込みを通してしか表せません。そこで局所の conv1d（k = 9）埋め込みを使います。
- **予測型（PreMSSC）**: 1区間ずらした規則 Y_i = Σ_j ĉ(Q_{i−1}, K_j)·V_{j+1}（Eq. 8）を、アブレーション（`predictive: true`）だけで使います。i ≥ 1 に適用し、区間0は前の区間がないため通常の規則のままです。
- **学習**: 共通の手順に従います（論文の Adam lr 1e-4・10 epoch・batch 32 は採用しません）。

## 区間境界の誤差の解析

`analysis.segment_error_profile(recovered, split, segment_length=L0, token_offset=0)` と `analysis.model_error_profile(model, recovered, split)` を使います。

- `predict_split` と同じ敷き詰めで、各復元位置の出力ブロック内オフセットを求めます。
- そのオフセットを窓内のトークン位置に換算し、区間内の位置と最寄りの区間境界までの距離を求めます。
- それぞれごとに、平均二乗誤差（1偏波シンボルあたり）と SER を返します。

## 設定ファイル

| ファイル | 条件 | params | RMPS 理論 / 実行（DP 時刻あたり） | 先読み |
| --- | --- | ---: | ---: | ---: |
| `preformer.yaml` | 共通、L₀ = 4 | 69,572 | 205,272 / 205,312 | 64 |
| `preformer_l0_1.yaml` | L₀ = 1 | 69,572 | 417,752 / 417,792 | 64 |
| `preformer_l0_16.yaml` | L₀ = 16 | 69,572 | 154,648 / 154,688 | 64 |
| `preformer_predictive.yaml` | 予測型、L₀ = 4 | 69,572 | 202,681 / 202,721 | 64 |

head・スケールあたりの乗算は、区間組数 × (2·L_s·d_head + 3) + N·d_head（スケールの重み）です。
