# 伝送路と残留歪みの可視化

`nlc visualize <図の種類>` で、伝送中の信号の変化と、共通 DSP の後に残る歪みを図にします。探索用の図で、報告書の数値の出典にはしません。

| 図の種類 | 内容 | データ |
| --- | --- | --- |
| `distance` | スパンごとの SNR と、5地点の星座図（濃さは点の密度の平方根） | 専用 seed のシミュレーション |
| `causes` | ASE のみ・Kerr のみ・両方の SNR と、誤差電力に占める割合 | 専用 seed のシミュレーション |
| `error-vectors` | 星座点ごとの誤差の 1σ 楕円と、振幅方向・位相方向の標準偏差 | 固定データの val（または train） |
| `error-correlation` | 位相誤差・振幅誤差の自己相関と、X/Y 偏波間の相関 | 固定データの val（または train） |

```bash
nlc visualize causes                                  # 共通伝送路、-3〜+7 dBm
nlc visualize distance --power 0 --power 6
nlc visualize distance --channel shi_dp16qam_100gbd_5x100km
nlc visualize error-correlation --dataset freire_dp16qam_28gbd_15x100km --power 0
```

- `link.py` と `residual.py` が計算、`figures.py` が描画、`runs.py` がデータの読込と保存を担当します。伝搬と DSP は `forward.link.ForwardLink` と `dsp.chain` をそのまま使います。
- 保存先は `outputs/visualization/<図の種類>-<名前>-<条件のハッシュ>/` です。`figure.png`、`data.json`（条件・数値・由来）、`run_status.json` を書き、`distance` は描いたシンボルも `arrays.npz` に残します。条件が同じなら上書き、違えば別の場所になります。
- `causes` の3条件は同じビットと同じ ASE の乱数を使います。ASE のみと Kerr のみの割合の和は、両者の相互作用の分だけ 100% からずれます。
- 途中の距離では、そこまでに累積した分散（送信側の事前補償を差し引いた分）だけを CDC で戻します。
- `distance` と `causes` は単一キャリアの伝送路だけに対応します。GPU を使うときは `outputs/.gpu.lock` を待ちます。
- 図を追加するときは、計算を配列で返す関数と描画関数に分け、計算は答えの分かる信号でテストします。
