# 伝送路と残留歪みの可視化

`nlc visualize <図の種類>` で、伝送中の信号の変化と、共通 DSP の後に残る歪みを図にします。探索用の図で、報告書の数値の出典にはしません。

| 図の種類 | 内容 | データ |
| --- | --- | --- |
| `distance` | スパンごとの SNR と、5地点の星座図（濃さは点の密度の平方根） | 専用 seed のシミュレーション |
| `causes` | ASE のみ・Kerr のみ・両方の SNR と、誤差電力に占める割合 | 専用 seed のシミュレーション |
| `error-vectors` | 星座点ごとの誤差の 1σ 楕円と、振幅方向・位相方向の標準偏差 | 固定データの val（または train） |
| `error-correlation` | 位相誤差・振幅誤差の自己相関と、X/Y 偏波間の相関 | 固定データの val（または train） |
| `compensation` | DSP only・DBP・学習済みモデルの出力の星座図、大きなずれの割合、残った誤差電力の内訳、似た位相誤差が続く長さ | 共通比較の完了した実行と、その固定データの val |
| `patterns` | どんな振幅の並びで判定を誤るか、誤りの周りにあるシンボルの電力、手法ごとの誤り率と、直した誤り・新しくできた誤り | 共通比較の完了した実行と、その固定データの val |
| `power-map` | 最初の数スパンの瞬時電力（時間×距離）と、平均・上位 1% の電力 | 専用 seed のシミュレーション |
| `spectrum` | 距離ごとのスペクトル（ASE あり・なし）と、信号の帯域の外に出た電力 | 専用 seed のシミュレーション |
| `receiver` | 共通 DSP の各段の星座図と波形の振幅 | 固定データの val の1フレーム |
| `explorer` | 距離・送信電力・残す原因を操作し、星座図・SNR・スペクトルを連動して見る HTML | 専用 seed のシミュレーション |

```bash
nlc visualize causes                                  # 共通伝送路、-3〜+7 dBm
nlc visualize distance --power 0 --power 6
nlc visualize distance --channel shi_dp16qam_100gbd_5x100km
nlc visualize error-correlation --dataset freire_dp16qam_28gbd_15x100km --power 0
nlc visualize compensation --power 6                  # 既定は DBP 2種類、BiLSTM、Masked Transformer
nlc visualize compensation --run linear --run common_extended/bilstm
nlc visualize patterns                                # 比べる手法は compensation と同じ指定
nlc visualize power-map --spans 1 --shown 24
nlc visualize spectrum --power 6
nlc visualize receiver --power 0
nlc visualize explorer                                # -3〜+7 dBm、GPU で約5分
```

- `link.py`（距離と原因）、`signal.py`（波形とスペクトル）、`residual.py`（誤差）、`patterns.py`（判定の誤りと並び）、`methods.py`（補償した出力）、`explorer.py`（HTML 用の集計と書き出し）が計算、`figures.py` が描画、`runs.py` がデータの読込と保存を担当します。伝搬と DSP は `forward.link.ForwardLink` と `dsp.chain` をそのまま使います。
- 保存先は `outputs/visualization/<図の種類>-<名前>-<条件のハッシュ>/` です。`figure.png`（`explorer` は `explorer.html`）、`data.json`（条件・数値・由来）、`run_status.json` を書き、`distance`・`power-map`・`spectrum` は描いた配列も `arrays.npz` に残します。条件が同じなら上書き、違えば別の場所になります。
- `causes` の3条件は同じビットと同じ ASE の乱数を使います。ASE のみと Kerr のみの割合の和は、両者の相互作用の分だけ 100% からずれます。
- 途中の距離では、そこまでに累積した分散（送信側の事前補償を差し引いた分）だけを CDC で戻します。
- `compensation` と `patterns` は `outputs/<track>/<実行名>/` の重み・DBP の設定・利得補正を読み、学習も調整もしません。計算し直した SNR が、その実行の `metrics/val.json` と 0.01 dB を超えて違えばエラーになります。
- 誤差電力（SNR）だけで手法を比べないでください。平均二乗誤差で学習したモデルは出力が星座点に張り付くことがあり、間違った点に張り付いた分が残っていても誤差電力は小さくなります。`compensation` は Q と、判定の境界を越えたずれの割合を並べて示します。誤りが 0 個のときの Q は下限で、「≥」を付けます。
- `patterns` の誤差棒は、シンボルどうしが独立だとみなした 95% の範囲です。DSP only の誤りを基準にするため、DSP only に誤りがない条件ではエラーになります。16QAM だけに対応します。
- `explorer.html` は1ファイルで完結し、サーバーもネットワークも使わずに開けます。見た目と操作はひな形の `explorer.html`、数値と画像の埋め込みは `explorer.py` にあります。最終距離の SNR は、同じ条件の `causes` と一致します。
- `receiver` の SNR は、偏波ごとに最適な複素利得を1つ掛けてから計算します。位相と振幅をそろえる前の段も比べられます。
- `distance`、`causes`、`power-map`、`spectrum`、`receiver`、`explorer` は単一キャリアの伝送路だけに対応します。GPU を使うときは `outputs/.gpu.lock` を待ちます。
- 図を追加するときは、計算を配列で返す関数と描画関数に分け、計算は答えの分かる信号でテストします。
