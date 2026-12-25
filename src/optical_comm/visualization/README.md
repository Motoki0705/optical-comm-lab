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
| `forward-growth` | 順伝播モデルの誤差が増える原因。1スパンの誤差、つないだときの増幅、雑音の影響 | 順方向の共通比較の保存済みの評価 |
| `forward-models` | 順伝播モデルと精密 SSFM の比較3枚。波形と星座図（`forward-waveform`）、周波数ごとの誤差（`forward-spectrum`）、非線形の歪みの再現度（`forward-distortion`） | 順方向の共通比較の重みと、その固定データの val |
| `accuracy` | 補正モデルの精度の早見表。0・+3・+6 dBm の Q と、学習をやり直したときのばらつき | 保存済みの報告値 |
| `correction` | 補正前のずれの大きさごとに、必要な補正のうち実際に動かした割合、残ったずれ、かえって悪くなった割合 | 完了した実行の重みと、固定データの val |
| `power-transfer` | ある送信電力で学習したモデルを、ほかの電力でそのまま使ったときの Q | 完了した実行の重みと、固定データの val（全電力） |
| `influence` | 前後のどのシンボルが出力を動かすか。渡した範囲と実際に使っている範囲 | 完了した実行の重みと、固定データの val |
| `bridge` | 順伝播モデルが作った信号に補正モデルをかけ、精密 SSFM の信号のときと同じ Q・同じ順位になるか | 両方の共通比較の重みと、順方向の固定データの val |
| `compare` | モデルを2つ選び、計算量・精度・星座図を並べて見る HTML。順伝播モデルと補正モデルを切り替える | 両方の共通比較の保存済みの評価と重み、両方の固定データの val |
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
nlc visualize forward-growth --power 6
nlc visualize forward-models                          # 3枚を1回の計算でまとめて作る
nlc visualize forward-models --method seno --method fno   # 色を付けて比べる方式（5つまで）
nlc visualize accuracy
nlc visualize correction --run bilstm --run masked_transformer
nlc visualize power-transfer --run bilstm
nlc visualize influence --power 6
nlc visualize bridge
nlc visualize compare                                 # 0・+3・+6 dBm の全方式
nlc visualize explorer                                # -3〜+7 dBm、GPU で約5分
```

- `link.py`（距離と原因）、`signal.py`（波形とスペクトル）、`residual.py`（誤差）、`patterns.py`（判定の誤りと並び）、`methods.py`（補償した出力）、`explorer.py`（HTML 用の集計と書き出し）が計算、`figures.py` が描画、`runs.py` がデータの読込と保存を担当します。伝搬と DSP は `forward.link.ForwardLink` と `dsp.chain` をそのまま使います。
- 順伝播モデルの図は、`forward_models.py` が計算、`forward_figures.py` が描画、`forward_runs.py` がデータの読込と保存を担当します。方式の定義と評価の規約は [docs/forward](../../../docs/forward/README.md) にあります。
- 補正モデルの精度の図は、`equalizers.py` が計算、`equalizer_figures.py` が描画、`equalizer_runs.py` がデータの読込と保存を担当します。
- 順伝播と補正をつなぐ図は、`bridge.py` と `compare.py`（ひな形は `compare.html`）にあります。
- 保存先は `outputs/visualization/<図の種類>-<名前>-<条件のハッシュ>/` です。`figure.png`（`explorer` と `compare` は `explorer.html`）、`data.json`（条件・数値・由来）、`run_status.json` を書き、`distance`・`power-map`・`spectrum` は描いた配列も `arrays.npz` に残します。条件が同じなら上書き、違えば別の場所になります。
- `causes` の3条件は同じビットと同じ ASE の乱数を使います。ASE のみと Kerr のみの割合の和は、両者の相互作用の分だけ 100% からずれます。
- 途中の距離では、そこまでに累積した分散（送信側の事前補償を差し引いた分）だけを CDC で戻します。
- `compensation` と `patterns` は `outputs/<track>/<実行名>/` の重み・DBP の設定・利得補正を読み、学習も調整もしません。計算し直した SNR が、その実行の `metrics/val.json` と 0.01 dB を超えて違えばエラーになります。
- 誤差電力（SNR）だけで手法を比べないでください。平均二乗誤差で学習したモデルは出力が星座点に張り付くことがあり、間違った点に張り付いた分が残っていても誤差電力は小さくなります。`compensation` は Q と、判定の境界を越えたずれの割合を並べて示します。誤りが 0 個のときの Q は下限で、「≥」を付けます。
- `patterns` の誤差棒は、シンボルどうしが独立だとみなした 95% の範囲です。DSP only の誤りを基準にするため、DSP only に誤りがない条件ではエラーになります。16QAM だけに対応します。
- `forward-growth` は計算をやり直さず、`outputs/forward/common/` にある報告済みの評価（test）を読むだけです。「増幅」は、つないだ後の誤差を、正しい電界を毎回入力したときの誤差の合計で割った値です。スパンごとの誤差がばらばらな向きなら 1、毎回同じ向きならスパン数になり、それを超えると誤差が次の誤差を増やしています。1 より小さくなる理由は方式で違います。BiLSTM と SENO は、たまった ASE の一部を毎回落とすため、1スパンの誤差の合計では同じ雑音を何度も数えます。PINO は信号そのものを失い、つないだ後の誤差が信号の電力と同じ大きさで頭打ちになります。
- `forward-models` は、[固定した重みの一覧](../../../configs/forward/generalization_checkpoints.yaml) の SHA-256 と一致する重みだけを使います。どの方式にも、精密 SSFM と同じ送信信号と同じ ASE を与えます。独自の雑音を作る CGAN は、同じ時刻どうしで比べられないため対象外です。FNO・KNO・S-SSFM＋FNO は、[再学習した重み](../../../reports/forward/README.md#spectral-fix)に一覧を更新するまで、古い重みに修正後の層を使うので、公表済みの値とも再評価の値とも一致しません。`forward-growth` のこの3方式は、再評価まで修正前の結果です。
- `forward-distortion` の歪みは、非線形係数を 0 にして同じ ASE で伝搬した場合との差です。両方に共通する ASE を除かないと、再現度が高く見えます。「再現できなかった割合」は、歪みの差の電力を精密 SSFM の歪みの電力で割った値で、非線形をまったく計算しない「線形」は、定義どおり 100% になります。
- `accuracy` は報告済みの test の値を読むだけです。ばらつきは、学習の上限を延ばした実行（`common_extended`）と、乱数を変えた実行（`ablation/<名前>_seed*`）があるものだけに付きます。印がない手法は、ばらつきが小さいのではなく、まだ調べていません。
- `correction` の「必要な補正」は、DSP only の出力から送信シンボルまでの差です。平均二乗誤差で学習したモデルは出力が星座点に張り付くことがあり、そのときは小さいずれの割合が 1 に近づき、大きいずれは間違った点に張り付いて残ります。
- `power-transfer` は、学習した電力で決めた重み・正規化・利得補正をそのまま使います。学習した電力での SNR が、その実行の `metrics/val.json` と 0.01 dB を超えて違えばエラーになります。
- `influence` の「影響」は、入力の各シンボルに独立な小さい雑音を足したときに、出力へ移る電力の割合です（勾配の二乗を 256 か所で平均）。出力が複数シンボルのモデルは、ブロックの中央のシンボルで測ります。前後から受ける影響の合計がほぼ 0 の方式では、「影響の半分・90% が入る範囲」は意味を持ちません。
- `bridge` は、どの順伝播モデルにも精密 SSFM と同じ送信信号と同じ ASE を与え、共通の受信処理（分散補償まで）の後に補正モデルをかけます。補正モデルは精密 SSFM の信号で学習したもので、学習し直しません。順方向の val は 16,384 シンボル×2フレームと短く、誤りの数が少ないため、0.1〜0.2 dB の差は読み取れません。
- `compare` の計算量は1偏波・1シンボルあたりの実数乗算の数です。順伝播モデルは全区間の合計、補正モデルは共通の受信処理を除いた分の理論値で、報告書と同じ数え方です（DBP は理論値だけが記録されています）。精密 SSFM は刻み幅を自動で決めるため、送信電力で計算量が変わります。精度は報告済みの test の値、星座図とその下の SNR は val で計算した値です。距離を選べるのは順伝播モデルだけで、全区間を1回で計算する方式は最終距離だけを表示します。
- `explorer.html` は1ファイルで完結し、サーバーもネットワークも使わずに開けます。見た目と操作はひな形の `explorer.html`、数値と画像の埋め込みは `explorer.py` にあります。最終距離の SNR は、同じ条件の `causes` と一致します。
- `receiver` の SNR は、偏波ごとに最適な複素利得を1つ掛けてから計算します。位相と振幅をそろえる前の段も比べられます。
- `distance`、`causes`、`power-map`、`spectrum`、`receiver`、`explorer` は単一キャリアの伝送路だけに対応します。GPU を使うときは `outputs/.gpu.lock` を待ちます。
- 図を追加するときは、計算を配列で返す関数と描画関数に分け、計算は答えの分かる信号でテストします。
