# 固定データ（`optical_comm.data`）

伝送シミュレーションの出力を**一度だけ**生成して保存し、全方式が同じデータ・同じ評価位置を使うための仕組みです。共通契約は [architecture/README.md](../architecture/README.md) の第2節、手順の宣言は [experiment-protocol.md](../architecture/experiment-protocol.md) にあります。この文書はその実装（配置・形式・seed・検証・窓）を説明します。

## 生成と再生成

```bash
python -m optical_comm.data.generation --config configs/dataset/sc_dp16qam_32gbd_20x80km.yaml
# 省略可: --root <保存先>（既定 <checkout>/datasets、環境変数 NLC_DATASET_ROOT でも変更可）
#         --device cuda|cpu
```

Python からは `generate_dataset(load_dataset_config(name), device=...) -> DatasetHandle` です。伝搬は (電力, 分割, フレーム) ごとにシミュレータを1回呼ぶだけで、モデルを追加しても再実行しません。シミュレータは伝送路の種類で決まります（`simulation.channels.simulator_for`）: 単一キャリアは `simulation.pipeline.simulate_frame`、OFDM（YAML に `ofdm` 節）は `simulation.ofdm.pipeline.simulate_ofdm_frame`。伝送路は `simulation.channels.load_channel` で読みます。

- **再実行**: 既存ファイルは配列ごとの SHA256 を照合して再利用します（伝搬しません）。不一致なら `ValueError` で止まります。
- **欠けたファイル**（HDF5 は git 管理外）: そのファイルだけ再生成し、manifest に記録済みのハッシュと**一致しなければ** `ValueError` です（シミュレータやコードの変更、非決定的な伝搬を検出します）。
- **別のシミュレータ関数**で同じ `dataset_id` を補うことは拒否します（`manifest["simulator"]` に関数名を記録）。
- 生成中は `datasets/<dataset_id>/.lock` の排他ロックで二重生成を防ぎます。ファイルと manifest は一時ファイルからの置換で書くため、中断しても壊れたファイルは残りません。中断後は同じコマンドで続きから生成します。

## dataset_id とディレクトリ構成

`dataset_id = <name>-<12桁の16進>`。ハッシュは `{schema_version, データ設定の全項目, channel.config_hash()}` の正規 JSON の SHA256 先頭12桁です。データ設定（電力・フレーム数・シンボル数・guard・root seed・rx_predsp を保存する分割）や伝送路の物理設定が1つでも変われば別の ID になります。保存先・デバイスは ID に入りません。

```text
datasets/<dataset_id>/manifest.json        git 管理（再現の記録）
datasets/<dataset_id>/p+3.0dBm/train.h5    git 管理外（manifest から再生成）
datasets/<dataset_id>/p+3.0dBm/val.h5
datasets/<dataset_id>/p+3.0dBm/test.h5
datasets/<dataset_id>/.lock
```

電力のディレクトリ名は符号付き・小数1〜3桁で一意です（`p-3.0dBm`、`p+0.0dBm`、`p+0.25dBm`）。電力は**両偏波合計**の平均送信電力 [dBm] です。

## HDF5 の中身（1ファイル = 1電力 × 1分割）

| 配列 | 型・形状 | 内容 |
| --- | --- | --- |
| `rx` | complex64 `[R, 2, N]` | 共通 DSP 後の受信シンボル（モデル入力の元） |
| `tx` | complex128 `[R, 2, N]` | 正解シンボル（教師・評価専用、読込時に complex64） |
| `tx_bits` | uint8 `[R, 2, N, b]` | 正解ビット（Gray 写像の入力、MSB 先頭） |
| `eval_mask` | bool `[R, N]` | 学習・評価に使う位置 |
| `row_frame` | int32 `[R]` | 行 → フレーム番号 |
| `rx_predsp` | complex64 `[F, 2, M]` | CDC 前の受信場（DBP 用）。設定した分割だけ |

属性: `dataset_id`、`split`、`power_dbm`、`schema_version`、`frames_json`（フレームごとのシミュレータ meta: seed、刻み数、DSP の遅延・位相推定、実行時間など）。`frames_json` は配列ハッシュの対象外です（実行時間を含むため）。

**行と位置**: 単一キャリアでは1フレーム = 1行、位置 = 時刻です。シミュレータが `[2, S, K]`（OFDM: シンボル × データサブキャリア）を返した場合は S 行に並べ替え、位置 = サブキャリアになります。形式自体は領域に依存しません。

**OFDM**（[physics の §14](../physics/README.md)）: 1 OFDM 記号 = 1行、位置 k = k 番目のデータサブキャリア（周波数の昇順、パイロットは飛ばすので、パイロットの両側の位置は周波数が 2 本分離れる）。`symbols_per_frame` は偏波あたりのデータ記号数 S·K で、K = 196 の倍数でなければ生成時に ValueError。OFDM の 2 条件は S = 335、1フレーム = 335 行 × 196 位置。`row_frame` が行 → フレームを与え、`rx_predsp` はフレームごと `[F, 2, n_frame·s_store]`（n_frame = 343 × 288 DAC 標本、学習記号を含む）なので、DBP は1フレームの全行をまとめて `dbp_equalize(rx_predsp[f], tx[rows].transpose(1, 0, 2), channel, config)` で処理し `[2, S, K]` を行に戻します。

## seed と独立性

各フレームの seed は `SeedSequence(root_seed, spawn_key=(split_code, power_code, frame))` です。これは `SeedSequence(root_seed).spawn` の木で同じ位置にある子と同じものです。

- `split_code`: train = 0、val = 1、test = 2
- `power_code = round(power_dbm × 1000) + 1000000`（リストの順番ではなく値で決まるので、電力を追加しても他の seed は変わりません）
- シミュレータ内部ではこの子からさらに送信ビット（偏波ごと）と ASE（増幅器・偏波ごと）の独立な系列を作ります（`simulation/pipeline.py` の説明を参照）。

したがって train/val/test・電力・フレームのすべてで、送信ビット系列と雑音系列は独立です。テストでは、分割・電力の間に長さ32の同一シンボル部分列が1つもないこと、spawn key が重複しないことを確認しています。manifest にはフレームごとの entropy と spawn key を記録します。

## guard と eval_mask

単一キャリアの各行では `eval_mask = [G, N − G)` です。両端の guard G は、モデルの窓（`ContextSpec` の left/right）が行の外に出ないための余白です。共通データ（N = 65536、G = 1024）では評価位置は 1行あたり 63488 = 2¹¹ × 31 = 124 × 512 で、2048 以下の2のべき乗のブロック長はすべて端数なく敷き詰められます。全方式が同じ `eval_mask` の同じ位置を評価します。OFDM の行は guard 0 とし、窓は `pad_mode="zero"`（行外を0で埋める）で扱います。

## 読み出し: `load_split` と3つの容器

```python
split = load_split(dataset_id, power_dbm, "val", load_rx_predsp=False, verify=True)
```

`dataset_id` と manifest・ファイル属性・分割・電力の不一致、配列ハッシュの不一致は `ValueError` です。配列は読み取り専用になります。

| 容器（`data.schema`） | 中身 | 使い道 |
| --- | --- | --- |
| `SequenceSplit` | `rx, tx, tx_bits, eval_mask, rx_predsp?, meta` | 学習（Trainer）と評価（evaluator）だけ |
| `InputView`（`split.inputs()`） | `rx, eval_mask, meta, rx_predsp?` — **正解のフィールドを持たない** | 推論（`predict_split`、`dsp_only`、DBP） |
| `RecoveredSymbols` | `symbols [R,2,N]`, `coverage [R,N]`, `meta` | 評価器への入力。評価位置以外は NaN |

`meta` には `dataset_id, split, power_dbm, modulation, modulation_order, row_frame, array_sha256, channel_config_hash, guard_symbols, simulator, frames` が入ります。`frames` の DSP 推定値（遅延同期・位相不定性の解消）は共通 DSP が正解を使って求めた値で、契約どおり `rx` の生成にだけ使われています。

## 窓（`data.windowing`）

- 行のテンソル `[R, N, 4]`（`Re X, Im X, Re Y, Im Y`）をデバイスに置き、バッチごとに添字で窓 `[B, left + out + right, 4]` を集めます。全窓を作り置きしません（Transformer の約1000長の窓でも 4096 窓で約 65 MB）。
- 窓は1つの行の中だけから取り、分割は別テンソルなので跨ぎません。`pad_mode="valid"` で窓が行に収まらないと `ValueError`（guard 不足）です。
- **学習バッチ**（`TrainingBatches`）: 1回の更新で復元する位置数を揃えます（既定 4096 位置 = 単一出力 4096 窓、ブロック長 B なら 4096/B 窓）。目標は `eval_mask` 内だけです。ブロックの開始ずれを epoch ごと・行ごとにランダムに変え、順番も epoch ごとに並べ替えます。乱数は Trainer の `torch.Generator` だけで、再開時に復元されます。
- **推論**（`predict_split(model, inputs, batch_positions, normalization=...)`）: `eval_mask` の各連続区間を長さ `out` のブロックで敷き詰め、各位置を**ちょうど1回**復元します。区間長が `out` で割り切れない場合、既定（`remainder="error"`）は `ValueError`、`remainder="tail"` は区間の末尾に揃えた最後のブロックの未復元部分だけを使います。欠落・重複・評価位置外への書き込み・`dataset_id` 不一致は `ValueError`、`InputView` 以外を渡すと `TypeError` です。

## 正規化

スカラー倍率 `scale = sqrt(E|rx|²)` を **train の評価位置（両偏波）だけ**から推定します（`ScalarNormalization.estimate` は train 以外を拒否）。モデル入力は `rx / scale`、出力は `× scale` で元の尺度に戻し、損失と評価は元の尺度で計算します。倍率は `best.pt` に保存され、val/test にそのまま適用されます。

## 設定（`configs/dataset/`）

| 名前 | 用途 | 内容 |
| --- | --- | --- |
| `sc_dp16qam_32gbd_20x80km` | 共通比較・要素別検証 | −3〜+7 dBm（1 dB 刻み 11点）、フレーム数 train 8 / val 2 / test 4、65536 シンボル/フレーム、guard 1024、root seed 20261219、`rx_predsp` は val/test |
| `ofdm_ltne_16qam_20gsps_5x100km` | LTNE 論文条件（5 チャネル WDM の中心） | **未生成**。設定から求めた ID は `ofdm_ltne_16qam_20gsps_5x100km-46aeddbe910c`。チャネルあたり −6、−4、−2、0、+2 dBm（[物理モデル §14.7〜14.8](../physics/README.md)）、各電力で train 8 / val 2 / test 4 フレーム |
| `ofdm_dp16qam_32gsps_20x80km` | OFDM 共通リンク（単一チャネル） | **生成済み**。`ofdm_dp16qam_32gsps_20x80km-848e685329cb`。−3〜+7 dBm（1 dB 刻み 11点）、各電力で train 8 / val 2 / test 4 フレーム |
| `tiny` | テスト・動作確認のみ | 3スパンの試験用伝送路、0 / +3 dBm、2/1/1 フレーム × 4096 シンボル |

共通データの規模: 評価位置は電力あたり train 507904、val 126976、test 253952 位置（各位置2偏波）。HDF5 は電力あたり約 65 MB（`tx` を complex128 で保存、`rx_predsp` を含む）、11電力で約 0.7 GB です。

## 合成チャネル（`data.synthetic`）

`SyntheticChannel` と `simulate_synthetic_frame` は、既知の歪み `rx = ISI(tx·exp(jκP|tx|²)) + 偏波間結合 + AWGN` を返す**物理を含まない試験用チャネル**です。データ・学習・評価の経路が正しく学習できるかを、ファイバ計算なしで確かめるためだけに使います（`generate_synthetic_dataset`）。研究結果には使いません。manifest の `simulator` に関数名が残るので、合成データと物理シミュレーションのデータは区別できます。

## 拡張するとき

- 新しい条件は `configs/dataset/<name>.yaml` を追加します（全キーが `dataset_id` に入ります）。
- OFDM はシミュレータが `[2, S, K]` を返せばそのまま行に並びます（`frame_rows`）。OFDM の行は guard 0（`2·guard < K` を生成時に確認）、窓は `pad_mode="zero"` です。
- 形式を変える場合は `SCHEMA_VERSION` を上げます（ID が変わり、旧データと混ざりません）。
