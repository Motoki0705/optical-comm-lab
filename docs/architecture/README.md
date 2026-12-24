# アーキテクチャと共通契約

この文書は、伝送シミュレーション、固定データ、モデル、学習、評価を結ぶ**共通契約**です。各モジュールはここに書いた入出力だけで接続し、内部の実装は所有者が自由に決められます。契約を変える場合は、親（統合担当）が変更を判断し、この文書・テスト・関係者へ同時に反映します。

研究の目的・要件は [requirements.md](../requirements.md)、論文ごとの条件と出典は [docs/papers/](../papers/README.md)、物理モデルは [docs/physics/](../physics/README.md)、データ形式は [docs/dataset/](../dataset/README.md)、評価規約は [docs/evaluation/](../evaluation/README.md) にあります。

## 全体の流れ

```text
configs/channel/*.yaml ─┐
configs/dataset/*.yaml ─┴─> simulation.pipeline.simulate_frame()  (伝搬は条件・電力・seed・分割ごとに1回)
                              │  FrameResult（送信ビット・正解シンボル・DSP前波形・共通DSP後シンボル）
                              v
                         data.generation → datasets/<dataset_id>/   (HDF5 + manifest.json、内容ハッシュ)
                              │  SequenceSplit（train / val / test、行×偏波×位置、eval_mask）
             ┌────────────────┼──────────────────────────────┐
             v                v                              v
  baselines（学習不要/LS）  data.windowing（ContextSpec に従う窓） → training.Trainer（train で学習、val で選択）
             │                                               │  best checkpoint を固定・再読込
             └──────────────> evaluation.evaluator（同じ評価位置・ビット数） <─┘
                                   │  metrics JSON（BER・Q・SER・EVM・SNR・GMI、計数・CI）
                                   v
                     evaluation.complexity / benchmark → experiments.runner → outputs/<track>/<run>/
                                   v
                         evaluation.comparison → reports/（CSV・図・日本語報告）
```

## 用語と単位

| 用語 | 定義 |
| --- | --- |
| 送信電力 `launch_power_dbm` | **両偏波の合計**の平均光電力 [dBm]（各偏波は半分）。WDM ではチャネルあたり。 |
| フレーム | 1回の独立な伝搬。送信ビット・ASE の乱数ストリームはフレームごとに独立。 |
| 行 (row) | モデルが扱う1本の系列。単一キャリアでは1フレーム=1行（時間方向）、OFDM では1 OFDMシンボル=1行（サブキャリア方向）。 |
| 位置 (position) | 行内のシンボル番号。単一キャリアでは時刻、OFDM ではデータサブキャリア番号。 |
| `eval_mask` | 学習・評価に使う位置。**全方式で同一**。単一キャリアでは各フレーム両端の guard を除く `[G, N-G)`。 |
| 複素→実数表現 | 最後の軸を `(Re X, Im X, Re Y, Im Y)` の4成分とする float32。 |

## 1. シミュレーション（`optical_comm.simulation`、`optical_comm.dsp`）

公開する入口は次の関数です。設定は `configs/channel/*.yaml` から読み込んだ `ChannelConfig`（dataclass）。

```python
def simulate_frame(channel: ChannelConfig, launch_power_dbm: float, n_symbols: int,
                   seed: np.random.SeedSequence, device: str = "cuda") -> FrameResult: ...
```

`FrameResult`（`optical_comm.simulation.pipeline` で定義）:

| フィールド | 型・形状 | 内容 |
| --- | --- | --- |
| `tx_bits` | uint8 `[2, N, b]` | 偏波ごとの送信ビット（Gray 写像の入力）。b = log2(M)。 |
| `tx_symbols` | complex128 `[2, N]` | 正解シンボル。各偏波の平均エネルギー1。 |
| `rx_predsp` | complex64 `[2, N·s_store]` | コヒーレント受信直後（CDC 前）の場。物理単位 √W（最終 EDFA 後）。DBP 用。 |
| `rx_dsp` | complex64 `[2, N]` | 共通 DSP 後のシンボル。`rx_dsp[p, k]` は `tx_symbols[p, k]` に対応（同期済み）。 |
| `meta` | dict（JSON 化可能） | seed エントロピー、刻み数、遅延推定、位相推定、正規化係数、実行時間など。 |

共通受信 DSP（全方式の入力になる）: 理想コヒーレント受信 → 周波数領域 CDC → RRC 整合フィルタ → 1 sps へ間引き → 遅延同期 → フレーム・偏波ごとの定数位相補正 → ブラインド振幅正規化。DBP は `rx_predsp` から CDC の代わりに逆伝搬を行い、**以降は同じ関数**を通す。PMD・レーザ位相雑音・周波数オフセットは扱わない（設定で要求されたらエラー）。正解シンボルを使う処理（遅延同期、位相の π/2 不定性の解消）は `meta` に記録し、モデル入力の生成以外に使わない。

OFDM（LTNE 用）は `optical_comm.simulation.ofdm` が同じファイバ・増幅器を使い、`FrameResult` と同じフィールドを返す（`tx_symbols`/`rx_dsp` は `[2, S, K]` = OFDMシンボル×データサブキャリア）。

## 2. 固定データ（`optical_comm.data`）

- **生成**: `data.generation.generate_dataset(dataset_cfg) -> DatasetHandle`。分割（train/val/test）・電力・フレームごとに `SeedSequence(root_seed).spawn` で独立な seed を割り当て、伝搬は一度だけ行う。分割後に窓を切る（窓は行・分割を跨がない）。
- **保存**: `datasets/<dataset_id>/manifest.json` と `datasets/<dataset_id>/p<電力>/<split>.h5`。`dataset_id = <name>-<設定ハッシュ12桁>`。各配列の SHA256 と生成版（git commit、パッケージ版）を manifest に記録。HDF5 は git 管理外、manifest は管理対象。
- **読み出し**: `data.dataset.load_split(dataset_id, power_dbm, split) -> SequenceSplit`。

`SequenceSplit`（`optical_comm.data.schema`）:

| フィールド | 形状 | 内容 |
| --- | --- | --- |
| `rx` | complex64 `[R, 2, N]` | モデル入力の元（共通 DSP 後）。 |
| `tx` | complex64 `[R, 2, N]` | 正解（教師・評価専用）。 |
| `tx_bits` | uint8 `[R, 2, N, b]` | 正解ビット（評価専用）。 |
| `eval_mask` | bool `[R, N]` | 学習・評価に使う位置。 |
| `rx_predsp` | complex64 `[F, 2, M]` | DBP 用（任意読込）。 |
| `meta` | dict | dataset_id、split、power、content hash、行→フレーム対応、modulation。 |

正規化（スカラーの入力尺度）は train の `rx` だけから推定し、val/test に同じ値を適用する。

## 3. モデル（`optical_comm.models`）

全モデルは `models.base.Equalizer`（`torch.nn.Module`）を継承し、`models.registry.register_model(name)` で登録する。

```python
@dataclass(frozen=True)
class ContextSpec:
    left: int      # 出力ブロックより前に必要な位置数（過去側）
    out: int       # 一度に復元する位置数（単一出力=1、ブロック出力=B）
    right: int     # 出力ブロックより後に必要な位置数（未来側=先読み）
    # 入力長 L_in = left + out + right

class Equalizer(nn.Module):
    output_mode: Literal["symbol", "distortion"]
    def context_spec(self) -> ContextSpec: ...
    def forward_raw(self, x: Tensor) -> Tensor: ...   # x: float32 [B, L_in, 4] -> [B, out, 4]
    def forward(self, x: Tensor) -> Tensor:           # 復元シンボル [B, out, 4]
        # symbol: forward_raw(x) / distortion: x[:, left:left+out] - forward_raw(x)
    def op_count(self) -> OpCount: ...                # 1窓あたりの実数乗算・FLOPs（特徴抽出込み）
```

- 入力窓・Triplet 特徴・区間分割・ブロック処理はモデル側（またはそのモデルの `adapter.py`）で行う。窓の切り出し自体は共通の `data.windowing` が `ContextSpec` に従って行う。
- **評価位置の統一**: `eval_mask` の全位置を、各モデルが**ちょうど1回**ずつ復元する。単一出力モデルは stride 1、ブロックモデルは `eval_mask` の区間を長さ `out` で敷き詰める（区間長は使用する全ブロック長の公倍数になるよう guard を決める）。欠落・重複・位置ずれ・dataset_id 不一致は `ValueError`。
- `OpCount` は `real_mults_theoretical`（論文の RMPS 規約）、`real_mults_executed`（実装が実際に行う乗算。例: 密行列を計算後にマスクする場合）、`flops`、`params` を持つ。RMPS = 乗算数 / `out`。
- 設定は各モデルの `config.py`（dataclass、入れ子にしない）。モデルはその dataclass の実体を**ちょうど1つ**属性（例 `self.config`）に持ち、`best.pt` から `registry.build_model(name, config)` で再構築できるようにする。`configs/model/<name>.yaml` が既定値。

## 4. 学習（`optical_comm.training`）

`Trainer(model, train_split, val_split, cfg)` が損失（復元シンボルの複素 MSE、`eval_mask` 内）、optimizer、scheduler、早期終了、checkpoint（best/last、再開用状態）、seed、デバイス、精度、JSONL ログを扱う。

- **選択基準（事前宣言）**: validation MSE が最小の epoch を best とする。test は学習・選択に一切使わない。
- **学習成立の診断**（旧 Issue #64 の教訓）: 毎 epoch、train/val の MSE を「補償なし（`rx` をそのまま出力）」の MSE と比べた比を記録する。最終的に val 比が 1 未満でない場合は「学習不成立」と結果に明記する。
- 完了後、best checkpoint を**新しいプロセス状態で再読込**し、val と test を評価する。val 指標が学習時の記録と一致することを確認する。

## 5. 評価（`optical_comm.evaluation`）

- 判定: 復元シンボルを M-QAM の最小距離で硬判定（追加のラベル依存スケーリングなし）。Gray ビットと比較。
- 指標: BER（誤りビット数・総ビット数・偏波別）、Q = 20·log10(√2·erfcinv(2·BER)) [dB]、Clopper–Pearson 95% 区間とその Q 換算、SER、EVM、SNR = 10·log10(E|x|²/E|ŷ−x|²)、GMI（ガウス近似のビット LLR）。誤り0の場合は BER を上限値（片側95%）で表し Q を下限として扱う。
- ΔQ は同じ電力・同じ test データの「共通 DSP のみ」との差。
- 計算量: 理論 RMPS（特徴抽出込み）、実行乗算、FLOPs、パラメータ数、先読み（`right` 位置数）、実測の遅延・スループット・ピークメモリ（機器・精度・batch・計測手順を記録）。

## 6. 実験（`optical_comm.experiments`）と保存

`configs/experiment/{paper_reproduction,common_comparison,ablation}/*.yaml` が channel・dataset・model・training・evaluation の設定名を組み合わせる。`runner` は「データ確保 → 学習 → best 固定・再読込 → val/test 評価 → 計算量・速度」を行い、`outputs/<track>/<run_name>/` に次を保存する。

`config.yaml`（解決済み）、`provenance.json`（論文番号・図表・原論文からの変更点・dataset_id・seed・コマンド・git 版・環境・機器）、`train_log.jsonl`、`train_summary.json`（停止理由、学習成立の判定と余裕、best の再読込照合）、`best.pt`、`last.pt`、学習率予備試行の重み、`metrics/{val,test}.json`、`complexity.json`、`predictions_sample.npz`（星座図用の小標本）、`figures/`。

`outputs/` 全体は Git 管理外。`outputs/` と `datasets/` は D: の作業用ファイルを保持し、毎時 E: に複製する。[ミラーの設定・検証・復元手順](../../.agents/ops/storage_mirror/README.md)を参照。

3系統は名前空間で分ける: `paper_reproduction`（原論文条件）、`common_comparison`（共通伝送路・同一データ）、`ablation`（要素別検証・派生実験）。原論文の報告値は `docs/papers/reported_values.csv` に別保存し、実測値と同じ列に混ぜない。

## 7. 伝送路の可視化（`optical_comm.visualization`）

`nlc visualize <図の種類>` が、伝送中の信号の変化、受信処理の各段、共通 DSP 後と補償後に残る歪み、判定を誤りやすい並び、順伝播モデルと精密 SSFM のずれ、補正モデルの精度とその理由、両者のつながりを図または操作できる HTML にし、`outputs/visualization/` に図・数値・条件を保存する。探索専用で、固定データは train/val だけを読み、シミュレーションは固定データと別の seed を使う。test は、保存済みの報告値を `forward-growth`・`accuracy`・`compare` が読むだけで、計算し直さない。図の一覧と使い方は [パッケージの README](../../src/optical_comm/visualization/README.md) を参照。

## 所有範囲

| パス | 所有者 |
| --- | --- |
| `docs/architecture/`、`models/base.py`、`models/registry.py`、`pyproject.toml`、`configs/experiment/`、ルート文書 | 親 |
| `simulation/`、`dsp/`、`baselines/dbp.py`、`configs/channel/`、`docs/physics/`、`tests/{simulation,dsp}/` | 伝送担当 |
| `data/`、`training/`、`evaluation/`、`baselines/{dsp_only,linear}.py`、`configs/{dataset,training,evaluation}/`、`docs/{dataset,evaluation}/`、`tests/{data,training,evaluation}/` | データ・評価担当 |
| `models/<各方式>/`、`models/components/`、`tests/models/` | 段階2で割り当て |
