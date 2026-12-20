# 光ファイバー非線形補償の再構築と全モデルの実験

> 本文は採用時の原文のままです。文中の `.work/` は 2026-12-20 にユーザーの指示で削除しました。「隣の papers.md」は [docs/papers/source-papers.md](../papers/source-papers.md) にあります。現在の規則は [AGENTS.md](../../AGENTS.md#worktrees-runs-and-outputs) を参照してください。

ユーザーが採用した構成案。隣の papers.md はユーザー提供の9論文のMarkdown原文。論文の報告値・今後の比較案と、今回の測定値を区別する。原論文の図表・式・公開実装も確認して根拠を残す。

## 進め方

対象は /home/kamimura/projects/optical-comm-lab のみ。旧コードをすべて消去し、一から設計・実装する。開始前に既存の規約、変更、worktree、実験プロセスと保存物を確認し、旧版のコミットを新規のローカルGitタグで保全し、復元可能と確認してから専用の新規ブランチで行う。旧実装・旧互換層・旧テスト・旧設定やスクリプトを新ブランチの追跡対象から明示的に取り除き、新規実装・テスト・設定と文書に置き換える。Git履歴、ユーザーの未保存変更、別worktree、環境、.work/、研究データ・既存成果物・報告書は保全する。旧結果は過去の参考として区別。無差別な削除や履歴改変、mainへの直接変更やマージは行わない。現行の運用・研究倫理ルールに従い、新設計と衝突する旧ディレクトリの説明は改訂。既存のIssue・PR運用と担当範囲を確認する。

Claudeが親として統合・進行管理。独立の実装をサブエージェントに分担し並列に進める。調査・実装・確認を含む同時稼働の子は合計最大2、孫委任なし。最初にデータ・入出力の仕様とテストを設計し、例えば一人は伝送・DSP、もう一人はデータ・評価、その後はモデル群で担当ファイルを分ける。共有ファイルの編集とGit操作は親が統合。リポジトリ指定のエージェント設定の利用可否を確認し、無断で代替しない。独立validatorの追加は依頼外。モデルの学習・評価は必須。単一GPU上では重い学習・計測を直列化し、他のジョブと競合させない。

## 採用した構成

```text
optical-comm-lab/
├── README.md, AGENTS.md, CLAUDE.md, pyproject.toml, uv.lock
├── configs/
│   ├── channel/, dataset/, model/, training/, evaluation/
│   └── experiment/{paper_reproduction,common_comparison,ablation}/
├── src/optical_comm/
│   ├── simulation/{transmitter/,fiber/,amplifier/,receiver/,pipeline.py}
│   ├── dsp/{filtering,dispersion,synchronization,normalization}.py
│   ├── data/{generation,dataset,dataloader,splitting,windowing,storage,schema}.py
│   ├── models/
│   │   ├── base.py, registry.py
│   │   ├── components/{attention/,embedding.py,positional_encoding.py,feedforward.py,normalization.py}
│   │   ├── mlp/, triplet_nn/, bilstm/, cnn/, cnn_bilstm/
│   │   ├── transformer/, masked_transformer/, ltne/, nleformer/, performer/, preformer/
│   │   └── 各方式に model.py, config.py, adapter.py, README.md と固有部品
│   ├── baselines/{dsp_only,dbp,linear}.py
│   ├── training/{trainer,losses,optimizers,schedulers,checkpoint,early_stopping,callbacks}.py
│   ├── evaluation/{evaluator.py,metrics/,complexity.py,benchmark.py,comparison.py}
│   ├── visualization/{constellation,waveform,training_curves,comparison}.py
│   ├── experiments/{runner,sweep,tracking}.py
│   ├── cli/, utils/
├── datasets/   生成済みデータとmanifest
├── outputs/    実行ごとの設定、ログ、環境、checkpoint、評価値、予測、図
├── reports/    研究レポート、比較表、グラフ
├── docs/{architecture,physics,dataset,evaluation,papers}/
├── tests/{simulation,dsp,data,models,training,evaluation,integration}/
└── notebooks/  探索用
```

実際の責務に沿って作成し、空の部品や重複実装を避ける。新モデルは固有実装、設定、登録とテストを追加すれば同じ学習・検証・評価に参加できるようにする。候補は Python 3.12、uv、PyTorch、NumPy/SciPy、GPU伝搬にCuPy、Hydra/OmegaConf、HDF5、TensorBoard・JSONL、Matplotlib・pandas、Typer、pytest・Ruff・mypy。ローカルで再現できるCLIに generate/train/evaluate/sweep/compare を用意する。

## 固定する条件と検証

1. 変調・二偏波・パルス整形、Manakov SSFM、損失・分散・Kerr、EDFA・ASE、受信とDSPを共通設定化。単一キャリアの候補はDP-16QAM、SSMF、32 GBd、80 km×20スパン。前案の具体値は例であり、条件は根拠と数値検証を経て決定し、評価前に固定。送信電力の定義と単位を明示。無歪み、線形限界、雑音、刻み幅とサンプリングに対する収束を検証。
2. 条件・電力・シード・分割ごとに伝搬を一度実行。独立した送信系列と雑音系列でtrain/val/testを作り、分割後に窓を切る。送信ビット、両偏波の正解複素シンボル、DBP用のDSP前受信波形、共通DSP後の受信シンボル、時刻対応、valid_mask、生成版、条件・シード・内容ハッシュを保存。IDで固定し、モデル追加で伝搬を再実行しない。正規化の推定はtrainのみ。正解は教師・評価用に限定し、推論への混入を検査。
3. 窓・Triplet・セグメント化は各adapterが共通部品を使う。直接復元と受信値から推定歪みを引く方式を共通出力（復元シンボル・位置・有効マスク）へ統一。単一出力・ブロック出力間で同じ評価位置とビット数を事前固定。欠落・重複・位置ずれ、データID不一致はエラー。先読み・境界処理・両偏波の集計を記録。
4. 共通Trainerで損失、optimizer、scheduler、早期終了、再開、GPU/CPU、精度、seedとログを管理。公平な探索予算と選択基準を宣言。検証データだけでハイパーパラメータとbest checkpointを選び、固定して再読込し独立テストで最終評価。実測転移は別ステージ。学習不要の手法にも同じ対象で評価を行う。
5. 共通評価器で電力ごとのBER（誤り数と総ビット数も）、Q値・DSP比ΔQ、SER/EVM/SNR、適用可能ならGMI。Q換算式とゼロ誤りの扱い、統計的不確かさを明示。特徴抽出込みのRMPS、FLOPs、パラメータ数、実測遅延、throughput、peak memory、先読みを記録。機器・精度・batch・計測方法を統一または明記し、理論削減と実測を分ける。

## 実験と完了条件

- 仕様・保全 → 伝送と物理検証 → データ → 共通評価とDSP/DBP/線形 → MLPで全経路 → Triplet NN、BiLSTM、CNN単体、CNN-BiLSTM → 標準Transformer → 物理マスク版、NLEformer、Performer、Preformer → OFDMとLTNE → 全比較。独立部分は並列化する。
- 9論文のすべてを対象に papers.md の各比較案を実行する。原論文条件での再現、同一条件比較、要素別検証の3系統を別管理する。マスク有無とブロック長、標準/GQAのみ/EfficientFFNのみ/両方、Performerの窓・特徴数、Preformerの区間長と境界誤差などを検証する。
- LTNEはOFDM送受信・周波数領域の近傍サブキャリアで学習し、対応するOFDM基準と比較。単一キャリアの派生実験は別名で区別。Performer・Preformerは光伝送への応用。CNN-BiLSTMは共通シミュレーションでの学習・評価を必ず実行し、実測転移に必要なデータがなければ実測部分のみ未検証とする。原論文の条件が不明な部分は仮定と変更点を記録する。
- 全学習対象（11モデルおよび比較対象の学習型手法・各実験条件）で本学習、検証、最良重みの固定と独立テスト評価まで実行。実装、簡易テスト、短縮試走、キュー投入だけで終了しない。各モデル・条件の進捗表を維持し、失敗は原因を直して再開し、阻害要因がある場合も可能な他の条件を進める。未実行・未収束・未検証を明記し、性能改善なしも報告する。
- 実験ごとに論文番号・図表・変更点、データID、設定、seed、実行コマンド、Git版、環境、学習曲線・best/last、評価JSON・図を保存。実測比較表CSV、電力対BER・Q、計算量/速度対Q、星座図を含む日本語報告書を作る。論文値は実測と別列。親はテスト・実行ログと保存結果を照合し、段階ごとの進捗と最後に対象別の成否・根拠パス・残課題を報告する。
