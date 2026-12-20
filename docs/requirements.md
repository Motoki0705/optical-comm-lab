# User requirements

## Original research request

> このrepoでは、光通信における研究リポジトリを開発していきます。基本的な内容としては、リバーサルコンピューティングを用いて、光ファイバの長距離伝送におけるノイズ除去をシミュレーションで再現し、それをモデルに学習させることです。まずは、シミュレーションの仕様、学習戦略、モデルアーキを決めて、それを実装する方針にいます。シミュレーションの仕様を提案してください。

Clarifications supplied by the user:

> リザバーコンピューティングのことです

> まずはソフトウェア上で補償性能を検証する（推奨：伝送モデルを先に検証しやすい）

## Implementation request (verbatim)

> それでは、実装をしてください。モデルの学習まで行い。最終レポートまで作成してください。レポートは不要な詳細を除き、必要な可視化を中心に説明する形にしてください。表、図、実験結果の可視化等を積極的に作成してください。これらはサブエージェントを用いて項目ごとに可視化を作成する実装を行い、成果物の保存までさせてください。レポートはその専門を知らない人でも理解できる粒度を意識してください。開発の進行はgithubを用いてください。タスク、問題はissueに起票し、実装はPRでコントロールしてください。また、サブエージェントベースの進行を行い。調査はscout, 実装はgpt-6.1-sol-maxにしてください。独立したvalidatorは１回実施すること。サブエージェントも独自にissueを作成できます。scoutは様々な用途で使用できます。様々なディレクトリにそれを拡張する方針を記述してください。無造作な欄列を防ぐ目的であり、適切に設置して下さい。AGENTS.mdはrepo直下においてください。これはサブエージェントにも伝播します。

## Accepted simulation proposal

The user authorized implementing the preceding proposal. Its numerical settings, data contract, controls, comparisons, and completion criteria are preserved in `experiment-plan.md`. It is a simulation study of ideal terminals and a single wavelength; performance on physical hardware or WDM is not claimed. Training success is not defined as mandatory improvement: negative or inconclusive held-out results must be reported honestly.

## Repository maintenance follow-up (verbatim)

> scoutを用いて、構造化されていないファイル、使われていなモジュールやスクリプト、一時限りのコード等がないかを定期的にスキャンして、issue化するというワークフローをお願いします。

Confirmed cadence:

> 開発の節目ごとに実施（推奨：変更に追従でき、不要な定期実行を避けられる）

The workflow runs at development checkpoints (start of work, structural changes, and before PR review), rather than on a calendar. A read-only scout gathers evidence; an authorized parent or implementation worker creates or updates GitHub Issues after deduplication. This maintenance investigation is distinct from the single independent validator evaluation. The simulation, training, visualization, and final report requirements remain active.

## Blender Kerr animation follow-up (verbatim)

> blenderを用いて、kerr効果についてのアニメーションを作成してください。また、PRはマージしてください。今後の運用としてPRは機能ごとに出す形にしてください。また、issueもタスク、機能、問題単位で分けてください。解決済みはcloseすること。AGENTS.mdに記述して

Quality and physical-model request:

> 品質が低すぎます。ブレンダーで物理的なシミュレーションを作成しそれを高品質な描写で撮影してください。それらをもとに説明を組んでください。アニメーションは複数用意してください。

User's visual preference:

> 実物に近いファイバの接写＋内部の光の可視化（推奨）

Latest spatial-propagation request:

> 光の光線が反射しつつ、どのような変化が起きるかを表現してください。今の表現は物理シミュレーションをする必要がないレベルです。claude code opus にアドバイスをもらってください。

Confirmed educational-model choice (2026-10-13 JST, verbatim):

> 反射と変化が見える教育用モデル（推奨：強度の誇張と元の通信モデルとの差を明記）

The latest request requires a spatial field model with a fiber boundary; the
existing 80 km temporal-envelope films do not establish reflecting spatial rays.
The new method and its scope are recorded in [spatial-kerr.md](spatial-kerr.md).
The completed 1600 km research and 80 km pulse calculation remain separate
studies. Claude Code Opus was consulted for design advice under
[Issue #23](https://github.com/Motoki0705/optical-comm-lab/issues/23); implementing
and checking the circular spatial model is tracked in
[Issue #24](https://github.com/Motoki0705/optical-comm-lab/issues/24).

The selected educational model uses a circular multimode core, continuous light,
and a clearly labeled hypothetical strong Kerr coefficient, together with a
linear control and a weak reference. It was initially pursued as a working
assumption; the user explicitly selected that direction on 2026-10-13 JST.
The exaggerated effect and differences from the original communications model
must be disclosed. This confirmation requires no numerical recalculation or
change to the saved model.

Completion requires computed transverse fields and flow rather than manually
placed reflecting paths, ordinary numerical checks, multiple high-quality
Blender animations with an explanation based on their saved calculations, and
reproducible artifacts whose normalization and display scales are disclosed.
Flow lines represent the local field flow, not individual photon trajectories.
Exploratory slab runs do not qualify the circular model. Merge authorization is
present in the user's request; each coherent feature or problem has its own
Issue and PR, resolved Issues are closed, and partial work remains open as
specified in the root `AGENTS.md`. No independent-validator count was specified
for this follow-up, so its count is zero; the original research's single
evaluation is not reused.

## Optical NLC rebuild request (2026-12-19, verbatim)

Codex relayed the following user-approved request to Claude Code, which acts as the coordinating (parent) agent:

> Codexから、ユーザーが承認した光ファイバー非線形補償の再構築と全モデルの再現実験の実行依頼です。あなたが親として今から着手し、実装・本学習・検証・独立テスト評価・比較報告まで進めてください。まず下記2ファイルを全文読み、対象と完了条件を確認してください。
> /home/kamimura/projects/optical-comm-lab/.work/optical-nlc-20261219/papers.md （ユーザー提供の9論文Markdown原文）
> /home/kamimura/projects/optical-comm-lab/.work/optical-nlc-20261219/implementation.md （採用したディレクトリ構成、実装方針、実験要件）
>
> 対象は /home/kamimura/projects/optical-comm-lab のみ。開始時点は main 04cdd1d62232174341563f82bff9c16596e696f4。現状・規約と未保存作業を確認し、旧版をローカルGitタグで保全した上で、新規ブランチ上で既存コードをすべて消去して一から実装してください。履歴・他worktree・過去の研究成果やデータ・未保存分・.work/は保全し、mainの直接変更やマージは禁止。実装はサブエージェントで並列化し、同時に稼働する子は全役割合計で最大2、孫委任なし。親が統合と検証を担当してください。
>
> 共通の伝送路・固定データ・学習・評価環境を維持し、9論文の全対象および比較モデルを実際に学習・検証し、検証で選んだ最良重みを固定して独立テストまで行うことがユーザーの明示要件です。学習不要の基準手法も評価してください。試走やジョブ投入だけで終了せず、各結果を確認してください。LTNEはOFDMで実施。原論文の再現・共通比較・派生実験を区別し、実測データ不足などはその条件のみ未検証と明示して他を進めてください。最初に両資料の確認と担当分割を短く知らせ、そのまま進めてください。段階ごとに進捗を、最後に全モデルの学習・検証・テストの成否表、測定結果、根拠ファイル、未解決事項を日本語で報告してください。

The two referenced files are tracked verbatim as [papers/source-papers.md](papers/source-papers.md) (papers.md) and [architecture/adopted-plan.md](architecture/adopted-plan.md) (implementation.md).

> The two files now exist only at the tracked paths above. At the user’s request, the former `.work/` scratch area was deleted on 2026-12-20, so the quoted paths no longer exist. See [AGENTS.md](../AGENTS.md#worktrees-runs-and-outputs) for the current rules.

Confirmed decisions for this task:

- Preservation: old main 04cdd1d is kept in the local annotated tag `legacy/pre-nlc-rebuild-20261219`; an extracted copy matched all 693 tracked files. Work proceeds on `feat/nlc-rebuild-20261219`; main is not changed or merged.
- Sub-agents (2026-12-19, verbatim user answer): 「サブはopus xhighを使って」. The `gpt-6.1-sol` implementation role and the `scout` role named in `AGENTS.md` cannot be launched from Claude Code, so implementation workers and read-only scout-equivalent checks use Claude Opus with reasoning effort xhigh. This substitution is a recorded limitation, not a change to the repository's standing role rules.
- Independent validator: no count was specified for this task, so the count is zero. "独立テスト" means evaluating validation-selected, frozen weights on held-out test data.
- Tracking: parent Issue #65 and child Issues #66–#74.

## 追加依頼（2026-12-19、ユーザー → Codex 経由で受領）

確認時点のコミットは d1f9a9c です。完了条件に次を追加します（要旨。手順は `docs/architecture/experiment-protocol.md` の「追加要件」）。

1. Performer（FAVOR+）と Preformer（区間相関）を独立した重点検証対象にします。共通条件の本学習、validation での選択、best の再読込、独立 test、要素別検証まで行います。標準・マスク付き Transformer や NLEformer などと比べて、少ない乗算で同等以上の補償が得られるかを検証します。「約 10 万実数乗算／偏波シンボルで DSP 比 ΔQ が +2〜3 dB に届くか」は検証する仮説で、目標に合わせた選別や未測定値の補完は禁止です。理論値と実装上の乗算、推論時間、メモリ、先読み、境界誤差、未収束や改善なしも報告します。
2. 最終成果物として、全手法の計算量と補償精度を同じ座標上で比べる散布図を1枚作り、日本語報告書に載せます。横軸は特徴抽出込みの RMPS（対数）、縦軸は同一 test・同一電力の共通 DSP 比 ΔQ です。0・+3・+6 dBm を全モデル同じ条件で載せ、電力を記号で区別します。重なりとゼロ誤りの下限を区別し、未実施は欠測と明記します。図・元 CSV・再生成手順と、各 run との対応を残します。
3. 共通比較の条件を揃え、例外と実学習量の差を一覧にします。論文別伝送路の再現は別枠で続け、共通散布図に混ぜません。原方式の LTNE は OFDM で別に評価し、共通単一キャリアデータ上の LTNE 由来の局所窓方式は、派生版と明示して同じ条件で学習・評価します。

