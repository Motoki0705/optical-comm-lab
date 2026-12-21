# 実行結果と固定データのミラー

学習と解析は D: の作業用ファイルを使い続けます。毎時、安定したファイルを E: の ext4 に一方向で複製します。D: の削除・移動・リンクへの置換は行いません。学習や GPU に依存しない運用処理のため、Python 3.12 の標準ライブラリを使うスクリプトと unit の原本を `.agents/ops/` にまとめています。

| 用途 | ディレクトリ |
| --- | --- |
| D: 作業用 | `/home/kamimura/projects/optical-comm-lab/{outputs,datasets}/` |
| E: ミラー | `/mnt/wsl/tennis-data/home/kamimura/projects/optical-comm-lab/{outputs,datasets}/` |

`outputs/` は進捗表、検証資料、チェックポイントを含めて Git 管理外です。`datasets/` の manifest は引き続き Git で追跡し、HDF5・NPZ・ロックを除外します。既存の `outputs/` の追跡解除は統合担当が一度だけ `git rm -r --cached -- outputs` で行います。作業用の実体を消さないよう `--cached` を付けてください。

## 初回の確認と導入

メインの作業場所で実行します。予定が妥当なら user unit を設置し、初回の複製と照合が成功してからタイマーを有効にします。

```bash
cd /home/kamimura/projects/optical-comm-lab
ops=.agents/ops/storage_mirror
unit=optical-comm-lab-storage-mirror
mirror=(nice -n 15 ionice -c 3 .venv-nlc/bin/python -B "$ops/mirror.py")
"${mirror[@]}" cycle --dry-run
```

```bash
install -Dm644 -t "$HOME/.config/systemd/user" "$ops/$unit.service" "$ops/$unit.timer" &&
systemctl --user daemon-reload &&
systemctl --user start "$unit.service" &&
"${mirror[@]}" verify &&
systemctl --user enable --now "$unit.timer"
```

`OnCalendar=hourly`、`Persistent=true` で、ユーザーマネージャー停止中に逃した実行は再開時に一度補います。手動で再実行する場合は `systemctl --user start "$unit.service"` を使います。実行中は作業場所のディレクトリを `flock` し、手動の照合を含めて重複を拒否します。学習のロックとは独立しています。

```bash
systemctl --user list-timers "$unit.timer"
journalctl --user -u "$unit.service" -n 20 --no-pager
"${mirror[@]}" verify
```

## 対象と照合

- `cycle --dry-run` は書き込まず、`copy` に予定ファイル数とバイト数、`skipped_d`・`skipped_e` に理由別のパスを出します。ディレクトリ単位で除外した run の中は数えません。
- 作業側の通常の `outputs/<track>/<run>/` と `outputs/.stale/<track>/<run>/` は `run_status.json` が `complete`・`capped`・`failed` のときだけ対象です。`running`、未作成、読めない形式は保留します。`qualification/` と `analysis/` の資料には状態ファイルを要求しません。更新後10分未満のファイルは次回以降に再判定します。
- `outputs/forward/` では階層の深さを問わず、`run_status.json` があるディレクトリにだけ上記の状態判定を適用します。状態ファイルがなければ走査を続け、既存の物理基準、参照キャッシュ、入力やログも複製します。`datasets/fwd_*/` は HDF5 も対象です。
- `.lock`・`*.lock`（`outputs/.gpu.lock` を含む）、シンボリックリンク、特殊ファイルは複製しません。リンクは辿らず、ハードリンクは個別のファイルとして複製します。
- `mountpoint` と `findmnt` でラベル `tennis-data` の ext4 と開いたマウントの一致を確認できない場合は中止します。空きは ext4 と、`/mnt/e` がマウント済みならホスト側でも確認し、コピー予定量に加えて 20 GiB を確保します。
- 一時ファイルに書き、モードと更新時刻を保存して `fsync` し、読み戻した SHA-256 がコピー元と一致してからファイル単位で置換します。D: にないファイル（`missing_on_d`）、E: のほうが新しいファイル（`newer_on_e`）は E: に残します。
- 成功のたびに E: のプロジェクト直下の `.storage-mirror.json` を原子的に更新します。`files` のキーが相対パスで、各値はバイト数・更新時刻（ns）・モード・SHA-256 です。照合済みでサイズ・更新時刻・モードが同じファイルは通常のハッシュ計算を省き、7日ごと、または `"${mirror[@]}" cycle --full` で再計算します。
- `verify` は E: の記録済みファイルをすべて再読込し、不在・不一致で失敗します。`unrecorded` は照合対象外です。中断でコピーだけ済んだファイルは次の `cycle` で D: と E: の一致を確かめてから記録します。照合失敗時は両方の実体と記録を保全し、差異を調べてください。

## 復元

まず `verify` の成功を確認し、対象が `files` にあることを確かめます。例では進捗表を専用の一時ディレクトリへ取り出し、記録された SHA-256 と照合します。

```bash
backup=/mnt/wsl/tennis-data/home/kamimura/projects/optical-comm-lab
relative=outputs/progress.csv
"${mirror[@]}" verify &&
expected=$(.venv-nlc/bin/python -c '
import json, sys
with open(sys.argv[1]) as manifest:
    print(json.load(manifest)["files"][sys.argv[2]]["sha256"])
' "$backup/.storage-mirror.json" "$relative") &&
restore=$(mktemp -d) &&
cp --no-dereference --preserve=mode,timestamps -- "$backup/$relative" "$restore/file" &&
test ! -L "$restore/file" &&
printf '%s  %s\n' "$expected" "$restore/file" | sha256sum --check
```

照合が成功し、対象を書き込む処理がなく、復元先が空いていることを確認した後に、必要なファイルだけ元の相対位置へ戻します。実行中の run、進捗表、ロックを上書きしないでください。ミラーは最新の複製のみを保持し、過去の版は保存しません。
