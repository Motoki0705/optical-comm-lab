# 順方向伝搬の共通条件での比較（学習 seed 0）

単一波長 DP-16QAM、32 GBd、80 km × 20 スパンで、学習型17方式と物理基準6方式を精密 SSFM に対して比較した。[共通手順](../../../docs/forward/README.md)に従い、学習型の設定と重みを validation で選び、3電力共通の重みを独立 test で評価した。全69行を採用した。原論文条件、未学習の電力・距離、学習 seed 間のばらつきは対象外である。

> **FNO・KNO・S-SSFM＋FNO（K・L・T）の値は、不具合のあったコードによる。** 学習で更新されない係数が、フレーム全体の評価で周波数 0 の近くの成分に掛かっていた。コードは修正した。再学習と再評価はこれから行う（[総合報告の注記](../README.md#spectral-fix)）。

**3電力とも、固定 SSFM 8分割の主指標の絶対誤差は学習型17方式すべてを下回った。** 0 dBm の |ΔQ| と +3 / +6 dBm の |ΔSNR| は順に 0.00615、0.0435、0.341 dB だった。学習型でこの3値が最小の電力符号付き Seq2Seq-FDD は 0.00926、0.0605、0.462 dB で、実数乗算は約379万回と SSFM 8分割（59,040回）の約64倍だった。両方式とも 0 dBm の ΔQ の95%区間はゼロを含む。点推定の順序から有意差は言えない。

Learned SSFM は 21,120 回の乗算で済み、0 dBm では 0.0478 秒と SSFM 8分割の 0.158 秒を下回ったが、+6 dBm の |ΔSNR| は 6.87 dB に広がった。PINO は validation の最良時点でも1段 NMSE が 0.235～0.255 で、test の20段連結 NMSE は全電力で1を超えた。

## 図の読み方

- [費用対精度](complexity.svg)の横軸は全20スパンの実数乗算数（回 / 1偏波の1復元シンボル）、[GPU時間](gpu.svg)は RTX 5060 Ti での伝搬秒数 / 65,536 シンボルの1フレーム。ともに対数軸。時間は乱数生成・転送と受信処理を除く5回の中央値。○・△・□ が 0・+3・+6 dBm に対応する。近接点は引出線と英数字で識別し、値は [CSV](summary.csv) で確認できる。
- 縦軸は固定 DBP 後の絶対差（左が Q、右が SNR、単位 dB、0.01 まで線形、以降は対数）。各電力64フレーム、32,505,856 ビットで基準の誤りは順に137、0、0。下段の × は誤りゼロで Q が下限のため ΔQ を点推定できない条件。+3 / +6 dBm は |ΔSNR| を主に読む。
- CSV の符号は方式 − 精密 SSFM。ΔQ の95%区間は両者の97.5%区間の反対側の端点を引いたもの。定まらない端点は空欄。ビット独立を仮定しており、相関による不確かさを過小評価し得る。CGAN のみ乱数が異なる非対比較で受信 NMSE は参考値。
- [雑音負荷](loaded.svg)は基準 BER を4%に合わせた補助比較（左が固定 DBP、右が CDC）。CDC の +6 dBm は負荷前に基準が既に6.73%のため、全23方式でこの指標のみ除外した。

## Run ID と設定

`outputs/forward/common/` 以下の相対パスを示す。物理基準は `d4ded33` の電力別実行で、各 Invocation ID は CSV の `invocation` にある。学習型は `616e925` で実行し、run 名が[モデル設定](../../../configs/forward/model/)のファイル名（拡張子を除く）と一致する。[共通学習設定](../../../configs/forward/training/common.yaml)から選んだ本学習の基準学習率（転移前）を示す。窓と片側余白はシンボル単位。表の差は追加雑音なしの固定 DBP 後、単位は dB。列名の数字は送信電力（dBm）を示す。

| 図 | Run ID | 設定 | 学習率 | best / 総更新 | ΔQ 0 | ΔSNR +3 | ΔSNR +6 |
|---|---|---|---:|---:|---:|---:|---:|
| A | `physics/precise` | 81 / 95 / 137 分割 | — | — | 0 | -1.31e-09 | +7.9e-11 |
| B | `physics/linear` | γ = 0 | — | — | -2.28 | -7.75 | -15.9 |
| C | `physics/ssfm1` | 1 分割 | — | — | -1.36 | -6.03 | -13.9 |
| D | `physics/ssfm2` | 2 分割 | — | — | -0.314 | -1.98 | -7.52 |
| E | `physics/ssfm4` | 4 分割 | — | — | -0.0324 | -0.375 | -2.38 |
| F | `physics/ssfm8` | 8 分割 | — | — | +0.00615 | -0.0435 | -0.341 |
| G | `bilstm` | 窓 25 | 0.003 | 40,000 / 40,000 | -0.453 | -0.642 | -1.11 |
| H | `transformer` | 窓 25 | 0.003 | 5,000 / 13,000 | -10.6 | -11.4 | -11.5 |
| I | `deeponet` | 窓 25 | 0.003 | 40,000 / 40,000 | -7.17 | -10.1 | -12.6 |
| J | `seno` | 窓 25、1 段 | 0.003 | 35,302 / 35,302 | -1.03 | -1.82 | -4.54 |
| K | `fno` | 余白 64 | 0.003 | 39,000 / 40,000 | -49.6 | -26.6 | -29.5 |
| L | `kno` | 余白 64 | 0.003 | 40,000 / 40,000 | -23 | -23.8 | -26.7 |
| M | `fdd_bilstm` | 窓 5 | 0.003 | 40,000 / 40,000 | -0.0437 | -0.428 | -1.71 |
| N | `fdd_transformer` | 窓 5 | 0.003 | 11,000 / 19,000 | -3.94 | -5.56 | -6.76 |
| O | `seq2seq_fdd` | 余白 6 | 0.003 | 39,999 / 39,999 | +0.0449 | -0.0618 | -0.534 |
| P | `co_lstm` | 窓 13 | 0.003 | 25,000 / 33,000 | -2.83 | -4.71 | -7.42 |
| Q | `ofdm_transformer` | 窓 5 | 0.003 | 40,000 / 40,000 | -0.182 | -0.551 | -1.82 |
| R | `param_seq2seq` | 余白 2 | 0.003 | 39,999 / 39,999 | +0.00926 | -0.0605 | -0.462 |
| S | `learned_ssfm` | 余白 64、2 段 | 0.003 | 7,000 / 15,000 | -0.216 | -1.76 | -6.87 |
| T | `ssfm_fno` | 余白 64、1 分割 | 0.001 | 39,000 / 40,000 | -1.36 | -5.4 | -13 |
| U | `pino` | 余白 6 | 0.001 | 26,000 / 34,000 | -30.4 | -32.3 | -37.5 |
| V | `direct_bilstm` | 窓 309 | 0.003 | 4,982 / 4,982 | -2.03 | -6.19 | -13.7 |
| W | `cgan` | 窓 201 | 0.003 | 11,000 / 19,000 | -4.72 | -10.6 | -18.3 |

O・R は第1段38,277更新と転移1,722更新（第1段の4.5%を四捨五入）。第1段を1回増やすと計40,001回になる。J・V は45分の時間上限で停止した。時間・更新数の上限で止まった方式の収束は未確認。各停止理由、計算量、時間、データセット ID は CSV に記録した。

## 再生成

掲載した CSV と図は、物理基準の `d4ded33` と学習型の `616e925` の run から、`56add2e` の集計コードで再現できる。`fno`・`kno`・`ssfm_fno` は再学習の前に `outputs/forward/superseded/common/<方式>-616e925/` へ移す。移した後は、下の手順は掲載版と一致しない（再学習が終わるまでは 3 方式の行が除外になる）。再学習が終わった後に掲載版を再現するには、`56add2e` のチェックアウトで、[古い run を元の位置に見せるシェル](#old-runs)の中から同じ手順を実行する。

リポジトリ直下で実行する。日本語フォントと保存済みの run が必要。重みの読み込みや再推論は行わない。
出力先は毎回新しくする。CSV は改行コードをそろえて比較する。
図は SVG と PNG が生成される。収録した SVG は作成日時と行末空白を除き、描画用の自動 ID とその参照を出現順に付け直して比較する。方式・電力別の点の ID は保持する。

```bash
(
set -e
M=/home/kamimura/projects/optical-comm-lab
out=$(mktemp -d)
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/src"
export NLC_OUTPUTS_ROOT="$M/outputs" NLC_DATASET_ROOT="$M/datasets"
"$M/.venv-nlc/bin/python" -m optical_comm.forward.summary --out "$out"
diff -u --strip-trailing-cr reports/forward/common/summary.csv "$out/summary.csv"
"$M/.venv-nlc/bin/python" - "$out" <<'PY'
import re, sys
from pathlib import Path

def stable(path):
    ids = {}
    def rename(m):
        return ids.setdefault(m[0], f"auto_{len(ids)}")
    svg = re.sub(r"<dc:date>.*?</dc:date>", "", path.read_text())
    svg = re.sub(r"\b[mp][0-9a-f]{10}\b", rename, svg)
    return [s.rstrip() for s in svg.splitlines()]

for name in ("complexity.svg", "gpu.svg", "loaded.svg"):
    if stable(Path("reports/forward/common") / name) != stable(Path(sys.argv[1]) / name):
        raise SystemExit(f"図に差があります {name}")
PY
)
```

<a id="old-runs"></a>
**古い run を元の位置に見せるシェル**　次のコマンドは、専用のマウント名前空間でシェルを開く。その中でだけ、移した 3 方式の run が元のパスに見える。実際のディレクトリは変わらず、`exit` で元に戻る。CSV は run の絶対パスを含むため、写しではなくこの方法を使う。

```bash
forward=/home/kamimura/projects/optical-comm-lab/outputs/forward
unshare --user --map-root-user --mount bash -c '
    for name in fno kno ssfm_fno; do
        mount --bind "$1/superseded/common/$name-616e925" "$1/common/$name" || exit
    done
    exec bash' old-runs "$forward"
```

[総合報告](../README.md)に計時の注意と論文条件・汎化の再生成先を示す。
