# 未学習の電力と距離への汎化

**実行待ち**。以下は[事前規約 §2](../../../docs/forward/README.md)と[評価手順](../../../src/optical_comm/forward/generalization.py)に基づく掲載予定。共通条件の [best の一覧](../../../configs/forward/generalization_checkpoints.yaml)で重みのハッシュを確かめ、validation の再計算値を学習記録と照合する。追加学習も重みの選び直しも行わない。

## 電力別の図（power.png）

20 スパンで −3、+1.5、+4.5、+7.5 dBm を評価する。同じ送信ビットと ASE で学習電力の 0、+3、+6 dBm も測る。横軸は両偏波合計の送信電力、縦軸は精密 SSFM からの SNR 差。固定 DBP と CDC を分ける。

## 距離別の図（distance.png）

+3 dBm で 30 スパン（2,400 km）まで延長する。横軸はスパン数、縦軸は連結電界 NMSE。ASE の有無を分ける。距離入力を持たない全区間型 V・W は対象外とし、理由を残す。

## 記録が揃った後の集計

リポジトリ直下で実行する。`outputs/forward/generalization/<方式>/<条件>/metrics.json` と共通の重み・学習記録を使用する。初回は一時出力を点検し、掲載後に同じ版と環境で下の比較を行う。

```bash
(
set -e
M=/home/kamimura/projects/optical-comm-lab
out=$(mktemp -d)
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/src"
export NLC_OUTPUTS_ROOT="$M/outputs" NLC_DATASET_ROOT="$M/datasets"
"$M/.venv-nlc/bin/python" -m optical_comm.forward.generalization summarize --out "$out"
for name in summary.csv spans.csv power.png distance.png; do
    cmp "reports/forward/generalization/$name" "$out/$name"
done
)
```

[総合報告に戻る](../README.md)
