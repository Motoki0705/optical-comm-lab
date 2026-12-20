# レポートページ用の軽量CSV

公開版のレポートページの原稿（HTMLとJavaScript）は `site/` に収録しています。
`page/data/` の7ファイルは、[共通比較の元データ](../data/README.md)から表示用に列と行を選び、数値を丸めたものです。元の精度での比較や実行記録の確認には `../data/` を使います。

リポジトリのルートで次を実行すると、Python標準ライブラリだけで再生成できます。

```sh
python reports/nlc-rebuild-20261219/page/make_page_data.py \
  reports/nlc-rebuild-20261219/data reports/nlc-rebuild-20261219/page/data
```

- `runs.csv` は元の88件の順序を保ち、QとΔQは小数点以下4桁、SNRは3桁、電力・RMPS・学習秒数は整数、BERと推論秒数は有効数字4桁で表示します。ΔQの符号や判定は元データから引き継ぎます。`track` は `models.csv` の方式別区分です。
- `curves.csv` は行がepoch、列が学習型33件のrun名です。値は検証MSE比（有効数字4桁）で、各runの終了後は空欄です。
- `link_profile.csv` は送信点、10 kmごとの地点、各EDFAの直前・直後を順に残し、累積非線形位相を有効数字5桁に丸めます。
- `models.csv` は表示用の列を選び、RMPSを整数に丸めます。`link.csv`、`dsp_chain.csv`、`protocol.csv` は元の全列・全行を使います。
