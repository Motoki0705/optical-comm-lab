"""Compare recorded paper-track tests with the ledger, without opening checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NamedTuple

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure

from optical_comm.data.storage import canonical_json, default_dataset_root, repo_root
from optical_comm.forward import (
    data,
    evaluate,
    paper,
    paper_metrics,
    paper_studies,
    runner,
    summary,
    train,
)
from optical_comm.forward.data import SpanSplit, power_dir
from optical_comm.forward.link import ForwardLink
from optical_comm.forward.models import build_model
from optical_comm.forward.models.ssfm import span_parameters
from optical_comm.forward.paper import PaperPlan
from optical_comm.forward.summary import Record, _check, _read
from optical_comm.forward.teacher_steps import record_holds

# A record that breaks any of these is excluded with its reason. Nothing else is caught.
INVALID = (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, ArithmeticError)

DBM = (-3, 0, 3, 6)
MW = (0.1, 0.25, 0.5, 1, 2)
KM = (800, 1600)
KNO = tuple(f"{p:g} dBm" for p in DBM)
CDC = tuple(f"{km} km {pol}" for km in KM for pol in "XY")
QUIET = tuple(f"{km} km ASEなし" for km in KM)
WDM = tuple(f"{p:g} mW/ch" for p in MW)
COARSE = " 粗1段のみ"
Q_METRICS = {"q": "直接Q", "q_noise_loaded": "雑音負荷Q"}
ROLES = {"trained": "学習電力", "interpolation": "内挿", "extrapolation": "外挿"}
BASELINES = {
    "fdd_transformer_bilstm": "全15段で学習",
    "fdd_transformer_bilstm_span1": "第1段だけで学習",
}
FORMATS = {2: "OOK", 4: "PAM4"}
FIBRES = {
    name: f"{FORMATS[levels]} {km} km D{dispersion}"
    for name, (levels, km, dispersion) in paper_studies.IMDD_PLANS.items()
}
ASE = {False: "ASEなし", True: "ASEあり"}
OFDM_COUNTED = "256副搬送波 200 OFDM symbols 1600 km"


def _times(measured: float, reported: float) -> float:
    return abs(measured) / reported


def _power(measured: float, reported: float) -> float:
    """Both in dB, for an NMSE or a ratio of two."""
    return float(10 ** ((measured - reported) / 10))


# Largest relative difference of a reference energy that the evaluator propagated again from
# the shared seeds. The stored fields are complex64, and studies 12 and 7 differ by 3e-10.
REPEATED = 1e-6
# The same after CDC, against the energies from the stored field (4e-9 in studies 12, 9 and 7).
RECEIVED = 1e-5


class Written(NamedTuple):
    """What the evaluator of a study always writes, at each of the ``parts`` of a record."""

    fields: dict[str, tuple[int, ...]]  # errors before the EDFA, and their spans. Empty: every one
    ratios: tuple[str, ...] = ()  # errors of the received field only
    cdc: tuple[int, ...] = ()  # spans behind which ``transmission.cdc`` has the SNR
    receivers: tuple[str, ...] = ()  # with Q and SNR, after the last span
    parts: Callable[[Record], list[Record]] = lambda r: [r]


def _points(r: Record) -> list[Record]:
    return r["points"]


def _with_coarse(r: Record) -> list[Record]:
    return [r, r["coarse_ssfm"]]


QUIET_CHAIN = "chained_without_ase"
SPANWISE: dict[str, tuple[int, ...]] = {"chained": (), "one_step": ()}
CHAIN: dict[str, tuple[int, ...]] = {"chained": ()}
FORMS = ("nmse", "amplitude_nmse", "power_nmse")
SCALAR, CODED = paper_metrics.SCALAR_RECEIVERS, tuple(paper_metrics.CODED_RECEIVERS)
WRITTEN = {
    1: Written({}, FORMS),  # and the sums and the spectrum, which _imdd reads by name
    2: Written({}, FORMS, receivers=("cdc", "dbp"), parts=_points),
    3: Written({QUIET_CHAIN: (5,)}),
    4: Written(CHAIN, receivers=SCALAR, parts=_points),
    5: Written(CHAIN, parts=_points),  # and the SNR after DBP, which _ofdm_point reads by name
    6: Written(CHAIN, receivers=SCALAR, parts=_points),
    7: Written(SPANWISE, cdc=(10,)),
    8: Written(SPANWISE, receivers=CODED),
    9: Written({QUIET_CHAIN: (10, 20)}, cdc=(10, 20)),
    10: Written(SPANWISE, cdc=(15,)),
    11: Written(SPANWISE, cdc=(10,), parts=_with_coarse),
    12: Written({"chained": (10, 20, 30)}, cdc=(10, 20, 30), parts=_with_coarse),
    13: Written(SPANWISE | {QUIET_CHAIN: (1, 5, 10, 20)}),
    14: Written(CHAIN, receivers=CODED, parts=_points),
    15: Written({}),  # one row at each power and length, which _seno reads by name
}


class Rule(NamedTuple):
    """Test points next to one reported value, and the caveat of that comparison."""

    points: tuple[str, ...]  # empty excludes the comparison explicitly
    caveat: str
    series: str = ""  # name of these points in the figure and in the README
    scale: Callable[[float, float], float] | None = None  # measured / reported. None: table only
    plans: tuple[str, ...] = ()  # runs behind the points, by default the study's first plan


def _per_fibre(which: str, label: str, series: str, caveat: str) -> tuple[Rule, ...]:
    """One rule for each fibre of study 1, so a finished run does not wait for the others."""
    return tuple(
        Rule(
            tuple(f"{fibre} {p} dBm {label}" for p in paper_studies.IMDD_DBM),
            caveat,
            series,
            _times,
            (name,),
        )
        for name, fibre in FIBRES.items()
        if which in fibre
    )


# (study, source, figure, condition, metric, unit) -> rules. Values and relations stay in the CSV.
RULES: dict[tuple[int | str, ...], tuple[Rule, ...]] = {
    **{
        (1, "R", "§3.1", f"{name} 20–80 km", "振幅nMSE", "1"): _per_fibre(
            name,
            "振幅",
            f"{name} 振幅nMSE",
            "総説のnMSEの定義・電力とパルス形状が未確認。受信場の|E|で比べる",
        )
        for name in FORMATS.values()
    },
    **{
        (1, "R", "§3.1", f"{name} 20–80 km", "スペクトル電力nMSE", "1"): tuple(
            rule
            for label, series in (
                ("スペクトル", f"{name} スペクトルnMSE"),
                ("搬送波を除くスペクトル", f"{name} 同（搬送波を除く）"),
            )
            for rule in _per_fibre(
                name,
                label,
                series,
                "nMSEの定義と電力が未確認。|FFT(E)|²を平滑化せずに比べ、原報の光低域フィルタは省く",
            )
        )
        for name in FORMATS.values()
    },
    (1, "R", "§3.1", "0〜15 dBm 20–80 km", "波形nMSE", "1"): _per_fibre(
        "",
        "複素場",
        "波形nMSE（電力の掃引）",
        "どの波形のnMSEかが未確認。複素場で比べ、振幅と電力の値を併記",
    ),
    (1, "R", "§3.1", "分散16–32 ps/(nm·km)", "波形nMSE", "1"): _per_fibre(
        " 80 km",
        "複素場",
        "波形nMSE（分散の掃引）",
        "どの波形のnMSEかと電力が未確認。D＝17と32だけを複素場で比べ、振幅と電力の値を併記",
    ),
    (1, "R", "§3.1・表2", "80 km 32768 bit", "SSFM比時間", "%"): (
        Rule((), "原報の計時機器とSSFMの刻みが未確認で、時間比を並べない"),
    ),
    (13, "原報", "抄録", "PDM-16QAM 1600 km −3〜6 dBm", "正規化MSE", "1"): (
        Rule(
            KNO,
            "同一ASEで20段の電界を比較。原報の分母・観測点・ASE処理は未確認",
            "1600 km 累積NMSE",
            _times,
        ),
    ),
    (13, "原報", "表V", "h=32 1600 km 6 dBm", "MSE", "1"): (
        Rule((), "MSEの正規化が未確認。抄録の正規化MSEと区別"),
    ),
    (13, "原報", "表V", "h=32 1600 km 6 dBm", "FNO MSE", "1"): (Rule((), "比較対象のFNOは未測定"),),
    (13, "原報", "表V", "h=32", "パラメータ数", "個"): (
        Rule(("共有モデル",), "核の構成・モード数・重み共有に仮定あり"),
    ),
    (13, "原報", "表IV", "1600 km h=32", "KNO実乗算", "回/偏波シンボル"): (
        Rule(("全20段",), "4 spsで共通の計数規則を使用。原報の計数範囲は未確認"),
    ),
    (13, "原報", "表IV", "1600 km 0.1 km刻み", "SSFM実乗算", "回/偏波シンボル"): (
        Rule((), "paperの計数記録はKNOのみ"),
    ),
    (13, "原報", "表V", "h=32", "学習時間", "s"): (
        Rule((), "機器・学習量・探索を含む計時範囲の一致を確認できない"),
    ),
    **{
        (13, "原報", "表IV", "1600 km GPU型番未確認", metric, "s"): (
            Rule((), "原報のGPU型番・計時系列長が不明"),
        )
        for metric in ("KNO時間", "SSFM時間")
    },
    (9, "R", "§5.1.2", "QPSK・16QAM・64QAM 各距離", "SNR差", "dB"): (
        Rule(
            CDC,
            "総説の複数変調に対し16QAMのみ。0 dBm、同一ASE、CDC後の差の絶対値で照合",
            "CDC後のSNR差",
            _times,
        ),
    ),
    (9, "R", "§5.1.2", "長距離 ASEあり・なし 名称に揺れあり", "nMSE", "1"): (
        Rule((), "総説はASE条件混在。原報図4の無ASE電界NMSEとは別"),
    ),
    **{
        (3, "原報", "図3(b)", f"5波 400 km ASEなし {point}", "正規化MSE", "1"): (
            Rule(
                (point,),
                "全帯域の終端電界。波長間隔を近似しPMDを省略、損失・学習量を変更",
                "400 km 全帯域NMSE",
                _times,
            ),
        )
        for point in WDM
    },
    **{
        (3, "原報", "図5(b)", "5波 1040 km 5 dBm/ch 16384 symbols/波/偏波 RTX 3090", metric, "s"): (
            Rule((), "距離・電力・系列長・計時機器が異なる"),
        )
        for metric in ("推論時間", "C-SSFM時間", "NP-SSFM時間")
    },
    (12, "原報", "抄録", "単波 最長2400 km", "SNR誤差", "dB"): (
        Rule(
            ("800 km", "1600 km", "2400 km"),
            "SNRの定義が原報未確認。DP-16QAM・0 dBmを仮定し、CDC後の両偏波合算で精密SSFMと比較",
            "SNR誤差（FNO補正後）",
            _times,
        ),
        Rule(
            tuple(f"{km} km{COARSE}" for km in (800, 1600, 2400)),
            "補正しない粗い1段。原報値は補正後の誤差で、補正後の行との差がFNOの効果",
            "同（粗1段のみ）",
            _times,
        ),
    ),
    **{
        (12, "原報", "抄録", condition, metric, "%"): (
            Rule((), "原報の機器と計時範囲が未確認で、時間比を並べない"),
        )
        for condition, metric in (
            ("単波 固定0.1 km基準", "C-SSFM比時間"),
            ("単波 最大0.05°基準", "NP-SSFM比時間"),
        )
    },
    (12, "原報", "抄録", "21波 800 km", "NMSE", "1"): (
        Rule((), "21波は対象外。単波の電界NMSEとは比べない"),
    ),
    (7, "原報", "抄録", "各方式の適用条件", "MSE", "1"): (
        Rule(
            tuple(f"{p} dBm" for p in (-3, 0, 3)),
            "抄録MSEの定義と条件が未確認。800 kmの累積電界NMSE、単波28 GBdを仮定",
            "800 km 累積NMSE",
            _times,
        ),
        Rule(
            tuple(f"{p} dBm 80 km" for p in (-3, 0, 3)),
            "抄録MSEの定義と条件が未確認。最初の1スパンだけの電界NMSE",
            "80 km NMSE",
            _times,
        ),
    ),
    **{
        (7, "R", "§3.7.2", "単波 800 km 0 dBm 論文版との対応未確認", f"{name} SNR", "dB"): (
            Rule((f"0 dBm {name}",), "総説の値で論文版との対応が未確認。送受信条件の違いを含む"),
        )
        for name in ("DeepONet", "SSFM")
    },
    (8, "C", "§3.3.3・表1", "FDD-BiLSTM比", "NMSE改善率", "%"): tuple(
        Rule(
            (f"BiLSTM（{label}）比",),
            "総説は定義・距離・比較相手の学習スパンを示さない。1200 km全帯域の 1−NMSE比",
            f"NMSE改善率（BiLSTM {label}）",
            plans=("fdd_transformer", name),
        )
        for name, label in BASELINES.items()
    ),
    (8, "C", "§3.3.3・表1", "FDD-BiLSTM比", "Q誤差の改善量", "dB"): tuple(
        Rule(
            tuple(
                f"{receiver} {metric} BiLSTM（{label}）比"
                for receiver in paper_metrics.CODED_RECEIVERS.values()
                for metric in Q_METRICS.values()
            ),
            "総説は定義・距離・受信方法を示さない。1200 kmの中央波で、正なら改善",
            f"Q誤差の改善量（BiLSTM {label}）",
            plans=("fdd_transformer", name),
        )
        for name, label in BASELINES.items()
    ),
    **{
        (8, "C", "§3.3.3・表1", "WDM", metric, "%"): (
            Rule((), "原報の刻み・系列長・機器が未確認で、時間比を並べない"),
        )
        for metric in ("C-SSFM比時間", "NP-SSFM比時間")
    },
    (15, "原報", "抄録", "未学習距離", "最悪NMSE", "dB"): (
        Rule(
            ("100・120 kmの最大",),
            "原報の変調・速度・ASEが未確認。5 dBmの単一ファイバを20 km刻みで評価",
            "80 km超の最悪NMSE",
            _power,
        ),
    ),
    (15, "原報", "補足図S1(c–d)", "距離汎化 5 dBm 80 km学習→80 km未満評価", "汎化NMSE", "dB"): (
        Rule(
            ("20 km", "40 km", "60 km"),
            "原報の変調・速度・ASEが未確認。5・10 kmは評価していない",
            "80 km未満のNMSE",
            _power,
        ),
    ),
    (
        *(15, "原報", "補足図S1(a–b)", "電力汎化 400 km 5 dBm学習→0〜10 dBm評価"),
        *("汎化NMSEの最悪値", "dB"),
    ): (
        Rule(
            ("0〜10 dBmの最大",),
            "原報の400 kmはASEを含む可能性があり、ASEなしの測定とは条件が違いうる",
            "400 kmの最悪NMSE",
            _power,
        ),
    ),
    (
        *(15, "原報", "補足図S1(c–d)", "距離汎化 5 dBm 80 km学習→100/120 km評価"),
        *("最大相対劣化", "dB"),
    ): (
        Rule(
            ("120 km",),
            "式(S1)。基準を別に学習したのは120 kmだけで、100 kmの劣化は未測定",
            "相対劣化 120 km",
            _power,
            ("seno", "seno_d120"),
        ),
    ),
    (
        *(15, "原報", "補足図S1(a–b)", "電力汎化 400 km 5 dBm学習→10 dBm評価"),
        *("相対劣化", "dB"),
    ): (
        Rule(
            ("10 dBm",),
            "式(S1)。基準は10 dBmの80 km教師で学習。原報のASEの扱いが未確認",
            "相対劣化 10 dBm",
            _power,
            ("seno", "seno_p10"),
        ),
    ),
    **{
        (15, "原報", f"補足図S1({panel})", f"{condition}評価", metric, "dB"): (
            Rule((), "この条件で基準を学習していないため、式(S1)の相対劣化を計算できない"),
        )
        for panel, condition, metric in (
            ("a–b", "電力汎化 400 km 5 dBm学習→9 dBm", "相対劣化"),
            ("a–b", "電力汎化 400 km 5 dBm学習→8 dBm", "相対劣化"),
            ("a–b", "電力汎化 400 km 5 dBm学習→0〜7 dBm", "最大相対劣化"),
            ("c–d", "距離汎化 5 dBm 80 km学習→80 km未満", "最大相対劣化"),
        )
    },
    **{
        (15, "原報", "表1・補足表S2", "400 km RTX 3060 Ti 131072 samples", metric, "s"): (
            Rule((), "系列長と計時機器が異なる"),
        )
        for metric in ("SENO推論時間", "SSFM時間", "Full-link時間", "Span-wise時間")
    },
    (11, "原報", "Introduction・図2–3周辺", "単波・7波", "星座SNR差", "dB"): (
        Rule(
            ("800 km",),
            "原報の変調・速度・電力・SNR定義が未確認。単波DP-16QAM・32 GBd・0 dBmを仮定",
            "SNR差（学習後）",
            _times,
        ),
        Rule(
            (f"800 km{COARSE}",),
            "学習しない固定1刻みSSFM。原報値は学習後の差で、学習後の行との差が学習の効果",
            "同（粗1段のみ）",
            _times,
        ),
    ),
    (
        *(11, "原報", "Introduction・図2–3周辺", "単波 640 km超 C-SSFM・NP-SSFM比"),
        *("高速化", "倍"),
    ): (Rule((), "原報の計時機器が未確認で、SSFMの刻みも異なる"),),
    (10, "原報", "式(1)・図3–5", "5波 各250000 symbols 1200 km", "NMSE", "1"): (
        Rule(
            ("1200 km",),
            "1フレーム16,800シンボル。原報のASEの扱い・余白・学習スパンが未確認",
            "1200 km 全帯域NMSE",
            _times,
        ),
    ),
    **{
        (10, "原報", "表1", "5波 各1000000 symbols 80 km RTX 3090", metric, "s"): (
            Rule((), "系列長・刻み・計時機器が異なる"),
        )
        for metric in ("推論時間", "vanilla-FDD時間", "簡略Co-LSTM時間", "NP-SSFM時間")
    },
    (10, "原報", "抄録", "40波 140 GBd", "可変SSFM比時間", "%"): (Rule((), "40波は対象外"),),
    **{
        (14, "原報", "図8–10", condition, "平均Q誤差", "dB"): tuple(
            Rule(
                (f"{condition} {label}",),
                "原報のQの求め方と平均の取り方が未確認。変調を仮定し、使えた電力だけで絶対値を平均",
                f"平均{label}誤差",
                _times,
            )
            for label in Q_METRICS.values()
        )
        for condition in paper_metrics.CODED_RECEIVERS.values()
    },
    **{
        (14, "原報", "表4", f"800 km RTX 3090{power}", metric, "s"): (
            Rule((), "系列長・刻み・計時機器が異なる"),
        )
        for power, metric in (
            ("", "推論時間"),
            (" −1.5 dBm", "NP-SSFM時間"),
            (" 6 dBm", "NP-SSFM時間"),
            ("", "固定SSFM時間"),
        )
    },
    (6, "原報", "抄録", "シミュレーション 28 GBd 1200 km", "MSE", "1"): (
        Rule(
            tuple(f"{role}の最大NMSE" for role in ROLES.values()),
            "原報の正規化とASEの有無が未確認。16QAM、ASEあり、1200 kmの累積電界NMSE",
            "1200 km 累積NMSE",
            _times,
        ),
    ),
    (6, "原報", "抄録", "シミュレーション −5〜5 dBm", "実効SNR差", "dB"): tuple(
        Rule(
            tuple(f"{role}の最大 {label}" for role in ROLES.values()),
            "原報の実効SNRを測る受信処理が未確認。16QAM、1200 kmの差の絶対値",
            f"SNR差（{label}）",
            _times,
        )
        for label in ("CDC後", "10段DBP後")
    ),
    **{
        (2, "原報", f"§IV-{'AB'[i % 2]}", f"200 km {p} dBm", "式(7)の正規化MSE", "1"): tuple(
            Rule(
                (f"200 km {p} dBm {label}",),
                "式(7)は電力とも振幅とも読める。モデルと基準のASEは別の実現値",
                f"200 km 正規化MSE（{label}）",
                _times,
            )
            for label in ("電力", "振幅")
        )
        for i, p in enumerate(("−2", "−1", "0", "1", "2", "3", "4", "4.5"))
    },
    (2, "原報", "図11", "1000 km 0 dBm 20回平均", "振幅の正規化MSE", "1"): tuple(
        Rule(
            (f"1000 km 0 dBm {label}",),
            "図の説明は振幅、縦軸と本文は電力。モデルと基準のASEは別の実現値、2フレーム",
            f"1000 km 正規化MSE（{label}）",
            _times,
            ("cgan_1000km",),
        )
        for label in ("電力", "振幅")
    ),
    **{
        (2, "原報", f"図17({panel})", f"{km} km {samples} samples", "GANの実乗算", "回"): (
            Rule(
                (f"{km} km 式(10)",),
                "図6の層幅を原報の式(10)に入れた計数。測定ではない",
                plans=(plan,),
            ),
        )
        for panel, km, samples, plan in (
            ("b", 200, 500, "cgan"),
            ("a", 1000, 40000, "cgan_1000km"),
        )
    },
    **{
        (2, "原報", f"図17({panel})", condition, "SSFMの実乗算", "回"): (
            Rule(
                (),
                "式(8)のkは本文になく、k＝10は原報値に合う値として選んだため照合にならない",
                plans=(plan,),
            ),
        )
        for panel, condition, plan in (
            ("b", "200 km 500 samples", "cgan"),
            ("a", "1000 km 40000 samples", "cgan_1000km"),
        )
    },
    (4, "原報", "図2(b)", "80 km −3/0/3 dBm", "シンボルMSEが0.0005未満の割合", "%"): tuple(
        Rule(
            tuple(f"{p:g} dBm {label}" for p in paper_metrics.PINO_DBM),
            "送信電力で正規化。原報はスパン損失を戻すかを示さず、増幅後が近い読み方",
            f"5×10⁻⁴未満の割合（{label}）",
        )
        for label in ("増幅後", "増幅前")
    ),
    (4, "原報", "図5", "320 km 131072 symbols", "SSFM比高速化", "倍"): (
        Rule((), "原報の計時機器とSSFMの刻みが未確認"),
    ),
    **{
        (5, "原報", "図5", f"2048副搬送波 1600 km {ase}", "EVM", "%"): (
            Rule(
                (f"2048副搬送波 {ase}",),
                "最終EDFAの前で測定。原報が前後どちらかは未記録で、γ・分散・損失も仮定",
                f"1600 km EVM（{ase}）",
                _times,
            ),
        )
        for ase in ASE.values()
    },
    **{
        (5, "原報", "図6", "400/800/1200/1600 km ASEあり DBP後", f"SNR差の範囲{end}", "dB"): (
            Rule(
                tuple(f"{n}副搬送波 {label}" for n in paper_metrics.OFDM_SUBCARRIERS),
                "原報の副搬送波数・受信処理・DBPの刻みが未記録。4距離での差の絶対値。"
                "送信データに複素定数1個を合わせるので、一様な誤差は差に出ない",
                f"DBP後のSNR差（{label}）",
                _times,
            ),
        )
        for end, label in (("下端", "4距離の最小"), ("上端", "4距離の最大"))
    },
    (5, "原報", "§III 図表番号は未記録", OFDM_COUNTED, "Transformerの乗算数", "回"): (
        Rule(
            ("重み行列",),
            "原報の数え方での計数で、測定ではない。射影2個は原報値に合う数として選んだので、"
            "一致は照合にならない",
        ),
    ),
    **{
        (5, "原報", "§III 図表番号は未記録", OFDM_COUNTED, f"{method}の乗算数", "回"): (
            Rule((), caveat),
        )
        for method, caveat in (
            ("BiLSTM", "比較対象のBiLSTMは学習していない"),
            ("SSFM", "原報の数え方が未記録で、刻みも異なる"),
        )
    },
    **{
        (5, "原報", "図9", f"{OFDM_COUNTED} CPU", metric, "s"): (
            Rule((), "原報のCPUの型番が未記録"),
        )
        for metric in ("推論時間", "SSFM時間")
    },
}

# Rows without a ledger row of their own, directly after the named one.
EXTRA: dict[tuple[int | str, ...], tuple[Record, Rule]] = {
    # No numeric Fig. 4 reference. Never assign the review's 0.02 to these points.
    (9, "R", "§5.1.2", "長距離 ASEあり・なし 名称に揺れあり", "nMSE", "1"): (
        dict(
            figure_table="図4",
            source="原報",
            extraction="",
            condition="0 dBm ASEなし",
            metric="NMSE",
            relation="",
            value="",
        ),
        Rule(QUIET, "図4に対応する原報値CSVの数値行なし"),
    ),
    (7, "R", "§3.7.2", "単波 800 km 0 dBm 論文版との対応未確認", "SSFM SNR", "dB"): (
        dict(metric="SNR差の絶対値", value="0.2", extraction="26.1と25.9の差"),
        Rule(
            ("0 dBmの差",),
            "総説の2値の差で、論文版との対応が未確認。CDC後の両偏波合算SNR",
            "800 km SNR差",
            _times,
        ),
    ),
}


def _check_teachers(plan: PaperPlan) -> None:
    """The dataset ID encodes configuration only. Compare every recorded array."""
    cfg = plan.dataset
    tracked = summary.DATASETS / plan.dataset_id / "manifest.json"
    actual = default_dataset_root() / plan.dataset_id / "manifest.json"
    files = {f"{power_dir(p)}/{split}.h5": (p, split) for p, split in cfg.files()}
    rule = paper.STUDIES[plan.study].step_rule
    reference = _read(tracked)
    for manifest in (reference, _read(actual)):
        _check(
            manifest["dataset_id"] == plan.dataset_id
            and manifest["config"] == cfg.content()
            and manifest["channel_hash"] == plan.channel.config_hash()
            and manifest["files"].keys() == files.keys(),
            "teacher manifest identity/files",
        )
        _check(rule is None or record_holds(plan, rule, manifest.get("step_check")), "step check")
        for key, (power, split) in files.items():
            record = manifest["files"][key]
            arrays = record["arrays"]
            # x and y exist only where the plan stores the field of every span.
            stored = cfg.splits[split].store_spans
            names = {a for a in data.ARRAYS if stored or a not in ("x", "y")}
            _check(
                record["split"] == split
                and record["power_dbm"] == power
                and arrays.keys() == names
                and all(re.fullmatch("[0-9a-f]{64}", a["sha256"]) for a in arrays.values())
                and arrays == reference["files"][key]["arrays"],
                f"teacher manifest arrays {key}",
            )
            data.checked_frame_seeds(
                record["frames"],
                cfg.seed_root(split),
                split,
                power,
                cfg.splits[split].frames,
                seed_power_dbm=cfg.seed_power(power, split),
            )


def _check_score(validation: Record, plan: PaperPlan) -> None:
    # Replay train.validate in training-power order, including its zero-error floor.
    powers = list(map(str, plan.training.powers_dbm))
    metric = summary.SELECTION_METRICS.get(plan.model.model, "nmse")
    _check(validation.keys() == {metric, "score"}, "validation powers")
    ratios = validation[metric]
    _check(ratios.keys() == set(powers), "validation powers")
    _check(
        all(type(r) in (int, float) and 0 <= r < math.inf for r in ratios.values()),
        "validation NMSE",
    )
    score = sum(math.log10(max(ratios[p], sys.float_info.min)) for p in powers) / len(powers)
    _check(validation["score"] == score, "validation score")


class Planned(NamedTuple):
    """The limits of one stage, as the trainer takes them from the plan."""

    stage: str
    budget: int
    deadline_s: float  # since the start of the first stage


def _stages(s: Record, plan: PaperPlan) -> list[Planned]:
    """``train._Trainer.fit``: the whole budget, or for Seq2Seq two stages that share it."""
    cfg = plan.training
    if plan.model.model not in train.SEQ_MODELS:
        return [Planned("main", cfg.max_updates, cfg.time_limit_s)]
    first = cfg.first_stage_budget()
    return [
        Planned("main", first, cfg.time_limit_s * first / cfg.max_updates),
        Planned("transfer", cfg.transfer_updates(s["stages"][0]["updates"]), cfg.time_limit_s),
    ]


def _replay(s: Record, directory: Path, plan: PaperPlan, planned: list[Planned]) -> None:
    """Follow one trainer through its log: candidates, every stage and the best validation."""
    best, stages, cfg = s["best"], s["stages"], plan.training
    for candidate in s["candidates"]:
        ran, reason = candidate["updates"], candidate["stop_reason"]
        # A diverged candidate has no validation. Otherwise it uses its whole budget.
        whole = ran == cfg.candidate_updates and reason == "max_updates"
        diverged = 0 <= ran <= cfg.candidate_updates and reason == "diverged"
        _check(
            candidate["budget"] == cfg.candidate_updates
            and (whole if "validation" in candidate else diverged),
            "candidate budget",
        )
        if "validation" in candidate:
            _check_score(candidate["validation"], plan)
    _check(s["reload_check"]["matched"] is True, "reload_check")
    _check_score(s["reload_check"]["validation"], plan)
    # A stage summary has only the last validation, which need not be the best.
    log = [json.loads(line) for line in (directory / "train_log.jsonl").read_text().splitlines()]
    n, end, step = len(s["candidates"]), 0, cfg.validation_interval
    for candidate, event in zip(s["candidates"], log[:n], strict=True):
        _check(candidate.items() <= event.items(), "candidate log")
    main = rest = log[n:]
    for event in main:
        _check_score(event["validation"], plan)
    # From before the first stage until after the last. A stage's own time starts a little later.
    elapsed = s["main_wall_time_s"] if "main_wall_time_s" in s else s["wall_time_s"]
    spent, lowest = 0.0, math.inf
    _check(
        [stage["stage"] for stage in stages] == [p.stage for p in planned]
        # Only a used-up time limit skips the second stage.
        or [stage["stage"] for stage in stages] == ["main"]
        and elapsed >= planned[-1].deadline_s,
        "training stages",
    )
    for i, (stage, (name, budget, deadline)) in enumerate(zip(stages, planned, strict=False)):
        start, end = end, end + stage["updates"]
        updates = [*range((start // step + 1) * step, end, step), end]
        events, rest = rest[: len(updates)], rest[len(updates) :]
        _check(
            [e["main_updates"] for e in events] == updates
            and all(
                e["updates"] == e["main_updates"] - start
                and all(e[key] == stage[key] for key in ("stage", "config", "learning_rate"))
                for e in events
            )
            and stage.items() <= events[-1].items(),
            "main log",
        )
        _check(stage["budget"] == budget and 0 < stage["updates"] <= budget, f"{name} budget")
        # Validations without a new best of all stages. The count starts again in each stage.
        stale = [0]
        for score in (e["validation"]["score"] for e in events):
            stale.append(0 if score < lowest else stale[-1] + 1)
            lowest = min(lowest, score)
        full, reason = stage["updates"] == budget, "nothing in the plan"
        if stale[-1] >= cfg.patience and (full or end % step == 0):
            reason = "early_stopping"
        elif full:
            reason = "max_updates"
        spent += stage["wall_time_s"]
        if stage["stop_reason"] == "time_limit":
            timed = elapsed - sum(later["wall_time_s"] for later in stages[i + 1 :]) >= deadline
        else:
            timed = spent < deadline and stage["stop_reason"] == reason
        _check(timed and max(stale[:-1]) < cfg.patience, f"{name} stop_reason")
    _check(not rest, "main log")
    _check(0 < best["updates"] <= s["updates"] == end, "updates")
    winner = min(main, key=lambda e: e["validation"]["score"])
    _check(
        winner["main_updates"] == best["updates"]
        and all(winner[k] == best[k] for k in ("stage", "learning_rate", "validation")),
        "best validation",
    )


def _spans(s: Record, path: Path, plan: PaperPlan) -> list[str]:
    """Study 4 selects and trains span 1, then every later span from the weights before it."""
    shared = {"n_spans", "launch_symbols"}
    config = {k: v for k, v in plan.model.config.items() if k not in shared}
    config["physics"] = span_parameters(plan.channel, plan.training.scale)
    spec, cfg = replace(plan.model, model="pino_sp", config=config), plan.training
    first, *later = parts = s["spans"]
    _check([p["span"] for p in parts] == list(range(1, plan.channel.fiber.n_spans + 1)), "spans")
    summary.check_selection(dict(first, model=asdict(spec)), spec, cfg, plan.channel)
    rate = first["selected"]["learning_rate"] * cfg.transfer_lr_ratio
    # transfer_training.LinkTrainer.fit gives every later span the same share of the first.
    share = cfg.transfer_updates(first["updates"]), cfg.time_limit_s * cfg.transfer_fraction
    for part in parts:
        planned = _stages(first, plan) if part is first else [Planned("transfer", *share)]
        _replay(part, path / f"span{part['span']}", plan, planned)
        before, after = part["best"]["validation"], part["reload_check"]["validation"]
        _check(train.validation_matches(before, after), "reload_check")
    for part in later:
        (stage,) = part["stages"]
        _check(
            part["candidates"] == []
            and stage["config"] == part["best"]["config"] == first["selected"]["config"]
            and math.isclose(stage["learning_rate"], rate),
            "span transfer",
        )
    # The assembled link repeats the validation of its spans.
    best, reloaded = s["best"]["validation"], s["reload_check"]["validation"]
    scores = [p["best"]["validation"]["score"] for p in parts]
    linked = {f"nmse_span{p['span']}": p["best"]["validation"]["nmse"] for p in parts}
    _check(
        s["reload_check"]["matched"] is True
        and train.validation_matches(best, reloaded)
        and train.validation_matches({"score": sum(scores) / len(scores), **linked}, best)
        and s["best"]["updates"] == s["updates"] == sum(p["updates"] for p in parts)
        and canonical_json(s["best"]["config"])
        in [canonical_json(c) for c in plan.resolved()["candidates"]],
        "assembled link",
    )
    return [p["stages"][-1]["stop_reason"] for p in parts]


def _training(path: Path, plan: PaperPlan) -> Record:
    cfg = plan.resolved()
    _check(canonical_json(_read(path / "config.json")) == canonical_json(cfg), "config.json")
    s = _read(path / "train_summary.json")
    for key in ("study", "track", "dataset_id", "model", "training", "training_spans"):
        _check(canonical_json(s[key]) == canonical_json(cfg[key]), f"train_summary {key}")
    _check(s["run"] == path.name and s["exception"] is None, "run/exception")
    _check(
        s["git_dirty_src"] is False and bool(re.fullmatch("[0-9a-f]{40}", s["git_commit"])),
        "training git",
    )
    expected = paper.STUDIES[plan.study].status
    _check(s.get("evaluation_status") == expected, "evaluation_status")
    best = s["best"]
    _check(
        best["sps"] == s["sps"] == plan.channel.signal.sps_sim
        and best["scale"] == s["scale"] == plan.training.scale,
        "sps/scale",
    )
    if plan.model.model == "pino_link":
        stops = _spans(s, path, plan)
        stop, unconverged = stops[-1], any(stop != "early_stopping" for stop in stops)
    else:
        _replay(s, path, plan, _stages(s, plan))
        summary.check_selection(s, plan.model, plan.training, plan.channel)
        # Stage 2 of Seq2Seq always runs a fixed share of stage 1, so stage 1 decides.
        stops = [stage["stop_reason"] for stage in s["stages"]]
        stop, unconverged = stops[0], stops[0] != "early_stopping" or stops[-1] == "time_limit"
    _check(
        s["stop_reason"] == ("time_limit" if "time_limit" in stops else stop)
        and s["possibly_unconverged"] is unconverged,
        "stop_reason",
    )
    return s


def _energies(row: Record) -> tuple[float, float]:
    error, signal = row["sum_sq_error"], row["sum_sq_signal"]
    _check(0 <= error < math.inf and 0 < signal < math.inf, "error/signal")
    return error, signal


DIVERGED = "モデルが発散"


def _lost(row: Record) -> str:
    """Why the model has no number here. Empty unless it diverged."""
    if row.get("status") != "diverged":
        return ""
    if "first_diverged_span" not in row:  # a mean over powers names no span
        return f"{DIVERGED}（{row['skipped']}）"
    _check(bool(row["reason"]) and row["first_diverged_span"] > 0, "divergence")
    return f"{DIVERGED}（第{row['first_diverged_span']}段、{row['reason']}）"


class Value(NamedTuple):
    measured: float | None
    note: str = ""
    used: str = ""  # "12/19" for a mean over a part of the test powers


type Values = dict[str, Value]  # by test point


def _value(row: Record, key: str, note: str = "") -> Value:
    """A recorded number with its note, or no number and the recorded reason."""
    value = row[key]
    if value is None:
        note = _lost(row) or row.get("skipped") or row.get("snr_skipped", "")
        _check(bool(note), f"{key} without a reason")
    else:
        _check(type(value) in (int, float) and math.isfinite(value), key)
    return Value(value, note)


def _nmse(rows: list[Record], spans: Sequence[int]) -> None:
    _check([r["span"] for r in rows] == list(spans), "NMSE spans")
    for row in rows:
        if _lost(row):
            _check(row["nmse"] is None and 0 < row["sum_sq_signal"] < math.inf, "NMSE")
            continue
        error, signal = _energies(row)
        _check(math.isfinite(row["nmse"]) and row["nmse"] == error / signal, "NMSE")


def _energy(field: np.ndarray) -> float:
    return float(np.sum(np.abs(field.astype(np.complex128)) ** 2))


def _check_reference(r: Record, plan: PaperPlan) -> None:
    """Receive the stored fields of the precise SSFM again. That names the power and the distance
    of a record after CDC, even where every power launches the same symbols. A sweep stores the
    field of one power only, so there the records of its other powers remain unbound."""
    written, guard, power = WRITTEN[plan.study], evaluate.GUARD_SYMBOLS, r["power_dbm"]
    for span in written.cdc or (r["n_spans"],):
        last = span == r["n_spans"]
        arrays = ("x_rx" if last else "x", "tx_symbols", "tx_bits")
        split = data.load_span_split(plan.dataset_id, power, "test", arrays=arrays)
        channel = plan.channel.with_overrides({"fiber": {"n_spans": span}})
        link = ForwardLink.build(channel, power, split.n_symbols, "cpu")
        symbols = [
            evaluate.recovered_symbols(field.astype(np.complex128), sent, link, "cdc")
            for field, sent in zip(
                split.x_rx if last else split.x[:, span], split.tx_symbols, strict=True
            )
        ]
        where = f"reference after CDC at {power:g} dBm {link.channel.link_length / 1000:g} km"
        if written.cdc:
            stored = evaluate.polarization_snr(split.tx_symbols, np.stack(symbols), None, guard)
            for part in written.parts(r):
                (point,) = (p for p in part["transmission"]["cdc"] if p["span"] == span)
                for name, pol in point["polarizations"].items():
                    for key in ("sum_sq_signal", "sum_sq_error"):
                        found, expected = pol["reference"][key], stored[name]["reference"][key]
                        _check(math.isclose(found, expected, rel_tol=RECEIVED), where)
        else:  # no energies, but the SNR of every frame
            (point,) = (p for p in written.parts(r) if p["power_dbm"] == power)
            frames = point["receivers"]["cdc"]["reference"]["per_frame"]["snr_db"]
            again = evaluate.symbol_metrics(symbols, split, guard)["per_frame"]["snr_db"]
            limit = 10 * math.log10(1 + RECEIVED)
            _check(
                all(math.isclose(a, b, abs_tol=limit) for a, b in zip(frames, again, strict=True)),
                where,
            )


def _check_errors(r: Record, plan: PaperPlan) -> None:
    """Everything that the evaluator of this study always writes, none of it missing."""
    written = WRITTEN[plan.study]
    parts = written.parts(r)
    for part in parts:
        for key, spans in written.fields.items():
            _check(bool(part.get(key)), f"missing series {key}")
            _nmse(part[key], spans or range(1, r["n_spans"] + 1))
        for key in written.ratios:
            _check(key in part, f"missing ratio {key}")
            _value(part, key)
        points = part.get("transmission", {}).get("cdc", []) if written.cdc else []
        _check([p["span"] for p in points] == list(written.cdc), "missing SNR after CDC")
        for point in points:
            _check_point(point, plan)
        if written.receivers:
            _check(list(part.get("receivers", [])) == list(written.receivers), "missing receivers")
            _receivers(part, plan)
    if written.cdc or written.receivers:
        _check_reference(r, plan)
    if not written.fields or not plan.dataset.splits["test"].store_spans:
        return
    # Bind the reference energies to the hash-verified test fields. Otherwise a replaced
    # row could change the power without changing its ratio.
    arrays = sorted({"x" if key == QUIET_CHAIN else "y" for key in written.fields})
    split = data.load_span_split(plan.dataset_id, r["power_dbm"], "test", arrays=arrays)
    stored = [_energy(split.y[:, k]) for k in range(r["n_spans"] if "y" in arrays else 0)]
    # Each noiseless EDFA exactly restores the span loss. Before any EDFA the
    # reference energy is therefore the stored launch energy divided by its gain.
    quiet = _energy(split.x[:, 0]) / plan.channel.span_gain if "x" in arrays else 0.0
    for key in written.fields:
        for row in (row for part in parts for row in part[key]):
            expected = quiet if key == QUIET_CHAIN else stored[row["span"] - 1]
            _check(
                math.isclose(row["sum_sq_signal"], expected, rel_tol=REPEATED),
                f"study {plan.study} reference energy of {key} span {row['span']}",
            )


def _same(found: float | None, expected: float | None) -> bool:
    """Equal in dB up to the rounding of another library version, or both undefined."""
    if found is None or expected is None:
        return found is expected
    return math.isclose(found, expected, abs_tol=1e-9)


def _snr(error: float, signal: float) -> float | None:
    return 10 * math.log10(signal / error) if error else None


def _check_snr(row: Record) -> None:
    _check(_same(row["snr_db"], _snr(*_energies(row))), "SNR")


def _delta(pol: Record) -> float | None:
    ref, model = pol["reference"], pol["model"]
    _check_snr(ref)
    _check_snr(model)
    _check(ref["sum_sq_signal"] == model["sum_sq_signal"], "CDC signal")
    delta = summary._difference(model["snr_db"], ref["snr_db"])
    _check(pol["delta_snr_db"] == delta, "delta_snr_db")
    return delta


def _check_point(
    point: Record, plan: PaperPlan, *, names: str = "XY", guard: int | None = None
) -> None:
    """The SNR behind a receiver at one distance, from the energies of each polarization."""
    lost, pols = _lost(point), point["polarizations"]
    _check(
        point["distance_km"] == point["span"] * plan.channel.fiber.span_length_km
        and point["guard_symbols"] == (evaluate.GUARD_SYMBOLS if guard is None else guard)
        and pols.keys() == set(names),
        "SNR distance/guard",
    )
    for pol in pols.values():
        if lost:
            _check_snr(pol["reference"])
            _check(set(pol["model"].values()) == {None}, "SNR of a diverged model")
        else:
            _delta(pol)
    if plan.study == 9:  # recorded for each polarization only
        return
    # Otherwise also pooled over the polarizations before the logarithm.
    for system in ("reference",) if lost else ("reference", "model"):
        rows = [pol[system] for pol in pols.values()]
        pooled = _snr(*(sum(r[k] for r in rows) for k in ("sum_sq_error", "sum_sq_signal")))
        _check(_same(point[f"{system}_snr_db"], pooled), "pooled SNR")
    if point["abs_delta_snr_db"] is not None:
        delta = abs(point["model_snr_db"] - point["reference_snr_db"])
        _check(point["abs_delta_snr_db"] == delta, "abs_delta_snr_db")


def _records(path: Path, plan: PaperPlan, s: Record) -> list[Record]:
    """The evaluator's record of every stored test power: this run, these frames, best.pt."""
    test, spans = plan.dataset.splits["test"], plan.channel.fiber.n_spans
    ase: bool | list[bool] = plan.channel.amplifier.ase
    if plan.study == 5:  # evaluated over twice the teachers' link, without and with ASE
        spans, ase = paper_metrics.OFDM_DBP_SPANS[-1], [False, True]
    records = []
    for dbm in test.powers_dbm:
        r = _read(path / power_dir(dbm) / "metrics.json")
        _check(
            r["method"] == path.name and r["track"] == "paper" and r["power_dbm"] == dbm,
            "method/track/power",
        )
        _check(
            r["dataset_id"] == plan.dataset_id
            and r["split"] == "test"
            and (r["n_frames"], r["n_symbols_per_frame"], r["n_spans"])
            == (test.frames, test.symbols, spans),
            "test dataset/dimensions",
        )
        # The evaluator of study 13 is shared with the common conditions and names neither.
        named = plan.study == 13 or (r["study_id"], r["ase"]) == (plan.study, ase)
        _check(named, "study/ASE")
        prov = r["provenance"]
        _check(
            prov["git_commit"] == s["git_commit"]
            and prov["git_dirty_src"] is False
            and prov["checkpoint"] == "best.pt"
            and s["best"].items() <= prov.items(),
            "metrics provenance",
        )
        _check_errors(r, plan)
        records.append(r)
    return records


class Run(NamedTuple):
    info: Record
    plan: PaperPlan
    records: list[Record]  # these two are empty unless the run is complete and passed all checks
    values: Values


def _bilstm(run: Run) -> Values:
    values: Values = {}
    for point, power, r in zip(WDM, MW, run.records, strict=True):
        _check(
            r["figure_table"] == "図3(b)"
            and r["n_channels"] == 5
            and r["distance_km"] == 400
            and math.isclose(r["power_mw_per_channel"], power, rel_tol=1e-12)
            and math.isclose(10 ** (r["power_dbm"] / 10), power, rel_tol=1e-12),
            "図3(b) conditions",
        )
        values[point] = _value(r[QUIET_CHAIN][0], "nmse")
    return values


def _co_lstm(run: Run) -> Values:
    (r,) = run.records
    refs = r["reported_values"]
    _check(
        r["power_dbm"] == 0
        and refs["delta_snr_db"]
        == dict(
            source="R", figure_table="§5.1.2", metric="SNR差", relation="<", value=0.5, unit="dB"
        )
        and refs["chained_without_ase"]
        == dict(source="原報", figure_table="図4", metric="NMSE", ase=False, csv_row=None),
        "reported_values",
    )
    values: Values = {
        point: _value(row, "nmse") for point, row in zip(QUIET, r[QUIET_CHAIN], strict=True)
    }
    for km, cdc in zip(KM, r["transmission"]["cdc"], strict=True):
        _check(cdc["distance_km"] == km, "CDC distance")
        for pol in "XY":
            delta = cdc["polarizations"][pol]["delta_snr_db"]
            note = "誤差和ゼロでSNR差が未定義" if delta is None else ""
            values[f"{km} km {pol}"] = Value(delta, note)
    return values


def _kno(run: Run) -> Values:
    plan = run.plan
    test, spans = plan.dataset.splits["test"], plan.channel.fiber.n_spans
    values: Values = {}
    for point, power, r in zip(KNO, DBM, run.records, strict=True):
        _check(r["power_dbm"] == power and spans == 20, "KNO conditions")
        _check(
            r["transmission_frames"]
            == dict(
                dataset_id=plan.dataset_id,
                n_frames=test.frames,
                n_symbols_per_frame=test.symbols,
                q_dataset_status="no separate Q dataset",
            ),
            "transmission_frames",
        )
        values[point] = _value(r["chained"][-1], "nmse")
        count = r["complexity"]
        summary._complexity(count, "span", test.symbols, spans)
        for key, v in (("共有モデル", count["window"]["params"]), ("全20段", count["total"])):
            _check(
                0 < v < math.inf and values.setdefault(key, Value(v)) == Value(v), "KNO complexity"
            )
    return values


def _against_coarse(run: Run) -> Values:
    """Studies 12 and 11: the model and one coarse step alone, on the same frames and ASE."""
    (r,) = run.records
    return {
        f"{point['distance_km']:g} km{suffix}": _value(point, "abs_delta_snr_db")
        for suffix, system in (("", r), (COARSE, r["coarse_ssfm"]))
        for point in system["transmission"]["cdc"]
    }


def _deeponet(run: Run) -> Values:
    values: Values = {}
    for r in run.records:
        power = f"{r['power_dbm']:g} dBm"
        values[power] = _value(r["chained"][-1], "nmse")
        values[f"{power} 80 km"] = _value(r["chained"][0], "nmse")
        (point,) = r["transmission"]["cdc"]
        values[f"{power} DeepONet"] = _value(point, "model_snr_db")
        values[f"{power} SSFM"] = _value(point, "reference_snr_db")
        values[f"{power}の差"] = _value(point, "abs_delta_snr_db")
    return values


def _full_band(r: Record, plan: PaperPlan) -> Value:
    """The accumulated error of all carriers after the last span."""
    last, full = r["chained"][-1], r["full_band_nmse"]
    _check(
        full["distance_km"] == plan.channel.link_length / 1000
        and full["nmse"] == last["nmse"]
        and _lost(full) == _lost(last),
        "full_band_nmse",
    )
    return _value(full, "nmse")


def _seq2seq(run: Run) -> Values:
    return {"1200 km": _full_band(run.records[0], run.plan)}


def _test_file(plan: PaperPlan) -> Record:
    """The committed manifest's entry of the only test file."""
    (power,) = plan.dataset.splits["test"].powers_dbm
    manifest = _read(summary.DATASETS / plan.dataset_id / "manifest.json")
    return manifest["files"][f"{power_dir(power)}/test.h5"]


def _receivers(row: Record, plan: PaperPlan) -> None:
    """Q, its state and every difference again from the error counts, the BERs and the SNRs."""
    test, guard = plan.dataset.splits["test"], evaluate.GUARD_SYMBOLS
    labels = int(math.log2(plan.channel.signal.modulation_order))
    bits = data.polarizations(plan.channel) * (test.symbols - 2 * guard) * labels
    for name, r in row["receivers"].items():
        lost, error, status = _lost(r), r["error_db"], r["error_status"]
        systems = [r["reference"]] + ([] if lost else [r["model"]])
        for own in systems:
            frames, found = own["per_frame"], own["ber"]
            _check(
                frames["bits"] == [bits] * test.frames
                and found["bits"] == sum(frames["bits"])
                and own["guard_symbols"] == guard,
                f"bits/guard of {name}",
            )
            again = evaluate.ber_report(sum(frames["errors"]), found["bits"])
            _check(
                all(0 <= n <= bits for n in frames["errors"])
                and all(found[k] == again[k] for k in ("errors", "ber", "zero_errors"))
                and all(q["q_is_lower_bound"] == again["zero_errors"] for q in (own, found))
                and all(_same(q["q_db"], again["q_db"]) for q in (own, found)),
                f"Q of {name} from its error count",
            )
        if lost:
            _check(
                r["model"] is None
                and set(error.values()) == {None}
                and set(status.values()) == {"diverged"},
                "diverged receiver",
            )
            continue
        paired, noise = evaluate.paired_difference(r["model"], r["reference"]), r["noise_loaded"]
        bers = noise["ber_model"], noise["ber_reference"]
        _check(
            noise["target_ber"] == evaluate.PAPER_TARGET_BER and all(0 <= b <= 1 for b in bers),
            f"noise-loaded BER of {name}",
        )
        loaded = summary._difference(*map(evaluate.q_from_ber, bers))
        # The evaluator drops the difference afterwards unless both systems met the target.
        state = evaluate.loaded_q_status({**noise, "delta_q_db": loaded}, r["reference"]["ber"])
        _check(
            noise["status"] == state
            and _same(noise["delta_q_db"], loaded if state == "target_met" else None),
            f"noise-loaded Q of {name}",
        )
        direct, snr = paired["delta_q_status"], paired["delta_snr_db"]
        errors = [own["ber"]["errors"] for own in systems]
        if direct == "measured" and min(errors) < paper_metrics.MIN_BIT_ERRORS:
            direct = "too_few_errors"
        _check(
            error == dict(q=paired["delta_q_db"], q_noise_loaded=noise["delta_q_db"], snr=snr)
            and status["q"] == direct
            and status["q_noise_loaded"] == state,
            f"receiver differences of {name}",
        )


def _sweep(run: Run) -> list[Record]:
    """Points of one test file launched at every test power."""
    (r,), plan = run.records, run.plan
    points, stored = r["points"], _test_file(plan)
    trained = list(plan.training.powers_dbm)
    powers = [p["power_dbm"] for p in points]
    _check(
        powers == list(paper.STUDIES[plan.study].test_sweep(plan))
        and r["training_powers_dbm"] == trained
        and [p["role"] for p in points] == [paper_metrics.power_role(p, trained) for p in powers]
        and {p["distance_km"] for p in points} == {plan.channel.link_length / 1000}
        and r["test_symbols_sha256"] == stored["arrays"]["tx_symbols"]["sha256"]
        and r["test_frames"] == stored["frames"]
        and len({p["launch_sha256"] for p in points}) == len(points),
        "test sweep",
    )
    for name in WRITTEN[plan.study].receivers:
        references = {canonical_json(p["receivers"][name]["reference"]) for p in points}
        _check(len(references) == len(points), f"one reference {name} at several powers")
    if plan.study != 2:  # a map of the whole link has no spans
        _check(all(p["nmse"] == p["chained"][-1]["nmse"] for p in points), "final NMSE")
        # The first fibre only attenuates the energy of the launch, which has the same
        # seeds at every power. A point under another power would break the proportion.
        launch = [p["chained"][0]["sum_sq_signal"] / 10 ** (p["power_dbm"] / 10) for p in points]
        _check(all(math.isclose(e, launch[0], rel_tol=REPEATED) for e in launch), "launch energy")
    return points


def _coded(run: Run) -> Values:
    points = _sweep(run)
    means, values = run.records[0]["mean_error"], {}
    for receiver, condition in paper_metrics.CODED_RECEIVERS.items():
        for metric, label in Q_METRICS.items():
            mean = means[receiver][metric]["all"]
            _check(mean == paper_metrics._mean_error(points, receiver, metric), "mean Q error")
            share = f"{mean['n_used']}/{mean['n_points']}"
            used = f"{share}電力の平均"
            left_out = [row["status"] for row in mean["left_out"]]
            for status in dict.fromkeys(left_out):
                used += f"、{status} {left_out.count(status)}点を除外"
            value = _value(mean, "mean_abs_db", used)
            values[f"{condition} {label}"] = (
                Value(None, f"{value.note}、{used}")
                if value.measured is None
                else value._replace(used=share if left_out else "")
            )
    return values


def _fno(run: Run) -> Values:
    points = _sweep(run)
    largest, values = run.records[0]["largest"], {}
    measures = {"NMSE": ("nmse", lambda p: p["nmse"])} | {
        label: (f"abs_delta_snr_db_{name}", paper_metrics._abs_snr(name))
        for name, label in (("cdc", " CDC後"), ("dbp10", " 10段DBP後"))
    }
    for role, rows in paper_metrics._by_role(points).items():
        for label, (key, value) in measures.items():
            row = largest[role][key]
            _check(row == paper_metrics._largest(rows, value), "largest error")
            at = f"{row['power_dbm']:g} dBmで最大" if "power_dbm" in row else ""
            if role in ROLES:
                values[f"{ROLES[role]}の最大{label}"] = _value(row, "value", at)
    return values


def _cgan(run: Run) -> Values:
    (r,), values = run.records, {}
    km = f"{run.plan.channel.link_length / 1000:g} km"
    for p in _sweep(run):
        power = f"{p['power_dbm']:g} dBm".replace("-", "−")
        for label, key in (("電力", "power_nmse"), ("振幅", "amplitude_nmse")):
            noise = [p["ase_only"][k][key] for k in ("another_draw", "no_ase")]
            _check(all(0 < v < math.inf for v in noise), "NMSE of ASE alone")
            note = "精密SSFMどうしでも、ASEの引き直しで{:.3g}、ASEを除くと{:.3g}".format(*noise)
            values[f"{km} {power} {label}"] = _value(p, key, note)
    samples = paper_metrics.CGAN_LINKS[run.plan.model.name].count_samples
    _check(r["published_count"]["data_samples"] == samples, "data length of the count")
    values[f"{km} 式(10)"] = _value(r["published_count"], "gan")
    return values


def _pino(run: Run) -> Values:
    values: Values = {}
    for p in _sweep(run):
        for label, key in (("増幅後", "after_gain"), ("増幅前", "before_gain")):
            point = f"{p['power_dbm']:g} dBm {label}"
            if (symbols := p["symbol_mse_80_km"]) is None:
                _check(bool(_lost(p)), "symbol error without a reason")
                values[point] = Value(None, _lost(p))
                continue
            _check(0 <= symbols[key]["share_below"] <= 1, "share of symbols")
            values[point] = Value(100 * symbols[key]["share_below"])
    return values


def _transformer(run: Run) -> Values:
    """Study 8's Transformer or one baseline on the stored test teachers. It has no value alone."""
    (r,), plan, stored = run.records, run.plan, _test_file(run.plan)
    _full_band(r, plan)
    _check(
        r["reference_sha256"] == stored["arrays"]["y"]["sha256"]
        and r["test_symbols_sha256"] == stored["arrays"]["tx_symbols"]["sha256"]
        and r["test_frames"] == stored["frames"],
        "test frames",
    )
    return {}


def _improvement(ours: Run, baseline: Run) -> Values:
    """Study 8's Transformer against one baseline."""
    records = [*ours.records, *baseline.records]
    change = paper_metrics.transformer_improvement(*records)
    against = f"BiLSTM（{BASELINES[change['baseline']]}）比"
    ratio = change["nmse_improvement"]
    lost = [_lost(r["full_band_nmse"]) for r in records]
    values: Values = {
        against: Value(None, max(lost) or change["nmse_skipped"])
        if ratio is None
        else Value(100 * ratio)
    }
    for name, receiver in paper_metrics.CODED_RECEIVERS.items():
        for metric, label in Q_METRICS.items():
            row = change["q_error_reduction"][name][metric]
            states = "、".join(f"{k}: {v}" for k, v in row.get("skipped", {}).items())
            if "diverged" in row.get("skipped", {}).values():
                states = f"{DIVERGED}（{states}）"
            values[f"{receiver} {label} {against}"] = Value(row["value_db"], states)
    return values


def _seno_point(row: Record, plan: PaperPlan, power: float, km: float, spans: int) -> Record:
    """One noiseless condition of study 15, launched from the shared test seeds."""
    split = data.load_span_split(
        plan.dataset_id, plan.training.powers_dbm[0], "test", arrays=("x",)
    )
    stored = _energy(split.x[:, 0])
    loss_db = plan.channel.fiber.alpha_db_per_km * km + plan.training.powers_dbm[0] - power
    _nmse([row], [spans])
    _check(
        (row["power_dbm"], row["span_length_km"], row["distance_km"]) == (power, km, km * spans)
        and math.isclose(row["sum_sq_signal"], stored * 10 ** (-loss_db / 10), rel_tol=REPEATED)
        and row["nmse_db"] == (10 * math.log10(row["nmse"]) if row["nmse"] else None),
        f"study 15 point {power:g} dBm {km * spans:g} km",
    )
    return row


# Launch power, fibre length and number of spans of study 15's two baselines.
SENO_BASES = {"seno_p10": (10, 80, 5), "seno_d120": (5, 120, 1)}


def _seno(run: Run) -> Values:
    """Study 15: the fixed weights over power and distance, or one baseline without a value."""
    (r,), plan, name = run.records, run.plan, run.plan.model.name
    role = "baseline" if name in SENO_BASES else "generalization"
    _check((r["plan"], r["role"]) == (name, role), "study 15 role")
    if name in SENO_BASES:
        _seno_point(r["point"], plan, *SENO_BASES[name])
        return {}
    by_power, by_length = r["power"]["points"], r["distance"]["points"]
    for power, row in zip(range(11), by_power, strict=True):
        _seno_point(row, plan, power, 80, 5)
    for km, row in zip(range(20, 121, 20), by_length, strict=True):
        _seno_point(row, plan, 5, km, 1)

    def worst(rows: list[Record]) -> Value:
        if lost := [row for row in rows if row["nmse_db"] is None]:
            return Value(None, max(map(_lost, lost)) or "NMSEがゼロの点を含む")
        row = max(rows, key=lambda row: row["nmse_db"])
        at = row["power_dbm"], row["distance_km"]
        return Value(row["nmse_db"], "{:g} dBm・{:g} kmで最大".format(*at))

    _check(
        r["distance"]["worst_beyond_80_km_nmse_db"] == worst(by_length[4:]).measured, "worst NMSE"
    )
    return {
        **{f"{row['distance_km']:g} km": worst([row]) for row in by_length[:3]},
        "100・120 kmの最大": worst(by_length[4:]),
        "0〜10 dBmの最大": worst(by_power),
    }


def _penalty(general: Run, base: Run) -> Values:
    """Eq. (S1): the fixed weights against the baseline that was trained at its condition."""
    (r,), (own,) = general.records, base.records
    power, km, spans = SENO_BASES[base.plan.model.name]
    fixed = r["power"]["points"][10] if spans == 5 else r["distance"]["points"][5]
    trained, same = own["point"], ("launch_sha256", "reference_steps_per_span")
    _check(
        r["test_symbols_sha256"] == own["test_symbols_sha256"]
        and r["test_frames"] == own["test_frames"]
        and all(fixed[key] == trained[key] for key in same)
        and math.isclose(fixed["sum_sq_signal"], trained["sum_sq_signal"], rel_tol=REPEATED),
        "test frames of both SENO runs",
    )
    point = f"{power} dBm" if spans == 5 else f"{km} km"
    for row in (fixed, trained):
        if row["nmse_db"] is None:
            return {point: Value(None, _lost(row) or "NMSEがゼロ")}
    return {point: Value(fixed["nmse_db"] - trained["nmse_db"])}


def _ofdm_point(p: Record, plan: PaperPlan, split: SpanSplit) -> Values:
    """One signal of study 5, bound to the launch that the test seeds give at its settings."""
    n, ase, rows = p["subcarriers"], p["ase"], p["chained"]
    channel = plan.channel.with_overrides(paper_metrics.ofdm_test(n, ase=ase))
    test = ForwardLink.build(channel, split.meta["power_dbm"], split.n_symbols, "cpu")
    payload = paper_metrics.ofdm_payload(channel.ofdm, split.n_symbols, split.tx_symbols.shape[-1])
    sent = replace(split, tx_symbols=split.tx_symbols[..., :payload])
    launch = paper_metrics._launch(sent, test, plan.study)
    # The first fibre only attenuates the launch. Without ASE every later one does the same.
    energy = _energy(launch) / channel.span_gain
    attenuated = rows[:1] if ase else rows
    _check(
        all(math.isclose(r["sum_sq_signal"], energy, rel_tol=REPEATED) for r in attenuated),
        f"study 5 reference energy at {n} subcarriers",
    )
    _check(
        p["distance_km"] == channel.link_length / 1000
        and p["payload"]["ofdm_symbols"] * p["payload"]["data_subcarriers"] == payload
        and all(row["evm_percent"] == paper_metrics._evm(row) for row in rows)
        and all(p[key] == rows[-1][key] for key in ("nmse", "evm_percent")),
        f"study 5 point at {n} subcarriers",
    )
    values = {f"{n}副搬送波 {ASE[ase]}": _value(p, "evm_percent")}
    if not ase:
        _check(p["dbp"] == [], "DBP without ASE")
        return values
    data_energy = _energy(sent.tx_symbols)
    # The files hold no field of this link. The ASE that DBP leaves grows with the distance.
    noise = [row["polarizations"]["X"]["reference"]["sum_sq_error"] for row in p["dbp"]]
    _check(noise == sorted(noise), "order of the distances after DBP")
    found, signed = [], []
    for row, span in zip(p["dbp"], paper_metrics.OFDM_DBP_SPANS, strict=True):
        _check(row["span"] == span, "DBP spans")
        _check_point(row, plan, names="X", guard=0)
        found.append(_value(row, "abs_delta_snr_db"))
        x, delta = row["polarizations"]["X"], row["delta_snr_db"]
        _check(
            delta == x["delta_snr_db"]
            and math.isclose(x["reference"]["sum_sq_signal"], data_energy, rel_tol=REPEATED),
            "SNR after DBP",
        )
        signed.append(
            f"{row['distance_km']:g} km " + ("値なし" if delta is None else f"{delta:+.2f}")
        )
    note = f"モデル − 精密SSFM [dB]は{'、'.join(signed)}".replace("-", "−")
    lost = [value.note for value in found if value.measured is None]
    for label, end in (("最小", min), ("最大", max)):
        value = None if lost else end(v.measured for v in found if v.measured is not None)
        values[f"{n}副搬送波 4距離の{label}"] = Value(value, "、".join([*lost[:1], note]))
    return values


def _ofdm(run: Run) -> Values:
    (r,), plan, stored = run.records, run.plan, _test_file(run.plan)
    points = {(p["subcarriers"], p["ase"]): p for p in r["points"]}
    conditions = [(n, ase) for n in paper_metrics.OFDM_SUBCARRIERS for ase in ASE]
    _check(
        [(p["subcarriers"], p["ase"]) for p in r["points"]] == conditions
        and r["test_symbols_sha256"] == stored["arrays"]["tx_symbols"]["sha256"]
        and r["test_frames"] == stored["frames"]
        and [e["evm_percent"] for e in r["evm"]] == [points[2048, a]["evm_percent"] for a in ASE],
        "study 5 test",
    )
    split = data.load_span_split(plan.dataset_id, r["power_dbm"], "test", arrays=("tx_symbols",))
    values: Values = {}
    for p in r["points"]:
        values |= _ofdm_point(p, plan, split)
    count, sps = r["published_count"], plan.channel.signal.sps_sim
    model = build_model(plan.model.model, r["provenance"]["config"], sps)
    _check(
        paper_metrics.OFDM_COUNT.items() <= count.items()
        and count["per_sample"] == model.matrix_products()
        and count["transformer"] == count["per_sample"] * count["samples"] * count["spans"],
        "published count",
    )
    return values | {"重み行列": _value(count, "transformer")}


def _check_sums(row: Record, stored: Record, lost: str) -> None:
    """Each ratio from its own sums, over the reference sums of the stored fields."""
    for key, reference in stored.items():
        sums = row["sums"][key]
        _check(
            math.isclose(sums["sum_sq_signal"], reference["sum_sq_signal"], rel_tol=REPEATED),
            f"study 1 reference sum of {key}",
        )
        if lost:
            _check(row[key] is sums["sum_sq_error"] is None, "errors of a diverged model")
        else:
            error, signal = _energies(sums)
            _check(row[key] == error / signal, f"study 1 ratio {key}")


def _imdd(run: Run) -> Values:
    """Study 1: one format over one fibre, at every launch power."""
    plan, signal = run.plan, run.plan.channel.signal
    levels, km, dispersion = paper_studies.IMDD_PLANS[plan.model.name]
    values: Values = {}
    for r in run.records:
        _check(
            (r["modulation"], r["distance_km"], r["dispersion_ps_per_nm_km"])
            == (FORMATS[levels], km, dispersion),
            "study 1 fibre",
        )
        split = data.load_span_split(plan.dataset_id, r["power_dbm"], "test", arrays=("x_rx",))
        fields = [*split.x_rx[:, 0].astype(np.complex128)]
        rate = signal.sps_sim * signal.symbol_rate_gbaud
        stored = paper_metrics._spectrum_errors(None, fields, rate)
        spectrum, detection, lost = r["spectrum"], r["direct_detection"], _lost(r)
        _check_sums(r, evaluate.waveform_sums(fields, fields), lost)
        _check_sums(spectrum, stored["sums"], lost)
        _check(spectrum["band_ghz"] == stored["band_ghz"], "band of the precise SSFM")
        point = f"{FIBRES[plan.model.name]} {r['power_dbm']:g} dBm"
        if lost:
            _check(detection["model"] is None, "detection of a diverged model")
            for label in ("複素場", "振幅", "スペクトル", "搬送波を除くスペクトル"):
                values[f"{point} {label}"] = Value(None, lost)
            continue
        symbols = len(fields) * split.n_symbols
        wrong = [detection[system]["symbol_errors"] for system in ("model", "reference")]
        _check(
            detection["symbols"] == symbols and all(0 <= n <= symbols for n in wrong),
            "symbol errors",
        )
        share, outside = spectrum["error_share_outside"], ""
        if share is not None:
            _check(0 <= share <= 1, "error outside the band")
            outside = f"場の誤差の{share:.0%}は、基準の電力の99 %を含む帯域の外"
        others = "振幅では{amplitude_nmse:.3g}、電力では{power_nmse:.3g}".format(**r)
        detected = "検波後の判定誤りはモデル{}個、精密SSFM {}個".format(*wrong)
        values |= {
            f"{point} 複素場": _value(r, "nmse", others),
            f"{point} 振幅": _value(r, "amplitude_nmse", f"{detected}（{symbols:,}シンボル）"),
            f"{point} スペクトル": _value(spectrum, "nmse", outside),
            f"{point} 搬送波を除くスペクトル": _value(spectrum, "nmse_without_carrier", outside),
        }
    return values


class Unfinished(Exception):
    """A run without a result yet: its status and the reason."""


def _queue(root: Path) -> tuple[dict[tuple[int, str], list[Record]], list[str]]:
    """The rows of all queue records by study and plan, and the files that cannot be read."""
    rows: dict[tuple[int, str], list[Record]] = {}
    damaged = []
    for path in sorted((root.parents[1] / "logs").glob("fwd78-paper-*.json")):
        try:
            jobs = [((job["study"], job["name"]), job) for job in json.loads(path.read_text())]
        except INVALID:
            damaged.append(path.name)
            continue
        for plan, job in jobs:
            rows.setdefault(plan, []).append(job)
    return rows, damaged


def _queued(jobs: list[Record], damaged: list[str], path: Path) -> Record | None:
    """The completed training behind a run, where the newest row of its plan decides. None for
    a run without any row, as the documented commands leave it.

    ``skipped_complete`` repeats the checks of an earlier job, so it only confirms one."""
    for job in jobs:
        _check(Path(job["run_dir"]).resolve() == path.resolve(), "queue run_dir")
    jobs = sorted(jobs, key=lambda job: datetime.fromisoformat(job["started"]))
    done = [j for j in jobs if (j["action"], j["status"]) == ("train", "complete")]
    if damaged and not done:
        raise Unfinished("未完了", f"読めないキュー記録 {'、'.join(damaged)}")
    if not jobs:
        if path.exists():
            return None
        raise Unfinished("未実施", "run・キュー記録なし")
    newest = jobs[-1]
    state = f"キュー {newest['action']}={newest['status']}"
    if newest["action"] == "train" and newest["status"] in ("complete", "skipped_complete"):
        if done:
            return done[-1]
        state += "、complete の記録なし"
    raise Unfinished("未完了", state if path.exists() else state + "、run未作成")


def _run(root: Path, plan: PaperPlan, jobs: list[Record], damaged: list[str]) -> Run:
    path = root / plan.model.name
    info = dict(
        status="未完了",
        run_id=path.name,
        dataset_id=plan.dataset_id,
        git_commit="",
        updates="",
        stop_reason="",
        possibly_unconverged="",
        run_reason="",
    )
    records: list[Record] = []
    values: Values = {}
    try:
        job = _queued(jobs, damaged, path)
        status = _read(path / "run_status.json")
        _check(status["run"] == path.name and status["track"] == "paper", "run_status identity")
        if status["status"] != "complete":
            raise Unfinished("未完了", f"run_status={status['status']}")
        s = _training(path, plan)
        _check(
            job is None
            or job["exit_code"] == 0
            and job["git_commit"] == s["git_commit"]
            and Path(job["dataset_dir"]).resolve()
            == (default_dataset_root() / plan.dataset_id).resolve(),
            "queue train",
        )
        if not (summary.DATASETS / plan.dataset_id / "manifest.json").is_file():
            missing = f"追跡する manifest.json なし（datasets/{plan.dataset_id}/）"
            raise Unfinished("未完了", missing)
        _check_teachers(plan)
        records = _records(path, plan, s)
        # Every check of this run comes before any comparison that needs it.
        values = STUDIES[plan.study].measure(Run(info, plan, records, {}))
    except Unfinished as exc:
        info["status"], info["run_reason"] = exc.args
    except FileNotFoundError as exc:
        info["run_reason"] = f"記録欠落 {Path(exc.filename).name}"
    except INVALID as exc:
        info.update(status="除外", run_reason=f"記録不整合 {exc}")
    else:
        info.update(
            status="完了",
            git_commit=s["git_commit"],
            updates=s["updates"],
            stop_reason=s["stop_reason"],
            possibly_unconverged=s["possibly_unconverged"],
            run_reason="" if job else "キュー記録なし",
        )
    return Run(info, plan, records, values)


class Study(NamedTuple):
    plans: tuple[str, ...]
    measure: Callable[[Run], Values]  # checks one run and gives all points that rest on it alone
    main: tuple[str, ...]  # series in the README
    caveat: str  # the most important one, for the README
    compare: Callable[[Run, Run], Values] | None = None  # points of the two runs that a rule names


# A new plan needs its study's entry here, a measure and one rule for each ledger row.
STUDIES = {
    1: Study(
        tuple(FIBRES),
        _imdd,
        tuple(f"{name} 振幅nMSE" for name in FORMATS.values()),
        "原報は未入手。nMSEの定義・電力・パルス形状が未確認。"
        "分散と損失だけの線形伝搬でも、24条件中19条件で上限を下回る。OOKの歪みは、電力ごとの"
        "線形フィルタでもほぼ再現できる（検証フレーム）。「収束未確認」は更新の上限で止まった計画に"
        "付く印で、誤差が最も大きいのは早期停止した direct_bilstm と direct_bilstm_pam4_d32",
    ),
    2: Study(
        ("cgan", "cgan_1000km"),
        _cgan,
        tuple(f"{km} km 正規化MSE（{label}）" for km in (200, 1000) for label in ("電力", "振幅")),
        "式(7)が電力か振幅かは未確定。モデルと基準のASEは別の実現値",
    ),
    3: Study(
        ("fdd_bilstm",),
        _bilstm,
        ("400 km 全帯域NMSE",),
        "ASEなし。波長間隔を近似、PMDを省略、損失と学習量を変更",
    ),
    4: Study(
        ("pino",),
        _pino,
        tuple(f"5×10⁻⁴未満の割合（{label}）" for label in ("増幅後", "増幅前")),
        "シンボル誤差の正規化とスパン損失の扱いが未確認。増幅前の基準は、線形伝搬だけでも−3・0 dBm"
        "で満たす（検証フレーム）",
    ),
    5: Study(
        ("ofdm_transformer",),
        _ofdm,
        tuple(f"1600 km EVM（{ase}）" for ase in ASE.values()),
        "EVMを測る帯域と観測点、SNR差の副搬送波数と受信処理が未記録。"
        "本実装の網は、約40 GHzより外のASEを伝えない（検証フレーム）。教師は原報と同じくASEなし",
    ),
    6: Study(
        ("fno",),
        _fno,
        ("1200 km 累積NMSE", "SNR差（CDC後）", "SNR差（10段DBP後）"),
        "抄録の0.002は正規化とASEの有無が未確認。総説はASEありを含む条件で正規化MSEが"
        "0.02を十分下回ると書く。受信処理も未確認。16QAMだけを評価。値は電力の区分ごとの最大",
    ),
    7: Study(
        ("deeponet",),
        _deeponet,
        ("800 km 累積NMSE", "800 km SNR差"),
        "MSEの定義が未確認。SNRは総説の値",
    ),
    8: Study(
        ("fdd_transformer", *BASELINES),
        _transformer,
        tuple(f"NMSE改善率（BiLSTM {label}）" for label in BASELINES.values()),
        "総説は定義・距離・比較相手の学習スパンを示さない。負の値は悪化。"
        "層の幅80は5波用の値で仮定し、Transformerの1スパンの誤差の主な理由"
        "（検証フレーム、幅160・FFN 640で確認）。"
        "BiLSTMの2件は学習の途中で検証値が急増し、その前の重みで評価",
        _improvement,
    ),
    9: Study(
        ("co_lstm",),
        _co_lstm,
        ("CDC後のSNR差",),
        "総説の複数変調の目安に対し、16QAMだけを評価",
    ),
    10: Study(
        ("seq2seq_fdd",),
        _seq2seq,
        ("1200 km 全帯域NMSE",),
        "ASEの扱い・余白・学習スパンが未確認",
    ),
    11: Study(
        ("learned_ssfm",),
        _against_coarse,
        ("SNR差（学習後）", "同（粗1段のみ）"),
        "伝送条件とSNRの定義が未確認。7波は対象外",
    ),
    12: Study(
        ("ssfm_fno",),
        _against_coarse,
        ("SNR誤差（FNO補正後）", "同（粗1段のみ）"),
        "変調・電力・SNRの定義が未確認。21波は対象外",
    ),
    13: Study(
        ("kno",),
        _kno,
        ("1600 km 累積NMSE",),
        "MSEの分母・観測点・ASEの扱いが未確認",
    ),
    14: Study(
        ("param_seq2seq",),
        _coded,
        tuple(f"平均{label}誤差" for label in Q_METRICS.values()),
        "Qの求め方と平均の取り方が未確認",
    ),
    15: Study(
        ("seno", "seno_p10", "seno_d120"),
        _seno,
        ("80 km超の最悪NMSE", "400 kmの最悪NMSE"),
        "変調・速度・ASEの扱いが未確認",
        _penalty,
    ),
}


def _measure(runs: Sequence[Run]) -> tuple[Record, Values]:
    """State and values of one comparison. Every run it needs has settled its own state."""
    infos = [run.info for run in runs]
    if len(runs) == 1:
        return infos[0], runs[0].values
    info = {k: " + ".join(dict.fromkeys(str(i[k]) for i in infos)) for k in infos[0]}
    if len({i["run_reason"] for i in infos}) > 1:
        reasons = [f"{i['run_id']}: {i['run_reason']}" for i in infos if i["run_reason"]]
        info["run_reason"] = "、".join(reasons)
    if failed := [i["status"] for i in infos if i["status"] != "完了"]:
        info["status"] = failed[0]
    else:
        compare = STUDIES[runs[0].plan.study].compare
        assert compare is not None
        try:
            return info, compare(*runs)
        except INVALID as exc:  # what the two runs must share
            info.update(status="除外", run_reason=f"記録不整合 {exc}")
    info.update(dict.fromkeys(("git_commit", "updates", "stop_reason", "possibly_unconverged"), ""))
    return info, {}


def _range(relation: str, measured: float, reported: float) -> str:
    if relation == "≈":
        return "許容幅不明"
    within = {
        "<": measured < reported,
        "≤": measured <= reported,
        ">": measured > reported,
        "=": measured == reported,
    }[relation]
    return "範囲内" if within else "範囲外"


def _rows(ref: Record, rule: Rule, info: Record, values: Values) -> list[Record]:
    """One ledger row, or a row without a number, at every test point of a rule."""
    rows = []
    for point in rule.points or ("",):
        done = point and info["status"] == "完了"
        measured, note, used = values[point] if done else Value(None)
        judgment, numeric, ratio = info["status"], "", None
        if measured is not None and ref["value"]:
            compared = abs(measured) if ref["metric"] == "SNR差" else measured
            numeric = _range(ref["relation"], compared, float(ref["value"]))
            judgment = "参考" if rule.caveat else numeric
            if rule.scale:
                ratio = rule.scale(measured, float(ref["value"]))
        elif info["status"] == "完了":
            judgment = "発散" if note.startswith(DIVERGED) else "比較不可"
        rows.append(
            dict(
                ref,
                point=point,
                measured=measured,
                numeric_range=numeric,
                judgment=judgment,
                reason="。".join(filter(None, (rule.caveat, note))),
                **info,
                series=rule.series,
                ratio=ratio,
                used=used,  # for the figure and the README. In the CSV ``reason`` says it
            )
        )
    return rows


def collect(root: Path) -> list[Record]:
    queue, damaged = _queue(root)
    runs = {
        name: _run(root, paper.load_plan(name), queue.get((number, name), []), damaged)
        for number, study in STUDIES.items()
        for name in study.plans
    }
    with (repo_root() / "docs/forward/reported_values.csv").open(encoding="utf-8") as stream:
        sources = list(csv.DictReader(stream))
    rules = RULES.copy()
    measured: dict[tuple[str, ...], tuple[Record, Values]] = {}
    rows = []
    for ref in sources:
        number, metric = int(ref["study_id"]), ref["metric"]
        key = (number, ref["source"], ref["figure_table"], ref["condition"], metric, ref["unit"])
        _check(key in rules, f"unknown or duplicate ledger row: {key}")
        if number == 9 and metric == "SNR差":
            _check(ref["relation"] == "<" and float(ref["value"]) == 0.5, "R §5.1.2")
        pairs = [(ref, rule) for rule in rules.pop(key)]
        if extra := EXTRA.get(key):
            pairs.append(({**ref, **extra[0]}, extra[1]))
        for source, rule in pairs:
            names = rule.plans or STUDIES[number].plans[:1]
            if names not in measured:
                measured[names] = _measure([runs[n] for n in names])
            rows += _rows(source, rule, *measured[names])
    _check(not rules, f"missing ledger rows: {list(rules)}")
    return rows


def _series(rows: list[Record]) -> list[tuple[str, dict[str, list[Record]]]]:
    """The rows of every study by the name of their comparison, in the order of the ledger IDs."""
    studies: dict[int, dict[str, list[Record]]] = {}
    for r in rows:
        studies.setdefault(int(r["study_id"]), {}).setdefault(r["series"], []).append(r)
    return [(next(iter(g.values()))[0]["study"], g) for _, g in sorted(studies.items())]


def _number(value: float) -> str:
    text = f"{value:,.0f}" if abs(value) >= 1000 else f"{value:#.3g}".rstrip(".")
    return text.replace("-", "−")


def _unit(group: list[Record]) -> str:
    return "" if group[0]["unit"] == "1" else f" {group[0]['unit']}"


def _reported(group: list[Record]) -> str:
    """The value as published, or the smallest and the largest of several."""
    values = sorted((r["value"] for r in group), key=float)
    ends = "〜".join(dict.fromkeys((values[0], values[-1]))).replace("-", "−")
    return f"{group[0]['relation'].replace('=', '')}{ends}{_unit(group)}"


def _measured(group: list[Record]) -> str:
    """The smallest and the largest number. Points without one are counted, not dropped."""
    found = [r["measured"] for r in group if r["measured"] is not None]
    lost = [r["judgment"] for r in group if r["measured"] is None]
    ends = "〜".join(dict.fromkeys(_number(v) for v in (min(found), max(found)))) if found else ""
    text = [f"{ends}{_unit(group)}"] if found else []
    return "、".join(text + [f"{n} {lost.count(n)}点" for n in dict.fromkeys(lost)])


def _used(group: list[Record]) -> str:
    """The powers behind each mean that leaves some of them out."""
    parts = [f"{r['point'].split()[0]} {r['used']}" for r in group if r["used"]]
    return f"平均した電力 {'・'.join(parts)}" if parts else ""


def _lines(rows: list[Record]) -> list[tuple[str, str, list[Record]]]:
    """Study, comparison and points of every line of the figure. A line without points says
    in words how many powers a mean covers, or why something has no place on the axis."""
    lines: list[tuple[str, str, list[Record]]] = []
    for name, series in _series(rows):
        title = f"{next(iter(series.values()))[0]['study_id']}  {name}"
        placed = [(s, group) for s, group in series.items() if any(r["ratio"] for r in group)]
        others = [r for s, group in series.items() if (s, group) not in placed for r in group]
        states = [r["status"] for r in others if r["status"] != "完了"]
        states += ["発散" for r in others if r["judgment"] == "発散"]
        state = "・".join(dict.fromkeys(states))
        if placed:
            state = state and f"他の比較は{state}"
        else:
            state = state or "比で示せる値なし（表とCSV）"
        notes = [(name, group) for g in placed for name, group in (g, (_used(g[1]), [])) if name]
        for comparison, group in notes + ([(state, [])] if state else []):
            lines.append((title, comparison, group))
            title = ""
    return lines


def _figure(rows: list[Record]) -> Figure:
    """Measured divided by reported value, for every comparison that has both, on one axis."""
    ink, muted, blue, rule = "#1d2a33", "#5d6b76", "#00617a", "#dfe4e7"
    lines = _lines(rows)
    ratios = [r["ratio"] for *_, group in lines for r in group if r["ratio"]]
    height = 1.75 + 0.31 * len(lines)
    fig = Figure(figsize=(11.6, height))
    # Names on the left and numbers on the right share the lines of the axis between them.
    ax = fig.add_axes((0.37, 0.65 / height, 0.36, 1 - 1.7 / height))
    ax.set(
        xscale="log",
        xlim=(min([0.1, *ratios]) / 2, max([10, *ratios]) * 2),
        ylim=(len(lines) - 0.4, -0.6),
        yticks=[],
    )
    ax.set_xlabel("測定値 ÷ 原報・総説の値（対数軸）。1より左なら原報以下", fontsize=10, color=ink)
    ax.minorticks_off()
    ax.tick_params(axis="x", colors=muted, labelsize=9)
    ax.spines[:].set_visible(False)
    ax.grid(axis="x", color=rule, lw=0.8)
    ax.set_axisbelow(True)
    ax.axvline(1, color=muted, lw=1.5, ls=(0, (4, 3)), zorder=2)
    beside = ax.get_yaxis_transform()
    text: Record = dict(transform=beside, va="center", fontsize=9.5, color=ink)
    left, right, measured, reported = -1.0, 1.72, 1.05, 1.43
    ax.text(measured, -1, "測定値", **text | dict(color=muted))
    ax.text(reported, -1, "原報・総説の値", **text | dict(color=muted))
    ax.text(1, -1, "原報・総説の値 ＝ 1", fontsize=9.5, color=muted, ha="center", va="center")
    for y, (title, comparison, group) in enumerate(lines):
        if title:
            ax.plot(
                *((left, right), (y - 0.5, y - 0.5)),
                **dict(transform=beside, color=rule, lw=0.8, clip_on=False),
            )
        ax.text(left, y, title, **text)
        ax.text(-0.03, y, comparison, ha="right", **text | ({} if group else dict(color=muted)))
        if group:
            x = [r["ratio"] for r in group if r["ratio"]]
            ax.plot(x, [y] * len(x), "-", color=blue, lw=2, alpha=0.3, zorder=3)
            ax.plot(x, [y] * len(x), "o", color=blue, ms=8, mec="white", mew=1.2, zorder=4)
            # The count of points without a number needs the room of a smaller type.
            whole = all(r["measured"] is not None for r in group)
            ax.text(measured, y, _measured(group), **text | dict(fontsize=9.5 if whole else 8))
            ax.text(reported, y, _reported(group), **text)
    title = "論文条件の部分再現　｜　条件差を含む参考比較"
    fig.text(0.01, 1 - 0.2 / height, title, fontsize=14, color=ink, va="top")
    return fig


def _readme(rows: list[Record]) -> str:
    lines = []
    for name, series in _series(rows):
        everything = [r for group in series.values() for r in group]
        number = int(everything[0]["study_id"])
        study = STUDIES[number]
        # Every plan and every comparison of two runs has a state of its own.
        states: dict[str, dict[str, None]] = {}
        for r in everything:
            state = r["status"] + (f"（{r['run_reason']}）" if r["run_reason"] else "")
            if "True" in str(r["possibly_unconverged"]):
                state += "。学習は収束未確認"
            states.setdefault(state, {})[r["run_id"]] = None
        state = "<br>".join(
            f"{'、'.join(plans)}: {s}" if len(states) > 1 else s for s, plans in states.items()
        )
        main = []
        for comparison in study.main:
            group = series[comparison]
            ratios = [r["ratio"] for r in group if r["ratio"] is not None]
            within = f"（比が1以下 {sum(v <= 1 for v in ratios)}/{len(group)}点）" if ratios else ""
            measured = _measured(group) if any(r["status"] == "完了" for r in group) else "―"
            used = f"。{_used(group)}" if _used(group) else ""
            main.append(f"{comparison} {measured} ／ {_reported(group)}{within}{used}")
        cells = (
            f"{number} {name}",
            "、".join(f"`{plan}`" for plan in study.plans),
            state,
            "<br>".join(main) or "―",
            study.caveat,
        )
        lines.append(f"| {' | '.join(cells)} |")
    table = "\n".join(lines)
    return f"""# 論文条件での順方向伝搬（部分再現）

> 研究6・12・13の値は、[層の不具合](../README.md#spectral-fix)を修正したコードで計算し直した。
> 研究12・13の初めの掲載値は、[修正前後の値](../fourier_fix.md)に残した。

| 研究 | run ID | 状態 | 主な測定値 ／ 原報・総説の値 | 主な制約 |
| --- | --- | --- | --- | --- |
{table}

![測定値と原報・総説の値の比](comparison.svg)

点は1つの test 条件での測定値を、対応する原報・総説の値または上限で割った比。
破線（1）より左なら誤差は原報の値以下。dB の NMSE と相対劣化は電力比に直した。
割合・計算量・改善率は図に載せず、[CSV](summary.csv) に残した。
SNR 差・SNR 誤差・Q 誤差は、どの研究もモデルと精密 SSFM の差の絶対値で比べる。
偏波ごとに1つの差を持つ研究9だけは、表と CSV の値に符号（モデル − 精密 SSFM）を残す。
研究14の Q 誤差の平均は、誤りが少ない電力や目標 BER に届かない電力を除く。一部の電力
だけの平均には、使えた電力数／試験した電力数を図と表に添え、除いた理由を CSV に残した。
NMSE は全フレーム・両偏波（単一偏波の研究は X だけ）の誤差エネルギーの和を、
精密 SSFM の電界エネルギーの和で割った値。

## 比較の限界

伝送・教師・構成・学習・評価がすべて原報と一致した研究はない。仮定と変更は
[再現計画](../../../docs/forward/paper.md)に記した。測定値のある比較はすべて参考で、
範囲内でも原報の再現とは言わない。学習 seed は0だけなので、ばらつきは不明。
研究ごとに条件が違うため、この図や表で方式の順位を付けない。
次の研究の詳しい結果と、原報に届かなかった点の診断または原報との違いは、再現計画の各節にある。

- [研究12と7の結果と診断](../../../docs/forward/paper.md#研究12と7の結果と診断)
- [研究6と13の結果と診断](../../../docs/forward/paper.md#研究6と13の結果と診断)
- [研究4の結果と診断](../../../docs/forward/paper.md#研究4の結果と診断)
- [研究8の結果と診断](../../../docs/forward/paper.md#研究8の結果と診断)
- [研究5の結果と診断](../../../docs/forward/paper.md#研究5の結果と診断)
- [研究1の結果と診断](../../../docs/forward/paper.md#研究1の結果と診断)
- [研究15の結果と診断](../../../docs/forward/paper.md#研究15の結果と診断)
- [研究11と10の結果](../../../docs/forward/paper.md#研究11と10の結果)
- [研究14の結果](../../../docs/forward/paper.md#研究14の結果)
- [研究2の結果](../../../docs/forward/paper.md#研究2の結果)

## CSV と再生成

[原報値](../../../docs/forward/reported_values.csv)の全行を保持し、
対応点ごとに point と measured を追記。numeric_range は数値だけの照合で、
「<」は厳密な未満、「=」は記載値との一致、「≈」は許容幅不明として判定を保留する。
条件差や未確認事項があれば judgment は「参考」、発散したモデルは数値なしの「発散」、
対応する測定がなければ「比較不可」。理由は reason にある。ratio は図の値。
run もキュー記録もなければ未実施、生成中・実行中・失敗・記録欠落は未完了、不整合は除外。
キュー記録があれば最新の行で決め、キューを通さない直接実行は run_status.json が complete
なら同じ検査で採否を決めて run_reason に「キュー記録なし」と残す。読めないキュー記録が
あるときは、他に学習完了の行がない研究だけを未完了とし、ファイル名を示す。
run_reason に理由を残し、run の全検査を通るまで測定値を空欄にする。
run_id と dataset_id は計画上の識別子、git_commit は採用した実行の版。

リポジトリ直下で実行する。日本語フォント（Noto Sans CJK JP 等）が必要。
集計は全候補・全検証時点の指標から選択スコアを再計算し、
[追跡した manifest](../../../datasets/) と実行側の全分割・全電力の配列ハッシュを照合する。
基準エネルギーは、test の HDF5 に電界がある研究では保存した電界から、送信電力を掃引する
研究では電力比から、研究5では test の seed で作り直した送信場から確認する。
CDC 後の SNR は、保存した精密 SSFM の電界を CDC に通し直し、基準側の値と照合する。
電力を掃引する研究2・4・6・14が電界を残すのは1電力だけなので、残りの電力どうしの
受信記録の取り違えは検出できない（同じ記録の重複だけを除く）。研究2の波形誤差も同様。
Q とその差は記録された誤り数と BER から計算し直すが、誤り数そのものは数え直さない。
学習の各段の予算は計画から計算し、停止理由は検証の履歴と経過時間から確かめる。
重みの読込や推論は行わない。
別ディレクトリに出し、キューの進行や版の違いを確認する。掲載後に加わった run やキューの
行は、その研究の行だけを変える。

```bash
main=/home/kamimura/projects/optical-comm-lab
out=$(mktemp -d)
export CUDA_VISIBLE_DEVICES="" PYTHONPATH="$PWD/src"
export NLC_OUTPUTS_ROOT="$main/outputs" NLC_DATASET_ROOT="$main/datasets"
"$main/.venv-nlc/bin/python" -m optical_comm.forward.paper_summary --out "$out"
diff -ru reports/forward/paper "$out"
```

完了した教師の manifest を追跡していない研究は、理由を付けて未完了とする。
`$main/datasets/<dataset_id>/manifest.json` を `datasets/<dataset_id>/` へ写してから集計する。
"""


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("reports/forward/paper"))
    parser.add_argument("--png", action="store_true", help="also save a PNG preview")
    args = parser.parse_args(argv)
    root = runner.outputs_root() / "paper"
    out = args.out.resolve()
    _check(not out.is_relative_to(root.resolve()), "cannot write into the paper runs")
    rows = collect(root)
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out) as temp:
        stage = Path(temp)
        (stage / "README.md").write_text(_readme(rows), encoding="utf-8")
        with (stage / "summary.csv").open("w", encoding="utf-8", newline="") as stream:
            fields = [key for key in rows[0] if key != "used"]
            writer = csv.DictWriter(stream, fields, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        with rc_context(
            {
                "font.family": summary._font(),
                "svg.fonttype": "none",
                "svg.hashsalt": "forward-paper",
            }
        ):
            fig = _figure(rows)
            svg = stage / "comparison.svg"
            fig.savefig(svg, metadata={"Date": None})
            # Matplotlib emits trailing spaces in multi-line SVG paths.
            svg.write_text(
                re.sub(r"[ \t]+\n", "\n", svg.read_text(encoding="utf-8")), encoding="utf-8"
            )
            if args.png:
                fig.savefig(stage / "comparison.png", dpi=140)
        for path in stage.iterdir():
            path.replace(out / path.name)


if __name__ == "__main__":
    main()
