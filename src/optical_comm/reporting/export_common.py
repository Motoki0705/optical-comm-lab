"""Export the completed common comparison from saved records. No model or dataset payloads."""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
from pathlib import Path
from typing import Any

import yaml

from optical_comm.data.generation import DatasetConfig, dataset_id_for, load_dataset_config
from optical_comm.data.storage import repo_root
from optical_comm.dsp.chain import residual_dispersion_length
from optical_comm.evaluation.metrics import ber_report
from optical_comm.reporting import figures, focus, tables
from optical_comm.reporting.records import RunRecord, expected_specs, lookup, read_record
from optical_comm.simulation.amplifier.edfa import ase_psd_per_polarization
from optical_comm.simulation.config import MANAKOV_FACTOR, ChannelConfig, load_channel_config
from optical_comm.simulation.fiber.ssfm import FiberSpan, effective_length, nonlinear_phase_steps
from optical_comm.simulation.receiver.coherent import frontend_cutoff_hz

type Row = dict[str, Any]

ROOT = repo_root()
SRC = "src/optical_comm"
COMMON = focus.COMMON
DATASET = "sc_dp16qam_32gbd_20x80km"
CHANNEL_FILE = f"configs/channel/{DATASET}.yaml"
DATASET_FILE = f"configs/dataset/{DATASET}.yaml"
EVAL_FILE = "configs/evaluation/default.yaml"
TRAIN_FILE = "configs/training/default.yaml"
EXPERIMENTS = [f"configs/experiment/{COMMON}/{name}.yaml" for name in ("baselines", "learned")]
POWERS = focus.SCATTER_POWERS

# Labels and short descriptions of the common configurations.
METHODS = {
    "dsp_only": ("共通DSPのみ", "DSP", "受信DSPの出力をそのまま使う。全方式の比較基準。"),
    "linear": ("線形等化", "FIR", "2×2複素FIRをtrainで最小二乗推定し、正則化をvalで選ぶ。"),
    "dbp_ideal": ("多段DBP", "DBP", "細かく分割したスパンを逆伝搬する。多段の比較基準。"),
    "dbp_1step_filtered": (
        "単段DBP（フィルタあり）",
        "DBP",
        "各スパンで強度を低域通過させ、帯域と非線形係数をvalで選ぶ。",
    ),
    "dbp_1step_unfiltered": (
        "単段DBP（フィルタなし）",
        "DBP",
        "各スパンで強度を直接使い、非線形係数をvalで選ぶ。",
    ),
    "mlp": ("全結合NN", "MLP", "両偏波の入力窓を平坦化し、全結合層で中央の歪みを推定する。"),
    "triplet_nn": ("三重積NN", "MLP", "近傍の三重積を特徴量にして偏波ごとに歪みを推定する。"),
    "cnn": ("畳み込みNN", "CNN", "一次元畳み込みとLeakyReLUの出力を平坦化し全結合層に渡す。"),
    "bilstm": ("双方向LSTM", "RNN", "順方向と逆方向の全時刻の隠れ状態をまとめて読み出す。"),
    "cnn_bilstm": ("CNN＋双方向LSTM", "RNN", "畳み込み後の系列を双方向LSTMと全結合層で処理する。"),
    "transformer": (
        "標準Transformer",
        "Transformer",
        "全位置の自己注意で中央のブロックを一括補償する。",
    ),
    "masked_transformer": (
        "物理マスクTransformer",
        "Transformer",
        "非線形相互作用に基づくマスクで注意先を制限する。",
    ),
    "nleformer": (
        "NLEformer",
        "Transformer",
        "複数の注意ヘッドが鍵と値を共有し、ゲート付きFFNを使う。",
    ),
    "performer": ("Performer", "Transformer", "FAVOR+の直交ランダム特徴で自己注意を近似する。"),
    "preformer": ("Preformer", "Transformer", "長さの異なる区間の相関を重ねて使う。予測なし。"),
    "ltne_sc_derived": (
        "LTNE派生版（単一搬送波）",
        "Transformer",
        "単一搬送波の片偏波を局所窓で処理し、中央のシンボルを推定する。",
    ),
}
PAPERS = {
    1: "Zhang et al. (2019)",
    2: "Freire et al. (Caveats, 2022)",
    3: "Freire et al. (OFC 2022)",
    4: "Gautam et al. (2023)",
    5: "Behinaein Hamgini et al. (2023/2024)",
    6: "Fang et al. (LTNE)",
    7: "Shi et al. (NLEformer)",
    8: "Choromanski et al. (2021)",
    9: "Du et al. (2022)",
}


COST_FIELDS = (
    "params",
    "lookahead_positions",
    "rmps_theoretical_per_pol_symbol",
    "rmps_executed_per_pol_symbol",
)
MODEL_FIELDS = (
    "model_config",
    "label_ja",
    "kind",
    "family",
    "context_left",
    "context_out",
    "context_right",
    *COST_FIELDS,
)
RESULT_FIELDS = (
    "dataset_id",
    "git_commit",
    "git_dirty",
    "test_q_db",
    "test_q_db_raw",
    "val_q_db",
    "val_q_db_raw",
    "reference_run",
    "gain_x_abs",
    "gain_y_abs",
    "gain_x_phase_deg",
    "gain_y_phase_deg",
    "gain_q_change_db",
    "stop_reason",
    "epochs_completed",
    "best_epoch",
    "best_val_mse_ratio",
    "selected_lr",
    "reload_ok",
    "run_wall_time_s",
    "bench_device_name",
    "bench_precision",
    "bench_batch_positions",
)


def _model(record: RunRecord, row: Row, channel: ChannelConfig) -> Row:
    method = record.base_name
    label, family, description = METHODS[method]
    options = (
        record.model_config or lookup(record.config, "linear_fit.config") or record.method_options
    )
    if record.method == "dbp":
        options = {**options, "sps": options.get("sps") or channel.signal.sps_store}
    origin = "、".join(f"[{i}] {PAPERS[i]}" for i in record.papers)
    if not record.learned_method:
        origin = "共通比較の基準方式" + (f"（関連論文 {origin}）" if origin else "")
    if record.references:
        origin += " / " + "、".join(record.references)
    return {
        "method": method,
        "model_config": record.model_config_name,
        "label_ja": label,
        "kind": "learned" if record.learned_method else "baseline",
        "family": family,
        "track": "derived" if method == "ltne_sc_derived" else "common",
        "origin": origin,
        "architecture_ja": description,
        "hyperparameters": options,
        **{
            f"context_{key}": lookup(record.complexity, f"context.{key}")
            for key in ("left", "out", "right")
        },
        **{key: row.get(key) for key in COST_FIELDS},
        "counting_notes": lookup(record.complexity, "notes"),
        "declared_exception": focus.KNOWN_EXCEPTIONS[method][0]
        if method in focus.KNOWN_EXCEPTIONS
        else None,
        "source": f"outputs/{record.key}/config.yaml",
    }


def run_data(records: list[RunRecord], channel: ChannelConfig) -> dict[str, list[Row]]:
    """Keep the reporting package's Q, ΔQ, gain, claim, bound and RMPS conventions."""
    refs = tables.References(records)
    runs: list[Row] = []
    curves: list[Row] = []
    models: dict[str, Row] = {}
    for record in records:
        ref = refs.get(record)
        if not record.complete or ref is None or record.test_raw is None or record.val_raw is None:
            raise ValueError(f"{record.key}: missing complete run, raw metrics or DSP reference")
        row = tables.run_row(record, ref)
        model = _model(record, row, channel)
        method = record.base_name
        previous = models.setdefault(method, model)
        if any(previous[k] != v for k, v in model.items() if k != "source"):
            raise ValueError(f"{record.key}: inconsistent model across powers")
        identity = {"run": record.name, "method": method, "power_dbm": record.power_dbm}
        summary = record.train_summary or {}
        best = summary.get("best_epoch")
        epochs = summary.get("epochs_completed")
        runs.append(
            {
                **identity,
                **{k: model[k] for k in MODEL_FIELDS},
                **{k: row.get(k) for k in RESULT_FIELDS},
                **{k: v for k, v in row.items() if k.startswith(("delta_q", "val_delta_q"))},
                "ber": row["test_ber"],
                "bit_errors": row["test_bit_errors"],
                "n_bits": row["test_bits"],
                "q_is_lower_bound": row["test_q_is_lower_bound"],
                "q_is_lower_bound_raw": row["test_q_is_lower_bound_raw"],
                "val_q_is_lower_bound": tables.q_value(record, "val")[1],
                "val_q_is_lower_bound_raw": tables.q_value(record, "val_raw")[1],
                "snr_db": row["test_snr_db"],
                "evm": row["test_evm_rms_percent"],
                "gmi": row["test_gmi"],
                "ngmi": row["test_ngmi"],
                "mse_ratio": row["test_mse_ratio"],
                "dbp_xi": lookup(record.config, "dbp_config.xi"),
                "dbp_bandwidth_ghz": lookup(record.config, "dbp_config.intensity_bandwidth_ghz"),
                "selected_ridge": lookup(record.config, "linear_fit.selected_ridge"),
                "optimizer_steps": summary.get("optimizer_steps"),
                "wall_time_s": row.get("train_wall_time_s"),
                "learned": row.get("mse_below_zero_comp"),
                "budget_capped": summary["stop_reason"] in ("max_epochs", "time_limit")
                if summary
                else None,
                "best_at_end": best >= epochs - 1
                if best is not None and epochs is not None
                else None,
                "inference_time_s": row.get("bench_latency_median_s"),
                "peak_memory_bytes": row.get("bench_peak_memory_bytes"),
                "run_dir": f"outputs/{record.key}",
            }
        )
        if record.learned_method:
            log = record.train_log()
            if best is None or len(log) != epochs or not 1 <= best <= len(log):
                raise ValueError(f"{record.key}: invalid main training history")
            for i, entry in enumerate(log, 1):
                if entry["epoch"] != i:
                    raise ValueError(f"{record.key}: unexpected epoch at row {i}")
                curves.append(
                    {
                        **identity,
                        "epoch": i,
                        "lr": entry["lr"],
                        "train_mse_ratio": entry["train_mse_ratio"],
                        "val_mse_ratio": entry["val_mse_ratio"],
                        "train_positions": entry["train_positions"],
                        "is_best": i == best,
                        "improved": entry["is_best"],
                        "epoch_time_s": entry.get("epoch_time_s"),
                        "wall_time_s": entry.get("elapsed_s"),
                    }
                )
    return {"runs": runs, "curves": curves, "models": list(models.values())}


def _param(
    group: str,
    key: str,
    label: str,
    symbol: str,
    value: Any,
    unit: str,
    source: str,
    formula: str | None = None,
) -> Row:
    return {
        "group": group,
        "key": key,
        "label_ja": label,
        "symbol": symbol,
        "value": value,
        "unit": unit,
        "source": source,
        "derived": formula is not None,
        "formula": formula,
    }


def _config_rows(
    group: str, path: str, config: Row, fields: dict[str, tuple[str, str, str]], section: str = ""
) -> list[Row]:
    return [
        _param(group, section + k, label, symbol, lookup(config, k), unit, f"{path}:{section}{k}")
        for k, (label, symbol, unit) in fields.items()
    ]


def _power_w(dbm: float) -> float:
    return 1e-3 * 10 ** (dbm / 10)


def _cutoff_ghz(c: ChannelConfig) -> float:
    s = c.signal
    return (
        frontend_cutoff_hz(c.symbol_rate, s.sps_store, s.n_channels, s.channel_spacing_ghz * 1e9)
        / 1e9
    )


def link_data(c: ChannelConfig, d: DatasetConfig, evaluation: Row) -> list[Row]:
    cfg = c.to_dict()
    signal = cfg["signal"]
    # Keep the parameter tables aligned by row.
    # fmt: off
    rows = [
        _param("送信", "channel_name", "伝送路名", "", c.name, "", f"{CHANNEL_FILE}:name"),
        _param("送信", "description", "伝送路の概要", "", c.description, "",
               f"{CHANNEL_FILE}:description"),
    ]
    rows += _config_rows("送信", CHANNEL_FILE, signal, {
        "modulation_order": ("正方QAMの変調多値数", "M", ""),
        "symbol_rate_gbaud": ("シンボルレート", "Rs", "GBd"),
        "rolloff": ("RRCロールオフ率", "ρ", ""),
        "rrc_span_symbols": ("RRC長（nullは周波数領域の巡回処理）", "", "symbol"),
        "wavelength_nm": ("中心波長", "λ", "nm"),
        "precompensation_fraction": ("送信側の分散補償率", "f", ""),
        "n_channels": ("チャネル数", "Nch", ""),
        "channel_spacing_ghz": ("チャネル間隔（単一波では未使用）", "Δf", "GHz"),
    }, "signal.")
    rows += _config_rows("ファイバ", CHANNEL_FILE, cfg["fiber"], {
        "n_spans": ("スパン数", "N", ""),
        "span_length_km": ("スパン長", "L", "km"),
        "alpha_db_per_km": ("電力損失", "αdB", "dB/km"),
        "dispersion_ps_per_nm_km": ("波長分散係数", "D", "ps/(nm·km)"),
        "beta3_ps3_per_km": ("3次分散係数", "β₃", "ps³/km"),
        "gamma_per_w_km": ("非線形係数", "γ", "1/(W·km)"),
    }, "fiber.")
    rows += _config_rows("増幅", CHANNEL_FILE, cfg["amplifier"], {
        "noise_figure_db": ("EDFA雑音指数", "NF", "dB"),
        "ase": ("各EDFAでASEを付加", "", ""),
    }, "amplifier.")
    rows += _config_rows("受信", CHANNEL_FILE, signal, {
        "sps_store": ("受信波形の標本数", "s_store", "sample/symbol"),
    }, "signal.")
    rows += _config_rows("数値計算", CHANNEL_FILE, signal, {
        "sps_sim": ("伝搬計算の標本数", "s_sim", "sample/symbol"),
    }, "signal.")
    rows += _config_rows("数値計算", CHANNEL_FILE, cfg["ssfm"], {
        "max_nonlinear_phase_deg": ("1刻みの平均非線形位相上限", "Δφmax", "°"),
        "max_step_km": ("刻み長上限", "hmax", "km"),
        "precision": ("伝搬の複素数精度", "", ""),
    }, "ssfm.")
    rows.append(_param("データ分割", "dataset_name", "データセット名", "", d.name, "",
                       f"{DATASET_FILE}:name"))
    rows += _config_rows("データ分割", DATASET_FILE, d.content(), {
        "channel": ("伝送路設定名", "", ""),
        "launch_powers_dbm": ("入射電力（両偏波合計）", "P₀", "dBm"),
        "frames.train": ("学習フレーム数", "", "frame"),
        "frames.val": ("検証フレーム数", "", "frame"),
        "frames.test": ("テストフレーム数", "", "frame"),
        "symbols_per_frame": ("フレーム長", "Nsym", "symbol/偏波"),
        "guard_symbols": ("片端の除外幅", "g", "symbol"),
        "root_seed": ("生成用の親シード", "", ""),
        "store_rx_predsp": ("分散補償前の受信波形を保存する分割", "", ""),
    })
    rows += _config_rows("評価", EVAL_FILE, evaluation, {
        "confidence": ("Clopper–Pearson信頼水準", "C", ""),
        "predict_batch_positions": ("予測バッチ長", "", "位置"),
        "benchmark_device": ("推論計測のデバイス", "", ""),
        "benchmark_precision": ("推論計測の精度", "", ""),
        "benchmark_batch_positions": ("推論計測のバッチ長", "", "位置"),
        "benchmark_warmup": ("推論計測前の予行", "", "回"),
        "benchmark_iters": ("推論計測回数", "", "回"),
    })

    # fmt: on
    sim = f"{SRC}/simulation"
    ssfm = f"{sim}/fiber/ssfm.py"
    src = f"{sim}/config.py"
    span = FiberSpan.from_channel(c)
    s = c.signal
    psd = ase_psd_per_polarization(c.amplifier.noise_figure_db, c.span_gain, c.carrier_frequency)
    # fmt: off
    rows += [
        _param("送信", "polarizations", "偏波数", "Npol", 2, "", f"{sim}/pipeline.py:84"),
        _param("送信", "mapping", "ビット割当", "", "Gray", "",
               f"{sim}/transmitter/modulation.py:33"),
        _param("送信", "bits_per_symbol", "偏波シンボル当たりのビット数", "b", s.bits_per_symbol,
               "bit", f"{src}:85", "log₂ M"),
        _param("送信", "symbol_period_ps", "シンボル周期", "Ts", 1e12 / c.symbol_rate, "ps",
               f"{CHANNEL_FILE}:signal.symbol_rate_gbaud", "1/Rs"),
        _param("送信", "carrier_thz", "光搬送周波数", "ν", c.carrier_frequency / 1e12, "THz",
               f"{src}:158", "c/λ"),
        _param("ファイバ", "link_length_km", "全長", "Ltot", c.link_length / 1e3, "km",
               f"{src}:190", "N L"),
        _param("ファイバ", "alpha_per_km", "電力減衰係数", "α", c.alpha * 1e3, "1/km",
               f"{src}:163", "αdB ln(10)/10"),
        _param("ファイバ", "effective_length_km", "1スパンの実効長", "Leff",
               effective_length(span.length, span.alpha) / 1e3, "km", f"{ssfm}:59",
               "(1−exp(−αL))/α"),
        _param("ファイバ", "beta2_ps2_per_km", "群速度分散", "β₂", c.beta2 * 1e27, "ps²/km",
               f"{src}:168", "−D λ²/(2πc)"),
        _param("ファイバ", "dispersion_length_km", "分散長（基準幅はシンボル周期）", "LD",
               1 / c.symbol_rate**2 / abs(c.beta2) / 1e3, "km", f"{src}:168", "Ts²/|β₂|"),
        _param("ファイバ", "dispersion_ps_per_nm", "総累積分散", "Dtot",
               c.link_dispersion_ps_per_nm,
               "ps/nm", f"{src}:200", "D N L"),
        _param("ファイバ", "manakov_factor", "Manakov係数", "κ", MANAKOV_FACTOR, "", f"{src}:25"),
        _param("増幅", "gain_db", "各EDFAの電力利得", "GdB", 10 * math.log10(c.span_gain),
               "dB", f"{src}:195", "αdB L"),
        _param("増幅", "ase_psd", "EDFA 1台・1偏波当たりのASE電力密度", "Sase", psd, "W/Hz",
               f"{sim}/amplifier/edfa.py:24", "(10^((NF+GdB)/10)−1) h ν/2"),
        _param("受信", "detection", "検波方式", "", "理想コヒーレント（局発雑音・周波数偏差なし）",
               "", f"{sim}/pipeline.py:307"),
        _param("受信", "cutoff_ghz", "受信帯域の片側上限", "fc", _cutoff_ghz(c), "GHz",
               f"{sim}/receiver/coherent.py:16", "Rs s_store/2"),
        _param("受信", "cd_memory_symbols", "分散による時間広がり", "Mcd", c.cd_memory_symbols(),
               "symbol", f"{src}:225", "|β₂| Ltot 2π(1+ρ) Rs²"),
        _param("数値計算", "scheme", "伝搬法と境界条件", "", "対称Manakov SSFM・周期境界",
               "", f"{sim}/pipeline.py:199"),
        _param("数値計算", "sample_rate_ghz", "伝搬時の標本化周波数", "fs",
               s.sps_sim * s.symbol_rate_gbaud,
               "GHz", f"{sim}/pipeline.py:168", "Rs s_sim"),
    ]
    # fmt: on
    limit = c.ssfm.max_step_km
    for p in POWERS:
        power = _power_w(p)
        steps = nonlinear_phase_steps(
            span,
            power,
            math.radians(c.ssfm.max_nonlinear_phase_deg),
            None if limit is None else limit * 1e3,
        )
        # fmt: off
        rows += [
            _param("ファイバ", f"nonlinear_length_{p:g}_km", f"非線形長（{p:g} dBm）", "LNL",
                   1 / (span.gamma_manakov * power) / 1e3, "km", f"{ssfm}:55",
                   "1/(κ γ P₀), P₀ [W]"),
            _param("数値計算", f"steps_{p:g}_per_span", f"1スパンの刻み数（{p:g} dBm）", "K",
                   len(steps), "step", f"{ssfm}:77",
                   "κ γ P₀ exp(−αz) Leff(h) ≤ Δφmax [rad], h ≤ min(hmax, L−z) の最大hで反復"),
        ]
        # fmt: on
    positions = d.symbols_per_frame - 2 * d.guard_symbols
    rows.append(
        _param(
            "評価",
            "positions_per_frame",
            "1フレームの評価位置数",
            "Neval",
            positions,
            "位置",
            f"{SRC}/data/generation.py:177",
            "Nsym−2g",
        )
    )
    bits = {split: positions * d.frames[split] * 2 * s.bits_per_symbol for split in ("val", "test")}
    for split, count in bits.items():
        rows.append(
            _param(
                "評価",
                f"{split}_bits",
                f"{split}の評価ビット数",
                f"n_{split}",
                count,
                "bit",
                f"{DATASET_FILE}:frames.{split}",
                f"Neval × frames.{split} × Npol × b",
            )
        )
    bound = ber_report(0, bits["test"], evaluation["confidence"])
    rows.append(
        _param(
            "評価",
            "zero_error_q_db",
            "testで誤り0のときのQ下限",
            "Qmin",
            bound["q_db"],
            "dB",
            f"{SRC}/evaluation/metrics/ber.py:38",
            "p=1−(1−C)^(1/n_test), Q=20 log₁₀(√2 erfcinv(2p))",
        )
    )
    return rows


def link_profile(c: ChannelConfig) -> list[Row]:
    """Nominal signal only. Keep both sides of every EDFA at exactly the same distance."""
    f = c.fiber
    span = FiberSpan.from_channel(c)
    length = f.span_length_km
    leff = effective_length(span.length, span.alpha)
    rows = []
    launch = {f"power_{p:g}_dbm": p for p in POWERS}
    for index in range(f.n_spans):
        for local in [*range(0 if index == 0 else 1, math.ceil(length)), length]:
            distance = index * length + local
            integral = index * leff + effective_length(local * 1e3, span.alpha)
            point = "pre_edfa" if local == length else "fiber" if local else "launch"
            row: Row = {
                "distance_km": distance,
                "span": index + 1,
                "point": point,
                "dispersion_ps_per_nm": f.dispersion_ps_per_nm_km * distance,
            }
            for p in POWERS:
                row[f"power_{p:g}_dbm"] = p - f.alpha_db_per_km * local
                row[f"nonlinear_phase_{p:g}_rad"] = span.gamma_manakov * _power_w(p) * integral
            rows.append(row)
            if point == "pre_edfa":
                rows.append({**row, "point": "post_edfa", **launch})
    return rows


def dsp_chain(c: ChannelConfig) -> list[Row]:
    s = c.signal
    chain = f"{SRC}/dsp/chain.py"
    stages = [
        (
            "frontend",
            "理想コヒーレント受信・帯域制限",
            f"片側{_cutoff_ghz(c):g} GHz、{s.sps_sim}→{s.sps_store} sps、complex64で保存",
            f"{SRC}/simulation/pipeline.py:269-274",
        ),
        (
            "cdc",
            "波長分散補償",
            f"残留{residual_dispersion_length(c) / 1e3:g} kmを周波数領域で補償。DBPは逆伝搬",
            f"{chain}:137-147",
        ),
        (
            "rrc",
            "RRC整合フィルタ",
            f"ロールオフ率{s.rolloff:g}、周波数領域の巡回処理",
            f"{chain}:95-96",
        ),
        ("decimation", "間引き", "オフセット0、1 spsへ", f"{chain}:96-98"),
        (
            "sync",
            "偏波ごとの遅延同期",
            "送信シンボルとの巡回相互相関の絶対値が最大の遅延を補償",
            f"{chain}:104-105",
        ),
        ("phase", "定数位相推定", "フレーム・偏波ごとに4乗法で推定", f"{chain}:106"),
        (
            "quadrant",
            "位相の象限決定",
            "送信シンボルとの相関でπ/2の不定性を解消",
            f"{chain}:107-108",
        ),
        (
            "refinement",
            "位相の微調整",
            f"{s.modulation_order}QAMの判定帰還で残差を補償",
            f"{chain}:109-110",
        ),
        (
            "normalization",
            "振幅正規化",
            "判定補助M2M4で推定した信号電力の平方根で割る",
            f"{chain}:111-112",
        ),
    ]
    return [
        {"order": i, "key": k, "label_ja": label, "parameters": params, "source": source}
        for i, (k, label, params, source) in enumerate(stages, 1)
    ]


def protocol(training: Row, d: DatasetConfig, link: list[Row]) -> list[Row]:
    # fmt: off
    rows = _config_rows("学習", TRAIN_FILE, training, {
        "loss": ("損失（両偏波の複素MSE）", "", ""),
        "optimizer": ("最適化手法", "", ""),
        "betas": ("Adamの減衰率", "β", ""),
        "weight_decay": ("重み減衰", "", ""),
        "grad_clip": ("勾配ノルムの上限", "", ""),
        "batch_positions": ("1更新の復元位置数（末尾は端数可）", "", "位置"),
        "micro_batch_positions": ("勾配蓄積時の分割幅（例外はmodels参照）", "", "位置"),
        "lr_candidates": ("学習率候補", "η", ""),
        "lr_selection_epochs": ("候補ごとの試行長", "", "epoch"),
        "max_epochs": ("本学習の最大長", "", "epoch"),
        "patience": ("検証MSEが改善しないときの待機長", "", "epoch"),
        "min_delta": ("改善判定の最小差", "", ""),
        "max_wall_time_s": ("本学習の制限時間", "", "s"),
        "warmup_epochs": ("線形ウォームアップ", "", "epoch"),
        "min_lr_ratio": ("最終学習率と初期学習率の比", "", ""),
        "seed": ("学習用シード", "", ""),
        "precision": ("学習精度", "", ""),
        "reload_rtol": ("最良重み再読込時の検証MSE相対許容差", "", ""),
        "learned_tolerance": ("学習成立の余裕（最良検証MSE比 < 1−余裕）", "", ""),
    })
    guard = d.guard_symbols
    rows += [
        _param("学習", "min_context", "左右それぞれの最小文脈（例外はmodels参照）", "",
               focus.MIN_CONTEXT, "symbol", f"{SRC}/reporting/focus.py:MIN_CONTEXT"),
        _param("学習", "normalization", "入力の尺度", "", "train受信信号のみから推定", "",
               f"{SRC}/training/trainer.py:217"),
        _param("学習", "train_windows", "窓の抽出", "",
               "行ごとに開始位置をずらし、端の不完全ブロックを除外", "",
               f"{SRC}/data/windowing.py:237-245"),
        _param("学習", "lr_selection", "学習率の選択", "", "試行中の最小検証MSEで選択", "",
               f"{SRC}/training/lr_selection.py:77"),
        _param("学習", "schedule", "学習率の推移", "", "更新ごとに線形増加後、余弦減衰", "",
               f"{SRC}/training/schedulers.py:25-31"),
        _param("学習", "schedule_epochs", "予備選択と本学習に共通の減衰期間", "",
               training["lr_schedule_epochs"] or training["max_epochs"], "epoch",
               f"{TRAIN_FILE}:lr_schedule_epochs", "lr_schedule_epochs または max_epochs"),
        _param("学習", "best_weights", "最良重み", "",
               "検証MSE最小のbest.ptを再読込し、検証後にtestを評価", "",
               "docs/architecture/experiment-protocol.md:87-88"),
        _param("評価", "gain_correction", "判定前の利得補正", "",
               "偏波別にvalでa=Σyx*/Σ|x|²を推定し、valとtestをaで割る", "",
               f"{SRC}/experiments/runner.py:165-205"),
        _param("評価", "claim_threshold_db", "DSPのみとの差を主張する絶対値の下限", "|ΔQ|",
               tables.SIGNIFICANT_DELTA_Q_DB, "dB",
               f"{SRC}/reporting/tables.py:SIGNIFICANT_DELTA_Q_DB"),
        _param("評価", "eval_mask", "評価位置（0起点・右端を除く）", "",
               [guard, d.symbols_per_frame - guard],
               "位置", f"{SRC}/data/generation.py:177", "[g, Nsym−g)"),
    ]
    # fmt: on
    return rows + [
        r
        for r in link
        if r["key"]
        in (
            "confidence",
            "positions_per_frame",
            "bits_per_symbol",
            "val_bits",
            "test_bits",
            "zero_error_q_db",
        )
    ]


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    return None if isinstance(value, float) and not math.isfinite(value) else value


def _json(value: Any) -> str:
    return json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(",", ":"))


def write_pair(out: Path, name: str, rows: list[Row], meta: list[Row]) -> None:
    """Write one object per line for reviewable diffs. CSV nested cells hold JSON."""
    columns = list(rows[0])
    with (
        (out / f"{name}.csv").open("w", encoding="utf-8", newline="") as csv_file,
        (out / f"{name}.json").open("w", encoding="utf-8") as json_file,
    ):
        writer = csv.DictWriter(csv_file, columns, lineterminator="\n")
        writer.writeheader()
        json_file.write('{"rows":[\n')
        for i, raw in enumerate(rows):
            row = _clean(raw)
            writer.writerow(
                {k: _json(v) if isinstance(v, (dict, list, bool)) else v for k, v in row.items()}
            )
            json_file.write((",\n" if i else "") + _json(row))
        json_file.write('\n],"meta":' + _json(meta) + "}\n")


def _records(
    d: DatasetConfig, dataset_id: str, training: Row, evaluation: Row, params: Row
) -> list[RunRecord]:
    # load_records also scans unrelated tracks. Only open the two declared common run lists.
    specs = expected_specs(ROOT / path for path in EXPERIMENTS)
    if len(specs) != 88 or any(s.track != COMMON or s.dataset != d.name for s in specs):
        raise ValueError("expected the frozen 88 common runs")
    records = []
    for spec in specs:
        r = read_record(COMMON, spec.name, ROOT / "outputs" / COMMON / spec.name, spec, True)
        if not r.complete:
            raise ValueError(f"{r.key}: {r.status} {r.missing}")
        if (
            r.config["run"] != spec.to_dict()
            or r.config["dataset_config"] != d.content()
            or r.config["dataset_id"] != dataset_id
            or r.config["evaluation_config"] != evaluation
        ):
            raise ValueError(f"{r.key}: saved and current configuration differ")
        if r.learned_method:
            expected = {
                **training,
                **spec.training_overrides,
                "seed": spec.seed,
                "lr": lookup(r.lr_selection, "selected_lr"),
            }
            actual = r.config["training_config"]
            if any(actual.get(k) != v for k, v in expected.items() if k != "device"):
                raise ValueError(f"{r.key}: training protocol mismatch")
        gain = lookup(r.val, "gain_correction")
        for key in tables.SPLITS:
            split = key.removesuffix("_raw")
            metrics = getattr(r, key)
            if (
                not metrics
                or metrics["split"] != split
                or metrics["dataset_id"] != dataset_id
                or metrics["power_dbm"] != spec.power_dbm
                or metrics["ber"]["total"]["bits"] != params[f"{split}_bits"]
                or lookup(gain, "fitted_on") != "val"
                or metrics.get("gain_correction") != (gain if key == split else None)
            ):
                raise ValueError(f"{r.key}: inconsistent {key} metrics")
        records.append(r)
    return records


def export(out: Path) -> dict[str, list[Row]]:
    d = load_dataset_config(ROOT / DATASET_FILE)
    c = load_channel_config(ROOT / CHANNEL_FILE)
    dataset_id = dataset_id_for(d, c)
    training = yaml.safe_load((ROOT / TRAIN_FILE).read_text())
    evaluation = yaml.safe_load((ROOT / EVAL_FILE).read_text())
    link = link_data(c, d, evaluation)
    records = _records(d, dataset_id, training, evaluation, {r["key"]: r["value"] for r in link})
    datasets = {
        **run_data(records, c),
        "link": link,
        "link_profile": link_profile(c),
        "dsp_chain": dsp_chain(c),
        "protocol": protocol(training, d, link),
    }
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    inputs = [
        f"Git HEAD {head}",
        f"dataset_id {dataset_id}",
        *EXPERIMENTS,
        CHANNEL_FILE,
        DATASET_FILE,
        TRAIN_FILE,
        EVAL_FILE,
        f"outputs/{COMMON}/*/{{run_status.json,config.yaml,provenance.json,complexity.json}}",
        f"outputs/{COMMON}/*/metrics/{{val,test,val_raw,test_raw}}.json",
        f"outputs/{COMMON}/*/{{train_log.jsonl,train_summary.json,lr_selection.json}}",
        f"{SRC}/simulation/{{config,pipeline,amplifier/edfa,fiber/ssfm,receiver/coherent}}.py",
        f"{SRC}/dsp/chain.py",
        f"{SRC}/evaluation/metrics/{{ber,q}}.py",
        "docs/papers/README.md",
        "docs/architecture/experiment-protocol.md",
        f"{SRC}/reporting/{{records,tables,focus,figures}}.py",
    ]
    meta = [
        {
            "label": "export_common.py",
            "value": Path(__file__).read_text(encoding="utf-8"),
            "type": "code",
            "lang": "python",
        },
        {"label": "Input", "value": "\n".join(inputs)},
    ]
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in datasets.items():
        write_pair(out, name, rows, meta)
    return datasets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    datasets = export(parser.parse_args().out)
    print(", ".join(f"{name}={len(rows)}" for name, rows in datasets.items()))
    runs = datasets["runs"]
    for note in (
        figures.sign_change_note(runs, "delta_q_db", "delta_q_raw_db", "method"),
        figures.claim_change_note(runs, "method"),
    ):
        if note:
            print(note)


if __name__ == "__main__":
    main()
