"""Make the compact CSV files the report page draws, from the exported common-track data.

Input: reports/nlc-rebuild-20261219/data/*.csv (written by optical_comm.reporting.export_common).
Output: one CSV per page dataset in the given directory. Values are only selected and rounded.
"""

import csv
import sys
from pathlib import Path

# fmt: off
RUNS = [
    "run", "method", "label_ja", "kind", "family", "track", "power_dbm",
    "rmps_theoretical_per_pol_symbol", "rmps_executed_per_pol_symbol", "params",
    "context_left", "context_out", "context_right", "lookahead_positions",
    "test_q_db", "test_q_db_raw", "val_q_db", "delta_q_db", "delta_q_raw_db", "val_delta_q_db",
    "delta_q_kind", "delta_q_kind_raw", "delta_q_claim", "delta_q_claim_raw",
    "delta_q_sign_differs", "delta_q_claim_differs", "q_is_lower_bound", "q_is_lower_bound_raw",
    "bit_errors", "n_bits", "ber", "snr_db",
    "stop_reason", "epochs_completed", "best_epoch", "selected_lr", "wall_time_s",
    "budget_capped", "best_at_end", "reload_ok", "inference_time_s", "peak_memory_bytes",
    "dbp_xi", "dbp_bandwidth_ghz", "selected_ridge", "run_dir",
]

MODELS = [
    "method", "label_ja", "kind", "family", "track", "origin", "architecture_ja", "model_config",
    "context_left", "context_out", "context_right", "params", "lookahead_positions",
    "rmps_theoretical_per_pol_symbol", "rmps_executed_per_pol_symbol", "declared_exception",
]
# fmt: on


def read(src: Path, name: str) -> list[dict[str, str]]:
    with (src / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write(out: Path, name: str, columns: list[str], rows: list[dict[str, str]]) -> None:
    with (out / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, columns, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def num(value: str | None, digits: int) -> str:
    return "" if value is None or value == "" else f"{float(value):.{digits}f}"


def sig(value: str | None, digits: int) -> str:
    return "" if value is None or value == "" else f"{float(value):.{digits}g}"


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("Usage: make_page_data.py SOURCE_DIR OUTPUT_DIR")
    src, out = map(Path, sys.argv[1:])
    if src.resolve() == out.resolve():
        raise SystemExit("Choose a separate output directory to preserve the source CSVs.")
    out.mkdir(parents=True, exist_ok=True)

    models = {m["method"]: m for m in read(src, "models")}

    runs = []
    for r in read(src, "runs"):
        r = dict(r, track=models[r["method"]]["track"], power_dbm=num(r["power_dbm"], 0))
        for k in (
            "test_q_db",
            "test_q_db_raw",
            "val_q_db",
            "delta_q_db",
            "delta_q_raw_db",
            "val_delta_q_db",
        ):
            r[k] = num(r[k], 4)
        for k in ("rmps_theoretical_per_pol_symbol", "rmps_executed_per_pol_symbol", "wall_time_s"):
            r[k] = num(r[k], 0)
        r["snr_db"] = num(r["snr_db"], 3)
        r["ber"] = sig(r["ber"], 4)
        r["inference_time_s"] = sig(r["inference_time_s"], 4)
        runs.append(r)
    write(out, "runs", RUNS, runs)

    curves = read(src, "curves")
    learned = list(dict.fromkeys(c["run"] for c in curves))
    by_epoch: dict[int, dict[str, str]] = {}
    for c in curves:
        row = by_epoch.setdefault(int(c["epoch"]), {"epoch": c["epoch"]})
        row[c["run"]] = sig(c["val_mse_ratio"], 4)
    write(out, "curves", ["epoch", *learned], [by_epoch[e] for e in sorted(by_epoch)])

    profile = [
        {k: (sig(v, 5) if k.startswith("nonlinear") else v) for k, v in p.items()}
        for p in read(src, "link_profile")
        if p["point"] != "fiber" or float(p["distance_km"]) % 10 == 0
    ]
    write(out, "link_profile", list(profile[0]), profile)

    write(
        out,
        "models",
        MODELS,
        [
            dict(m, **{k: num(m[k], 0) for k in MODELS if k.startswith("rmps") and m[k]})
            for m in models.values()
        ],
    )

    for name in ("link", "dsp_chain", "protocol"):
        rows = read(src, name)
        write(out, name, list(rows[0]), rows)


if __name__ == "__main__":
    main()
