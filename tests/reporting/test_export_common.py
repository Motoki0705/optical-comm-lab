"""Tiny in-memory runs. The only training artifact needed is the main epoch log."""

import csv
import json
from pathlib import Path

import pytest

from optical_comm.reporting import export_common as report
from optical_comm.reporting.records import RunRecord


def _run(tmp_path: Path, method: str, q: float, raw: float) -> RunRecord:
    name = f"{method}__p+3.0dBm"
    run = {"method": method, "power_dbm": 3}
    return RunRecord(
        report.COMMON,
        name,
        tmp_path / name,
        None,
        True,
        status="complete",
        config={"run": run, "dataset_id": "tiny"},
        test={"q_db": q, "mse_ratio": float("nan")},
        test_raw={"q_db": raw},
        val={"q_db": q + 1},
        val_raw={"q_db": raw - 1},
        complexity={"rmps_theoretical": 0},
    )


def test_export(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dsp = _run(tmp_path, "dsp_only", 8, 7)
    dbp = _run(tmp_path, "dbp_ideal", 10, 9)
    dbp.config["run"]["method"] = "dbp"
    dbp.complexity = {"rmps_theoretical": 235520, "rmps_executed": None}
    nn = _run(tmp_path, "mlp", 8.25, 6.75)
    nn.config["run"].update(method="learned", model_config="mlp")
    nn.config.update(model="mlp", model_config={"left": 64, "right": 64})
    nn.complexity = {"rmps_theoretical": 200, "rmps_executed_per_pol_symbol": 150}
    nn.train_summary = {"epochs_completed": 2, "best_epoch": 2, "stop_reason": "time_limit"}
    nn.run_dir.mkdir()
    epoch = dict(lr=0.001, train_mse_ratio=0.9, train_positions=32, is_best=True)
    (nn.run_dir / "train_log.jsonl").write_text(
        "\n".join(json.dumps(dict(epoch, epoch=i, val_mse_ratio=1 / i)) for i in (1, 2))
    )
    monkeypatch.setattr(report, "_records", lambda *_: [dsp, dbp, nn])
    report.export(tmp_path)
    for name in ("runs", "curves", "models", "protocol", "link", "link_profile", "dsp_chain"):
        payload = json.loads((tmp_path / f"{name}.json").read_text())
        with (tmp_path / f"{name}.csv").open() as handle:
            assert len(list(csv.DictReader(handle))) == len(payload["rows"])
        assert payload["meta"][0]["value"] == Path(report.__file__).read_text()
        assert "Git HEAD" in payload["meta"][1]["value"]
    _, baseline, learned = json.loads((tmp_path / "runs.json").read_text())["rows"]
    assert baseline["rmps_theoretical_per_pol_symbol"] == 235520
    assert baseline["rmps_executed_per_pol_symbol"] is None
    assert learned["rmps_theoretical_per_pol_symbol"] == 100
    assert learned["rmps_executed_per_pol_symbol"] == 150
    assert learned["mse_ratio"] is None
    assert learned["delta_q_db"] == learned["val_delta_q_db"] == 0.25
    assert learned["delta_q_raw_db"] == learned["val_delta_q_raw_db"] == -0.25
    assert learned["delta_q_sign_differs"] and learned["delta_q_claim"] == "gain"
    assert learned["budget_capped"] and learned["best_at_end"]
    curves = json.loads((tmp_path / "curves.json").read_text())["rows"]
    assert [entry["is_best"] for entry in curves] == [False, True]
    assert all(entry["improved"] for entry in curves)


def test_signal_at_edfas() -> None:
    rows = report.link_profile(report.load_channel_config(report.DATASET))
    assert len(rows) == 1621
    assert rows[80]["distance_km"] == rows[81]["distance_km"] == 80
    assert rows[80]["power_3_dbm"] == -13
    assert rows[81]["power_3_dbm"] == 3
    phase = rows[80]["nonlinear_phase_3_rad"]
    assert rows[81]["nonlinear_phase_3_rad"] == phase
    assert rows[-1]["nonlinear_phase_3_rad"] == pytest.approx(20 * phase)
    assert rows[-1]["dispersion_ps_per_nm"] == 27200
