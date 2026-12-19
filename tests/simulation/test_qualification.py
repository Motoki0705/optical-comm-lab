"""Smoke test of the qualification command on the small test channel (CPU, tiny grids)."""

import json

from optical_comm.simulation.qualification import main, summarize_sweep


def test_qualification_command_writes_compact_records(tmp_path):
    record = main(
        [
            "--channel",
            "test_dp16qam_32gbd_3x80km",
            "--out",
            str(tmp_path),
            "--device",
            "cpu",
            "--n-symbols",
            "2048",
            "--n-frames",
            "1",
            "--guard",
            "64",
            "--convergence-powers",
            "4",
            "--sweep-powers",
            "0",
            "4",
            "--timing-repeats",
            "1",
            "--quick",
        ]
    )
    for name in (
        "convergence.csv",
        "sweep.csv",
        "sweep.png",
        "dbp_selection.json",
        "qualification_all.json",
    ):
        assert (tmp_path / name).is_file(), name
    assert sum(f.stat().st_size for f in tmp_path.iterdir()) < 1_000_000
    saved = json.loads((tmp_path / "qualification_all.json").read_text())
    assert saved["config_hash"] == record["config_hash"]
    numerical = [r for r in record["convergence"] if r["check"] == "numerical"]
    assert {r["variant"] for r in numerical} >= {
        "phase_0.1deg",
        "phase_0.4deg",
        "sps_sim_8",
        "complex64",
    }
    assert all(r["passed"] for r in numerical)  # same-seed variants agree on this short link
    methods = {r["method"] for r in record["sweep"]}
    assert methods == {"dsp_only", "dbp_ideal", "dbp_1step_filtered", "dbp_1step_unfiltered"}
    summary = record["sweep_summary"]
    assert summary["gain_at_dsp_optimum_db"]["dbp_ideal"] > 0
    assert (
        record["noise_free_check"]["nmse_ideal_dbp_db"] < record["noise_free_check"]["nmse_cdc_db"]
    )


def test_summary_finds_parabolic_optimum():
    rows = [
        {"power_dbm": p, "method": m, "snr_db": s - 0.1 * (p - 1.0) ** 2}
        for p in (-1.0, 0.0, 1.0, 2.0, 3.0)
        for m, s in (("dsp_only", 17.0), ("dbp_ideal", 19.0))
    ]
    summary = summarize_sweep(rows)
    assert summary["dsp_only_optimum_power_dbm_grid"] == 1.0
    assert abs(summary["dsp_only_optimum_power_dbm_parabolic"] - 1.0) < 1e-9
    assert abs(summary["gain_at_dsp_optimum_db"]["dbp_ideal"] - 2.0) < 1e-12
