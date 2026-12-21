"""Common-track aggregation with synthetic metrics and real CPU training records."""

import csv
import json
from dataclasses import asdict, replace

import pytest
import torch

from optical_comm.evaluation.metrics import ber_report, q_from_ber
from optical_comm.forward import data, summary, train
from optical_comm.forward.data import power_dir
from optical_comm.forward.evaluate import fixed_dbp, paired_difference
from optical_comm.simulation.config import load_channel_config

BITS = 32_505_856
COMMIT = "1" * 40


def write(path, record):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(record))


def side(errors, snr):
    report = ber_report(errors, BITS)
    return dict(ber=report, q_db=report["q_db"], q_is_lower_bound=errors == 0, snr_db=snr)


def transmission(rx, p, method):
    unreachable = rx == "cdc" and p == 6
    errors = 2_000_000 if unreachable else 0 if rx == "dbp" and p else 120
    ref = side(errors, 18)
    exact = method == "precise"
    model = ref if exact else side(320, 16)
    br = errors / BITS if unreachable else 0.04
    bm = br if exact else 0.05
    noise = dict(
        target_ber=0.04,
        ber_reference=br,
        ber_model=bm,
        noise_seed=4,
        noise_sigma=0 if unreachable else 0.2,
        delta_q_db=q_from_ber(bm) - q_from_ber(br),
    )
    mode = "unpaired" if method == "cgan" else "paired"
    return {
        "reference": ref,
        "model": model,
        mode: paired_difference(model, ref),
        "noise_loaded": noise,
    }


def timing(seconds):
    return {"median": seconds, "all": [seconds * 3, seconds / 2, seconds, seconds * 2, seconds / 4]}


def run(root, method):
    physical = method == "precise"
    path = root / "physics" / method if physical else root / method
    provenance = dict(git_commit=COMMIT, git_dirty_src=False)
    if not physical:
        spec = train.load_model_spec(method)
        choice = dict(config=spec.candidates()[0], learning_rate=0.001, validation={"score": 0.2})
        best = dict(config=choice["config"], validation={"score": 0.1})
        stage = dict(updates=101)
        if method == "pino":
            stage["physics_gpu_s"] = 9.5
        write(path / "run_status.json", dict(status="complete", run=method))
        write(
            path / "train_summary.json",
            dict(
                **provenance,
                run=method,
                model=asdict(spec),
                training=asdict(train.load_training_config()),
                exception=None,
                reload_check={"matched": True},
                dataset_id=summary.WAVE,
                track="common",
                device="cuda",
                candidates=[dict(choice, learning_rate=0.003, validation={"score": 0.5}), choice],
                selected=choice,
                best=best,
                stages=[stage],
                updates=101,
                stop_reason="time_limit",
                main_wall_time_s=11,
                wall_time_s=13,
            ),
        )
        provenance.update(best, checkpoint="best.pt")
        for filename in ("best.pt", "last.pt", "train_log.jsonl"):
            (path / filename).write_bytes(b"x")

    channel = load_channel_config("sc_dp16qam_32gbd_20x80km")
    archived = []
    for p in (0, 3, 6):
        seconds = 3 + p if physical else 1
        tx = {rx: transmission(rx, p, method) for rx in ("dbp", "cdc")}
        metrics = dict(
            method=method,
            track="common/physics" if physical else "common",
            power_dbm=p,
            dataset_id=summary.WAVE,
            split="test",
            n_frames=4,
            n_symbols_per_frame=65536,
            n_spans=20,
            fixed_dbp=fixed_dbp(channel, p).to_dict(),
            transmission_frames=dict(
                dataset_id=summary.Q64, n_frames=64, n_symbols_per_frame=65536
            ),
            provenance=provenance,
            transmission=tx,
            complexity=dict(
                total=500 if physical else 200.5,
                n_symbols=65536,
                n_spans=20,
                window={"params": 520},
            ),
            timing=dict(
                device="cuda",
                device_name="GPU",
                precision="torch.complex128",
                warmup=2,
                repeats=5,
                n_symbols=65536,
                n_spans=20,
                peak_extra_memory_bytes=1024,
                propagation_s=timing(seconds),
                chain_s=timing(seconds + 1),
            ),
        )
        if method in ("direct_bilstm", "cgan"):
            metrics.update(
                received_nmse=0.12, comparison="unpaired" if method == "cgan" else "paired"
            )
        else:
            metrics.update(
                one_step=[dict(span=k, sum_sq_error=1, sum_sq_signal=k) for k in range(1, 21)],
                chained=[dict(span=k, nmse=k / 100) for k in range(1, 21)],
            )
        write(path / power_dir(p) / "metrics.json", metrics)
        if physical:
            row = dict(
                method=method,
                power_dbm=p,
                invocation=f"run{p}",
                real_mults_per_pol_symbol=500,
                one_step_nmse=20 / 210,
                chained_nmse_20=0.2,
                propagation_s=seconds,
                chain_s=seconds + 1,
                propagation_speedup=1,
                peak_extra_memory_bytes=1024,
            )
            for rx, t in tx.items():
                report = ber_report(t["reference"]["ber"]["errors"], BITS, 0.975)
                width = report["q_db_ci_high"] - report["q_db_ci_low"] if report["errors"] else None
                missed = rx == "cdc" and p == 6
                row.update(
                    {
                        f"{rx}_delta_snr_db": 0,
                        f"{rx}_delta_q_db": 0 if width else None,
                        f"{rx}_delta_q_status": "measured" if width else "zero_errors_lower_bound",
                        f"{rx}_delta_q_low95_db": -width if width else None,
                        f"{rx}_delta_q_high95_db": width,
                        f"{rx}_loaded_delta_q_db": None if missed else 0,
                        f"{rx}_loaded_status": "reference_above_target" if missed else "target_met",
                        f"{rx}_loaded_reference_ber": t["noise_loaded"]["ber_reference"],
                    }
                )
            archived.append(row)
    if physical:
        with (root / "physics_summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(archived[0]))
            writer.writeheader()
            writer.writerows(archived)


@pytest.fixture
def common(tmp_path, monkeypatch):
    monkeypatch.setenv("NLC_OUTPUTS_ROOT", str(tmp_path))
    root = tmp_path / "forward/common"
    for method in ("precise", "fdd_bilstm", "direct_bilstm", "cgan", "pino"):
        run(root, method)
    write(root / "seno/run_status.json", {"status": "running"})
    return root


def test_csv(common, tmp_path, monkeypatch, capsys):
    out = tmp_path / "out"
    # The CSV remains usable even on a host without a Japanese font.
    monkeypatch.setattr(summary.font_manager.fontManager, "ttflist", [])
    with pytest.raises(SystemExit, match="日本語フォント"):
        summary.main(["--track", "common", "--out", str(out)])
    assert "除外 seno 0 dBm" in capsys.readouterr().out
    with (out / "summary.csv").open() as stream:
        records = list(csv.DictReader(stream))
    rows = {(r["method"], int(r["power_dbm"])): r for r in records}
    assert len(records) == len(rows) == 69
    assert sum(not r["exclusion_reason"] for r in records) == 15
    assert rows["precise", 3]["invocation"] == "run3"
    assert rows["precise", 3]["root_seed"] == "20261220"
    assert rows["precise", 3]["dataset_id"] == summary.WAVE
    assert rows["precise", 3]["q_dataset_id"] == summary.Q64
    assert rows["seno", 0]["exclusion_reason"] == "run_status=running"
    assert "missing" in rows["kno", 6]["exclusion_reason"]
    r = rows["fdd_bilstm", 0]
    assert r["run_dir"] == str(common / "fdd_bilstm")
    assert (r["family"], r["derivative"], r["comparison"]) == ("span", "True", "paired")
    assert (r["git_commit"], r["seed"], r["selected_window"], r["learning_rate"]) == (
        COMMIT,
        "0",
        "5",
        "0.001",
    )
    assert (r["params"], r["real_mults_per_pol_symbol"]) == ("520", "200.5")
    assert float(r["one_step_nmse"]) == 20 / 210
    assert float(r["chained_nmse_20"]) == 0.2 and not r["received_nmse"]
    assert (r["wall_time_s"], r["main_wall_time_s"], r["train_gpu_s"]) == ("13", "11", "")
    assert (r["updates"], r["stop_reason"]) == ("101", "time_limit")
    assert (rows["pino", 3]["train_gpu_s"], rows["pino", 3]["selected_pad"]) == ("9.5", "6")
    assert r["peak_extra_memory_bytes"] == "1024"
    assert (float(r["propagation_s"]), float(r["chain_s"])) == (1, 2)
    assert (float(r["propagation_speedup"]), float(r["chain_speedup"])) == (3, 2)
    for rx in ("dbp", "cdc"):
        assert float(r[f"{rx}_delta_snr_db"]) == -2
        assert r[f"{rx}_delta_q_status"] == "measured"
        assert float(r[f"{rx}_delta_q_db"]) == q_from_ber(320 / BITS) - q_from_ber(120 / BITS)
        a, b = (ber_report(e, BITS, 0.975) for e in (320, 120))
        for end, other in (("low", "high"), ("high", "low")):
            assert (
                float(r[f"{rx}_delta_q_{end}95_db"]) == a[f"q_db_ci_{end}"] - b[f"q_db_ci_{other}"]
            )
        assert r[f"{rx}_loaded_status"] == "target_met"
        assert float(r[f"{rx}_loaded_reference_ber"]) == 0.04
        assert float(r[f"{rx}_loaded_delta_q_db"]) == q_from_ber(0.05) - q_from_ber(0.04)
    for method, mode in (("direct_bilstm", "paired"), ("cgan", "unpaired")):
        r = rows[method, 6]
        assert (r["family"], r["comparison"], r["received_nmse"]) == ("link", mode, "0.12")
        assert not r["one_step_nmse"] and not r["chained_nmse_20"]
        assert r["dbp_delta_q_status"] == "zero_errors_lower_bound"
        assert not r["dbp_delta_q_db"] and not r["dbp_delta_q_low95_db"]
        assert float(r["dbp_delta_q_high95_db"]) < 0
        assert r["cdc_loaded_status"] == "reference_above_target" and not r["cdc_loaded_delta_q_db"]


def test_run_exclusions(common):
    write(common / "extra/run_status.json", {"status": "complete"})
    (common / "pino/best.pt").write_bytes(b"")
    for method in ("cgan", "direct_bilstm", "fdd_bilstm"):
        path = common / method / power_dir(6) / "metrics.json"
        metrics = json.loads(path.read_text())
        if method == "cgan":
            metrics["comparison"] = "paired"
        elif method == "direct_bilstm":
            metrics["provenance"]["validation"]["score"] = 99
        else:
            metrics["timing"]["chain_s"]["median"] = 0
        write(path, metrics)
    reasons = {
        "cgan": "comparison",
        "direct_bilstm": "validation",
        "pino": "best.pt",
        "fdd_bilstm": "median",
    }
    rows = summary.collect(common)
    assert sum("noncanonical" in r["exclusion_reason"] for r in rows) == 3
    for row in rows:
        if row["method"] in reasons:
            assert reasons[row["method"]] in row["exclusion_reason"]
            assert "dbp_delta_snr_db" not in row


def test_inconsistent_physics_is_local_to_power(common):
    path = common / "physics/precise" / power_dir(3) / "metrics.json"
    metrics = json.loads(path.read_text())
    metrics["complexity"]["total"] = 501
    write(path, metrics)
    rows = summary.collect(common)
    assert "physics_summary.csv" in rows[1]["exclusion_reason"]
    assert not rows[0]["exclusion_reason"] and not rows[2]["exclusion_reason"]
    assert all(
        "missing valid precise" in r["exclusion_reason"] for r in rows if r["method"] == "cgan"
    )


def test_drawn_points(common):
    rows = summary.collect(common)
    fig = summary.comparison_figure(rows, "complexity")
    q, snr = fig.axes
    assert q.get_xscale() == snr.get_xscale() == "log"
    assert len(q.lines) == len(snr.lines) == 15
    bounds = [line for line in q.lines if line.get_marker() == "x"]
    assert len(bounds) == 10
    assert all(line.get_transform() != q.transData for line in bounds)
    measured = [line for line in q.lines if line.get_marker() == "o"]
    assert len(measured) == 5 and all(line.get_transform() == q.transData for line in measured)
    assert {line.get_fillstyle() for line in measured} == {"none", "left", "full"}
    assert {line.get_marker() for line in snr.lines} == {"o", "^", "s"}
    cgan = next(line for line in snr.lines if line.get_gid() == "dbp_delta_snr_db-cgan-6")
    assert cgan.get_marker() == "s" and cgan.get_fillstyle() == "left"
    assert cgan.get_xydata().tolist() == [[200.5, 2]]
    loaded = summary.comparison_figure(rows, "loaded")
    dbp, cdc = loaded.axes
    assert (len(dbp.lines), len(cdc.lines)) == (15, 10)
    assert all(line.get_marker() != "s" for line in cdc.lines)
    assert any(
        "CDC +6 dBm" in text.get_text() and "除外" in text.get_text() for text in loaded.texts
    )
    for ax in summary.comparison_figure(rows, "gpu").axes:
        assert "propagation_s" in ax.get_xlabel()
        refs = [line for line in ax.lines if line.get_gid().startswith("ref-")]
        assert [line.get_xdata()[0] for line in refs] == [3, 6, 9]
        assert len(ax.lines) == 18


@pytest.fixture(scope="module")
def tiny_teachers(tmp_path_factory):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        root = tmp_path_factory.mktemp("summary-teachers")
        dataset = data.load_forward_dataset_config("tiny")
        dataset_id = data.generate(dataset, root=root, device="cpu", log=lambda _: None)
        yield root, dataset_id, dataset.splits["train"].powers_dbm
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("name", ["fdd_bilstm", "direct_bilstm", "pino"])
def test_training_reads_real_cpu_run(tiny_teachers, tmp_path, monkeypatch, name):
    root, dataset_id, powers = tiny_teachers
    cfg = replace(
        train.load_training_config(),
        powers_dbm=powers,
        scale_powers_mw=(1.0, 2.5),
        learning_rates=(0.001, 0.003),
        batch_positions=256,
        candidate_updates=1,
        max_updates=2,
        validation_interval=1,
    )
    spec = train.load_model_spec(name)
    if name == "pino":
        spec = replace(spec, config=dict(spec.config, width=8, layers=1, basis=4, points=4))
    else:
        spec = replace(spec, windows=(5, 9), config=dict(spec.config, hidden=4, layers=1))
    result = train.run_training(
        spec, cfg, dataset_id, device="cpu", root=tmp_path, dataset_root=root
    )
    path = tmp_path / "common" / name
    saved = json.loads((path / "train_summary.json").read_text())
    assert isinstance(result["training"]["learning_rates"], tuple)
    assert saved["training"]["learning_rates"] == list(cfg.learning_rates)
    assert saved["selected"] == result["selected"]
    assert saved["best"] == result["best"]

    # Keep the files intact. Adapt only the production environment checks on read.
    read = summary._read

    def read_as_common(file):
        record = read(file)
        if file.name == "train_summary.json":
            assert record["device"] == "cpu"
            assert isinstance(record["git_dirty_src"], bool)
            record.update(device="cuda", git_dirty_src=False)
        return record

    monkeypatch.setattr(summary, "_read", read_as_common)
    monkeypatch.setattr(summary, "WAVE", dataset_id)
    monkeypatch.setattr(train, "load_training_config", lambda: cfg)
    record, meta = summary._training(path)
    chosen = min(saved["candidates"], key=lambda c: c["validation"]["score"])
    assert record["selected"] == chosen
    assert record["best"]["validation"] == saved["reload_check"]["validation"]
    metric = "received_nmse" if name == "direct_bilstm" else "nmse"
    assert set(chosen["validation"][metric]) == set(map(str, cfg.powers_dbm))
    assert meta["learning_rate"] == chosen["learning_rate"]
    if name == "pino":
        assert meta["selected_pad"] == chosen["config"]["pad"]
        assert meta["selected_window"] is None
    else:
        assert meta["selected_window"] == 2 * chosen["config"]["half_window"] + 1
    assert meta["updates"] == cfg.max_updates and meta["stop_reason"] == "max_updates"
    assert meta["main_wall_time_s"] == saved["main_wall_time_s"]
    assert meta["train_gpu_s"] is None

    monkeypatch.setattr(train, "load_training_config", lambda: replace(cfg, seed=cfg.seed + 1))
    with pytest.raises(ValueError, match="training config/seed"):
        summary._training(path)
