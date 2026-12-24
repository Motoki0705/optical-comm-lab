"""Common-track aggregation with synthetic metrics and real CPU training records."""

import csv
import json
import random
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.text import Annotation

from optical_comm.evaluation.metrics import ber_report, q_from_ber
from optical_comm.forward import data, physics, runner, summary, train
from optical_comm.forward.data import power_dir
from optical_comm.forward.evaluate import fixed_dbp, paired_difference
from optical_comm.forward.link import ForwardLink
from optical_comm.forward.models import MODELS
from optical_comm.forward.models.ssfm import span_parameters
from optical_comm.simulation.config import load_channel_config

BITS = 32_505_856
COMMIT = "1" * 40


def write(path, record):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(record))


def side(errors, snr):
    report = ber_report(errors, BITS)
    return dict(ber=report, q_db=report["q_db"], q_is_lower_bound=errors == 0, snr_db=snr)


def defined_q(ber: float) -> float:
    q = q_from_ber(ber)
    assert q is not None
    return q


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
        delta_q_db=defined_q(bm) - defined_q(br),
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
        training = train.load_training_config()
        candidates: list[summary.Record] = []
        for config in spec.candidates():
            if method == "pino":
                config["physics"] = span_parameters(
                    load_channel_config("sc_dp16qam_32gbd_20x80km"), training.scale
                )
            for rate in training.learning_rates:
                candidates.append(
                    dict(
                        config=asdict(MODELS[spec.model][1](**config)),
                        learning_rate=rate,
                        validation={"score": 0.5},
                    )
                )
        choice = candidates[1]
        choice["validation"]["score"] = 0.2
        metric = {"direct_bilstm": "received_nmse", "cgan": "abs_delta_snr_db"}.get(method, "nmse")
        validation = {"score": 0.1, metric: dict.fromkeys(map(str, training.powers_dbm), 0.1)}
        stage = dict(
            stage="main",
            config=choice["config"],
            learning_rate=choice["learning_rate"],
            updates=101,
        )
        best = dict(stage, model=spec.model, validation=validation)
        if method == "pino":
            stage["physics_gpu_s"] = 9.5
        write(path / "run_status.json", dict(status="complete", run=method))
        write(
            path / "train_summary.json",
            dict(
                **provenance,
                run=method,
                model=asdict(spec),
                training=asdict(training),
                exception=None,
                reload_check={"matched": True, "validation": validation},
                dataset_id=summary.WAVE,
                track="common",
                device="cuda",
                candidates=candidates,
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
                unit="real multiplications per polarization symbol, all spans",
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
            metrics["complexity"]["per_link"] = dict(network=180.5, scaling=16, linear_ase=4)
            metrics.update(
                received_nmse=0.12, comparison="unpaired" if method == "cgan" else "paired"
            )
        else:
            metrics["complexity"]["per_span"] = dict(
                network=5.025, scaling=2, linear=2, gain=1, total=10.025
            )
            metrics.update(
                one_step=[dict(span=k, sum_sq_error=1, sum_sq_signal=k) for k in range(1, 21)],
                chained=[dict(span=k, nmse=k / 100) for k in range(1, 21)],
            )
        write(path / power_dir(p) / "metrics.json", metrics)
    if physical:
        archive(root)


def archive(root):
    """Companion CSV and host log for synthetic or CPU-generated precise jobs."""
    rows = []
    log = []
    for p in (0, 3, 6):
        r = json.loads((root / "physics/precise" / power_dir(p) / "metrics.json").read_text())
        invocation = f"{p + 1:032x}"
        log.append(f"| `fwd78-physics-precise-p{p}` | `{invocation}` | 06:38:01 |")
        one = r["one_step"]
        row = dict(
            method="precise",
            power_dbm=p,
            invocation=invocation,
            real_mults_per_pol_symbol=r["complexity"]["total"],
            one_step_nmse=sum(x["sum_sq_error"] for x in one)
            / sum(x["sum_sq_signal"] for x in one),
            chained_nmse_20=r["chained"][-1]["nmse"],
            propagation_s=r["timing"]["propagation_s"]["median"],
            chain_s=r["timing"]["chain_s"]["median"],
            propagation_speedup=1,
            peak_extra_memory_bytes=r["timing"]["peak_extra_memory_bytes"] or 1024,
        )
        for rx, t in r["transmission"].items():
            a, b = (
                ber_report(side["ber"]["errors"], side["ber"]["bits"], 0.975)
                for side in (t["model"], t["reference"])
            )
            for end, other in (("low", "high"), ("high", "low")):
                x, y = a["q_db_ci_" + end], b["q_db_ci_" + other]
                row[f"{rx}_delta_q_{end}95_db"] = None if x is None or y is None else x - y
            for key in ("delta_snr_db", "delta_q_db", "delta_q_status"):
                row[f"{rx}_{key}"] = t["paired"][key]
            noise = t["noise_loaded"]
            br = noise["ber_reference"]
            status = "target_met"
            if b["ber"] > 0.04:
                status = "reference_above_target"
            elif abs(br - 0.04) > 1 / b["bits"]:
                status = "target_missed"
            elif noise["delta_q_db"] is None:
                status = "undefined_q"
            row[f"{rx}_loaded_status"] = status
            row[f"{rx}_loaded_delta_q_db"] = noise["delta_q_db"] if status == "target_met" else None
            row[f"{rx}_loaded_reference_ber"] = br
        rows.append(row)
    (root / "run_log.md").write_text("\n".join(log) + "\n")
    write_table(root, rows)


def write_table(root, rows):
    with (root / "physics_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture
def common(tmp_path, monkeypatch):
    monkeypatch.setenv("NLC_OUTPUTS_ROOT", str(tmp_path))
    root = tmp_path / "forward/common"
    for method in ("precise", "fdd_bilstm", "direct_bilstm", "cgan", "pino"):
        run(root, method)
    write(root / "seno/run_status.json", {"status": "running"})
    return root


@pytest.mark.filterwarnings("ignore:Glyph .* missing from font")
def test_csv_and_images(common, tmp_path, monkeypatch, capsys):
    out = tmp_path / "out"
    # Exercise both renderers even on CI without a Japanese font.
    monkeypatch.setattr(summary, "_font", lambda: "DejaVu Sans")
    summary.main(["--track", "common", "--out", str(out)])
    for name in ("complexity", "gpu", "loaded"):
        assert (out / f"{name}.png").read_bytes().startswith(b"\x89PNG")
        assert "<svg" in (out / f"{name}.svg").read_text()
    assert "除外 seno 0 dBm" in capsys.readouterr().out
    with (out / "summary.csv").open() as stream:
        records = list(csv.DictReader(stream))
    rows = {(r["method"], int(r["power_dbm"])): r for r in records}
    assert len(records) == len(rows) == 69
    assert sum(not r["exclusion_reason"] for r in records) == 15
    assert rows["precise", 3]["invocation"] == f"{4:032x}"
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
        assert float(r[f"{rx}_delta_q_db"]) == defined_q(320 / BITS) - defined_q(120 / BITS)
        a, b = (ber_report(e, BITS, 0.975) for e in (320, 120))
        for end, other in (("low", "high"), ("high", "low")):
            assert (
                float(r[f"{rx}_delta_q_{end}95_db"]) == a[f"q_db_ci_{end}"] - b[f"q_db_ci_{other}"]
            )
        assert r[f"{rx}_loaded_status"] == "target_met"
        assert float(r[f"{rx}_loaded_reference_ber"]) == 0.04
        assert float(r[f"{rx}_loaded_delta_q_db"]) == defined_q(0.05) - defined_q(0.04)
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


def test_method_letters():
    methods = (
        "precise linear ssfm1 ssfm2 ssfm4 ssfm8 bilstm transformer deeponet seno fno kno "
        "fdd_bilstm fdd_transformer seq2seq_fdd co_lstm ofdm_transformer param_seq2seq "
        "learned_ssfm ssfm_fno pino direct_bilstm cgan"
    ).split()
    assert summary.LETTERS == dict(zip(methods, "ABCDEFGHIJKLMNOPQRSTUVW", strict=True))


def test_invalid_method_letters(monkeypatch):
    monkeypatch.setitem(summary.LETTERS, "unknown", "X")
    with pytest.raises(ValueError, match="unknown"):
        summary._check_letters()
    monkeypatch.delitem(summary.LETTERS, "unknown")
    monkeypatch.delitem(summary.LETTERS, "precise")
    with pytest.raises(ValueError, match="missing"):
        summary._check_letters()
    monkeypatch.setitem(summary.LETTERS, "precise", "B")
    with pytest.raises(ValueError, match="duplicate"):
        summary._check_letters()
    monkeypatch.setitem(summary.LETTERS, "precise", "")
    with pytest.raises(ValueError, match="invalid"):
        summary._check_letters()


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
    assert np.asarray(cgan.get_xydata()).tolist() == [[200.5, 2]]
    loaded = summary.comparison_figure(rows, "loaded")
    dbp, cdc = loaded.axes
    assert (len(dbp.lines), len(cdc.lines)) == (15, 10)
    assert all(line.get_marker() != "s" for line in cdc.lines)
    assert any(
        "CDC +6 dBm" in text.get_text() and "除外" in text.get_text() for text in loaded.texts
    )
    for ax in summary.comparison_figure(rows, "gpu").axes:
        assert "propagation_s" in ax.get_xlabel()
        refs = [line for line in ax.lines if (line.get_gid() or "").startswith("ref-")]
        assert [np.asarray(line.get_xdata())[0] for line in refs] == [3, 6, 9]
        assert len(ax.lines) == 18


def varied_rows():
    # F13 synthetic plot fixture. Each tuple gives cost, time and error scale.
    scales = {
        "precise": (540840, 1.31, 0),
        "linear": (6240, 0.014, 2.1),
        "ssfm1": (12840, 0.03, 1.40),
        "ssfm2": (19440, 0.052, 0.30),
        "ssfm4": (32640, 0.087, 0.052),
        "ssfm8": (59040, 0.158, 0.006),
        "bilstm": (5e7, 5.8, 3.8),
        "transformer": (3.6e7, 2.4, 5.3),
        "deeponet": (4e6, 0.62, 2.5),
        "seno": (9e7, 8, 4.4),
        "fno": (3e6, 0.49, 1.85),
        "kno": (1e6, 0.39, 2.6),
        "fdd_bilstm": (18638560, 2.2, 0.08),
        "fdd_transformer": (14e6, 1.16, 0.19),
        "seq2seq_fdd": (5e6, 0.51, 0.24),
        "co_lstm": (5.5e6, 0.47, 0.48),
        "ofdm_transformer": (6.3e6, 0.58, 0.29),
        "param_seq2seq": (5.1e6, 0.54, 0.22),
        "learned_ssfm": (21400, 0.073, 0.39),
        "ssfm_fno": (3.1e6, 0.52, 0.52),
        "pino": (1.3e7, 4.25, 3.6),
        "direct_bilstm": (2.9e6, 0.25, 5.9),
        "cgan": (4.1e5, 0.031, 7.6),
    }
    rng = random.Random(78)
    rows = []
    for method, (cost, seconds, error) in scales.items():
        family = (
            "physics" if method in summary.PHYSICS else "link" if method in summary.LINK else "span"
        )
        for j, power in enumerate((0, 3, 6)):
            if method == "precise":
                cost = (540840, 633240, 910440)[j]
                seconds = (1.31, 1.59, 2.33)[j]
            snr = min(17, error * (1, 3.6, 10)[j] * rng.uniform(0.77, 1.25))
            dq = snr * rng.uniform(0.09, 0.29)
            rows.append(
                dict(
                    exclusion_reason="",
                    method=method,
                    family=family,
                    power_dbm=power,
                    comparison="unpaired" if method == "cgan" else "paired",
                    real_mults_per_pol_symbol=cost,
                    propagation_s=seconds * rng.uniform(0.96, 1.05),
                    dbp_delta_q_db=None if power else snr * rng.uniform(0.8, 1.12),
                    dbp_delta_q_status="zero_errors_lower_bound" if power else "measured",
                    dbp_delta_snr_db=snr,
                    dbp_loaded_delta_q_db=dq,
                    dbp_loaded_status="target_met",
                    cdc_loaded_delta_q_db=None if power == 6 else dq * rng.uniform(0.3, 2.1),
                    cdc_loaded_status="reference_above_target" if power == 6 else "target_met",
                )
            )
    return rows


@pytest.mark.filterwarnings("ignore:Glyph .* missing from font")
def test_nearby_costs_remain_distinct_on_plot_and_bound_strip():
    # Span four decades with two nearby 0 dBm measurements and two +3 dBm bounds.
    rows = varied_rows()[:6]
    for row, cost in zip(rows, [100, 100, 1, 115, 111, 10000], strict=True):
        row[summary.COST] = cost
        if not row["power_dbm"]:
            row["dbp_delta_q_db"] = 0.1
    fig = summary.comparison_figure(rows, "complexity")
    FigureCanvasAgg(fig).draw()
    q = fig.axes[0]
    for i in (0, 1):
        a, b = q.lines[i], q.lines[i + 3]
        assert a.get_xdata()[0] == 100 and b.get_xdata()[0] == (115 if i == 0 else 111)
        assert not a.get_window_extent().overlaps(b.get_window_extent())
    check_leaders(fig, summary.LETTERS, (6, 6))


def coincident_rows(common):
    # Include all registered methods with deliberately coincident coordinates.
    rows = summary.collect(common)
    templates = {r["power_dbm"]: r for r in rows if r["method"] == "fdd_bilstm"}
    for row in rows:
        if row["exclusion_reason"]:
            template = templates[row["power_dbm"]]
            row.update({k: v for k, v in template.items() if k not in row})
            row["exclusion_reason"] = ""
    return rows


@pytest.mark.filterwarnings("ignore:Glyph .* missing from font")
@pytest.mark.parametrize(
    "name", ["complexity", pytest.param("gpu", id="propagation-time"), "loaded"]
)
@pytest.mark.parametrize("layout", ["coincident", "varied"])
def test_all_methods_labelled(common, name, layout):
    rows = coincident_rows(common) if layout == "coincident" else varied_rows()
    fig = summary.comparison_figure(rows, name)
    FigureCanvasAgg(fig).draw()
    key = {
        gid.removeprefix("method-"): t.get_text().split(maxsplit=1)
        for t in fig.texts
        if (gid := t.get_gid()) and gid.startswith("method-")
    }
    assert set(key) == {r["method"] for r in rows}
    assert (
        len({code for code, _ in key.values()}) == len({label for _, label in key.values()}) == 23
    )
    assert key["fdd_bilstm"][1] == "FDD-BiLSTM"
    assert key["direct_bilstm"][1] == "直接 BiLSTM"
    assert key["param_seq2seq"][1] == "電力符号付き Seq2Seq-FDD"
    codes = {method: code for method, (code, _) in key.items()}
    check_leaders(fig, codes, (69, 46 if name == "loaded" else 69))


NEARBY_POINTS = np.array([(108, 100)] * 3 + [(122, 112)])


def nearby_rows(name):
    # Two endpoints fix the log and symlog limits. Invert the resulting axes
    # to reproduce the review case in points from the bottom left of each panel.
    rows = [r for r in varied_rows() if r["power_dbm"] == 0][:6]

    def place(row, x, y):
        row[summary.COST] = row["propagation_s"] = x
        row["dbp_delta_q_db"] = row["dbp_delta_snr_db"] = y
        row["dbp_loaded_delta_q_db"] = row["cdc_loaded_delta_q_db"] = y

    for i, row in enumerate(rows):
        place(row, 1 + i, i)
    ax = summary.comparison_figure(rows, name).axes[0]
    coords = ax.transData.inverted().transform(ax.bbox.min + NEARBY_POINTS * ax.figure.dpi / 72)
    for row, (x, y) in zip(rows[1:5], coords, strict=True):
        place(row, x, y)
    return rows


@pytest.mark.filterwarnings("ignore:Glyph .* missing from font")
@pytest.mark.parametrize(
    "name", ["complexity", pytest.param("gpu", id="propagation-time"), "loaded"]
)
def test_nearby_point_and_coincident_leaders(name):
    fig = summary.comparison_figure(nearby_rows(name), name)
    FigureCanvasAgg(fig).draw()
    for ax in fig.axes:
        locations = [
            line.get_window_extent().get_points().mean(axis=0)
            for line in ax.lines
            if not (line.get_gid() or "").startswith("ref-")
        ]
        actual = (np.array(locations[1:5]) - ax.bbox.min) * 72 / fig.dpi
        np.testing.assert_allclose(actual, NEARBY_POINTS)
    check_leaders(fig, summary.LETTERS, (6, 6))


def check_leaders(fig, codes, expected_counts):
    names = [t.get_window_extent() for t in fig.texts if (t.get_gid() or "").startswith("method-")]
    for ax, expected in zip(fig.axes, expected_counts, strict=True):
        markers = {
            gid: line.get_window_extent()
            for line in ax.lines
            if (gid := line.get_gid()) and not gid.startswith("ref-")
        }
        assert len(markers) == expected
        labels = {}
        leaders = {}
        for text in ax.texts:
            gid = text.get_gid() or ""
            if not gid.startswith("label-"):
                continue
            point = gid.removeprefix("label-")
            _, method, power = point.rsplit("-", 2)
            assert text.get_text() == codes[method] + power
            patch = text.get_bbox_patch()
            assert patch is not None
            labels[point] = patch.get_window_extent()
            assert isinstance(text, Annotation)
            arrow = text.arrow_patch
            assert arrow is not None
            leaders[point] = arrow.get_path().transformed(arrow.get_transform())
        assert leaders.keys() == markers.keys()
        centers = {gid: box.get_points().mean(axis=0) for gid, box in markers.items()}
        for point, path in leaders.items():
            for other, box in labels.items():
                if other != point:
                    assert not path.intersects_bbox(box, filled=False), (point, other)
            for other, marker in markers.items():
                # All markers at the same position are the leader's destination.
                if not np.array_equal(centers[point], centers[other]):
                    assert not path.intersects_bbox(marker, filled=False), (point, other)
        boxes = [*names, *labels.values()]
        for i, box in enumerate(boxes):
            assert not any(box.overlaps(other) for other in boxes[:i])
            assert not any(box.overlaps(marker) for marker in markers.values())


@pytest.fixture(scope="module")
def tiny_teachers(tmp_path_factory):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        root = tmp_path_factory.mktemp("summary-teachers")
        powers = (0.0, 3.0, 6.0)
        dataset = replace(
            data.load_forward_dataset_config("tiny"),
            splits={
                "train": data.SplitSpec(1, 1024, powers),
                "val": data.SplitSpec(1, 1024, powers),
                "test": data.SplitSpec(1, 4096, powers),
            },
        )
        dataset_id = data.generate(dataset, root=root, device="cpu", log=lambda _: None)
        channel = load_channel_config(dataset.channel)
        for power in powers:
            link = ForwardLink.build(channel, power, 4096, "cpu")
            runner.evaluate_method(
                "precise",
                physics.precise,
                dataset_id,
                power,
                track="common/physics",
                count=runner.physics_count("precise", link),
                device="cpu",
                root=root,
                dataset_root=root,
            )
        archive(root / "common")
        yield root, dataset_id, powers, channel
    finally:
        torch.set_num_threads(previous)


@pytest.mark.parametrize("name", ["fdd_bilstm", "direct_bilstm", "pino"])
def test_training_reads_real_cpu_run(tiny_teachers, tmp_path, monkeypatch, name):
    root, dataset_id, powers, channel = tiny_teachers
    cfg = replace(
        train.load_training_config(),
        powers_dbm=powers,
        scale_powers_mw=(1.0, 2.0, 4.0),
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
        spec, cfg, dataset_id, device="cpu", root=tmp_path, dataset_root=root, evaluate=True
    )
    path = tmp_path / "common" / name
    for entry in ("physics", "physics_summary.csv", "run_log.md"):
        (path.parent / entry).symlink_to(root / "common" / entry)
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
        elif file.name == "metrics.json":
            assert record["timing"]["device"] == "cpu"
            assert record["timing"]["peak_extra_memory_bytes"] is None
            record["timing"].update(device="cuda", device_name="GPU", peak_extra_memory_bytes=1024)
            record["provenance"]["git_dirty_src"] = False
        return record

    monkeypatch.setattr(summary, "_read", read_as_common)
    monkeypatch.setattr(summary, "WAVE", dataset_id)
    monkeypatch.setattr(summary, "Q64", dataset_id)
    monkeypatch.setattr(summary, "DATASETS", root)
    monkeypatch.setattr(train, "load_model_spec", lambda _: spec)
    monkeypatch.setattr(train, "load_training_config", lambda: cfg)
    record, meta = summary._training(path, channel)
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

    rows = summary.collect(path.parent)
    accepted = [r for r in rows if r["method"] in ("precise", name)]
    assert len(accepted) == 6
    assert not [r["exclusion_reason"] for r in accepted if r["exclusion_reason"]]
    for row in accepted:
        if row["method"] == name:
            metrics = json.loads((path / power_dir(row["power_dbm"]) / "metrics.json").read_text())
            assert row["real_mults_per_pol_symbol"] == metrics["complexity"]["total"]
            assert (
                row["dbp_delta_snr_db"] == metrics["transmission"]["dbp"]["paired"]["delta_snr_db"]
            )
            assert row["params"] == metrics["complexity"]["window"]["params"]

    monkeypatch.setattr(train, "load_training_config", lambda: replace(cfg, seed=cfg.seed + 1))
    with pytest.raises(ValueError, match="training config/seed"):
        summary._training(path, channel)


@pytest.mark.parametrize("field", ["fdd", "hidden", "windows", "pads", "assumptions"])
def test_model_spec_mismatch(common, field):
    path = common / "fdd_bilstm/train_summary.json"
    s = json.loads(path.read_text())
    if field in ("fdd", "hidden"):
        s["model"]["config"][field] = False if field == "fdd" else 12
    else:
        s["model"][field].append("other" if field == "assumptions" else 7)
    write(path, s)
    rows = [r for r in summary.collect(common) if r["method"] == "fdd_bilstm"]
    assert len(rows) == 3 and all("model spec" in r["exclusion_reason"] for r in rows)


@pytest.mark.parametrize("issue", ["physics", "missing", "duplicate", "learning_rate"])
def test_candidate_grid(common, issue):
    path = common / "pino/train_summary.json"
    s = json.loads(path.read_text())
    candidates = s["candidates"]
    if issue == "physics":
        candidates[-1]["config"]["physics"]["scale"] *= 2
    elif issue == "missing":
        candidates.pop()
    elif issue == "duplicate":
        candidates[-1] = candidates[0]
    else:
        candidates[-1]["learning_rate"] = 1.0
    write(path, s)
    with pytest.raises(ValueError, match="candidate grid"):
        summary._training(path.parent, summary._conditions().channel)


@pytest.mark.parametrize(
    ("issue", "reason"),
    [
        ("worse", "validation minimum"),
        ("missing", "missing candidate validation"),
        ("learning_rate", "stage config/learning_rate"),
        ("config", "stage config/learning_rate"),
        ("reload_score", "reload_check validation"),
        ("reload_power", "reload_check validation"),
    ],
)
def test_selection_history(common, issue, reason):
    path = common / "fdd_bilstm/train_summary.json"
    s = json.loads(path.read_text())
    if issue == "worse":
        # Same window, worse validation. Keep both the stage and checkpoint LR consistent.
        s["selected"] = s["candidates"][0]
        for stage in (s["stages"][0], s["best"]):
            stage["learning_rate"] = s["selected"]["learning_rate"]
    elif issue == "missing":
        del s["candidates"][0]["validation"]
    elif issue == "learning_rate":
        s["stages"][0]["learning_rate"] = 0.003
    elif issue == "config":
        s["stages"][0]["config"]["hidden"] += 1
    elif issue == "reload_score":
        s["reload_check"]["validation"]["score"] += 0.01
    else:
        s["reload_check"]["validation"]["nmse"]["3.0"] += 0.01
    write(path, s)
    with pytest.raises(ValueError, match=reason):
        summary._training(path.parent, summary._conditions().channel)


def test_transfer_and_diverged_candidate(common):
    run(common, "seq2seq_fdd")
    path = common / "seq2seq_fdd/train_summary.json"
    s = json.loads(path.read_text())
    s["candidates"][0].pop("validation")
    s["candidates"][0]["stop_reason"] = "diverged"
    transfer = dict(s["stages"][0], stage="transfer", updates=2)
    transfer["learning_rate"] *= s["training"]["transfer_lr_ratio"]
    s["stages"].append(transfer)
    s["updates"] += 2
    s["best"].update(stage="transfer", learning_rate=transfer["learning_rate"])
    s["reload_check"]["validation"]["score"] += 1e-8
    write(path, s)
    _, meta = summary._training(path.parent, summary._conditions().channel)
    assert meta["learning_rate"] == s["selected"]["learning_rate"]


@pytest.mark.parametrize(
    ("method", "field"),
    [
        ("fdd_bilstm", "total"),
        ("fdd_bilstm", "per_span"),
        ("cgan", "per_link"),
        ("direct_bilstm", "total"),
        ("direct_bilstm", "unit"),
        ("fdd_bilstm", "n_symbols"),
        ("cgan", "n_spans"),
    ],
)
def test_inconsistent_complexity_at_every_power(common, method, field):
    for p in (0, 3, 6):
        path = common / method / power_dir(p) / "metrics.json"
        r = json.loads(path.read_text())
        count = r["complexity"]
        if field == "unit":
            count[field] = "per frame"
        elif field.startswith("per_"):
            count[field]["network"] += 1
        else:
            count[field] += 1
        write(path, r)
    rows = [r for r in summary.collect(common) if r["method"] == method]
    assert len(rows) == 3 and all(
        "total" in r["exclusion_reason"] or "complexity" in r["exclusion_reason"] for r in rows
    )


@pytest.mark.parametrize("change_reference", [True, False])
def test_one_gpu_across_powers(common, change_reference):
    paths = [common / "direct_bilstm"]
    if change_reference:
        paths.append(common / "physics/precise")
    for path in paths:
        file = path / power_dir(6) / "metrics.json"
        r = json.loads(file.read_text())
        r["timing"]["device_name"] = "other GPU"
        write(file, r)
    rows = summary.collect(common)
    assert not rows[0]["exclusion_reason"] and not rows[1]["exclusion_reason"]
    assert ("GPU mismatch" in rows[2]["exclusion_reason"]) == change_reference
    for r in rows:
        if r["method"] == "direct_bilstm":
            assert r["exclusion_reason"]
        if r["method"] == "cgan":
            assert bool(r["exclusion_reason"]) == change_reference


@pytest.mark.parametrize("issue", ["empty", "duplicate", "swapped", "duplicate_log", "missing_log"])
def test_invocation_must_match_host_log(common, issue):
    with (common / "physics_summary.csv").open() as stream:
        table = list(csv.DictReader(stream))
    log = common / "run_log.md"
    if issue == "empty":
        table[0]["invocation"] = ""
    elif issue == "duplicate":
        table[0]["invocation"] = table[1]["invocation"]
    elif issue == "swapped":
        table[0]["invocation"], table[1]["invocation"] = (
            table[1]["invocation"],
            table[0]["invocation"],
        )
    elif issue == "duplicate_log":
        log.write_text(log.read_text() + log.read_text().splitlines()[0] + "\n")
    else:
        log.unlink()
    write_table(common, table)
    rows = summary.collect(common)
    assert "invocation" in rows[0]["exclusion_reason"]
    if issue in ("duplicate", "swapped"):
        assert "invocation" in rows[1]["exclusion_reason"]


def test_index_physics_requires_host_ids_and_preserves_archive(common):
    channel = load_channel_config("sc_dp16qam_32gbd_20x80km")
    table = common / "physics_summary.csv"
    table.unlink()
    log = common / "run_log.md"
    lines = []
    for method in summary.PHYSICS:
        for p in summary.POWERS:
            path = common / "physics/precise" / power_dir(p) / "metrics.json"
            record = json.loads(path.read_text())
            link = ForwardLink.build(channel, p, 65536, "cpu")
            record.update(method=method, complexity=runner.physics_count(method, link))
            write(common / "physics" / method / power_dir(p) / "metrics.json", record)
            lines.append(f"| `fwd78-physics-{method}-p{p}` | `{len(lines) + 1:032x}` |")
    log.write_text("\n".join(lines[:-1]))
    with pytest.raises(ValueError, match="invocation"):
        summary.main(["--index-physics"])
    assert not table.exists()
    log.write_text("\n".join(lines))
    summary.main(["--index-physics"])
    rows = [r for r in summary.collect(common) if r["family"] == "physics"]
    assert len(rows) == 18 and all(not r["exclusion_reason"] for r in rows)
    assert [r["invocation"] for r in rows] == [f"{n:032x}" for n in range(1, 19)]
    original = table.read_bytes()
    with pytest.raises(FileExistsError):
        summary.main(["--index-physics"])
    assert table.read_bytes() == original


def test_manifest_identity(common, tmp_path, monkeypatch):
    name = summary.WAVE
    manifest = json.loads((summary.DATASETS / name / "manifest.json").read_text())
    manifest["config"]["root_seed"] += 1
    write(tmp_path / name / "manifest.json", manifest)
    q = summary.Q64
    write(
        tmp_path / q / "manifest.json",
        json.loads((summary.DATASETS / q / "manifest.json").read_text()),
    )
    monkeypatch.setattr(summary, "DATASETS", tmp_path)
    with pytest.raises(ValueError, match="manifest ID"):
        summary.collect(common)


def test_undefined_q_and_missed_target(common):
    path = common / "cgan" / power_dir(0) / "metrics.json"
    r = json.loads(path.read_text())
    t = r["transmission"]["dbp"]
    t["model"] = side(BITS // 2, 3)
    t["unpaired"] = paired_difference(t["model"], t["reference"])
    t["noise_loaded"].update(ber_model=0.5, delta_q_db=None)
    write(path, r)
    for path in common.glob("**/p+3.0dBm/metrics.json"):
        r = json.loads(path.read_text())
        noise = r["transmission"]["cdc"]["noise_loaded"]
        noise.update(
            ber_reference=0.045, delta_q_db=defined_q(noise["ber_model"]) - defined_q(0.045)
        )
        write(path, r)
    archive(common)
    rows = summary.collect(common)
    good = [r for r in rows if not r["exclusion_reason"]]
    assert len(good) == 15
    target = next(r for r in good if r["method"] == "cgan" and not r["power_dbm"])
    assert target["dbp_delta_q_status"] == target["dbp_loaded_status"] == "undefined_q"
    q = summary.comparison_figure(rows, "complexity").axes[0]
    assert [line.get_gid() for line in q.lines if line.get_marker() == "+"] == [
        "missing-dbp_delta_q_db-cgan-0"
    ]
    assert all(
        r["cdc_loaded_status"] == "target_missed" and r["cdc_loaded_delta_q_db"] is None
        for r in good
        if r["power_dbm"] == 3
    )
    fig = summary.comparison_figure(rows, "loaded")
    assert [len(ax.lines) for ax in fig.axes] == [14, 5]
    text = " ".join(t.get_text() for t in fig.texts)
    assert "DBP 0 dBm（cgan、Q 未定義）" in text
    assert "CDC +3 dBm（全方式、基準 BER 4% 未達）" in text


def test_no_accepted_rows_removes_stale_figures(common, tmp_path):
    (common / "physics_summary.csv").unlink()
    out = tmp_path / "reports"
    out.mkdir()
    (out / "gpu.png").write_bytes(b"old")
    (out / "notes.md").write_text("keep")
    with pytest.raises(SystemExit, match="集計できる結果"):
        summary.main(["--out", str(out)])
    with (out / "summary.csv").open() as stream:
        records = list(csv.DictReader(stream))
    assert len(records) == 69 and all(row["exclusion_reason"] for row in records)
    assert not (out / "gpu.png").exists()
    assert (out / "notes.md").read_text() == "keep"


@pytest.mark.parametrize("failure", ["font", "render", "publish"])
def test_no_partial_publication(common, tmp_path, monkeypatch, failure):
    out = tmp_path / "reports"
    out.mkdir()
    for file in ("summary.csv", "complexity.png", "gpu.svg"):
        (out / file).write_text("previous")

    def save(fig, path, **kwargs):
        if failure == "render" and path.name == "gpu.svg":
            raise OSError("render failed")
        path.write_text("new")

    monkeypatch.setattr(summary.Figure, "savefig", save)
    if failure == "font":
        monkeypatch.setattr(summary.font_manager.fontManager, "ttflist", [])
    else:
        monkeypatch.setattr(summary, "_font", lambda: "DejaVu Sans")
    if failure == "publish":
        (out / "gpu.svg").unlink()
        (out / "gpu.svg").mkdir()
    with pytest.raises((SystemExit, OSError), match="日本語フォント|render failed|invalid output"):
        summary.main(["--out", str(out)])
    assert sorted(p.name for p in out.iterdir()) == ["complexity.png", "gpu.svg", "summary.csv"]
    assert all(p.read_text() == "previous" for p in out.iterdir() if p.is_file())
