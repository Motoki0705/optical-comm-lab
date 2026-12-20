"""Execute one run: data → (selection on val) → fixed weights → one test evaluation.

The order is enforced structurally: the test split is loaded only after the
method's parameters (weights, ridge, DBP ξ/bandwidth) have been fixed and, for
learned models, the selected checkpoint has been reloaded and checked against
its logged validation MSE. Outputs follow ``docs/architecture/README.md`` §6.

Every method's output is scored twice (docs/architecture/experiment-protocol.md,
"判定前の利得補正"): ``metrics/{val,test}.json`` after dividing each polarization by
a complex scalar gain fitted on the validation output (unbiasing; the MSE-optimal
outputs of trained equalizers are shrunk toward the origin, which moves them off the
fixed decision grid), and ``metrics/{val,test}_raw.json`` without it.
"""

from __future__ import annotations

import contextlib
import dataclasses
import fcntl
import hashlib
import json
import math
import platform
import subprocess
import sys
import time
import traceback
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from optical_comm.baselines import dsp_only
from optical_comm.data.dataset import DatasetHandle
from optical_comm.data.generation import generate_dataset, load_dataset_config
from optical_comm.data.schema import RecoveredSymbols, SequenceSplit
from optical_comm.data.storage import repo_root
from optical_comm.data.windowing import ScalarNormalization, predict_split
from optical_comm.evaluation import benchmark
from optical_comm.evaluation.complexity import summarize
from optical_comm.evaluation.evaluator import evaluate, load_evaluation_config
from optical_comm.experiments.spec import (
    RunSpec,
    load_model_file,
    model_file_path,
    original_run,
    outputs_root,
    result_status,
)
from optical_comm.models.base import Equalizer
from optical_comm.models.registry import build_model
from optical_comm.training.checkpoint import load_best, verify_reload
from optical_comm.training.config import load_training_config
from optical_comm.training.lr_selection import select_learning_rate
from optical_comm.training.trainer import Trainer, seed_everything

SAMPLE_POSITIONS = 2048
GPU_LOCK = ".gpu.lock"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _relative(path: Path) -> str:
    try:
        return str(path.relative_to(repo_root()))
    except ValueError:
        return str(path)


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=repo_root(), capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out.stdout.strip()


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=2, ensure_ascii=False) + "\n")


@contextlib.contextmanager
def gpu_lock() -> Iterator[None]:
    """Serialize heavy runs on the single GPU across processes."""
    path = outputs_root() / GPU_LOCK
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def resolve_device(name: str) -> str:
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def environment() -> dict[str, Any]:
    cuda = torch.cuda.is_available()
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "numpy": np.__version__,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
    }


def provenance(spec: RunSpec, extra: dict[str, Any]) -> dict[str, Any]:
    status = _git("status", "--porcelain")
    return {
        "track": spec.track,
        "run": spec.name,
        "method": spec.method,
        "papers": list(spec.papers),
        "references": list(spec.references),
        "changes_from_paper": list(spec.changes_from_paper),
        "notes": spec.notes,
        "experiment_file": spec.experiment_file,
        "seed": spec.seed,
        "command": " ".join(sys.argv),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty_paths": status.splitlines() if status else [],
        "environment": environment(),
        **extra,
    }


def _sample(recovered: RecoveredSymbols, split: SequenceSplit) -> dict[str, np.ndarray]:
    """First ``SAMPLE_POSITIONS`` eval positions of row 0 (constellation figures)."""
    positions = np.flatnonzero(split.eval_mask[0])[:SAMPLE_POSITIONS]
    return {
        "positions": positions,
        "rx": split.rx[0][:, positions],
        "recovered": recovered.symbols[0][:, positions],
        "tx": split.tx[0][:, positions],
    }


def fit_gain(recovered: RecoveredSymbols, split: SequenceSplit) -> list[complex]:
    """Per-polarization unbiasing gain ``a = Σ y·x* / Σ |x|²`` over the evaluated positions.

    Called on the validation split only; the same gains are applied to test.
    """
    mask = recovered.coverage & split.eval_mask
    gains = []
    for pol in range(2):
        y = recovered.symbols[:, pol, :][mask].astype(np.complex128)
        x = split.tx[:, pol, :][mask].astype(np.complex128)
        gains.append(complex(np.sum(y * np.conj(x)) / np.sum(np.abs(x) ** 2)))
    return gains


def apply_gain(recovered: RecoveredSymbols, gains: list[complex]) -> RecoveredSymbols:
    """Divide each polarization by its gain (NaN outside coverage stays NaN)."""
    scale = np.asarray(gains, dtype=np.complex128)[None, :, None]
    symbols = (recovered.symbols / scale).astype(recovered.symbols.dtype)
    return RecoveredSymbols(symbols=symbols, coverage=recovered.coverage, meta=recovered.meta)


def gain_record(gains: list[complex]) -> dict[str, Any]:
    return {
        "fitted_on": "val",
        "X": {"re": gains[0].real, "im": gains[0].imag, "abs": abs(gains[0])},
        "Y": {"re": gains[1].real, "im": gains[1].imag, "abs": abs(gains[1])},
    }


def gains_from_record(record: dict[str, Any]) -> list[complex]:
    return [complex(record[p]["re"], record[p]["im"]) for p in ("X", "Y")]


def score(
    recovered: RecoveredSymbols, split: SequenceSplit, gains: list[complex], confidence: float
) -> tuple[dict[str, Any], dict[str, Any]]:
    """(gain-corrected metrics, raw metrics) of one split."""
    raw = evaluate(recovered, split, confidence=confidence)
    corrected = evaluate(apply_gain(recovered, gains), split, confidence=confidence)
    corrected["gain_correction"] = gain_record(gains)
    raw["gain_correction"] = None
    return corrected, raw


class RunContext:
    """Paths and shared objects of one run."""

    def __init__(self, spec: RunSpec, device: str) -> None:
        self.spec = spec
        self.device = device
        self.dir = spec.run_dir
        self.eval_cfg = load_evaluation_config(spec.evaluation)
        self.dataset_cfg = load_dataset_config(spec.dataset)
        self.handle: DatasetHandle | None = None

    def dataset(self) -> DatasetHandle:
        if self.handle is None:
            self.handle = generate_dataset(self.dataset_cfg, device=self.device)
            if self.spec.power_dbm not in self.handle.powers_dbm:
                raise ValueError(
                    f"power {self.spec.power_dbm} dBm is not in dataset {self.handle.dataset_id}"
                )
        return self.handle

    def load(self, split: str, **kwargs: Any) -> SequenceSplit:
        return self.dataset().load(self.spec.power_dbm, split, **kwargs)


def _benchmark(model: Equalizer, ctx: RunContext) -> dict[str, Any]:
    cfg = ctx.eval_cfg
    device = cfg.benchmark_device if torch.cuda.is_available() else "cpu"
    try:
        return benchmark.measure(
            model,
            device,
            precision=cfg.benchmark_precision,
            batch_positions=cfg.benchmark_batch_positions,
            warmup=cfg.benchmark_warmup,
            iters=cfg.benchmark_iters,
        )
    except (RuntimeError, ValueError) as exc:  # record, do not hide
        return {"error": f"{type(exc).__name__}: {exc}"}


def _run_learned(ctx: RunContext) -> dict[str, Any]:
    spec = ctx.spec
    model_file = load_model_file(str(spec.model_config))
    model_name = model_file["model"]
    model_cfg = {**model_file["config"], **spec.model_overrides}
    overrides = {"seed": spec.seed, "device": ctx.device, **spec.training_overrides}
    tcfg = load_training_config(spec.training, overrides)
    train, val = ctx.load("train"), ctx.load("val")

    def build() -> Equalizer:
        return build_model(model_name, model_cfg)

    selection = None
    original = original_run(spec.track, spec.name)
    if original:
        source = Path(original) / "lr_selection.json"
        prior = json.loads((outputs_root() / source).read_text())
        if (
            spec.lr_selection
            or tcfg.lr != prior["selected_lr"]
            or train.dataset_id != prior["dataset_id"]
            or spec.power_dbm != prior["power_dbm"]
            or tcfg.seed != prior["seed"]
        ):
            raise ValueError(f"fixed LR or run conditions disagree with {source}")
        _write_json(
            ctx.dir / "lr_selection.json",
            {
                "selection": f"fixed from {source}",
                "source": str(source),
                "selected_lr": tcfg.lr,
                "seed": tcfg.seed,
                "dataset_id": train.dataset_id,
                "power_dbm": spec.power_dbm,
                "trial_epochs": 0,
                "candidates": [],
                "schedule_epochs": tcfg.schedule_epochs,
            },
        )
    elif spec.lr_selection:
        selection = select_learning_rate(build, train, val, tcfg, ctx.dir)
        tcfg = selection.config
    seed_everything(tcfg.seed)
    result = Trainer(build(), train, val, tcfg, ctx.dir).fit()

    model, info = load_best(ctx.dir / "checkpoints" / "best.pt", map_location=ctx.device)
    reload_check, _ = verify_reload(model, info, val, device=ctx.device)
    if not reload_check["ok"]:
        raise RuntimeError(f"best.pt does not reproduce the logged validation MSE: {reload_check}")
    del train
    normalization = ScalarNormalization.from_dict(info["normalization"])

    def predict(split: SequenceSplit) -> RecoveredSymbols:
        return predict_split(
            model,
            split.inputs(),
            info["prediction_batch_positions"],
            normalization=normalization,
            device=ctx.device,
            pad_mode=info["pad_mode"],
            remainder=info["remainder"],
        )

    conf = ctx.eval_cfg.confidence
    val_rec = predict(val)
    gains = fit_gain(val_rec, val)
    val_metrics, val_raw = score(val_rec, val, gains, conf)
    del val
    test = ctx.load("test")  # loaded only now: weights and gains are fixed
    recovered = predict(test)
    test_metrics, test_raw = score(recovered, test, gains, conf)
    complexity = {**summarize(model), "benchmark": _benchmark(model, ctx)}
    return {
        "val": val_metrics,
        "test": test_metrics,
        "val_raw": val_raw,
        "test_raw": test_raw,
        "complexity": complexity,
        "sample": _sample(recovered, test),
        "resolved": {
            "model_file": str(spec.model_config),
            "model_file_sha256": _sha256(model_file_path(str(spec.model_config))),
            "model": model_name,
            "model_config": model_cfg,
            "model_metadata": {k: v for k, v in model_file.items() if k not in ("config",)},
            "training_config": tcfg.to_dict(),
            "lr_selection": None if selection is None else selection.candidates,
            "selected_lr": tcfg.lr,
            "train_result": result.to_dict(),
            "reload_check": reload_check,
        },
    }


def _run_dsp_only(ctx: RunContext) -> dict[str, Any]:
    conf = ctx.eval_cfg.confidence
    val = ctx.load("val")
    val_rec = dsp_only.recover(val.inputs())
    gains = fit_gain(val_rec, val)
    val_metrics, val_raw = score(val_rec, val, gains, conf)
    test = ctx.load("test")
    recovered = dsp_only.recover(test.inputs())
    test_metrics, test_raw = score(recovered, test, gains, conf)
    return {
        "val": val_metrics,
        "test": test_metrics,
        "val_raw": val_raw,
        "test_raw": test_raw,
        "complexity": {**dsp_only.complexity(), "lookahead_positions": 0},
        "sample": _sample(recovered, test),
        "resolved": {},
    }


def _run_linear(ctx: RunContext) -> dict[str, Any]:
    from optical_comm.baselines.linear import LinearFitConfig, fit_linear_equalizer, save_linear

    opts = dict(ctx.spec.method_options)
    cfg = LinearFitConfig(**opts)
    train, val = ctx.load("train"), ctx.load("val")
    model, norm, report = fit_linear_equalizer(train, val, cfg)
    save_linear(ctx.dir / "linear_equalizer.npz", model, norm, report)
    del train

    def run(split: SequenceSplit) -> RecoveredSymbols:
        return predict_split(
            model.to(ctx.device), split.inputs(), cfg.batch_positions,
            normalization=norm, device=ctx.device,
        )  # fmt: skip

    conf = ctx.eval_cfg.confidence
    val_rec = run(val)
    gains = fit_gain(val_rec, val)
    val_metrics, val_raw = score(val_rec, val, gains, conf)
    test = ctx.load("test")
    recovered = run(test)
    test_metrics, test_raw = score(recovered, test, gains, conf)
    return {
        "val": val_metrics,
        "test": test_metrics,
        "val_raw": val_raw,
        "test_raw": test_raw,
        "complexity": {**summarize(model), "benchmark": _benchmark(model, ctx)},
        "sample": _sample(recovered, test),
        "resolved": {"linear_fit": report, "linear_config": dict(opts)},
    }


def _dbp_recover(split: SequenceSplit, channel: Any, config: Any, device: str) -> RecoveredSymbols:
    """DBP + the channel's receiver DSP, in the dataset row layout (single carrier or OFDM)."""
    from optical_comm.baselines.dbp import dbp_rows

    if split.rx_predsp is None:
        raise ValueError(f"{split.split} split has no rx_predsp (store_rx_predsp)")
    rows = np.asarray(split.meta.get("row_frame", np.arange(split.rx.shape[0])))
    out = dbp_rows(split.rx_predsp, split.tx, rows, channel, config, device)
    symbols = np.where(split.eval_mask[:, None, :], out, np.nan).astype(np.complex64)
    return RecoveredSymbols(
        symbols=symbols,
        coverage=split.eval_mask.copy(),
        meta={
            "dataset_id": split.dataset_id,
            "split": split.split,
            "power_dbm": split.power_dbm,
            "method": "dbp",
        },
    )


def _ofdm_samples_per_data_symbol(channel: Any, symbols_per_frame: int) -> float:
    """DAC samples per data symbol of one polarization (training symbols, CP, pilots)."""
    o = channel.ofdm
    n_ofdm = symbols_per_frame // o.n_data  # data OFDM symbols S per frame
    return (o.training_symbols + n_ofdm) * o.symbol_samples / (n_ofdm * o.n_data)


def dbp_rmps(channel: Any, steps_per_span: int, sps: int, nfft: int = 1024) -> float:
    """Real multiplications per symbol, Hamgini et al. Eq. 9 convention (FFT size ``nfft``)."""
    return 4.0 * channel.fiber.n_spans * steps_per_span * sps * (2 * (math.log2(nfft) + 1) + 1)


def _run_dbp(ctx: RunContext) -> dict[str, Any]:
    from optical_comm.baselines.dbp import DbpConfig, frame_pairs, select_dbp_parameters
    from optical_comm.simulation.channels import load_channel
    from optical_comm.simulation.ofdm.config import OfdmChannelConfig

    opts = dict(ctx.spec.method_options)
    channel = load_channel(ctx.dataset_cfg.channel)
    ofdm = isinstance(channel, OfdmChannelConfig)
    base = DbpConfig(
        steps_per_span=int(opts["steps_per_span"]),
        sps=opts.get("sps"),
        intensity_bandwidth_ghz=opts.get("intensity_bandwidth_ghz"),
        xi=float(opts.get("xi", 1.0)),
    )
    val = ctx.load("val", load_rx_predsp=True)
    xi_grid = opts.get("xi_grid")
    bw_grid = opts.get("bandwidth_grid_ghz", [base.intensity_bandwidth_ghz])
    selection = None
    if xi_grid:
        if val.rx_predsp is None:
            raise ValueError("validation split has no rx_predsp (store_rx_predsp)")
        rows = np.asarray(val.meta.get("row_frame", np.arange(val.rx.shape[0])))
        frames = frame_pairs(val.rx_predsp, val.tx, rows, channel)
        selection = select_dbp_parameters(
            frames, channel, base, xi_grid, bw_grid, split="val",
            mask=None if ofdm else val.eval_mask[0], device=ctx.device,
        )  # fmt: skip
        config = selection.best
    else:
        config = base
    conf = ctx.eval_cfg.confidence
    val_rec = _dbp_recover(val, channel, config, ctx.device)
    gains = fit_gain(val_rec, val)
    val_metrics, val_raw = score(val_rec, val, gains, conf)
    del val
    test = ctx.load("test", load_rx_predsp=True)  # loaded only now: ξ, bandwidth, gains fixed
    recovered = _dbp_recover(test, channel, config, ctx.device)
    sps = config.sps or channel.signal.sps_store
    label = opts.get("label", f"dbp_{config.steps_per_span}stps")
    rmps = dbp_rmps(channel, config.steps_per_span, sps)
    if ofdm:  # Eq. 9 counts per DAC sample: scale to data symbols (CP, training, pilots)
        rmps *= _ofdm_samples_per_data_symbol(channel, ctx.dataset_cfg.symbols_per_frame)
    test_metrics, test_raw = score(recovered, test, gains, conf)
    for metrics in (val_metrics, val_raw, test_metrics, test_raw):
        metrics["method"] = label
    return {
        "val": val_metrics,
        "test": test_metrics,
        "val_raw": val_raw,
        "test_raw": test_raw,
        "complexity": {
            "method": label,
            "rmps_theoretical": rmps,
            "rmps_theoretical_per_pol_symbol": rmps,
            "rmps_unit": "per polarization symbol (Hamgini Eq. 9; NL exponent and intensity "
            "filter not counted)",
            "rmps_executed": None,
            "flops_per_symbol": None,
            "params": 0,
            "lookahead_positions": None,
            "notes": "RMPS after Hamgini et al. Eq. 9 with NFFT=1024 (overlap-save convention); "
            "this implementation uses whole-frame FFTs. Lookahead equals the channel memory.",
        },
        "sample": _sample(recovered, test),
        "resolved": {
            "dbp_config": config.to_dict(),
            "dbp_selection": None if selection is None else selection.to_dict(),
        },
    }


_METHODS = {
    "learned": _run_learned,
    "dsp_only": _run_dsp_only,
    "linear": _run_linear,
    "dbp": _run_dbp,
}


def status_of(spec: RunSpec) -> str | None:
    path = spec.run_dir / "run_status.json"
    if not path.is_file():
        return None
    return str(json.loads(path.read_text()).get("status"))


def run(spec: RunSpec, *, device: str = "auto", force: bool = False) -> dict[str, Any]:
    """Execute ``spec`` unless it already completed or hit the extended cap."""
    if status_of(spec) in ("complete", "capped") and not force:
        return json.loads((spec.run_dir / "run_status.json").read_text())
    if spec.run_dir.exists() and any(spec.run_dir.iterdir()):
        if not force:
            raise FileExistsError(
                f"{spec.run_dir} holds an unfinished run; inspect it and rerun with force=True"
            )
        stale = outputs_root() / ".stale" / spec.track / f"{spec.name}-{int(time.time())}"
        stale.parent.mkdir(parents=True, exist_ok=True)
        spec.run_dir.rename(stale)  # kept for inspection, outside the result tree
    run_dir = spec.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(device)
    started = _now()
    t0 = time.perf_counter()
    status_path = run_dir / "run_status.json"
    _write_json(status_path, {"status": "running", "started": started, "run": spec.name})
    with gpu_lock():
        try:
            ctx = RunContext(spec, device)
            out = _METHODS[spec.method](ctx)
        except Exception as exc:
            record = {
                "status": "failed",
                "started": started,
                "finished": _now(),
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            _write_json(status_path, record)
            raise
    handle = ctx.dataset()
    manifest = handle.path / "manifest.json"
    config = {
        "run": spec.to_dict(),
        "dataset_config": ctx.dataset_cfg.content(),
        "dataset_id": handle.dataset_id,
        "evaluation_config": dataclasses.asdict(ctx.eval_cfg),
        **out["resolved"],
    }
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(_jsonable(config), sort_keys=False, allow_unicode=True)
    )
    _write_json(run_dir / "metrics" / "val.json", out["val"])
    _write_json(run_dir / "metrics" / "test.json", out["test"])
    _write_json(run_dir / "metrics" / "val_raw.json", out["val_raw"])
    _write_json(run_dir / "metrics" / "test_raw.json", out["test_raw"])
    _write_json(run_dir / "complexity.json", out["complexity"])
    np.savez_compressed(run_dir / "predictions_sample.npz", **out["sample"])
    _write_json(
        run_dir / "provenance.json",
        provenance(
            spec,
            {
                "dataset_id": handle.dataset_id,
                "dataset_manifest": _relative(manifest),
                "dataset_manifest_sha256": _sha256(manifest),
                "device": device,
                "started": started,
                "finished": _now(),
                "wall_time_s": time.perf_counter() - t0,
            },
        ),
    )
    record = {
        "status": result_status(spec.track, config.get("train_result", {}).get("stop_reason")),
        "started": started,
        "finished": _now(),
        "run": spec.name,
        "test_q_db": out["test"]["q_db"],
        "test_ber": out["test"]["ber"]["total"]["ber"],
        "test_q_db_raw": out["test_raw"]["q_db"],
    }
    _write_json(status_path, record)
    return record
