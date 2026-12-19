"""Generate fixed datasets: one propagation per (power, split, frame), stored once.

``generate_dataset`` assigns every frame an independent
``SeedSequence(root_seed, spawn_key=(split_code, power_code, frame))`` -- the
child that ``SeedSequence(root_seed).spawn`` would produce at that tree position
-- calls the simulator once per frame, and stores each (power, split) as one HDF5
file. A re-run verifies stored content hashes instead of propagating again and
refuses to continue on any mismatch. The simulator follows the channel
(``simulation.channels.simulator_for``): ``simulate_frame`` for a single-carrier
channel, ``simulate_ofdm_frame`` (``[2, S, K]`` -> S rows of K subcarriers) for OFDM.

Regenerate from the command line::

    python -m optical_comm.data.generation --config configs/dataset/<name>.yaml
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import platform
import re
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import h5py
import numpy as np

import optical_comm
from optical_comm.data.dataset import DatasetHandle, split_relpath
from optical_comm.data.schema import SCHEMA_VERSION, SPLITS
from optical_comm.data.storage import (
    canonical_json,
    config_digest,
    default_dataset_root,
    describe_arrays,
    generation_lock,
    load_config_mapping,
    read_arrays,
    read_manifest,
    repo_root,
    verify_arrays,
    write_arrays,
    write_manifest,
)

SPLIT_CODES = {"train": 0, "val": 1, "test": 2}
_POWER_CODE_OFFSET = 1_000_000
_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


class ChannelLike(Protocol):
    def config_hash(self) -> str: ...

    def to_dict(self) -> dict[str, Any]: ...


class FrameLike(Protocol):
    """Read-only view of ``simulation.pipeline.FrameResult``."""

    @property
    def tx_bits(self) -> np.ndarray: ...

    @property
    def tx_symbols(self) -> np.ndarray: ...

    @property
    def rx_predsp(self) -> np.ndarray: ...

    @property
    def rx_dsp(self) -> np.ndarray: ...

    @property
    def meta(self) -> dict[str, Any]: ...


Simulator = Callable[..., FrameLike]


@dataclass(frozen=True)
class DatasetConfig:
    """Content-defining dataset settings (all fields enter ``dataset_id``)."""

    name: str
    channel: str
    launch_powers_dbm: tuple[float, ...]
    frames: Mapping[str, int]
    symbols_per_frame: int
    guard_symbols: int
    root_seed: int
    store_rx_predsp: tuple[str, ...] = ("val", "test")
    source: str | None = field(default=None, compare=False)

    def __post_init__(self) -> None:
        if not _NAME_RE.match(self.name):
            raise ValueError(f"dataset name {self.name!r} must match {_NAME_RE.pattern}")
        powers = tuple(float(p) + 0.0 for p in self.launch_powers_dbm)
        if len(set(powers)) != len(powers) or not powers:
            raise ValueError("launch_powers_dbm must be a non-empty list of distinct values")
        object.__setattr__(self, "launch_powers_dbm", powers)
        frames = {s: int(self.frames.get(s, 0)) for s in SPLITS}
        if set(self.frames) - set(SPLITS) or min(frames.values()) < 1:
            raise ValueError(f"frames must give at least one frame for each of {SPLITS}")
        object.__setattr__(self, "frames", frames)
        if self.guard_symbols < 0 or 2 * self.guard_symbols >= self.symbols_per_frame:
            raise ValueError("need 0 <= guard_symbols < symbols_per_frame / 2")
        stored = tuple(self.store_rx_predsp)
        if set(stored) - set(SPLITS):
            raise ValueError(f"store_rx_predsp entries must be in {SPLITS}")
        object.__setattr__(self, "store_rx_predsp", tuple(s for s in SPLITS if s in stored))

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any], source: str | None = None) -> DatasetConfig:
        known = {f.name for f in dataclasses.fields(cls)} - {"source"}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"unknown dataset config keys: {sorted(unknown)}")
        return cls(**dict(values), source=source)

    def content(self) -> dict[str, Any]:
        """JSON-ready description of everything that defines the stored content."""
        return {
            "name": self.name,
            "channel": self.channel,
            "launch_powers_dbm": list(self.launch_powers_dbm),
            "frames": dict(self.frames),
            "symbols_per_frame": self.symbols_per_frame,
            "guard_symbols": self.guard_symbols,
            "root_seed": self.root_seed,
            "store_rx_predsp": list(self.store_rx_predsp),
        }


def load_dataset_config(path_or_name: str | Path) -> DatasetConfig:
    """Load ``configs/dataset/<name>.yaml`` (or an explicit YAML path)."""
    values, path = load_config_mapping(path_or_name, "dataset")
    return DatasetConfig.from_mapping(values, source=str(path))


def dataset_id_for(cfg: DatasetConfig, channel: ChannelLike) -> str:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "dataset": cfg.content(),
        "channel_config_hash": channel.config_hash(),
    }
    return f"{cfg.name}-{config_digest(payload)}"


def frame_seed(root_seed: int, split: str, power_dbm: float, frame: int) -> np.random.SeedSequence:
    """Independent child seed for one frame, keyed by values rather than list order."""
    power_code = int(round(float(power_dbm) * 1000)) + _POWER_CODE_OFFSET
    if power_code < 0:
        raise ValueError(f"launch power {power_dbm} dBm is outside the seed key range")
    return np.random.SeedSequence(root_seed, spawn_key=(SPLIT_CODES[split], power_code, frame))


def frame_rows(frame: FrameLike, guard: int) -> dict[str, np.ndarray]:
    """Convert one frame to rows: ``[2, N]`` -> 1 row, ``[2, S, K]`` (OFDM) -> S rows."""
    tx, rx, bits = frame.tx_symbols, frame.rx_dsp, frame.tx_bits
    if tx.ndim not in (2, 3) or tx.shape[0] != 2:
        raise ValueError(f"tx_symbols must be [2, N] or [2, S, K], got {tx.shape}")
    if rx.shape != tx.shape or bits.shape[:-1] != tx.shape or bits.dtype != np.uint8:
        raise ValueError("rx_dsp/tx_bits shapes are inconsistent with tx_symbols")
    if tx.ndim == 2:
        tx, rx, bits = tx[None], rx[None], bits[None]
    else:
        tx, rx, bits = (np.moveaxis(a, 1, 0) for a in (tx, rx, bits))
    rows, _, n = tx.shape
    mask = np.zeros((rows, n), dtype=bool)
    mask[:, guard : n - guard] = True
    for name, array in (("tx_symbols", tx), ("rx_dsp", rx)):
        if not np.all(np.isfinite(array)):
            raise ValueError(f"simulator returned non-finite {name}")
    return {
        "rx": np.ascontiguousarray(rx, dtype=np.complex64),
        "tx": np.ascontiguousarray(tx, dtype=np.complex128),
        "tx_bits": np.ascontiguousarray(bits),
        "eval_mask": mask,
    }


def check_labels(tx_bits: np.ndarray, tx_symbols: np.ndarray) -> None:
    """Labels must be coherent: the Gray map of ``tx_bits`` equals ``tx_symbols``."""
    from optical_comm.simulation.transmitter.modulation import bits_to_symbols

    order = 2 ** tx_bits.shape[-1]
    mapped = np.asarray(bits_to_symbols(tx_bits, order))
    if mapped.shape != tx_symbols.shape or not np.allclose(mapped, tx_symbols, atol=1e-6):
        raise ValueError("tx_symbols are not the Gray mapping of tx_bits (label misalignment)")


def _git_state() -> dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *args], cwd=repo_root(), capture_output=True, text=True, check=True
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        return out.stdout.strip()

    status = run("status", "--porcelain")  # untracked, non-ignored files count as dirty
    return {
        "git_commit": run("rev-parse", "HEAD"),
        "git_dirty": bool(status) if status is not None else None,
    }


def _generator_info(device: str) -> dict[str, Any]:
    return {
        "package_version": optical_comm.__version__,
        **_git_state(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "h5py": h5py.__version__,
        "platform": platform.platform(),
        "device": device,
    }


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _regeneration_command(cfg: DatasetConfig) -> str:
    source = cfg.source or f"configs/dataset/{cfg.name}.yaml"
    try:
        source = str(Path(source).resolve().relative_to(repo_root()))
    except ValueError:
        pass
    return f"python -m optical_comm.data.generation --config {source}"


def _simulator_name(simulator: Simulator) -> str:
    return f"{simulator.__module__}.{getattr(simulator, '__qualname__', type(simulator).__name__)}"


def _json_default(value: Any) -> Any:
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"simulator meta value of type {type(value).__name__} is not JSON-able")


def _simulate_file(
    cfg: DatasetConfig,
    channel: ChannelLike,
    power: float,
    split: str,
    simulator: Simulator,
    device: str,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], str, float]:
    """Arrays of one file, per-frame seed records and the simulator meta (JSON text)."""
    started = time.perf_counter()
    parts: list[dict[str, np.ndarray]] = []
    predsp: list[np.ndarray] = []
    frames: list[dict[str, Any]] = []
    metas: list[dict[str, Any]] = []
    for index in range(cfg.frames[split]):
        seed = frame_seed(cfg.root_seed, split, power, index)
        t0 = time.perf_counter()
        result = simulator(channel, power, cfg.symbols_per_frame, seed=seed, device=device)
        elapsed = time.perf_counter() - t0
        shape = result.tx_symbols.shape
        if result.tx_symbols.ndim == 2 and shape[1] != cfg.symbols_per_frame:
            raise ValueError(f"simulator returned {shape[1]} symbols per frame")
        if result.tx_symbols.ndim == 3:  # OFDM [2, S, K]: S rows of K positions
            if shape[1] * shape[2] != cfg.symbols_per_frame:
                raise ValueError(f"simulator returned {shape[1]} x {shape[2]} symbols per frame")
            if 2 * cfg.guard_symbols >= shape[2]:
                raise ValueError(f"guard_symbols must be < {shape[2]} / 2 for OFDM rows")
        rows = frame_rows(result, cfg.guard_symbols)
        check_labels(np.asarray(result.tx_bits), np.asarray(result.tx_symbols))
        rows["row_frame"] = np.full(rows["tx"].shape[0], index, dtype=np.int32)
        parts.append(rows)
        if split in cfg.store_rx_predsp:
            predsp.append(np.asarray(result.rx_predsp, dtype=np.complex64))
        frames.append(
            {
                "frame": index,
                "seed_entropy": str(seed.entropy),
                "spawn_key": list(seed.spawn_key),
                "elapsed_s": round(elapsed, 3),
            }
        )
        metas.append(result.meta)
    arrays = {name: np.concatenate([p[name] for p in parts]) for name in parts[0]}
    if predsp:
        arrays["rx_predsp"] = np.stack(predsp)
    meta_json = json.dumps(metas, default=_json_default)
    return arrays, frames, meta_json, time.perf_counter() - started


def generate_dataset(
    dataset_cfg: DatasetConfig,
    *,
    root: Path | str | None = None,
    device: str = "cuda",
    simulator: Simulator | None = None,
    channel_loader: Callable[[str], ChannelLike] | None = None,
    log: Callable[[str], None] = print,
) -> DatasetHandle:
    """Generate (or verify and reuse) every file of a dataset; return its handle.

    Existing files are hash-verified and reused without propagation. A file that
    is recorded but missing is regenerated and must reproduce the recorded hashes.
    Any mismatch raises ``ValueError``.
    """
    if channel_loader is None:
        from optical_comm.simulation.channels import load_channel

        channel_loader = load_channel
    channel = channel_loader(dataset_cfg.channel)
    if simulator is None:  # simulate_frame, or simulate_ofdm_frame for an OFDM channel
        from optical_comm.simulation.channels import simulator_for

        simulator = simulator_for(channel)
    dataset_id = dataset_id_for(dataset_cfg, channel)
    dataset_dir = Path(root or default_dataset_root()) / dataset_id
    with generation_lock(dataset_dir):
        if (dataset_dir / "manifest.json").is_file():
            manifest = read_manifest(dataset_dir)
            if manifest.get("dataset_id") != dataset_id:
                raise ValueError(f"{dataset_dir}: manifest belongs to {manifest.get('dataset_id')}")
            if canonical_json(manifest["dataset_config"]) != canonical_json(dataset_cfg.content()):
                raise ValueError(f"{dataset_id}: stored dataset config differs from the request")
        else:
            manifest = {
                "schema_version": SCHEMA_VERSION,
                "dataset_id": dataset_id,
                "status": "incomplete",
                "dataset_config": dataset_cfg.content(),
                "channel": {
                    "name": dataset_cfg.channel,
                    "config_hash": channel.config_hash(),
                    "config": channel.to_dict(),
                },
                "seeding": {
                    "scheme": "SeedSequence(root_seed, spawn_key=(split_code, "
                    "round(power_dbm*1000)+1000000, frame))",
                    "root_seed": dataset_cfg.root_seed,
                    "split_codes": SPLIT_CODES,
                },
                "simulator": _simulator_name(simulator),
                "regeneration_command": _regeneration_command(dataset_cfg),
                "created_at": _now(),
                "generations": [],
                "files": {},
            }
        generation: dict[str, Any] | None = None
        for power in dataset_cfg.launch_powers_dbm:
            for split in SPLITS:
                rel = split_relpath(power, split)
                path = dataset_dir / rel
                recorded = manifest["files"].get(rel)
                if recorded is not None and path.is_file():
                    arrays, _ = read_arrays(path)
                    verify_arrays(arrays, recorded["arrays"], f"{dataset_id}/{rel}")
                    if set(arrays) != set(recorded["arrays"]):
                        raise ValueError(f"{dataset_id}/{rel}: stored arrays differ from manifest")
                    log(f"[{dataset_id}] verified {rel}")
                    continue
                if manifest["simulator"] != _simulator_name(simulator):
                    raise ValueError(
                        f"{dataset_id} was generated by {manifest['simulator']}, "
                        f"not {_simulator_name(simulator)}"
                    )
                if generation is None:
                    generation = {"started_at": _now(), **_generator_info(device)}
                    manifest["generations"].append(generation)
                arrays, frames, meta_json, elapsed = _simulate_file(
                    dataset_cfg, channel, power, split, simulator, device
                )
                described = describe_arrays(arrays)
                if recorded is not None:
                    if described != recorded["arrays"]:
                        raise ValueError(
                            f"{dataset_id}/{rel}: regenerated content differs from the manifest "
                            "(simulator or code changed, or non-deterministic propagation)"
                        )
                    log(f"[{dataset_id}] regenerated {rel} (hashes match)")
                attrs = {
                    "dataset_id": dataset_id,
                    "split": split,
                    "power_dbm": float(power),
                    "schema_version": SCHEMA_VERSION,
                    "frames_json": meta_json,
                }
                write_arrays(path, arrays, attrs)
                if recorded is None:
                    manifest["files"][rel] = {
                        "power_dbm": float(power),
                        "split": split,
                        "rows": int(arrays["rx"].shape[0]),
                        "positions": int(arrays["rx"].shape[2]),
                        "eval_positions": int(arrays["eval_mask"].sum()),
                        "arrays": described,
                        "frames": frames,
                        "elapsed_s": round(elapsed, 3),
                        "generated_at": _now(),
                    }
                    bits = int(arrays["tx_bits"].shape[-1])
                    manifest.setdefault("modulation", "gray_square_qam")
                    if manifest.setdefault("modulation_order", 2**bits) != 2**bits:
                        raise ValueError(f"{rel}: modulation order changed within the dataset")
                    log(f"[{dataset_id}] generated {rel} in {elapsed:.1f} s")
                manifest["updated_at"] = _now()
                write_manifest(dataset_dir, manifest)
        if generation is not None or manifest["status"] != "complete":
            manifest["status"] = "complete"
            if generation is not None:
                generation["finished_at"] = _now()
            manifest["updated_at"] = _now()
            write_manifest(dataset_dir, manifest)
    return DatasetHandle(dataset_id=dataset_id, path=dataset_dir, manifest=manifest)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", required=True, help="dataset YAML path or name")
    parser.add_argument("--root", default=None, help="dataset root (default: <checkout>/datasets)")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    handle = generate_dataset(load_dataset_config(args.config), root=args.root, device=args.device)
    print(f"{handle.dataset_id}\t{handle.path}")


if __name__ == "__main__":
    main()
