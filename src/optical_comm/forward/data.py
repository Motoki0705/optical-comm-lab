"""Fixed teacher data of the forward study: every span's input and pre-EDFA output.

For each (launch power, split, frame) the precise SSFM of :class:`ForwardLink`
propagates the frame once and records ``x_k`` (span input) and ``y_k`` (span
output before the EDFA, without the new ASE) for every span ``k``, the field
after the last EDFA (``x_rx``) and the transmitted bits and symbols. Splits are
fixed per transmitted frame before anything is windowed: all spans, windows and
power variants of one frame belong to one split.

Seeds follow :func:`optical_comm.data.generation.frame_seed` (value-keyed
``SeedSequence(root_seed, spawn_key=(split, power, frame))``) with a root seed of
its own, so the frames are independent of the compensation datasets. For
test-only power sweeps, shared_test_frames fixes the power key to zero.
For paired paper runs, test_root_seed overrides only the test stream,
with power key zero. Training and validation keep their own root and power.
Storage, hashing and locking reuse :mod:`optical_comm.data.storage`: payloads are
ignored HDF5 files, the manifest (seeds, SHA-256 of every array, git state and
the regeneration command) is tracked. Re-running verifies and reuses files; a
missing file is regenerated and must reproduce its recorded hashes.

Layout: ``datasets/<dataset_id>/p<power>/<split>.h5`` with

* ``x``, ``y``: complex64 ``[F, S, 2, n]`` (``S`` spans, ``n = N * sps_sim``), sqrt(W)
* ``x_rx``: complex64 ``[F, 2, n]`` after the last EDFA and its ASE
* ``tx_symbols``: complex128 ``[F, 2, N]``; ``tx_bits``: uint8 ``[F, 2, N, b]``

Single-polarization channels store zeros in Y of the fields and one row of
symbols and bits, ``[F, 1, N]`` and ``[F, 1, N, b]``. ``symbols`` of an OFDM split counts
DAC samples (``n = N * sps_sim`` as above), and the labels are the data subcarriers only.
The symbols of an intensity-modulated channel are its transmitted intensities from 0 to 1.

A split may name the spans that it keeps (``store_spans: [1, 3]``, zero-based). ``S`` is
then their number, in that order. All spans before the last one are still propagated.
``x[:, 0]`` need then not be the launch, nor ``y[:, -1]`` the end of the link, so
:func:`load_span_split` returns them only to callers that ask for partial spans.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import json
import platform
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch

import optical_comm
from optical_comm.data.generation import check_labels, frame_seed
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
from optical_comm.forward import intensity
from optical_comm.forward.link import ForwardLink
from optical_comm.forward.single_polarization import (
    channel_from_dict,
    intensity_levels,
    polarizations,
)
from optical_comm.simulation.channels import AnyChannelConfig
from optical_comm.simulation.config import load_channel_config
from optical_comm.simulation.pipeline import simulate_frame

SCHEMA_VERSION = 1
SPLITS = ("train", "val", "test")
CONFIG_KIND = "forward/dataset"
ARRAYS = ("x", "y", "x_rx", "tx_symbols", "tx_bits")
# What supports the teacher of each number of polarizations, for the manifest.
TEACHER_CHECK = {
    1: "single polarization, so not compared with simulate_frame: "
    "tests/forward/test_single_polarization.py checks it against an independent scalar split step",
    2: "bit-identical to simulate_frame",
}
FRAME_TOLERANCE = 1e-5  # largest difference of the received samples, relative to their RMS


def teacher_check(cfg: ForwardDatasetConfig, channel: AnyChannelConfig) -> str:
    rows = polarizations(channel)
    if cfg.check_spans is None or rows == 1:
        return TEACHER_CHECK[rows]
    return (
        f"frame 0 of each file compared with simulate_frame after span {cfg.check_spans} of "
        f"{channel.fiber.n_spans} only: equal bits, and received samples before the DSP within "
        f"{FRAME_TOLERANCE:g} of their RMS"
    )


def smooth_length(n: int) -> bool:
    """Only the prime factors 2, 3, 5 and 7, so that every FFT of a frame stays fast."""
    if n < 1:
        return False
    for prime in (2, 3, 5, 7):
        while n % prime == 0:
            n //= prime
    return n == 1


@dataclass(frozen=True)
class SplitSpec:
    """Frames, frame length and launch powers of one split."""

    frames: int
    symbols: int
    powers_dbm: tuple[float, ...]
    # False: keep only x_rx, symbols and bits (counting-only tests). A tuple: only these spans.
    store_spans: bool | tuple[int, ...] = True

    def __post_init__(self) -> None:
        powers = tuple(float(p) + 0.0 for p in self.powers_dbm)
        if not powers or len(set(powers)) != len(powers):
            raise ValueError("powers_dbm must be a non-empty list of distinct values")
        # WDM needs N * spacing / rate to be an integer, which 2^k cannot give for every grid.
        if self.frames < 1 or self.symbols < 1024 or not smooth_length(self.symbols):
            raise ValueError(
                "need frames >= 1 and symbols >= 1024 without prime factors other than 2, 3, 5, 7"
            )
        object.__setattr__(self, "powers_dbm", powers)
        if not isinstance(self.store_spans, bool):
            kept = tuple(self.store_spans)
            ascending = all(type(k) is int for k in kept) and list(kept) == sorted(set(kept))
            if not kept or not ascending or kept[0] < 0:
                raise ValueError("store_spans needs a boolean or ascending zero-based spans")
            object.__setattr__(self, "store_spans", kept)

    def spans(self, n_spans: int) -> tuple[int, ...]:
        """Zero-based spans whose fields the files keep, for a link of ``n_spans``."""
        if isinstance(self.store_spans, bool):
            return tuple(range(n_spans)) if self.store_spans else ()
        if self.store_spans[-1] >= n_spans:
            raise ValueError(f"store_spans {self.store_spans} outside a link of {n_spans} spans")
        return self.store_spans


@dataclass(frozen=True)
class ForwardDatasetConfig:
    """Content-defining settings (every field except ``source`` enters the id)."""

    name: str
    channel: str
    root_seed: int
    splits: Mapping[str, SplitSpec]
    source: str | None = field(default=None, compare=False)
    shared_test_frames: bool = False  # identical bits and ASE across powers for generalization

    test_root_seed: int | None = None
    check_spans: int | None = None  # spans of frame 0 to repeat with simulate_frame, None: all

    def __post_init__(self) -> None:
        if not self.splits or set(self.splits) - set(SPLITS):
            raise ValueError(f"splits must be a non-empty subset of {SPLITS}")
        if not isinstance(self.shared_test_frames, bool):
            raise ValueError("shared_test_frames must be boolean")
        if self.shared_test_frames and set(self.splits) != {"test"}:
            raise ValueError("shared frames require a test-only dataset")

        if self.test_root_seed is not None and (
            type(self.test_root_seed) is not int
            or self.test_root_seed < 0
            or self.shared_test_frames
            or "test" not in self.splits
        ):
            raise ValueError("test_root_seed needs a nonnegative integer and a separate test split")

        if self.check_spans is not None and (
            type(self.check_spans) is not int
            or self.check_spans < 1
            or not all(spec.store_spans is True for spec in self.splits.values())
        ):
            raise ValueError("check_spans needs a positive integer and stored span fields")

    def seed_root(self, split: str) -> int:
        if split == "test" and self.test_root_seed is not None:
            return self.test_root_seed
        return self.root_seed

    def seed_power(self, power: float, split: str = "test") -> float:
        """Only the seed key is shared. The simulator always sees the actual power."""
        paired = split == "test" and self.test_root_seed is not None
        return 0.0 if self.shared_test_frames or paired else power

    @classmethod
    def from_mapping(
        cls, values: Mapping[str, Any], source: str | None = None
    ) -> ForwardDatasetConfig:
        known = {f.name for f in dataclasses.fields(cls)} - {"source"}
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"unknown forward dataset keys: {sorted(unknown)}")
        splits = {
            name: SplitSpec(
                int(s["frames"]),
                int(s["symbols"]),
                tuple(s["powers_dbm"]),
                s.get("store_spans", True),
            )
            for name, s in dict(values["splits"]).items()
        }
        return cls(
            str(values["name"]),
            str(values["channel"]),
            int(values["root_seed"]),
            splits,
            source,
            shared_test_frames=values.get("shared_test_frames", False),
            test_root_seed=values.get("test_root_seed"),
            check_spans=values.get("check_spans"),
        )

    def content(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "channel": self.channel,
            "root_seed": self.root_seed,
            **({"test_root_seed": self.test_root_seed} if self.test_root_seed is not None else {}),
            # Preserve the content hash of all existing datasets.
            **({"shared_test_frames": True} if self.shared_test_frames else {}),
            **({"check_spans": self.check_spans} if self.check_spans is not None else {}),
            "splits": {
                name: {
                    "frames": spec.frames,
                    "symbols": spec.symbols,
                    "powers_dbm": list(spec.powers_dbm),
                    "store_spans": spec.store_spans
                    if isinstance(spec.store_spans, bool)
                    else list(spec.store_spans),
                }
                for name, spec in sorted(self.splits.items())
            },
        }

    def files(self) -> list[tuple[float, str]]:
        """``(power, split)`` of every file, in generation order."""
        return [(p, s) for s in SPLITS if s in self.splits for p in self.splits[s].powers_dbm]


def load_forward_dataset_config(path_or_name: str | Path) -> ForwardDatasetConfig:
    values, path = load_config_mapping(path_or_name, CONFIG_KIND)
    return ForwardDatasetConfig.from_mapping(values, source=str(path))


def dataset_id_for(cfg: ForwardDatasetConfig, channel: AnyChannelConfig) -> str:
    payload = {
        "schema_version": SCHEMA_VERSION,
        "kind": "forward_span_teacher",
        "dataset": cfg.content(),
        "channel_hash": channel.config_hash(),
    }
    return f"{cfg.name}-{config_digest(payload)}"


def power_dir(power_dbm: float) -> str:
    text = f"{power_dbm:+.3f}".rstrip("0")
    return f"p{text}0dBm" if text.endswith(".") else f"p{text}dBm"


def _git_state() -> dict[str, Any]:
    def run(*args: str) -> str | None:
        try:
            out = subprocess.run(
                ["git", *args], cwd=repo_root(), capture_output=True, text=True, check=True
            )
        except (OSError, subprocess.CalledProcessError):
            return None
        return out.stdout.strip()

    status = run("status", "--porcelain", "--", "src", "configs/forward")
    return {
        "git_commit": run("rev-parse", "HEAD"),
        "git_dirty_src": bool(status) if status is not None else None,
    }


def _seed_record(seed: np.random.SeedSequence) -> dict[str, Any]:
    return {"entropy": str(seed.entropy), "spawn_key": [int(k) for k in seed.spawn_key]}


def checked_frame_seeds(
    frames: object,
    root_seed: int,
    split: str,
    power_dbm: float,
    n_frames: int,
    *,
    seed_power_dbm: float,
) -> list[np.random.SeedSequence]:
    """Check the whole file before replaying any noise. Array hashes omit these records."""
    key = f"{power_dir(power_dbm)}/{split}.h5"
    key += f" (seed power {seed_power_dbm:g} dBm)"
    if not isinstance(frames, list) or len(frames) != n_frames:
        raise ValueError(f"{key}: expected {n_frames} frame seed records")
    seeds = []
    for index, record in enumerate(frames):
        seed = frame_seed(root_seed, split, seed_power_dbm, index)
        expected = {"frame": index, "seed": _seed_record(seed)}
        # JSON comparison also distinguishes booleans and floats from integer indices.
        if canonical_json(record) != canonical_json(expected):
            raise ValueError(f"{key}: frame {index} number or seed mismatch")
        seeds.append(seed)
    return seeds


def simulate_teacher_frame(
    channel: AnyChannelConfig,
    power_dbm: float,
    n_symbols: int,
    seed: np.random.SeedSequence,
    device: str,
    *,
    spans: Sequence[int],
) -> dict[str, np.ndarray]:
    """One frame: ``x``/``y`` ``[S, 2, n]`` of ``spans``, ``x_rx`` ``[2, n]``, symbols and bits."""
    link = ForwardLink.build(channel, power_dbm, n_symbols, device)
    bits, symbols, x0 = link.launch(seed)
    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []

    def record(index: int, x: torch.Tensor, y: torch.Tensor) -> None:
        if index in spans:
            xs.append(x.cpu().numpy().astype(np.complex64))
            ys.append(y.cpu().numpy().astype(np.complex64))

    x_rx = link.propagate(x0, seed, on_span=record)
    part: dict[str, np.ndarray] = {}
    if spans:
        part.update(x=np.stack(xs), y=np.stack(ys))
    part.update(
        x_rx=x_rx.cpu().numpy().astype(np.complex64),
        tx_symbols=symbols.astype(np.complex128),
        tx_bits=bits,
    )
    return part


def _simulate_file(
    cfg: ForwardDatasetConfig, channel: AnyChannelConfig, power: float, split: str, device: str
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], dict[str, Any]]:
    spec = cfg.splits[split]
    spans = spec.spans(channel.fiber.n_spans)
    arrays: dict[str, np.ndarray] = {}
    frames: list[dict[str, Any]] = []
    started = time.perf_counter()
    for index in range(spec.frames):
        seed = frame_seed(cfg.seed_root(split), split, cfg.seed_power(power, split), index)
        part = simulate_teacher_frame(channel, power, spec.symbols, seed, device, spans=spans)
        if not all(np.all(np.isfinite(part[k])) for k in ("x", "y", "x_rx") if k in part):
            raise ValueError(f"non-finite field in {split} frame {index} at {power} dBm")
        same = intensity.check_labels if intensity_levels(channel) else check_labels
        same(part["tx_bits"], part["tx_symbols"])
        # Fill the final buffers directly so stacking never doubles the file's memory.
        if index == 0:
            arrays = {k: np.empty((spec.frames, *a.shape), dtype=a.dtype) for k, a in part.items()}
        for name in arrays:
            arrays[name][index] = part[name]
        del part
        frames.append({"frame": index, "seed": _seed_record(seed)})
    link = ForwardLink.build(channel, power, spec.symbols, device)
    seed0 = frame_seed(cfg.seed_root(split), split, cfg.seed_power(power, split), 0)
    check = _check_frame(link, seed0, arrays, f"{split} {power} dBm", cfg.check_spans)
    info = {
        "frames": frames,
        "steps_per_span": int(link.steps.size),
        "simulate_frame_check": check,
        "runtime_s": time.perf_counter() - started,
    }
    return arrays, frames, info


def _check_frame(
    link: ForwardLink,
    seed: np.random.SeedSequence,
    arrays: dict[str, np.ndarray],
    where: str,
    spans: int | None = None,
) -> dict[str, Any]:
    """Cross-check frame 0 against the shared frame simulator (same seed, same device).

    With ``spans``, a link of only the first spans is repeated: bits, launch, the split steps,
    gain and ASE of the same seed. The later spans apply the same map again."""
    if link.polarizations == 1:
        if any(np.any(arrays[k][..., 1, :]) for k in ("x", "y", "x_rx") if k in arrays):
            raise ValueError(f"{where}: Y is not zero in a single-polarization teacher")
        return {
            "skipped": "simulate_frame launches both polarizations",
            "y_is_zero": True,
            "note": "tests/forward/test_single_polarization.py compares the scalar link with "
            "an independent split step",
        }
    power, n_symbols, device = link.launch_power_dbm, link.n_symbols, str(link.device)
    channel, received, stored = link.channel, arrays["x_rx"][0], "x_rx"
    if spans is not None:
        stored = f"the compared field, x of span {spans + 1},"
        channel = channel.with_overrides({"fiber": {"n_spans": spans}})
        received = arrays["x"][0, spans]  # after the gain and ASE of the span before
    reference = simulate_frame(channel, power, n_symbols, seed, device=device)
    rx_predsp = link.receive(received.astype(np.complex128))
    bits_equal = bool(np.array_equal(reference.tx_bits, arrays["tx_bits"][0]))
    max_diff = float(np.max(np.abs(reference.rx_predsp - rx_predsp)))
    rms = float(np.sqrt(np.mean(np.abs(reference.rx_predsp) ** 2)))
    check = {
        "frame": 0,
        "tx_bits_equal": bits_equal,
        "rx_predsp_max_abs_diff": max_diff,
        "rx_predsp_rms": rms,
        "note": f"{stored} is stored as complex64; simulate_frame keeps complex128 to the "
        "front-end",
        **({} if spans is None else {"spans_checked": spans, "n_spans": link.n_spans}),
    }
    if not bits_equal or max_diff > FRAME_TOLERANCE * rms:
        raise ValueError(f"{where} frame 0 does not match simulate_frame: {check}")
    return check


@dataclass(frozen=True)
class SpanSplit:
    """Read-only arrays of one (power, split) file and its metadata."""

    x: np.ndarray
    y: np.ndarray
    x_rx: np.ndarray
    tx_symbols: np.ndarray
    tx_bits: np.ndarray
    meta: dict[str, Any]

    @property
    def n_frames(self) -> int:
        return int(self.meta["n_frames"])

    def frame_seeds(self) -> list[np.random.SeedSequence]:
        """Recheck mutable metadata before evaluation and use only reconstructed seeds."""
        return checked_frame_seeds(
            self.meta["frames"],
            self.meta["root_seed"],
            self.meta["split"],
            self.meta["power_dbm"],
            self.n_frames,
            seed_power_dbm=0.0 if self.meta["shared_test_frames"] else self.meta["power_dbm"],
        )

    @property
    def n_spans(self) -> int:
        return int(self.meta["n_spans"])

    @property
    def n_symbols(self) -> int:
        """Frame length of the link. The labels of an OFDM frame are fewer."""
        return int(self.meta.get("n_symbols", self.tx_symbols.shape[-1]))


def generate(
    cfg: ForwardDatasetConfig,
    *,
    root: Path | str | None = None,
    device: str = "cuda",
    log: Callable[[str], None] = print,
    channel: AnyChannelConfig | None = None,
    regenerate: str | None = None,
    file_lock: Callable[[], AbstractContextManager[Any]] = contextlib.nullcontext,
    step_check: Mapping[str, Any] | None = None,
) -> str:
    """Generate, or verify and reuse, every file; return the dataset id.

    ``file_lock`` is entered around the propagation of each file (the shared GPU
    lock for CUDA runs), so the GPU is released between files. ``step_check`` is
    the passing record of ``forward.teacher_steps``, stored before the first file.
    """
    if channel is None:
        channel = load_channel_config(cfg.channel)
    elif channel.name != cfg.channel:
        raise ValueError("resolved channel does not match dataset.channel")
    if cfg.check_spans is not None and cfg.check_spans >= channel.fiber.n_spans:
        raise ValueError("check_spans must be shorter than the link")
    for spec in cfg.splits.values():
        spec.spans(channel.fiber.n_spans)  # fail before the first file
    dataset_id = dataset_id_for(cfg, channel)
    dataset_dir = Path(root or default_dataset_root()) / dataset_id
    with generation_lock(dataset_dir):
        manifest_path = dataset_dir / "manifest.json"
        if manifest_path.is_file():
            manifest = read_manifest(dataset_dir)
            if manifest.get("dataset_id") != dataset_id:
                raise ValueError(f"{dataset_dir}: manifest belongs to {manifest.get('dataset_id')}")
            if manifest["config"] != cfg.content():
                raise ValueError(f"{dataset_dir}: manifest dataset config mismatch")
        else:
            manifest = {
                "dataset_id": dataset_id,
                "schema_version": SCHEMA_VERSION,
                "kind": "forward_span_teacher",
                "config": cfg.content(),
                "channel": channel.to_dict(),
                "channel_hash": channel.config_hash(),
                "seed_rule": "SeedSequence(root_seed, spawn_key=(split_code, power_code, frame)); "
                "split_code train=0 val=1 test=2; power_code=round(1000 P)+1000000",
                "teacher": "precise SSFM of forward.link.ForwardLink "
                f"({teacher_check(cfg, channel)}); "
                "y_k is the span output before its EDFA, without new ASE",
                "regenerate": regenerate
                or "python -m optical_comm.forward.data --config " + _relative(cfg.source),
                "files": {},
            }
            if cfg.shared_test_frames:
                manifest["seed_rule"] += "; P=0 for all test powers (shared bits and ASE)"
            if cfg.test_root_seed is not None:
                manifest["seed_rule"] += "; test only uses test_root_seed and P=0"
        if step_check is not None and manifest.get("step_check") != step_check:
            manifest["step_check"] = step_check
            write_manifest(dataset_dir, manifest)
        for power, split in cfg.files():
            key = f"{power_dir(power)}/{split}.h5"
            path = dataset_dir / key
            recorded = manifest["files"].get(key)
            if key in manifest["files"]:
                checked_frame_seeds(
                    recorded.get("frames"),
                    cfg.seed_root(split),
                    split,
                    power,
                    cfg.splits[split].frames,
                    seed_power_dbm=cfg.seed_power(power, split),
                )
            if path.is_file() and recorded:
                arrays, _ = read_arrays(path)
                verify_arrays(arrays, recorded["arrays"], str(path))
                del arrays
                log(f"verified {key}")
                continue
            log(f"generating {key} on {device}")
            with file_lock():
                arrays, _, info = _simulate_file(cfg, channel, power, split, device)
            described = describe_arrays(arrays)
            if recorded:
                verify_arrays(arrays, recorded["arrays"], f"regenerated {path}")
            attrs = {
                "dataset_id": dataset_id,
                "split": split,
                "power_dbm": power,
                "schema_version": SCHEMA_VERSION,
            }
            write_arrays(path, arrays, attrs)
            del arrays
            manifest["files"][key] = {
                "split": split,
                "power_dbm": power,
                "arrays": described,
                **info,
                "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
                "generator": {
                    "package_version": optical_comm.__version__,
                    **_git_state(),
                    "python": sys.version.split()[0],
                    "numpy": np.__version__,
                    "torch": torch.__version__,
                    "h5py": h5py.__version__,
                    "platform": platform.platform(),
                    "device": device,
                    "device_name": torch.cuda.get_device_name(0)
                    if device.startswith("cuda")
                    else "cpu",
                },
            }
            write_manifest(dataset_dir, manifest)
            log(f"wrote {key} ({info['runtime_s']:.1f} s)")
    return dataset_id


def _relative(source: str | None) -> str:
    if source is None:
        return "<config>"
    try:
        return str(Path(source).resolve().relative_to(repo_root()))
    except ValueError:
        return source


def load_span_split(
    dataset_id: str,
    power_dbm: float,
    split: str,
    *,
    root: Path | str | None = None,
    verify: bool = True,
    arrays: Sequence[str] = ARRAYS,
    partial_spans: bool = False,
) -> SpanSplit:
    """Read one file; check the id, split, power and (by default) every array hash.

    ``x`` and ``y`` of a file that keeps only some spans need ``partial_spans=True``. Row ``i``
    is then span ``meta["stored_spans"][i]``.
    """
    dataset_dir = Path(root or default_dataset_root()) / dataset_id
    manifest = read_manifest(dataset_dir)
    key = f"{power_dir(float(power_dbm))}/{split}.h5"
    if manifest.get("dataset_id") != dataset_id or key not in manifest["files"]:
        raise ValueError(f"{dataset_id}: no file {key} in the manifest")
    cfg = ForwardDatasetConfig.from_mapping(manifest["config"])
    if dataset_id_for(cfg, channel_from_dict(manifest["channel"])) != dataset_id:
        raise ValueError(f"{dataset_id}: manifest dataset config mismatch")
    n_frames = cfg.splits[split].frames
    checked_frame_seeds(
        manifest["files"][key].get("frames"),
        cfg.seed_root(split),
        split,
        power_dbm,
        n_frames,
        seed_power_dbm=cfg.seed_power(power_dbm, split),
    )
    n_spans = int(manifest["channel"]["fiber"]["n_spans"])
    stored = cfg.splits[split].spans(n_spans)
    if 0 < len(stored) < n_spans and not partial_spans and {"x", "y"} & set(arrays):
        raise ValueError(
            f"{dataset_id}/{key} keeps only the zero-based spans {stored} of {n_spans}, "
            "so its x and y need partial_spans=True"
        )
    data, attrs = read_arrays(dataset_dir / key, list(arrays))
    if attrs.get("dataset_id") != dataset_id or attrs.get("split") != split:
        raise ValueError(f"{key}: file attributes do not match {dataset_id}/{split}")
    if float(attrs.get("power_dbm", "nan")) != float(power_dbm):
        raise ValueError(f"{key}: power attribute {attrs.get('power_dbm')} != {power_dbm}")
    recorded = manifest["files"][key]["arrays"]
    if verify:
        verify_arrays(data, recorded, str(dataset_dir / key))
    for value in data.values():
        value.setflags(write=False)
    empty = np.empty(0, dtype=np.complex64)
    meta = {
        "dataset_id": dataset_id,
        "split": split,
        "power_dbm": float(power_dbm),
        "channel": manifest["config"]["channel"],
        "channel_hash": manifest["channel_hash"],
        "root_seed": cfg.seed_root(split),
        "shared_test_frames": cfg.shared_test_frames
        or (split == "test" and cfg.test_root_seed is not None),
        "n_frames": n_frames,
        "frames": manifest["files"][key]["frames"],
        "steps_per_span": manifest["files"][key]["steps_per_span"],
        "n_spans": n_spans,
        "stored_spans": stored,
        "n_symbols": cfg.splits[split].symbols,
        # Verified above. The dataset id covers the settings only, not the arrays.
        "sha256": {name: recorded[name]["sha256"] for name in data} if verify else {},
    }
    return SpanSplit(
        x=data.get("x", empty),
        y=data.get("y", empty),
        x_rx=data.get("x_rx", empty),
        tx_symbols=data.get("tx_symbols", empty),
        tx_bits=data.get("tx_bits", np.empty(0, dtype=np.uint8)),
        meta=meta,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--config", required=True, help="configs/forward/dataset/<name>.yaml or a path"
    )
    parser.add_argument("--root", default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    cfg = load_forward_dataset_config(args.config)
    lock: Callable[[], AbstractContextManager[Any]] = contextlib.nullcontext
    if args.device.startswith("cuda"):
        from optical_comm.experiments.runner import gpu_lock  # shared outputs/.gpu.lock

        lock = gpu_lock
    dataset_id = generate(cfg, root=args.root, device=args.device, file_lock=lock)
    print(json.dumps({"dataset_id": dataset_id}))


if __name__ == "__main__":
    main()
