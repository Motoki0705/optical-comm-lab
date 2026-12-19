"""On-disk layout of fixed datasets: HDF5 payloads, content hashes and the manifest.

Layout (see ``docs/dataset/README.md``)::

    <root>/<dataset_id>/manifest.json           tracked by git
    <root>/<dataset_id>/p<power>/<split>.h5      ignored by git, regenerable
    <root>/<dataset_id>/.lock                    advisory generation lock

Every array is hashed with SHA256 over a small JSON header (dtype, shape) followed
by its C-ordered bytes, so a hash identifies content independent of HDF5 metadata.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from omegaconf import OmegaConf

MANIFEST_NAME = "manifest.json"
DATASET_ROOT_ENV = "NLC_DATASET_ROOT"


def repo_root() -> Path:
    """Checkout root (``src/optical_comm/data/storage.py`` -> three levels up)."""
    return Path(__file__).resolve().parents[3]


def default_dataset_root() -> Path:
    """``$NLC_DATASET_ROOT`` if set, else ``<checkout>/datasets``."""
    env = os.environ.get(DATASET_ROOT_ENV)
    return Path(env) if env else repo_root() / "datasets"


def load_config_mapping(path_or_name: str | Path, kind: str) -> tuple[dict[str, Any], Path]:
    """Mapping from a YAML path, or from ``configs/<kind>/<name>.yaml`` given a name."""
    path = Path(path_or_name)
    if not path.is_file():
        path = repo_root() / "configs" / kind / f"{path_or_name}.yaml"
    values = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
    if not isinstance(values, dict):
        raise ValueError(f"{path} must contain a mapping")
    return {str(k): v for k, v in values.items()}, path


def array_sha256(array: np.ndarray) -> str:
    array = np.ascontiguousarray(array)
    header = json.dumps({"dtype": array.dtype.str, "shape": list(array.shape)}, sort_keys=True)
    digest = hashlib.sha256(header.encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def describe_arrays(arrays: Mapping[str, np.ndarray]) -> dict[str, dict[str, Any]]:
    return {
        name: {"sha256": array_sha256(a), "dtype": a.dtype.str, "shape": list(a.shape)}
        for name, a in sorted(arrays.items())
    }


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def config_digest(obj: Any, length: int = 12) -> str:
    return hashlib.sha256(canonical_json(obj).encode()).hexdigest()[:length]


def _atomic_target(path: Path) -> Path:
    return path.with_name(f".{path.name}.tmp-{os.getpid()}")


def write_arrays(path: Path, arrays: Mapping[str, np.ndarray], attrs: Mapping[str, Any]) -> None:
    """Write arrays to an HDF5 file atomically (temporary file, then rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _atomic_target(path)
    try:
        # libver="latest" allows attributes above 64 KiB (per-frame simulator meta).
        with h5py.File(tmp, "w", track_order=True, libver="latest") as handle:
            for key, value in attrs.items():
                handle.attrs[key] = value
            for name, array in arrays.items():
                handle.create_dataset(name, data=np.ascontiguousarray(array), track_times=False)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def read_arrays(
    path: Path, names: list[str] | None = None
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with h5py.File(path, "r") as handle:
        keys = list(handle.keys()) if names is None else names
        arrays = {name: handle[name][()] for name in keys}
        attrs = {key: _plain(value) for key, value in handle.attrs.items()}
    return arrays, attrs


def _plain(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return value.decode()
    return value


def verify_arrays(
    arrays: Mapping[str, np.ndarray], recorded: Mapping[str, Mapping[str, Any]], where: str
) -> None:
    """Raise ``ValueError`` unless every array matches its recorded SHA256."""
    for name, array in arrays.items():
        if name not in recorded:
            raise ValueError(f"{where}: array {name!r} is not recorded in the manifest")
        actual = array_sha256(array)
        if actual != recorded[name]["sha256"]:
            raise ValueError(
                f"{where}: content hash mismatch for {name!r} "
                f"(manifest {recorded[name]['sha256'][:12]}, file {actual[:12]})"
            )


def read_manifest(dataset_dir: Path) -> dict[str, Any]:
    path = dataset_dir / MANIFEST_NAME
    if not path.is_file():
        raise FileNotFoundError(f"no dataset manifest at {path}")
    return json.loads(path.read_text())


def write_manifest(dataset_dir: Path, manifest: Mapping[str, Any]) -> None:
    path = dataset_dir / MANIFEST_NAME
    tmp = _atomic_target(path)
    try:
        tmp.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


@contextlib.contextmanager
def generation_lock(dataset_dir: Path) -> Iterator[None]:
    """Exclusive, non-blocking advisory lock so two generators never interleave."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    with open(dataset_dir / ".lock", "a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"dataset {dataset_dir.name} is being generated elsewhere") from exc
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)
