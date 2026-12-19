"""Read fixed datasets: ``load_split`` and the :class:`DatasetHandle` returned by generation."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from optical_comm.data.schema import SPLITS, SequenceSplit, power_key
from optical_comm.data.storage import (
    default_dataset_root,
    read_arrays,
    read_manifest,
    verify_arrays,
)

_LABELLED = ("rx", "tx", "tx_bits", "eval_mask", "row_frame")


def split_relpath(power_dbm: float, split: str) -> str:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    return f"{power_key(power_dbm)}/{split}.h5"


def load_split(
    dataset_id: str,
    power_dbm: float,
    split: str,
    *,
    root: Path | str | None = None,
    load_rx_predsp: bool = False,
    verify: bool = True,
) -> SequenceSplit:
    """Load one split, checking dataset identity and (by default) content hashes.

    Raises ``ValueError`` when the manifest, the file attributes or the array
    hashes disagree with the requested ``dataset_id``, power or split.
    """
    dataset_dir = Path(root or default_dataset_root()) / dataset_id
    manifest = read_manifest(dataset_dir)
    if manifest.get("dataset_id") != dataset_id:
        raise ValueError(
            f"dataset_id mismatch: directory {dataset_id!r} holds manifest for "
            f"{manifest.get('dataset_id')!r}"
        )
    rel = split_relpath(power_dbm, split)
    entry = manifest.get("files", {}).get(rel)
    if entry is None:
        raise FileNotFoundError(f"{dataset_id}: {rel} is not recorded in the manifest")
    names = list(_LABELLED)
    if load_rx_predsp:
        if "rx_predsp" not in entry["arrays"]:
            raise ValueError(f"{dataset_id}: {rel} was generated without rx_predsp")
        names.append("rx_predsp")
    path = dataset_dir / rel
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing; regenerate with: {manifest.get('regeneration_command')}"
        )
    arrays, attrs = read_arrays(path, names)
    for key, expected in (("dataset_id", dataset_id), ("split", split)):
        if attrs.get(key) != expected:
            raise ValueError(f"{path}: attribute {key}={attrs.get(key)!r}, expected {expected!r}")
    if float(attrs.get("power_dbm", np.nan)) != float(power_dbm):
        raise ValueError(f"{path}: power {attrs.get('power_dbm')} != requested {power_dbm}")
    if verify:
        verify_arrays(arrays, entry["arrays"], f"{dataset_id}/{rel}")
    meta: dict[str, Any] = {
        "dataset_id": dataset_id,
        "split": split,
        "power_dbm": float(power_dbm),
        "file": rel,
        "modulation": manifest["modulation"],
        "modulation_order": int(manifest["modulation_order"]),
        "row_frame": arrays["row_frame"].astype(int).tolist(),
        "array_sha256": {name: info["sha256"] for name, info in entry["arrays"].items()},
        "channel_config_hash": manifest["channel"]["config_hash"],
        "guard_symbols": int(manifest["dataset_config"]["guard_symbols"]),
        "simulator": manifest["simulator"],
        "frames": json.loads(attrs.get("frames_json", "[]")),
    }
    return SequenceSplit(
        rx=arrays["rx"].astype(np.complex64, copy=False),
        tx=arrays["tx"].astype(np.complex64),
        tx_bits=arrays["tx_bits"],
        eval_mask=arrays["eval_mask"].astype(bool, copy=False),
        rx_predsp=arrays.get("rx_predsp"),
        meta=meta,
    )


@dataclass(frozen=True)
class DatasetHandle:
    """A generated dataset: its id, directory and manifest."""

    dataset_id: str
    path: Path
    manifest: Mapping[str, Any]

    @property
    def root(self) -> Path:
        return self.path.parent

    @property
    def powers_dbm(self) -> list[float]:
        return [float(p) for p in self.manifest["dataset_config"]["launch_powers_dbm"]]

    def load(self, power_dbm: float, split: str, **kwargs: Any) -> SequenceSplit:
        return load_split(self.dataset_id, power_dbm, split, root=self.root, **kwargs)
