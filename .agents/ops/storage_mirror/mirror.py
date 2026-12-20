"""One-way, verified mirror of this checkout's stable files. Linux, Python 3.12."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import secrets
import shutil
import stat
import subprocess
import sys
import time
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import BinaryIO

ROOT = Path("/home/kamimura/projects/optical-comm-lab")
MOUNT = Path("/mnt/wsl/tennis-data")
BACKING = Path("/mnt/e")
TREES = ("datasets", "outputs")
MANIFEST = ".storage-mirror.json"
MIN_FREE = 20 * 1024**3
QUIET_NS = 600 * 10**9
FULL_INTERVAL_NS = 7 * 86400 * 10**9
DIR = os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW
READ = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_NOATIME


def mount_id(fd: int) -> str:
    # A bind mount can share st_dev with its parent but has a different mount ID.
    for line in Path(f"/proc/self/fdinfo/{fd}").read_text().splitlines():
        if line.startswith("mnt_id:"):
            return line.split()[1]
    raise RuntimeError("no mount ID for open directory")


def check_mount(fd: int) -> None:
    subprocess.run(["mountpoint", "-q", str(MOUNT)], check=True)
    result = subprocess.check_output(
        ["findmnt", "-rno", "SOURCE,FSTYPE,LABEL,FSROOT,ID", "--mountpoint", str(MOUNT)],
        text=True,
    ).split()
    if (
        len(result) != 5
        or not result[0].startswith("/dev/")
        or result[1:] != ["ext4", "tennis-data", "/", mount_id(fd)]
        or os.fstat(fd).st_dev == ROOT.stat().st_dev
    ):
        raise RuntimeError(f"expected the tennis-data ext4 volume at {MOUNT}, got {result}")


def require_space(fd: int, size: int) -> None:
    fs = os.fstatvfs(fd)
    if fs.f_bavail * fs.f_frsize < size + MIN_FREE:
        raise RuntimeError(f"insufficient free space on {MOUNT}")


@contextmanager
def anchor(path: Path):
    fd = os.open(path, DIR)
    try:
        if os.readlink(f"/proc/self/fd/{fd}") != str(path):
            raise RuntimeError(f"unexpected path or symlink in {path}")
        yield fd
    finally:
        os.close(fd)


@contextmanager
def directory(base: int, path: Path, *, create: bool = False, noatime: bool = False):
    """Keep every lookup relative to the pinned volume, even after a lazy unmount."""
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe directory: {path}")
    fd = os.dup(base)
    try:
        expected = mount_id(base)
        flags = DIR | os.O_NOATIME if noatime else DIR
        for name in path.parts:
            try:
                child = os.open(name, flags, dir_fd=fd)
            except FileNotFoundError:
                if not create:
                    raise
                require_space(fd, 4096)
                os.mkdir(name, 0o700, dir_fd=fd)
                os.fsync(fd)
                child = os.open(name, flags, dir_fd=fd)
            os.close(fd)
            fd = child
            if mount_id(fd) != expected:
                raise RuntimeError(f"nested mount in {path}")
        yield fd
    finally:
        os.close(fd)


def info_at(parent: int, name: str) -> os.stat_result | None:
    try:
        return os.stat(name, dir_fd=parent, follow_symlinks=False)
    except FileNotFoundError:
        return None


def signature(info: os.stat_result | None):
    if info is None:
        return None
    return (
        info.st_dev,
        info.st_ino,
        info.st_ctime_ns,
        info.st_mtime_ns,
        info.st_size,
        info.st_mode,
    )


def unchanged(before, after, path):
    if signature(before) != signature(after):
        raise RuntimeError(f"changed during cycle: {path}")


@contextmanager
def reading(base: int, path: Path, expected: os.stat_result):
    with directory(base, path.parent) as parent:
        with os.fdopen(os.open(path.name, READ, dir_fd=parent), "rb") as stream:
            unchanged(expected, os.fstat(stream.fileno()), path)
            if not stat.S_ISREG(expected.st_mode) or mount_id(stream.fileno()) != mount_id(parent):
                raise RuntimeError(f"not a regular file on this volume: {path}")
            yield stream
            unchanged(expected, info_at(parent, path.name), path)


def excluded(path: Path) -> bool:
    parts = path.parts
    return len(parts) > 1 and (
        (parts[0] == "outputs" and parts[1] == "forward")
        or (parts[0] == "datasets" and parts[1].startswith("fwd_"))
    )


@dataclass
class Inventory:
    files: dict[Path, os.stat_result] = field(default_factory=dict)
    skipped: dict[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    statuses: dict[Path, os.stat_result] = field(default_factory=dict)

    def scan(self, base: int, cutoff: int | None = None):
        """cutoff=None inventories E:, including retained files with no D: counterpart."""
        for name in TREES:
            self._visit(base, Path(name), cutoff)

    def _visit(self, parent: int, path: Path, cutoff: int | None):
        if excluded(path):
            self.skipped["excluded"].append(str(path))
            return
        if path.name.endswith(".lock"):  # Includes .lock and .gpu.lock. Never even stat them.
            self.skipped["lock"].append(str(path))
            return
        info = info_at(parent, path.name)
        if info is None:
            return
        if stat.S_ISLNK(info.st_mode):
            self.skipped["symlink"].append(str(path))
        elif stat.S_ISDIR(info.st_mode):
            with directory(parent, Path(path.name), noatime=cutoff is not None) as child:
                if cutoff is not None and not self._ready(child, path):
                    return
                for name in sorted(os.listdir(child)):
                    self._visit(child, path / name, cutoff)
        elif not stat.S_ISREG(info.st_mode):
            self.skipped["special"].append(str(path))
        elif cutoff is not None and info.st_mtime_ns > cutoff:
            self.skipped["recent"].append(str(path))
        else:
            self.files[path] = info

    def _ready(self, fd: int, path: Path) -> bool:
        if path.parts[0] != "outputs":
            return True
        # The runner writes outputs/<track>/<run>, moving replaced runs under .stale/.
        # Qualification and analysis trees contain ordinary files without a run status.
        parts = path.parts[1:]
        if parts[:1] == (".stale",):
            parts = parts[1:]
        marker = Path("run_status.json")
        info = info_at(fd, marker.name)
        if info is None:
            if len(parts) != 2 or parts[0] in {"qualification", "analysis"}:
                return True
            reason = "missing_status"
        elif stat.S_ISLNK(info.st_mode):
            self.skipped["symlink"].append(str(path / marker))
            reason = "invalid_status"
        elif not stat.S_ISREG(info.st_mode):
            reason = "invalid_status"
        else:
            try:
                with reading(fd, marker, info) as stream:
                    value = json.load(stream)
            except ValueError:
                value = None
            status = value.get("status") if isinstance(value, dict) else None
            if status in ("complete", "failed", "capped"):
                self.statuses[path] = info
                return True
            reason = "running" if status == "running" else "invalid_status"
        self.skipped[reason].append(str(path))
        return False

    def blocked(self) -> set[Path]:
        return {Path(name) for names in self.skipped.values() for name in names}


def metadata(info: os.stat_result) -> dict:
    return {"size": info.st_size, "mtime_ns": info.st_mtime_ns, "mode": stat.S_IMODE(info.st_mode)}


def digest(stream: BinaryIO) -> str:
    return hashlib.file_digest(stream, "sha256").hexdigest()


def hash_file(base: int, path: Path, info: os.stat_result) -> str:
    with reading(base, path, info) as stream:
        return digest(stream)


@contextmanager
def publication(base: int, path: Path, old: os.stat_result | None, size: int):
    """Publish only after the caller has synced and checked the private temporary."""
    require_space(base, size)
    with directory(base, path.parent, create=True) as parent:
        name = ".mirror-" + secrets.token_hex(16)
        fd = os.open(name, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=parent)
        with os.fdopen(fd, "w+b") as stream:
            try:
                yield stream
                unchanged(os.fstat(fd), info_at(parent, name), name)
                unchanged(old, info_at(parent, path.name), path)
                os.replace(name, path.name, src_dir_fd=parent, dst_dir_fd=parent)
                os.fsync(parent)
            except BaseException:
                remaining = info_at(parent, name)
                if remaining is not None and os.path.samestat(os.fstat(fd), remaining):
                    os.unlink(name, dir_fd=parent)
                raise


def copy_file(src: int, dst: int, path: Path, local: Inventory, old: os.stat_result | None) -> str:
    info = local.files[path]
    with publication(dst, path, old, info.st_size) as temp:
        with reading(src, path, info) as source:
            checksum = hashlib.sha256()
            while block := source.read(1024 * 1024):
                temp.write(block)
                checksum.update(block)
            temp.flush()
            fd = temp.fileno()
            os.fchmod(fd, stat.S_IMODE(info.st_mode))
            os.utime(fd, ns=(info.st_atime_ns, info.st_mtime_ns))
            os.fsync(fd)
            temp.seek(0)
            if digest(temp) != checksum.hexdigest() or metadata(os.fstat(fd)) != metadata(info):
                raise RuntimeError(f"temporary copy failed verification: {path}")
        for ancestor in path.parents:
            if ancestor in local.statuses:
                with directory(src, ancestor) as run:
                    unchanged(local.statuses[ancestor], info_at(run, "run_status.json"), ancestor)
    return checksum.hexdigest()


def load_manifest(dst: int | None):
    info = info_at(dst, MANIFEST) if dst is not None else None
    if info is None:
        return None, 0, {}
    with reading(dst, Path(MANIFEST), info) as stream:
        data = json.load(stream)
    if (
        not isinstance(data, dict)
        or data.get("version") != 1
        or not isinstance(data.get("last_full_ns"), int)
        or not isinstance(data.get("files"), dict)
    ):
        raise ValueError("unknown mirror manifest format")
    records = {}
    for name, record in data["files"].items():
        path = Path(name)
        if (
            len(path.parts) < 2
            or path.parts[0] not in TREES
            or ".." in path.parts
            or str(path) != name
            or excluded(path)
            or any(part.endswith(".lock") for part in path.parts)
        ):
            raise ValueError(f"invalid manifest path: {name}")
        if (
            not isinstance(record, dict)
            or any(not isinstance(record.get(k), int) for k in ("size", "mtime_ns", "mode"))
            or not isinstance(record.get("sha256"), str)
            or not re.fullmatch("[0-9a-f]{64}", record["sha256"])
        ):
            raise ValueError(f"invalid manifest record: {name}")
        records[path] = record
    return info, data["last_full_ns"], records


def save_manifest(dst, old, now, last_full, records):
    data = {
        "version": 1,
        "cycle_ns": now,
        "last_full_ns": last_full,
        "files": {str(path): record for path, record in records.items()},
    }
    payload = (json.dumps(data, sort_keys=True, indent=2) + "\n").encode()
    with publication(dst, Path(MANIFEST), old, len(payload)) as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def verify_record(dst, remote, path, record):
    info = remote.files.get(path)
    if info is None or {**metadata(info), "sha256": hash_file(dst, path, info)} != record:
        raise RuntimeError(f"mirror missing or verification failed: {path}")


def covered(path: Path, skipped: set[Path]) -> bool:
    return path in skipped or any(parent in skipped for parent in path.parents)


def cycle(src, mount, dst, remote, manifest, *, dry_run, full):
    previous, last_full, records = manifest
    now = time.time_ns()
    full = full or not last_full or now < last_full or now - last_full >= FULL_INTERVAL_NS
    local = Inventory()
    local.scan(src, now - QUIET_NS)
    skipped_d = local.blocked()
    skipped_e = remote.blocked()
    missing = [
        str(path)
        for path in sorted(remote.files.keys() - local.files.keys())
        if not covered(path, skipped_d)
    ]
    copies = []
    compare = []
    newer = []
    summary = {name: {"files": 0, "bytes": 0} for name in TREES}
    for path, info in local.files.items():
        if covered(path, skipped_e):
            continue
        old = remote.files.get(path)
        if old and old.st_mtime_ns > info.st_mtime_ns:
            newer.append(str(path))
        elif old and metadata(old) == metadata(info):
            record = records.get(path)
            if full or not record or not metadata(info).items() <= record.items():
                compare.append(path)
        else:
            copies.append(path)
            counts = summary[path.parts[0]]
            counts["files"] += 1
            counts["bytes"] += info.st_size

    report = {
        "dry_run": dry_run,
        "full": full,
        "copy": summary,
        "compare": len(compare),
        "skipped_d": local.skipped,
        "skipped_e": remote.skipped,
        "missing_on_d": missing,
        "newer_on_e": newer,
    }
    if dry_run:
        return report

    needed = sum(entry["bytes"] for entry in summary.values())
    require_space(mount, needed)
    if BACKING.is_mount() and shutil.disk_usage(BACKING).free < needed + MIN_FREE:
        raise RuntimeError(f"insufficient free space on {BACKING}")

    if full:
        # Keep evidence for retained E: files, even while D: is missing or busy.
        for path in records.keys() - set(copies) - set(compare):
            verify_record(dst, remote, path, records[path])
    for path in compare:
        info = local.files[path]
        checksum = hash_file(src, path, info)
        record = records.get(path)
        if record and metadata(info).items() <= record.items() and record["sha256"] != checksum:
            raise RuntimeError(f"D: content disagrees with recorded SHA-256: {path}")
        if hash_file(dst, path, remote.files[path]) != checksum:
            raise RuntimeError(f"same metadata but different contents: {path}")
        records[path] = {**metadata(info), "sha256": checksum}
    with ExitStack() as stack:
        target = dst
        if target is None:
            target = stack.enter_context(directory(mount, ROOT.relative_to("/"), create=True))
        for path in copies:
            checksum = copy_file(src, target, path, local, remote.files.get(path))
            records[path] = {**metadata(local.files[path]), "sha256": checksum}
        save_manifest(target, previous, now, now if full else last_full, records)
    return {**report, "records": len(records)}


def run(command: str, *, dry_run: bool = False, full: bool = False) -> dict:
    with anchor(ROOT) as src, anchor(MOUNT) as mount, ExitStack() as stack:
        check_mount(mount)
        # A read-only directory fd works before the first cycle and needs no lock file.
        try:
            fcntl.flock(src, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("mirror cycle or verification already active") from exc
        try:
            dst = stack.enter_context(directory(mount, ROOT.relative_to("/")))
        except FileNotFoundError:
            dst = None
        remote = Inventory()
        if dst is not None:
            remote.scan(dst)
        manifest = load_manifest(dst)
        if command == "verify":
            previous, _, records = manifest
            if previous is None:
                raise RuntimeError("no mirror manifest")
            for path, record in records.items():
                verify_record(dst, remote, path, record)
            return {
                "verified": len(records),
                "unrecorded": sorted(map(str, remote.files.keys() - records.keys())),
                "skipped_e": remote.skipped,
            }
        if command != "cycle":
            raise ValueError(f"unknown operation: {command}")
        return cycle(src, mount, dst, remote, manifest, dry_run=dry_run, full=full)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sync = commands.add_parser("cycle", help="copy eligible changes and update the manifest")
    sync.add_argument("--dry-run", action="store_true", help="only report the plan")
    sync.add_argument("--full", action="store_true", help="also re-hash unchanged D: and E: files")
    commands.add_parser("verify", help="re-hash the E: manifest entries, without writing")
    try:
        report = run(**vars(parser.parse_args()))
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"storage mirror: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
