"""Exercise the operational CLI on private trees, with no real mount or unit required."""

import fcntl
import hashlib
import importlib
import json
import os
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

OLD = 1_700_000_000_123_456_789
PAYLOAD = "datasets/a/power/train.h5"


def write(path: Path, data=b"payload", mtime=OLD):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    os.utime(path, ns=(mtime, mtime))
    return path


@pytest.fixture
def tool(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / ".agents/ops"))
    module = importlib.import_module("storage_mirror.mirror")
    for key in ("ROOT", "MOUNT", "BACKING"):
        path = tmp_path / key
        path.mkdir()
        monkeypatch.setattr(module, key, path)
    monkeypatch.setattr(module, "MIN_FREE", 0)
    return module


@pytest.fixture
def trees(tool, monkeypatch):
    monkeypatch.setattr(tool, "check_mount", lambda fd: None)
    return tool.ROOT, tool.MOUNT / tool.ROOT.relative_to("/")


def test_dry_run_copy_manifest_and_verify(trees, tool):
    src, dst = trees
    payload = write(src / PAYLOAD)
    payload.chmod(0o640)
    (src / "datasets/alias.npz").hardlink_to(payload)
    write(src / "outputs/progress.csv", b"csv")
    plan = tool.run("cycle", dry_run=True)
    assert plan["copy"] == {
        "datasets": {"files": 2, "bytes": 14},
        "outputs": {"files": 1, "bytes": 3},
    }
    assert not list(tool.MOUNT.iterdir())
    with pytest.raises(RuntimeError, match="no mirror manifest"):
        tool.run("verify")

    assert tool.run("cycle")["copy"] == plan["copy"]
    target = dst / PAYLOAD
    assert target.read_bytes() == b"payload"
    assert target.stat().st_mtime_ns == OLD
    assert stat.S_IMODE(target.stat().st_mode) == 0o640
    assert not target.samefile(dst / "datasets/alias.npz")
    assert not target.samefile(payload)
    manifest = json.loads((dst / tool.MANIFEST).read_text())
    assert manifest["files"][PAYLOAD] == {
        "mtime_ns": OLD,
        "size": 7,
        "mode": 0o640,
        "sha256": hashlib.sha256(b"payload").hexdigest(),
    }
    assert tool.run("verify")["verified"] == 3


def test_run_boundaries_locks_and_quiet_interval(trees, tool, monkeypatch):
    src, dst = trees
    now = OLD + tool.QUIET_NS
    monkeypatch.setattr(tool.time, "time_ns", lambda: now)
    for name in ("running", "missing", "bad", "complete"):
        run = src / "outputs/paper_reproduction" / name
        write(run / "checkpoints/best.pt")
        if name != "missing":
            status = b"{" if name == "bad" else json.dumps({"status": name}).encode()
            write(run / "run_status.json", status)
    write(src / "outputs/.stale/track/run/log")
    write(src / "outputs/qualification/channel/checks.json")
    write(src / "outputs/progress.md", mtime=OLD + 1)
    locks = ["outputs/.gpu.lock", "datasets/a/.lock", "datasets/b/other.lock"]
    for name in locks:
        write(src / name)

    original = tool.info_at

    def guarded(parent, name):
        assert not name.endswith(".lock")
        return original(parent, name)

    monkeypatch.setattr(tool, "info_at", guarded)
    result = tool.run("cycle")
    assert sorted(result["skipped_d"]["lock"]) == sorted(locks)
    assert result["skipped_d"]["recent"] == ["outputs/progress.md"]
    assert result["skipped_d"]["running"] == ["outputs/paper_reproduction/running"]
    assert len(result["skipped_d"]["missing_status"]) == 2
    assert result["skipped_d"]["invalid_status"] == ["outputs/paper_reproduction/bad"]
    assert (dst / "outputs/qualification/channel/checks.json").is_file()
    assert (dst / "outputs/paper_reproduction/complete/checkpoints/best.pt").is_file()
    assert result["records"] == 3

    write(src / "outputs/paper_reproduction/running/run_status.json", b'{"status":"capped"}')
    monkeypatch.setattr(tool.time, "time_ns", lambda: now + 1)
    assert tool.run("cycle")["records"] == 6
    assert (dst / "outputs/progress.md").is_file()


def test_forward_mirror(trees, tool):
    src, dst = trees
    forward = Path("outputs/forward")
    teacher = Path("datasets/fwd_teacher")
    unmarked = [
        teacher / "p+0.0dBm/train.h5",
        forward / "common/physics/linear/p+0.0dBm/metrics.json",
        forward / "common/tmp/check.json",
        forward / "common/run_log.md",
        forward / "reference/fwd_teacher/p+0.0dBm/bulk/symbols_dbp.npz",
        forward / "inputs/config.yaml",
    ]
    for path in unmarked:
        write(src / path)
    write(src / teacher / ".lock")
    for status in ("running", "unknown", "complete", "failed", "capped"):
        run = forward / "common" / status
        write(src / run / "run_status.json", json.dumps({"status": status}).encode())
        write(src / run / "p+0.0dBm/metrics.json")

    report = tool.run("cycle")
    assert report["skipped_d"] == {
        "lock": ["datasets/fwd_teacher/.lock"],
        "running": ["outputs/forward/common/running"],
        "invalid_status": ["outputs/forward/common/unknown"],
    }
    assert not (dst / teacher / ".lock").exists()
    for path in unmarked:
        assert (dst / path).read_bytes() == b"payload"
    for status in ("running", "unknown"):
        assert not (dst / forward / "common" / status).exists()
    for status in ("complete", "failed", "capped"):
        assert (dst / forward / "common" / status / "p+0.0dBm/metrics.json").is_file()
    assert tool.run("verify")["verified"] == len(unmarked) + 6


def test_symlinks_on_both_sides_and_nonregular_files(trees, tool, tmp_path):
    src, dst = trees
    outside = write(tmp_path / "other-project/data")
    write(src / PAYLOAD)
    (src / "datasets/link").symlink_to(outside)
    (src / "datasets/dir").symlink_to(outside.parent)
    os.mkfifo(src / "datasets/pipe")
    run = src / "outputs/common_comparison/run"
    write(run / "log")
    (run / "run_status.json").symlink_to(outside)
    (dst / "datasets").mkdir(parents=True)
    (dst / "datasets/a").symlink_to(outside.parent)
    skipped = tool.run("cycle")
    assert len(skipped["skipped_d"]["symlink"]) == 3
    assert skipped["skipped_d"]["special"] == ["datasets/pipe"]
    assert skipped["skipped_e"]["symlink"] == ["datasets/a"]
    assert skipped["records"] == 0
    assert list(outside.parent.iterdir()) == [outside]
    assert outside.read_bytes() == b"payload"


def test_newer_and_missing_files_are_retained(trees, tool):
    src, dst = trees
    payload = write(src / PAYLOAD)
    tool.run("cycle")
    payload.unlink()
    extra = write(dst / "outputs/extra")
    report = tool.run("cycle", full=True)
    assert report["missing_on_d"] == [PAYLOAD, "outputs/extra"]
    assert tool.run("verify")["unrecorded"] == ["outputs/extra"]
    assert extra.read_bytes() == b"payload"
    write(payload, b"stale", OLD - 1)
    assert tool.run("cycle")["newer_on_e"] == [PAYLOAD]
    assert (dst / PAYLOAD).read_bytes() == b"payload"
    assert tool.run("verify")["verified"] == 1


def test_replace_only_after_fsync_and_readback(trees, tool, monkeypatch):
    src, dst = trees
    write(src / PAYLOAD, b"old")
    tool.run("cycle")
    old = (dst / PAYLOAD).stat()
    manifest = (dst / tool.MANIFEST).read_bytes()
    write(src / PAYLOAD, b"new", OLD + 1)
    synced = set()
    fsync = os.fsync

    def sync(fd):
        fsync(fd)
        synced.add(os.fstat(fd).st_ino)

    def corrupt(stream):
        assert os.fstat(stream.fileno()).st_ino in synced
        assert stream.read() == b"new"
        assert (dst / PAYLOAD).read_bytes() == b"old"
        return "0" * 64

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", sync)
        patch.setattr(tool, "digest", corrupt)
        with pytest.raises(RuntimeError, match="failed verification"):
            tool.run("cycle")
    assert (dst / PAYLOAD).stat().st_ino == old.st_ino
    assert (dst / tool.MANIFEST).read_bytes() == manifest
    assert sorted((dst / PAYLOAD).parent.iterdir()) == [dst / PAYLOAD]
    tool.run("cycle")
    assert (dst / PAYLOAD).read_bytes() == b"new"
    assert (dst / PAYLOAD).stat().st_ino != old.st_ino
    assert tool.run("verify")["verified"] == 1


@pytest.mark.parametrize("changed", ["source", "destination", "status"])
def test_concurrent_changes_cancel_publication(trees, tool, monkeypatch, changed):
    src, dst = trees
    run = Path("outputs/common_comparison/model")
    marker = write(src / run / "run_status.json", b'{"status":"complete"}')
    source = write(src / run / "best.pt", b"old")
    target = dst / run / "best.pt"
    tool.run("cycle")
    write(source, b"new", OLD + 1)
    digest = tool.digest

    def race(stream):
        result = digest(stream)
        if changed == "source":
            write(source, b"busy", OLD + 2)
        elif changed == "status":
            write(marker, b'{"status":"running"}', OLD + 2)
        else:
            write(target, b"newer", OLD + 2)
        return result

    monkeypatch.setattr(tool, "digest", race)
    with pytest.raises(RuntimeError, match="changed during cycle"):
        tool.run("cycle")
    assert target.read_bytes() == (b"newer" if changed == "destination" else b"old")


def test_incremental_and_weekly_full_check(trees, tool, monkeypatch):
    src, dst = trees
    write(src / PAYLOAD)
    now = OLD + tool.QUIET_NS
    monkeypatch.setattr(tool.time, "time_ns", lambda: now)
    tool.run("cycle")
    with monkeypatch.context() as patch:
        patch.setattr(tool, "digest", lambda stream: pytest.fail("unexpected read"))
        assert not tool.run("cycle")["full"]
    write(src / PAYLOAD, b"changed")
    assert tool.run("verify")["verified"] == 1  # verify only needs E:
    now += tool.FULL_INTERVAL_NS
    with pytest.raises(RuntimeError, match="SHA-256"):
        tool.run("cycle")
    assert (dst / PAYLOAD).read_bytes() == b"payload"


def test_corruption_with_identical_size_and_mtime(trees, tool):
    src, dst = trees
    write(src / PAYLOAD)
    tool.run("cycle")
    write(dst / PAYLOAD, b"changed")
    with pytest.raises(RuntimeError, match=PAYLOAD):
        tool.run("verify")
    with pytest.raises(RuntimeError, match=PAYLOAD):
        tool.run("cycle", full=True)


def test_interrupted_cycle_requires_matching_hashes_to_rebuild_record(trees, tool):
    src, dst = trees
    write(src / PAYLOAD)
    write(dst / PAYLOAD, b"changed")
    with pytest.raises(RuntimeError, match="different contents"):
        tool.run("cycle")
    assert not (dst / tool.MANIFEST).exists()
    write(dst / PAYLOAD)
    assert tool.run("cycle")["compare"] == 1
    assert tool.run("verify")["verified"] == 1


def test_mountpoint_failure_prevents_first_write(tool, monkeypatch):
    def unmounted(command, check):
        assert command == ["mountpoint", "-q", str(tool.MOUNT)] and check
        raise subprocess.CalledProcessError(32, command)

    monkeypatch.setattr(subprocess, "run", unmounted)
    with pytest.raises(subprocess.CalledProcessError):
        tool.run("cycle")
    assert not list(tool.MOUNT.iterdir())


@pytest.mark.parametrize("label", ["ext4 other", "tmpfs tennis-data", ""])
def test_wrong_filesystem_is_refused_before_mkdir(tool, monkeypatch, label):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: None)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: f"/dev/sdx {label} / 99")
    monkeypatch.setattr(tool, "mount_id", lambda fd: "99")
    # Model a distinct E: device so the type/label check has to reject the mount.
    with monkeypatch.context() as patch:
        patch.setattr(os, "fstat", lambda fd: SimpleNamespace(st_dev=-1))
        with pytest.raises(RuntimeError, match="tennis-data"):
            tool.run("cycle")
    assert not list(tool.MOUNT.iterdir())


def test_exclusive_lock_and_capacity_guard(trees, tool, monkeypatch):
    src, dst = trees
    write(src / PAYLOAD)
    with tool.anchor(src) as fd:
        fcntl.flock(fd, fcntl.LOCK_EX)
        with pytest.raises(RuntimeError, match="already active"):
            tool.run("cycle")
    monkeypatch.setattr(tool, "MIN_FREE", 1 << 60)
    with pytest.raises(RuntimeError, match="free space"):
        tool.run("cycle")
    assert not dst.exists()


def test_mirror_ancestor_link_cannot_redirect_writes(trees, tool, tmp_path):
    src, dst = trees
    write(src / PAYLOAD)
    sibling = tmp_path / "sibling"
    sibling.mkdir()
    dst.parent.mkdir(parents=True)
    dst.symlink_to(sibling, target_is_directory=True)
    with pytest.raises(OSError):
        tool.run("cycle")
    assert not list(sibling.iterdir())


def test_invalid_manifest_never_selects_another_tree(trees, tool):
    src, dst = trees
    write(src / PAYLOAD)
    tool.run("cycle")
    manifest = dst / tool.MANIFEST
    data = json.loads(manifest.read_text())
    data["files"]["datasets/../../outside"] = data["files"].pop(PAYLOAD)
    manifest.write_text(json.dumps(data))
    before = manifest.read_bytes()
    for operation in ("verify", "cycle"):
        with pytest.raises(ValueError, match="invalid manifest path"):
            tool.run(operation)
    assert manifest.read_bytes() == before


def test_missing_mirror_file_is_detected_and_can_be_replaced(trees, tool):
    src, dst = trees
    write(src / PAYLOAD)
    tool.run("cycle")
    (dst / PAYLOAD).unlink()
    with pytest.raises(RuntimeError, match=PAYLOAD):
        tool.run("verify")
    assert tool.run("cycle")["copy"]["datasets"]["files"] == 1
    assert tool.run("verify")["verified"] == 1
