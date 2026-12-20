"""Run many experiment specifications one after another on the single GPU."""

from __future__ import annotations

import traceback
from collections.abc import Callable, Iterable

from optical_comm.experiments.runner import run, status_of
from optical_comm.experiments.spec import RunSpec
from optical_comm.experiments.tracking import write_progress


def sweep(
    specs: Iterable[RunSpec],
    *,
    device: str = "auto",
    retry_failed: bool = False,
    log: Callable[[str], None] = print,
) -> dict[str, list[str]]:
    """Execute runs in order; a failure is recorded and the sweep continues."""
    done: dict[str, list[str]] = {"complete": [], "skipped": [], "failed": []}
    for spec in specs:
        status = status_of(spec)
        if status in ("complete", "capped"):
            done["skipped"].append(spec.name)
            continue
        if status in ("failed", "running") and not retry_failed:
            log(f"[sweep] {spec.track}/{spec.name}: previous status {status}; skipped")
            done["skipped"].append(spec.name)
            continue
        log(f"[sweep] start {spec.track}/{spec.name}")
        try:
            record = run(spec, device=device, force=status is not None)
            log(f"[sweep] done {spec.name}: test Q {record.get('test_q_db')}")
            done.setdefault(record["status"], []).append(spec.name)
        except Exception:  # keep going; the failure is in run_status.json
            log(f"[sweep] FAILED {spec.name}\n{traceback.format_exc()}")
            done["failed"].append(spec.name)
        write_progress()
    write_progress()
    return done
