"""Compliant hardware discovery and queue claim state machine."""
from __future__ import annotations

from dataclasses import replace
from threading import Event, Lock, Thread
import time
from pathlib import Path
import shutil
from typing import Iterable

from .ledger import Ledger, LeaseConflict
from .models import HardwareInfo, Heartbeat, TaskSpec, utc_now, timestamp

NO_MATCH_RELEASE = "NO_MATCH_RELEASE"


def detect_hardware() -> HardwareInfo:
    gpu_name, vram, count = "unknown", 0, 0
    try:
        import torch
        count = int(torch.cuda.device_count())
        if count:
            prop = torch.cuda.get_device_properties(0)
            gpu_name = str(prop.name)
            vram = int(prop.total_memory)
    except Exception:
        pass
    ram = 0
    try:
        text = Path("/proc/meminfo").read_text(encoding="utf8")
        ram = int(next(line.split()[1] for line in text.splitlines() if line.startswith("MemTotal:"))) * 1024
    except (OSError, StopIteration, ValueError):
        pass
    try:
        free = int(shutil.disk_usage("/content").free)
    except OSError:
        free = int(shutil.disk_usage(Path.cwd()).free)
    name = gpu_name.upper()
    gpu_class = "unknown"
    for marker, label in (("H100", "H100_80G"), ("A100", "A100_80G" if vram >= 75 * 2**30 else "A100_40G"),
                          ("L4", "L4_24G"), ("T4", "T4_16G"), ("RTX PRO 6000", "G4"), ("G4", "G4")):
        if marker in name:
            gpu_class = label
            break
    return HardwareInfo(gpu_name, gpu_class, vram, ram, free, count, ram >= 140 * 2**30)


def task_matches(task: TaskSpec, hardware: HardwareInfo, account_type: str, *, warranty_remaining_seconds: float | None = None) -> bool:
    if hardware.gpu_class == "unknown" and task.kind not in ("report", "prepare"):
        return False
    if not task.authorized or task.status != "active" or account_type not in task.account_types:
        return False
    if task.requires_gpu_classes and hardware.gpu_class not in task.requires_gpu_classes:
        return False
    if hardware.vram_bytes < task.min_vram_gib * 2**30 or hardware.ram_bytes < task.min_ram_gib * 2**30:
        return False
    if hardware.local_free_bytes < task.min_local_free_gib * 2**30:
        return False
    if warranty_remaining_seconds is not None and warranty_remaining_seconds <= 0:
        return False
    return True


def match_tasks(tasks: Iterable[TaskSpec], hardware: HardwareInfo, account_type: str, *, warranty_remaining_seconds: float | None = None) -> list[TaskSpec]:
    return sorted((task for task in tasks if task_matches(task, hardware, account_type, warranty_remaining_seconds=warranty_remaining_seconds)),
                  key=lambda task: (-task.priority, task.created_at, task.task_id))


def claim_task(ledger: Ledger, *, worker_id: str, account_alias: str, hardware: HardwareInfo | None = None,
               task_id=None, preview=False, accepts=lambda task: True):
    account = ledger.get_account(account_alias)
    hardware = hardware or detect_hardware()
    candidates = [t for t in match_tasks(ledger.candidates(account_alias), hardware, account.type)
                  if (not task_id or task_id == t.task_id) and accepts(t)]
    if preview:
        return candidates
    if not candidates:
        return NO_MATCH_RELEASE
    for task in candidates:
        try:
            return ledger.claim_task(task.task_id, worker_id, account_alias)
        except LeaseConflict:
            continue
    return NO_MATCH_RELEASE


class WorkerSession:
    """Independent lease renewals continue while model loading or moving a checkpoint."""
    def __init__(self, ledger, lease, hardware, task, *, session_start=None, interval=90):
        self.ledger, self.lease, self.interval = ledger, lease, interval
        self.hb = Heartbeat(lease.worker_id, lease.account_alias, lease.task_id, lease.lease_id,
                            lease.fencing_token, hardware, target_steps=task.target_steps,
                            session_start=session_start or utc_now())
        self.stop, self.lock = Event(), Lock()
        self.thread = Thread(target=self._loop, daemon=True)
        self.lost = False

    def pulse(self, **metrics):
        with self.lock:
            if metrics.get("step_seconds"):
                metrics["samples"] = (*self.hb.samples[-9:], metrics["step_seconds"])
            self.hb = replace(self.hb, updated_at=utc_now(), **metrics)
            self.lease = self.ledger.renew_lease(self.lease.task_id, self.lease.lease_id,
                                                  self.lease.fencing_token, heartbeat=self.hb)

    def _loop(self):
        while not self.stop.wait(self.interval):
            try:
                self.pulse()
            except LeaseConflict:
                self.lost = True
                return
            except Exception:
                print("WARNING: heartbeat unavailable; will retry before lease expiry", flush=True)

    def reason(self):
        if self.lost or timestamp(self.lease.expires_at).timestamp() <= time.time():
            raise LeaseConflict("lease lost; cannot publish")
        return "operator_handoff" if self.lease.state == "handoff" else None

    def run(self, execute):
        self.pulse()
        self.thread.start()
        try:
            complete = execute() is not False
            self.reason()
        except Exception:
            # Keep the fence on a failed upload. No handoff or auto-retry of a failed arm.
            try:
                self.ledger.mark_failed(self.lease)
            except Exception:
                print("WARNING: lease state unknown; inspect before reclaiming", flush=True)
            raise
        finally:
            self.stop.set()
            self.thread.join()
        self.ledger.release_lease(self.lease.task_id, self.lease.lease_id,
                                  self.lease.fencing_token, complete=complete)
        return complete
