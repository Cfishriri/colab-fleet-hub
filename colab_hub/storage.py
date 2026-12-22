"""Storage backends with a stable boundary between local transactions and mirrors."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import tempfile
from uuid import uuid4
from typing import Any, Protocol, runtime_checkable

from .hf_store import HFStore, sha256_file
from .models import SyncReceipt, utc_now, safe_path, validate_id


@runtime_checkable
class StorageBackend(Protocol):
    kind: str
    durable: bool

    def publish_file(self, local: str | Path, remote_rel: str, *, kind: str = "artifact", identity: dict[str, Any] | None = None, lease: Any | None = None) -> SyncReceipt: ...
    def publish_tree(self, local_dir: str | Path, remote_rel: str, *, kind: str = "tree", identity: dict[str, Any] | None = None, lease: Any | None = None) -> list[SyncReceipt]: ...
    def publish_checkpoint(self, local_generation: str | Path, *, run_id: str, arm: str, step: int, identity: dict[str, Any] | None = None, lease: Any | None = None, force: bool = True) -> SyncReceipt: ...
    def publish_heartbeat(self, payload: dict[str, Any]) -> SyncReceipt | None: ...
    def restore_latest(self, *, run_id: str, arm: str, target: str | Path) -> dict[str, Any]: ...
    def flush(self, *, deadline: float | None = None) -> dict[str, Any]: ...


def _copy_atomic(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.resolve() == source.resolve():
        return
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.", suffix=".part", delete=False) as stream:
        temporary = Path(stream.name)
        with source.open("rb") as src:
            shutil.copyfileobj(src, stream, length=8 * 1024 * 1024)
        stream.flush()
        os.fsync(stream.fileno())
    if sha256_file(temporary) != sha256_file(source):
        raise ValueError("Drive copy checksum mismatch")
    os.replace(temporary, target)


@dataclass
class DriveBackend:
    root: Path
    kind: str = "drive"
    durable: bool = True

    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.kind = "drive"
        self.durable = True

    def publish_file(self, local, remote_rel, *, kind="artifact", identity=None, lease=None):
        target = self.root / safe_path(remote_rel)
        if self.root not in target.resolve().parents:
            raise ValueError("unsafe target")
        _copy_atomic(Path(local), target)
        size = target.stat().st_size
        return SyncReceipt(remote_rel, kind, size, size, sha256_file(target), None, utc_now())

    def publish_tree(self, local_dir, remote_rel, **kwargs):
        root = Path(local_dir)
        return [self.publish_file(p, f"{remote_rel}/{p.relative_to(root).as_posix()}", **kwargs)
                for p in sorted(root.rglob("*")) if p.is_file()]

    def publish_checkpoint(self, local_generation, *, run_id, arm, step, **kwargs):
        base = HFStore.prefix(run_id, arm)
        self.publish_tree(local_generation, f"{base}/gen-{step}", kind="checkpoint")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"latest.json"
            path.write_text(json.dumps({"step": step}), encoding="utf8")
            return self.publish_file(path, f"{base}/latest.json", kind="checkpoint")

    def publish_heartbeat(self, payload):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"heartbeat.json"
            path.write_text(json.dumps(payload), encoding="utf8")
            return self.publish_file(path, f"workers/{payload['worker_id']}/heartbeat.json", kind="heartbeat")

    def restore_latest(self, *, run_id, arm, target):
        root = self.root / HFStore.prefix(run_id, arm)
        latest = json.loads((root/"latest.json").read_bytes())
        source = root / f"gen-{int(latest['step'])}"
        for p in source.rglob("*"):
            if p.is_file():
                _copy_atomic(p, Path(target)/p.relative_to(source))
        return latest

    def flush(self, *, deadline=None):
        return {"kind": self.kind, "flushed": True}


class NvmeHfBackend:
    """The caller owns local transactions, so never duplicate a 45 GiB generation."""
    kind = "hf-nvme"
    durable = True

    def __init__(self, root, hf: HFStore, *, worker=None):
        self.root, self.hf, self.worker = Path(root).resolve(), hf, worker
        self.root.mkdir(parents=True, exist_ok=True)
        self.durable_step = 0
        self.restored = set()
        self.manual_worker_id = "manual-"+uuid4().hex[:12]
        self.manual_state = {}

    def publish_file(self, *args, **kwargs):
        return self.hf.publish_file(*args, **kwargs)

    def publish_tree(self, *args, **kwargs):
        return self.hf.publish_tree(*args, **kwargs)

    def publish_checkpoint(self, *args, **kwargs):
        receipt = self.hf.publish_checkpoint(*args, **kwargs)
        self.durable_step = receipt.durable_step
        return receipt

    def publish_heartbeat(self, payload):
        return self.hf.publish_metadata(f"workers/{payload['worker_id']}/heartbeat.json", payload, kind="heartbeat")

    def restore_latest(self, **kwargs):
        return self.hf.restore_latest(**kwargs)

    def flush(self, *, deadline=None):
        return {"kind": self.kind, "flushed": True}

    def progress(self, **updates):
        if self.worker:
            self.worker.pulse(**updates)
        else:
            self.manual_state.update(updates, updated_at=utc_now(), worker_id=validate_id(self.manual_worker_id))
            self.publish_heartbeat(self.manual_state)

    def publish(self, path, *, kind="artifact"):
        path = Path(path).resolve()
        relative = path.relative_to(self.root).as_posix()
        remote = f"runs/{self.root.name}/files/{relative}"
        publish = self.publish_tree if path.is_dir() else self.publish_file
        return publish(path, remote, kind=kind)


class DriveMirrorBackend(NvmeHfBackend):
    """The runner already commits to Drive first. Mirror failures never falsify a successful HF receipt."""
    kind = "hf-mirror"


def durable_due(step, *, last_durable_step=0, durable_every=50, milestones=(100, 160, 200, 300), force=False):
    if durable_every < 1:
        raise ValueError("durable_every must be positive")
    return step > last_durable_step and (force or step in milestones or step % durable_every == 0
                                        or step-last_durable_step >= durable_every)
