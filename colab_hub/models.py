"""Typed, JSON-safe records shared by the local control plane and workers."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from datetime import datetime, timezone
from enum import StrEnum
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit
import math
import os

_SHA = re.compile(r"^[0-9a-f]{64}$")
_ID = re.compile(r"^[A-Za-z0-9_@+-][A-Za-z0-9_.@+-]{0,159}$")


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def validate_id(value: str, name: str = "id") -> str:
    if not isinstance(value, str) or not value or not _ID.fullmatch(value) or value.startswith("-"):
        raise ValueError(f"invalid {name}")
    return value


def timestamp(value: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError("expected timestamp")
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        raise ValueError("timestamp requires a UTC offset")
    return dt


def safe_path(name: str) -> str:
    if not name or any(x in ("", ".", "..") or "\\" in x or ":" in x or "\0" in x
                       for x in name.split("/")):
        raise ValueError("unsafe relative path")
    return name


def redact(text: object) -> str:
    value = str(text)
    for key in ("HF_TOKEN", "GH_TOKEN", "GITHUB_TOKEN", "HUGGINGFACE_TOKEN", "PASSWORD"):
        token = os.environ.get(key)
        if token:
            value = value.replace(token, "<redacted>")
    value = re.sub(r'(?i)((?:https?|socks5h?)://)[^/\s"<>]+@', r"\1<redacted>@", value)
    value = re.sub(r"(?:ya29\.|1//)[A-Za-z0-9._-]{8,}", "<redacted>", value)
    return re.sub(r"(?:hf_|ghp_|github_pat_)[a-zA-Z0-9_]{20,}|(?i:password)\s*[:=]\s*\S+", "<redacted>", value)


def profile_path(value):
    if not isinstance(value, str) or value != redact(value) or value.startswith("-") or "://" in value or any(
            c in value for c in '\r\n\0{}="') or value.lower().startswith(("bearer ", "hf_", "ya29.", "1//")):
        raise ValueError("expected a CLI file path, not credentials")
    return value


def external_path(value):
    if not value or value.startswith(("//", "\\\\")):
        raise ValueError("expected a local CLI profile path")
    path = Path(profile_path(value)).expanduser().resolve()
    if any((parent/".git").exists() for parent in path.parents):
        raise ValueError("CLI credential files must be outside source repositories")
    return path


def proxy_display(value):
    if not value:
        return ""
    try:
        url = urlsplit(value)
        if (url.scheme not in ("http", "https", "socks5", "socks5h") or not url.hostname or not url.port or
                url.path not in ("", "/") or url.query or url.fragment or any(c.isspace() for c in value)):
            raise ValueError
    except (ValueError, TypeError, AttributeError):
        raise ValueError("expected an HTTP(S) or SOCKS5 proxy URL with port") from None
    host = url.netloc.rsplit("@", 1)[-1]
    return f"{url.scheme}://" + ("<redacted>@" if "@" in url.netloc else "") + host


def validate_sha(value: str | None, name: str = "sha256") -> str | None:
    if value is not None and (not isinstance(value, str) or not _SHA.fullmatch(value)):
        raise ValueError(f"invalid {name}")
    return value


class AccountType(StrEnum):
    WHITE = "white"
    BLACK = "black"


class TaskStatus(StrEnum):
    PLANNED = "planned"
    ACTIVE = "active"
    LEASED = "leased"
    RUNNING = "running"
    HANDOFF = "handoff"
    PAUSED = "paused"
    COMPLETE = "complete"
    FAILED = "failed"
    CANCELLED = "cancelled"
    RETIRED = "retired"


@dataclass(frozen=True)
class Account:
    alias: str
    type: str
    status: str = "active"
    connected_at: str | None = None
    warranty_start_at: str | None = None
    warranty_end_at: str | None = None
    drive_trusted: bool = False
    hf_repo_id: str | None = None
    balance_note: str = ""
    current_task_id: str | None = None
    last_seen_at: str | None = None
    colab_config: str = ""
    colab_auth_mode: str = "oauth2"
    colab_adc_file: str = ""
    proxy_url: str = ""
    cli_balance_cu: float | None = None
    cli_rate_per_hour: float | None = None
    cli_active_sessions: tuple[dict, ...] = ()
    cli_synced_at: str | None = None

    def __post_init__(self) -> None:
        validate_id(self.alias, "account alias")
        if self.type not in {x.value for x in AccountType}:
            raise ValueError("account type must be white or black")
        if self.status not in {"active", "retired", "disabled"}:
            raise ValueError("invalid account status")
        if self.colab_auth_mode not in ("oauth2", "adc") or type(self.drive_trusted) is not bool:
            raise ValueError("invalid account configuration")
        profile_path(self.colab_config)
        profile_path(self.colab_adc_file)
        if self.colab_adc_file and external_path(self.colab_adc_file) == (external_path(self.colab_config) if self.colab_config else None):
            raise ValueError("ADC and sessions require separate files")
        if not isinstance(self.proxy_url, str):
            raise ValueError("invalid proxy URL")
        object.__setattr__(self, "proxy_url", proxy_display(self.proxy_url))
        if any(v is not None and (type(v) not in (int, float) or not math.isfinite(v))
               for v in (self.cli_balance_cu, self.cli_rate_per_hour)):
            raise ValueError("invalid compute units")
        if not isinstance(self.cli_active_sessions, (list, tuple)) or not all(
                isinstance(x, dict) and not set(x) - {"name", "orphan", "endpoint", "hardware", "shape", "variant"}
                and all(isinstance(v, str) or (k == "orphan" and isinstance(v, bool)) for k, v in x.items())
                for x in self.cli_active_sessions):
            raise ValueError("invalid session summary")
        object.__setattr__(self, "cli_active_sessions", tuple(self.cli_active_sessions))
        for val in (self.connected_at, self.warranty_start_at, self.warranty_end_at, self.last_seen_at, self.cli_synced_at):
            if val is not None:
                timestamp(val)
        if self.type == "black" and self.drive_trusted:
            raise ValueError("black accounts never trust Drive")
        if self.warranty_start_at and self.warranty_end_at and timestamp(self.warranty_start_at) >= timestamp(self.warranty_end_at):
            raise ValueError("invalid warranty interval")
        if self.type == AccountType.BLACK and self.warranty_end_at is None and self.status == "active":
            raise ValueError("black account requires warranty_end_at")


@dataclass(frozen=True)
class HardwareInfo:
    gpu_name: str = "unknown"
    gpu_class: str = "unknown"
    vram_bytes: int = 0
    ram_bytes: int = 0
    local_free_bytes: int = 0
    cuda_device_count: int = 0
    high_ram: bool = False
    code_sha: str | None = None

    def __post_init__(self) -> None:
        if any(not isinstance(x, int) or x < 0 for x in (self.vram_bytes, self.ram_bytes, self.local_free_bytes, self.cuda_device_count)):
            raise ValueError("hardware capacities must be non-negative integers")


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    kind: str
    run_id: str
    priority: int = 0
    status: str = TaskStatus.PLANNED.value
    authorized: bool = False
    arm: str | None = None
    target_steps: int | None = None
    shard: str | None = None
    shard_count: int | None = None
    requires_gpu_classes: tuple[str, ...] = ()
    min_vram_gib: float = 0.0
    min_ram_gib: float = 0.0
    min_local_free_gib: float = 0.0
    account_types: tuple[str, ...] = (AccountType.WHITE.value, AccountType.BLACK.value)
    depends_on: tuple[str, ...] = ()
    storage_policy: str = "optional"
    created_by: str = "user"
    created_at: str = field(default_factory=utc_now)
    assigned_lease_id: str | None = None
    eval_task: str | None = None
    model: str = "qwen4"
    durable_every: int = 50
    save_every: int = 10

    def __post_init__(self) -> None:
        validate_id(self.task_id, "task id")
        validate_id(self.run_id, "run id")
        timestamp(self.created_at)
        if type(self.authorized) is not bool or type(self.priority) is not int:
            raise ValueError("invalid authorization or priority")
        for name in (self.arm, self.eval_task, self.model, *self.depends_on, *self.requires_gpu_classes):
            if name is not None:
                validate_id(name)
        if self.task_id in self.depends_on or not self.account_types:
            raise ValueError("invalid task constraints")
        if self.shard is not None:
            if not re.fullmatch(r"[0-9]+/[1-9][0-9]*", self.shard):
                raise ValueError("invalid shard")
            i, n = map(int, self.shard.split("/"))
            if i >= n or self.shard_count not in (None, n):
                raise ValueError("invalid shard bounds")
        if any(type(x) is not int or x < 1 for x in (self.durable_every, self.save_every)):
            raise ValueError("invalid save interval")
        if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in
               (self.min_ram_gib, self.min_vram_gib, self.min_local_free_gib)):
            raise ValueError("invalid task resources")
        if self.kind not in {"train", "eval", "report", "wave0", "prepare"}:
            raise ValueError("invalid task kind")
        if self.status not in {x.value for x in TaskStatus}:
            raise ValueError("invalid task status")
        if self.target_steps is not None and (type(self.target_steps) is not int or self.target_steps < 1):
            raise ValueError("target_steps must be positive")
        if self.shard_count is not None and (type(self.shard_count) is not int or self.shard_count < 1):
            raise ValueError("shard_count must be positive")
        if any(x not in {a.value for a in AccountType} for x in self.account_types):
            raise ValueError("invalid account type requirement")
        if self.storage_policy not in {"optional", "hf_required", "drive_required"}:
            raise ValueError("invalid storage policy")


@dataclass(frozen=True)
class Lease:
    task_id: str
    worker_id: str
    account_alias: str
    lease_id: str
    fencing_token: int
    claimed_at: str
    last_heartbeat_at: str
    expires_at: str
    state: str = "running"
    last_remote_commit: str | None = None

    def __post_init__(self) -> None:
        for value, name in ((self.task_id, "task id"), (self.worker_id, "worker id"), (self.account_alias, "account alias"), (self.lease_id, "lease id")):
            validate_id(value, name)
        for field in (self.claimed_at, self.last_heartbeat_at, self.expires_at):
            timestamp(field)
        if type(self.fencing_token) is not int or self.fencing_token < 1:
            raise ValueError("fencing_token must be positive")
        if self.state not in {"running", "handoff", "released", "expired", "reclaim_pending"}:
            raise ValueError("invalid lease state")


@dataclass(frozen=True)
class Heartbeat:
    worker_id: str
    account_alias: str
    task_id: str | None
    lease_id: str | None
    fencing_token: int | None
    hardware: HardwareInfo
    local_step: int = 0
    durable_step: int = 0
    target_steps: int | None = None
    completed_blocks: int = 0
    total_blocks: int = 0
    step_seconds: float | None = None
    sample_peak_bytes: int = 0
    train_peak_bytes: int = 0
    last_sync_seconds: float | None = None
    sync_state: str = "idle"
    samples: tuple[float, ...] = ()
    session_start: str | None = None
    last_remote_commit: str | None = None
    manifest_id: str | None = None
    updated_at: str = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        validate_id(self.worker_id, "worker id")
        validate_id(self.account_alias, "account alias")
        timestamp(self.updated_at)
        if self.session_start is not None:
            timestamp(self.session_start)
        if not isinstance(self.hardware, HardwareInfo):
            raise ValueError("invalid hardware")
        if any(type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in
               (*self.samples, self.step_seconds or 0, self.last_sync_seconds or 0)):
            raise ValueError("invalid timing")
        if self.task_id is not None:
            validate_id(self.task_id, "task id")
        if self.lease_id is not None:
            validate_id(self.lease_id, "lease id")
        if self.fencing_token is not None and self.fencing_token < 1:
            raise ValueError("invalid fencing_token")
        if min(self.local_step, self.durable_step, self.completed_blocks, self.total_blocks, self.sample_peak_bytes, self.train_peak_bytes) < 0:
            raise ValueError("heartbeat counters must be non-negative")


@dataclass(frozen=True)
class SyncReceipt:
    artifact_id: str
    artifact_kind: str
    bytes_total: int
    bytes_uploaded: int
    sha256: str
    remote_commit_sha: str | None
    published_at: str
    lease_id: str | None = None
    fencing_token: int | None = None
    durable_step: int | None = None
    verified: bool = True
    warning: str | None = None

    def __post_init__(self) -> None:
        safe_path(self.artifact_id)
        if self.bytes_total < 0 or self.bytes_uploaded < 0 or self.bytes_uploaded > self.bytes_total:
            raise ValueError("invalid receipt byte counts")
        if validate_sha(self.sha256) is None:
            raise ValueError("missing receipt checksum")
        timestamp(self.published_at)
        if not self.verified:
            raise ValueError("unverified receipts cannot be returned as successful")


@dataclass(frozen=True)
class TaskProgress:
    task_id: str
    kind: str
    run_id: str
    arm: str | None = None
    shard: str | None = None
    step: int = 0
    target_steps: int | None = None
    blocks_done: int = 0
    blocks_total: int = 0
    fraction: float = 0.0
    eta_at: str | None = None
    session_limit_at: str | None = None
    session_remaining_seconds: float | None = None
    warranty_remaining_seconds: float | None = None
    durability_lag_steps: int = 0
    sync_state: str = "idle"
    stale: bool = False
    updated_at: str = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        validate_id(self.task_id, "task id")
        validate_id(self.run_id, "run id")
        if not 0.0 <= self.fraction <= 1.0:
            raise ValueError("fraction must be between 0 and 1")
        if min(self.step, self.blocks_done, self.blocks_total, self.durability_lag_steps) < 0:
            raise ValueError("progress counters must be non-negative")


def to_jsonable(value: Any) -> Any:
    if isinstance(value, StrEnum):
        return value.value
    if is_dataclass(value):
        return {key: to_jsonable(item) for key, item in asdict(value).items()}
    if isinstance(value, tuple):
        return [to_jsonable(x) for x in value]
    if isinstance(value, list):
        return [to_jsonable(x) for x in value]
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    return value


def from_jsonable(cls: type[Any], value: dict[str, Any]) -> Any:
    if not is_dataclass(cls) or not isinstance(value, dict):
        raise TypeError("expected dataclass and object")
    data = dict(value)
    hints = {f.name: f.type for f in fields(cls)}
    if set(data) - set(hints):
        raise ValueError("unknown record field")
    if cls is HardwareInfo:
        return HardwareInfo(**data)
    if cls is Heartbeat and isinstance(data.get("hardware"), dict):
        data["hardware"] = HardwareInfo(**data["hardware"])
    if cls is TaskSpec:
        for key in ("requires_gpu_classes", "account_types", "depends_on"):
            if key in data:
                if not isinstance(data[key], (list, tuple)) or not all(isinstance(x, str) for x in data[key]):
                    raise ValueError("expected array of strings")
                data[key] = tuple(data[key])
    return cls(**{k: data[k] for k in hints if k in data})


def validate_jsonable(value: dict[str, Any], cls: type[Any]) -> Any:
    return from_jsonable(cls, value)
