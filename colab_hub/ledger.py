"""Atomic, local JSON control ledger with cooperative file locking."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import timedelta
import json
import os
from pathlib import Path
import tempfile
import time
from dataclasses import replace
from .hf_store import CONTROL, encode, sha256_bytes
from uuid import uuid4

from .models import Account, Heartbeat, Lease, TaskSpec, from_jsonable, to_jsonable, utc_now, timestamp, redact


class LedgerError(RuntimeError):
    """Stable control-plane error."""


class AuthorizationError(LedgerError):
    pass


class LeaseConflict(LedgerError):
    pass


@contextmanager
def _lock(path: Path, timeout: float = 30.0):
    """OS advisory locks are released even when a notebook or a CLI process dies."""
    with path.with_suffix(".lock").open("a+b") as f:
        if os.name == "nt":
            import msvcrt
            if f.tell() == 0:
                f.write(b"0")
                f.flush()
            f.seek(0)
        else:
            import fcntl
        deadline = time.monotonic() + timeout
        while True:
            try:
                if os.name == "nt":
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("ledger lock busy")
                time.sleep(.025)
        try:
            yield
        finally:
            if os.name == "nt":
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(f, fcntl.LOCK_UN)


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".part", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf8", newline="\n") as stream:
            json.dump(to_jsonable(value), stream, ensure_ascii=False, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        try:
            os.unlink(name)
        except FileNotFoundError:
            pass


def _read_json(path: Path, default: object) -> object:
    if not path.is_file():
        return default
    try:
        return json.loads(path.read_text(encoding="utf8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LedgerError(f"invalid ledger file: {path.name}") from exc


LIVE = {"running", "handoff"}
# Local-only: a remote queue writer must never select local ADC/session files or proxy destinations.
PROFILE_FIELDS = ("colab_config", "colab_adc_file", "proxy_url")


def assert_fence(state, task_id, lease_id, fencing_token, now=None):
    row = state.get("leases", {}).get(task_id)
    if not row or (row["lease_id"], row["fencing_token"]) != (lease_id, fencing_token) or row["state"] not in LIVE:
        raise LeaseConflict("stale lease fence")
    if timestamp(row["expires_at"]) <= timestamp(now or utc_now()):
        raise LeaseConflict("expired lease")
    return row


def _empty():
    return dict(schema=1, accounts={}, runs={}, tasks={}, leases={}, workers={}, progress={}, events=[])


def _get(mapping, key):
    if key not in mapping:
        raise LedgerError("unknown record")
    return mapping[key]


def _validate(state):
    if state.get("schema") != 1 or state.keys() != _empty().keys():
        raise ValueError("unsupported ledger schema")
    for key, cls, field in (("accounts", Account, "alias"), ("tasks", TaskSpec, "task_id"),
                            ("leases", Lease, "task_id"), ("workers", Heartbeat, "worker_id")):
        for name, row in state[key].items():
            if getattr(from_jsonable(cls, row), field) != name:
                raise ValueError("inconsistent ledger keys")
    raw = encode(state).decode()
    if redact(raw) != raw:
        raise ValueError("secret-like ledger data rejected")
    return state


def _overlap(a, b):
    if (a["run_id"], a["kind"]) != (b["run_id"], b["kind"]):
        return False
    if a["kind"] == "train":
        return a["arm"] == b["arm"]
    if a["kind"] == "eval":
        aa, bb = (r.get("shard") or "0/1" for r in (a, b))
        return a["eval_task"] == b["eval_task"] and (aa == bb or aa.split("/")[1] != bb.split("/")[1])
    return True


def _expire_stale(state, now):
    # Fence immediately at expiry, but leave two minutes for remote clock skew before automatic takeover.
    for key, row in state["leases"].items():
        if row["state"] not in LIVE or timestamp(row["expires_at"]) + timedelta(seconds=120) > timestamp(now):
            continue
        row["state"] = "expired"
        task = state["tasks"][key]
        if task["status"] in LIVE:
            task["status"] = "active"
        task["assigned_lease_id"] = None
        state["accounts"][row["account_alias"]]["current_task_id"] = None


def _eligible(state, task, account, now):
    if account["status"] != "active" or account["current_task_id"] or account["type"] not in task["account_types"]:
        return False
    if task["storage_policy"] == "drive_required" and not account["drive_trusted"]:
        return False
    if account["type"] == "black" and (timestamp(account["warranty_end_at"]) - timestamp(now)).total_seconds() <= 1800:
        return False
    if not task["authorized"] or task["status"] != "active" or task["assigned_lease_id"]:
        return False
    if any(state["tasks"].get(k, {}).get("status") != "complete" for k in task["depends_on"]):
        return False
    return not any(t["assigned_lease_id"] and _overlap(task, t) for t in state["tasks"].values())


class Ledger:
    """One atomic snapshot per transition. HF is authoritative when configured; never fall back to local claims."""
    def __init__(self, root, store=None):
        self.root, self.store = Path(root).resolve(), store
        self.root.mkdir(parents=True, exist_ok=True)
        suffix = "local"
        if store:
            key = [store.repo_id, store.branch]  # preserve existing model cache names
            if store.repo_type != "model":
                key.append(store.repo_type)
            suffix = sha256_bytes(encode(key))[:16]
        self.path = self.root / f"ledger-{suffix}.json"

    def _local_profiles(self, state):
        cached = _read_json(self.path, _empty())["accounts"]
        for alias, row in state["accounts"].items():
            for field in PROFILE_FIELDS:
                row[field] = cached.get(alias, {}).get(field, "")
        return state

    def snapshot(self):
        with _lock(self.path):
            if self.store:
                state = _validate(self._local_profiles(self.store.state(self.store.head()) or _empty()))
                _atomic_json(self.path, state)
                return state
            return _validate(_read_json(self.path, _empty()))

    def _change(self, event, subject, edit):
        op_id = uuid4().hex
        result = None
        def build(revision):
            nonlocal result
            state = _validate(self._local_profiles(self.store.state(revision) or _empty()) if self.store
                              else _read_json(self.path, _empty()))
            if any(row["id"] == op_id for row in state["events"]):
                if isinstance(result, Account):  # commit succeeded, but its response was lost
                    state["accounts"][result.alias].update({k: getattr(result, k) for k in PROFILE_FIELDS})
                return {}, [], state
            result = edit(state)
            if event == "task.plan" and not result["created"]:
                return {}, [], state
            state["events"] = state["events"][-199:] + [dict(id=op_id, type=event, subject=subject, at=utc_now())]
            _validate(state)
            shared = dict(state, accounts={alias: {k: v for k, v in row.items() if k not in PROFILE_FIELDS}
                                           for alias, row in state["accounts"].items()})
            adds = {CONTROL: encode(dict(state=shared, sha256=sha256_bytes(encode(shared))))}
            if event == "heartbeat":
                worker = state["workers"][subject]
                adds[f"workers/{subject}/heartbeat.json"] = encode(dict(data=worker, sha256=sha256_bytes(encode(worker))))
            return adds, [], state
        with _lock(self.path):
            if self.store:
                _, state = self.store.transact(build, event, control=True)
            else:
                _, _, state = build(None)
            _atomic_json(self.path, state)
            return result

    def add_account(self, account):
        def edit(s):
            if account.alias in s["accounts"] or account.current_task_id:
                raise LedgerError("duplicate or already assigned account")
            s["accounts"][account.alias] = to_jsonable(account)
            return account
        return self._change("account.add", account.alias, edit)

    def update_account(self, alias, **changes):
        def edit(s):
            if set(changes) - {"status", "balance_note", "warranty_end_at", "warranty_start_at", "connected_at",
                               "drive_trusted", "colab_config", "colab_auth_mode", "colab_adc_file", "proxy_url",
                               "cli_balance_cu", "cli_rate_per_hour", "cli_active_sessions", "cli_synced_at"}:
                raise ValueError("immutable account field")
            row = _get(s["accounts"], alias)
            row.update(to_jsonable(replace(Account(**row), **changes)))
            if row["status"] != "active" and row["current_task_id"]:
                task_id = row["current_task_id"]
                s["leases"][task_id]["state"] = s["tasks"][task_id]["status"] = "handoff"
            return Account(**row)
        return self._change("account.update", alias, edit)

    def retire_account(self, alias):
        return self.update_account(alias, status="retired")

    def get_account(self, alias):
        return Account(**_get(self.snapshot()["accounts"], alias))

    def list_accounts(self):
        return [Account(**v) for _, v in sorted(self.snapshot()["accounts"].items())]

    @staticmethod
    def _insert_task(state, task):
        if task.task_id in state["tasks"] or task.status != "planned" or task.authorized or task.assigned_lease_id:
            raise AuthorizationError("only new, unauthorized planned tasks may be added")
        run = state["runs"].setdefault(task.run_id, {"model": task.model})
        if run["model"] != task.model:
            raise ValueError("one model per run")
        state["tasks"][task.task_id] = to_jsonable(task)
        return task

    def add_task(self, task):
        return self._change("task.add", task.task_id, lambda s: self._insert_task(s, task))

    def add_plan(self, tasks):
        """Insert a whole run in one CAS; retries never reset existing work or its authorization."""
        def edit(s):
            created = 0
            for task in tasks:
                current = s["tasks"].get(task.task_id)
                if current:
                    if any(current[key] != getattr(task, key) for key in
                           ("run_id", "model", "kind", "arm", "target_steps", "eval_task", "shard")):
                        raise LedgerError("conflicting preset task")
                    continue
                row = to_jsonable(task)
                if any(old["status"] not in ("retired", "cancelled") and _overlap(old, row)
                       for old in s["tasks"].values()):
                    raise LedgerError("conflicting preset operation or evaluation partition")
                self._insert_task(s, task)
                created += 1
            return dict(created=created, skipped=len(tasks)-created)
        return self._change("task.plan", tasks[0].run_id, edit)

    def get_task(self, task_id):
        return from_jsonable(TaskSpec, _get(self.snapshot()["tasks"], task_id))

    def list_tasks(self, statuses=None):
        tasks = [from_jsonable(TaskSpec, v) for v in self.snapshot()["tasks"].values()
                 if statuses is None or v["status"] in statuses]
        return sorted(tasks, key=lambda x: (-x.priority, x.created_at, x.task_id))

    def split_eval(self, task_id, count):
        def edit(s):
            t = from_jsonable(TaskSpec, _get(s["tasks"], task_id))
            if t.kind != "eval" or t.status != "planned" or t.shard or not 1 <= count <= 256:
                raise LedgerError("split requires an unsharded planned evaluation")
            children = [replace(t, task_id=f"{task_id}-{i}-of-{count}", shard=f"{i}/{count}", shard_count=count)
                        for i in range(count)]
            if any(x.task_id in s["tasks"] for x in children):
                raise LedgerError("duplicate shard id")
            s["tasks"][task_id]["status"] = "retired"
            for row in s["tasks"].values():
                if task_id in row["depends_on"]:
                    row["depends_on"].remove(task_id)
                    row["depends_on"].extend(x.task_id for x in children)
            s["tasks"].update({x.task_id: to_jsonable(x) for x in children})
            return children
        return self._change("task.split", task_id, edit)

    def _transition(self, task_id, action, priority=None):
        def edit(s):
            t = _get(s["tasks"], task_id)
            if priority is not None:
                t["priority"] = priority
            if action == "activate" and t["status"] == "planned":
                t.update(status="active", authorized=True)
            elif action == "requeue" and t["authorized"] and t["status"] in ("failed", "paused", "active") and not t["assigned_lease_id"]:
                t["status"] = "active"
            elif action in ("pause", "cancel") and t["status"] not in ("complete", "cancelled", "retired"):
                if action == "pause" and not t["authorized"]:
                    raise AuthorizationError("cannot pause a planned task")
                t["status"] = "paused" if action == "pause" else "cancelled"
                if action == "cancel":
                    t["authorized"] = False
                if t["assigned_lease_id"]:
                    s["leases"][task_id]["state"] = "handoff"
            else:
                raise AuthorizationError("invalid task transition; activate planned work explicitly")
            return from_jsonable(TaskSpec, t)
        return self._change("task."+action, task_id, edit)

    def activate_task(self, task_id, priority=None):
        return self._transition(task_id, "activate", priority)

    def requeue_task(self, task_id, reason="", priority=None):
        return self._transition(task_id, "requeue", priority)

    def pause_task(self, task_id):
        return self._transition(task_id, "pause")

    def cancel_task(self, task_id):
        return self._transition(task_id, "cancel")

    def candidates(self, alias):
        s = self.snapshot()
        _expire_stale(s, utc_now())  # preview only: no write here
        account = _get(s["accounts"], alias)
        return [from_jsonable(TaskSpec, t) for t in s["tasks"].values() if _eligible(s, t, account, utc_now())]

    def claim_task(self, task_id, worker_id, account_alias, *, ttl_seconds=600, now=None):
        def edit(s):
            current = now or utc_now()
            _expire_stale(s, current)
            t = _get(s["tasks"], task_id)
            a = _get(s["accounts"], account_alias)
            if not t["authorized"]:
                raise AuthorizationError("not authorized")
            if not _eligible(s, t, a, current) or any(row["state"] in LIVE and row["worker_id"] == worker_id
                                                      for row in s["leases"].values()):
                raise LeaseConflict("lease unavailable")
            previous = s["leases"].get(task_id, {})
            if ttl_seconds <= 0:
                raise ValueError("invalid lease duration")
            lease = Lease(task_id, worker_id, account_alias, uuid4().hex, previous.get("fencing_token", 0)+1,
                          current, current, (timestamp(current)+timedelta(seconds=ttl_seconds)).isoformat())
            s["leases"][task_id] = to_jsonable(lease)
            t.update(status="running", assigned_lease_id=lease.lease_id)
            a.update(current_task_id=task_id, last_seen_at=current)
            return lease
        return self._change("lease.claim", task_id, edit)

    def get_lease(self, task_id):
        row = self.snapshot()["leases"].get(task_id)
        return Lease(**row) if row else None

    def list_leases(self):
        return [Lease(**v) for _, v in sorted(self.snapshot()["leases"].items())]

    def renew_lease(self, task_id, lease_id, fencing_token, *, ttl_seconds=600, now=None, heartbeat=None):
        def edit(s):
            current = now or utc_now()
            row = assert_fence(s, task_id, lease_id, fencing_token, current)
            if ttl_seconds <= 0:
                raise ValueError("invalid lease duration")
            if heartbeat:
                hb = to_jsonable(heartbeat)
                if any(hb[k] != row[k] for k in ("task_id", "lease_id", "fencing_token", "account_alias", "worker_id")):
                    raise LeaseConflict("heartbeat owner mismatch")
                s["workers"][heartbeat.worker_id] = s["progress"][task_id] = hb
            row.update(last_heartbeat_at=current, expires_at=(timestamp(current)+timedelta(seconds=ttl_seconds)).isoformat())
            s["accounts"][row["account_alias"]]["last_seen_at"] = current
            return Lease(**row)
        return self._change("heartbeat" if heartbeat else "lease.renew", heartbeat.worker_id if heartbeat else task_id, edit)

    def write_heartbeat(self, heartbeat):
        self.renew_lease(heartbeat.task_id, heartbeat.lease_id, heartbeat.fencing_token, heartbeat=heartbeat)
        return heartbeat

    def read_heartbeat(self, worker_id):
        hb = self.snapshot()["workers"].get(worker_id)
        return from_jsonable(Heartbeat, hb) if hb else None

    def mark_failed(self, lease):
        def edit(s):
            assert_fence(s, lease.task_id, lease.lease_id, lease.fencing_token)
            if s["tasks"][lease.task_id]["status"] not in ("paused", "cancelled"):
                s["tasks"][lease.task_id]["status"] = "failed"
        self._change("lease.failed", lease.task_id, edit)

    def handoff_lease(self, task_id, lease_id, fencing_token):
        def edit(s):
            row = assert_fence(s, task_id, lease_id, fencing_token)
            row["state"] = "handoff"
            if s["tasks"][task_id]["status"] == "running":
                s["tasks"][task_id]["status"] = "handoff"
            return Lease(**row)
        return self._change("lease.handoff", task_id, edit)

    def _finish(self, task_id, lease_id, token, status, now=None):
        def edit(s):
            row = _get(s["leases"], task_id)
            if status == "expired":
                if row["state"] not in LIVE or timestamp(row["expires_at"]) > timestamp(now or utc_now()):
                    raise LeaseConflict("lease not reclaimable")
            else:
                assert_fence(s, task_id, lease_id, token)
            row["state"] = "expired" if status == "expired" else "released"
            t = s["tasks"][task_id]
            if t["status"] not in ("paused", "cancelled", "failed"):
                t["status"] = "active" if status == "expired" else status
            t["assigned_lease_id"] = None
            s["accounts"][row["account_alias"]]["current_task_id"] = None
            return Lease(**row)
        return self._change("lease."+status, task_id, edit)

    def release_lease(self, task_id, lease_id, fencing_token, *, complete=False, failed=False):
        return self._finish(task_id, lease_id, fencing_token, "failed" if failed else "complete" if complete else "active")

    def reclaim_lease(self, task_id, *, now=None):
        return self._finish(task_id, None, None, "expired", now)

    def cached_warnings(self):
        # Fast local watcher polling must not issue HF requests or block on a remote CAS.
        from .profiles import warnings
        return warnings(_read_json(self.path, _empty())["accounts"].values())

    def read_status(self):
        from .eta import dashboard
        return dashboard(self.snapshot())
