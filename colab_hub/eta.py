"""Progress, ETA, and Asia/Shanghai countdown calculations."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from statistics import median
from typing import Iterable

BJ = timezone(timedelta(hours=8), "Asia/Shanghai")
UTC = timezone.utc


def _dt(value: datetime | str | None, default: datetime | None = None) -> datetime:
    if value is None:
        return default or datetime.now(UTC)
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    parsed = datetime.fromisoformat(text)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _iso(value: datetime) -> str:
    return value.astimezone(BJ).replace(microsecond=0).isoformat()


def robust_rate(samples: Iterable[float] | None, *, ewma_alpha: float = 0.35, fallback: float = 0.0) -> float:
    values = [float(x) for x in (samples or ()) if float(x) > 0]
    if not values:
        return max(0.0, fallback)
    recent = values[-10:]
    ewma = recent[0]
    for item in recent[1:]:
        ewma = ewma_alpha * item + (1 - ewma_alpha) * ewma
    return float(median(recent[-5:]) * 0.5 + ewma * 0.5)


def _countdown(end_at: datetime | str | None, *, now: datetime | str | None = None) -> dict[str, object]:
    current = _dt(now)
    end = _dt(end_at, current) if end_at is not None else current
    seconds = max(0.0, (end - current).total_seconds())
    return {"seconds": seconds, "at": _iso(end), "expired": seconds <= 0}


def train_eta(step: int, target_steps: int, *, step_seconds: float | None = None,
              sync_seconds: float = 0.0, samples: Iterable[float] | None = None,
              now: datetime | str | None = None, stale: bool = False) -> dict[str, object]:
    effective = robust_rate(samples, fallback=(step_seconds or 0.0)) + max(0.0, sync_seconds)
    remaining = max(0, target_steps - step)
    at = _dt(now) + timedelta(seconds=effective * remaining)
    return {"remaining": remaining, "seconds": effective * remaining, "at": _iso(at), "stale": bool(stale or not effective)}


def eval_eta(done: int, total: int, *, block_seconds: float | None = None,
             samples: Iterable[float] | None = None, now: datetime | str | None = None,
             stale: bool = False) -> dict[str, object]:
    effective = robust_rate(samples, fallback=(block_seconds or 0.0))
    remaining = max(0, total - done)
    at = _dt(now) + timedelta(seconds=effective * remaining)
    return {"remaining": remaining, "seconds": effective * remaining, "at": _iso(at), "stale": bool(stale or not effective)}


def session_countdown(session_start: datetime | str, *, hours: float = 22.5,
                      now: datetime | str | None = None) -> dict[str, object]:
    start = _dt(session_start)
    return _countdown(start + timedelta(hours=hours), now=now)


def warranty_countdown(warranty_end: datetime | str | None, *, now: datetime | str | None = None) -> dict[str, object]:
    return _countdown(warranty_end, now=now)


def compute_progress(done: int, total: int, *, kind: str = "train", stale: bool = False,
                    task_eta: dict[str, object] | None = None,
                    session: dict[str, object] | None = None,
                    warranty: dict[str, object] | None = None) -> dict[str, object]:
    fraction = 0.0 if total <= 0 else min(1.0, max(0.0, done / total))
    return {"kind": kind, "done": done, "total": total, "fraction": fraction, "stale": stale,
            "eta": task_eta, "session": session, "warranty": warranty}


def dashboard(state, now=None):
    from .profiles import warnings
    now = _dt(now)
    results = {k: [v for _, v in sorted(state[k].items())] for k in ("accounts", "tasks", "leases", "workers")}
    results.update(runs=state["runs"], events=state["events"][-20:], progress={}, beijing=_iso(now))
    results["warnings"] = warnings(results["accounts"])
    for a in results["accounts"]:
        a["warranty"] = warranty_countdown(a["warranty_end_at"], now=now) if a["type"] == "black" else None
    for task in results["tasks"]:
        key = task["task_id"]
        hb, lease = state["progress"].get(key, {}), state["leases"].get(key, {})
        stale = not hb or (now - _dt(hb["updated_at"])).total_seconds() > 270 or hb.get("lease_id") != lease.get("lease_id")
        common = dict(samples=hb.get("samples"), now=now, stale=stale)
        if task["kind"] == "eval":
            done, total = hb.get("completed_blocks", 0), hb.get("total_blocks", 0)
            eta = eval_eta(done, total, block_seconds=hb.get("step_seconds"), **common)
        else:
            done, total = hb.get("local_step", 0), task.get("target_steps") or 0
            eta = train_eta(done, total, step_seconds=hb.get("step_seconds"),
                            sync_seconds=(hb.get("last_sync_seconds") or 0)/task["durable_every"], **common)
        account = state["accounts"].get(lease.get("account_alias"), {})
        session = hb.get("session_start") or lease.get("claimed_at")
        if stale or eta["stale"] or not total:
            eta = None
        row = compute_progress(done, total, kind=task["kind"], stale=stale, task_eta=eta,
            session=session_countdown(session, now=now) if session and lease.get("state") in ("running", "handoff") else None,
            warranty=account.get("warranty"))
        results["progress"][key] = dict(row, heartbeat=hb, lease=lease)
    return results
