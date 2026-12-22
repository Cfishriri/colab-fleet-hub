"""One explicitly started, bounded capacity check per account in the local server."""
from datetime import datetime, timedelta, timezone
from http.client import HTTPConnection
import json
from threading import Event, Lock, Thread

from . import colab_cli
from .models import utc_now, validate_id

DEFAULT_GPUS = ("H100", "G4", "A100")


class GPUWatcherManager:
    def __init__(self, ledger, *, runner=None):
        self.ledger, self.runner = ledger, runner
        self._lock, self._states, self._running = Lock(), {}, {}

    def snapshot(self):
        with self._lock:
            return {k: dict(v) for k, v in self._states.items()}

    def _update(self, alias, **changes):
        with self._lock:
            self._states[alias].update(changes, updated_at=utc_now())

    def start(self, alias, gpus=DEFAULT_GPUS, interval_minutes=12, max_rounds=20, session_name=None):
        validate_id(alias, "account alias")
        session_name = validate_id(session_name or f"hub_{alias}", "session")
        if (not isinstance(gpus, (list, tuple)) or not gpus or any(g not in colab_cli.GPUS for g in gpus)
                or len(set(gpus)) != len(gpus) or type(interval_minutes) is not int or not 3 <= interval_minutes <= 1440
                or type(max_rounds) is not int or not 1 <= max_rounds <= 1000):
            raise ValueError("invalid GPU order, interval (3–1440 minutes) or round limit (1–1000)")
        if self.ledger.get_account(alias).status != "active":
            raise ValueError("inactive account")
        stop = Event()
        row = dict(alias=alias, status="starting", round=0, max_rounds=max_rounds, gpus=tuple(gpus),
                   interval_minutes=interval_minutes, session_name=session_name, current_gpu=None,
                   last_result=None, next_attempt_at=None, updated_at=utc_now())
        with self._lock:
            if alias in self._running:
                raise ValueError("watcher already running")
            self._states[alias] = row
            self._running[alias] = stop
            Thread(target=self._run, args=(alias, stop, dict(row)), name=f"watch-{alias}", daemon=True).start()
            return dict(row)

    def stop(self, alias):
        validate_id(alias, "account alias")
        with self._lock:
            if alias in self._running and self._states[alias]["status"] in {"starting", "checking", "requesting", "waiting"}:
                self._running[alias].set()
                self._states[alias].update(status="stopping", next_attempt_at=None)
            return dict(self._states.get(alias, dict(alias=alias, status="stopped")))

    def session_stopped(self, alias, session):
        with self._lock:
            row = self._states.get(alias)
            if row and row["status"] == "allocated" and row["session_name"] == session:
                row.update(status="stopped", last_result="stopped", updated_at=utc_now())

    def close(self):
        with self._lock:
            for event in self._running.values():
                event.set()

    def _allocated(self, alias, sessions):
        first = sessions[0]
        result = "allocated"
        try:
            self.ledger.update_account(alias, cli_active_sessions=sessions)
        except Exception:
            result = "allocated_sync_failed"  # allocation succeeded; never retry it
        self._update(alias, status="allocated", current_gpu=first["hardware"], session_name=first["name"],
                     last_result=result, next_attempt_at=None)

    def _run(self, alias, stop, opts):
        try:
            for n in range(1, opts["max_rounds"] + 1):
                if stop.is_set():
                    break
                account = self.ledger.get_account(alias)
                if account.status != "active":
                    break
                self._update(alias, status="checking", round=n, current_gpu=None, next_attempt_at=None)
                online = colab_cli.sessions(account=account, runner=self.runner)
                if online:
                    return self._allocated(alias, online)
                for gpu in opts["gpus"]:
                    if stop.is_set():
                        break
                    self._update(alias, status="requesting", current_gpu=gpu)
                    result = colab_cli.provision(opts["session_name"], gpu=gpu, account=account, runner=self.runner)
                    if result["ok"]:
                        return self._allocated(alias, [dict(name=result["session"], hardware=gpu, orphan=False)])
                    code = result["http_status"]
                    self._update(alias, last_result=code or result["error_code"])
                    if code == 412:
                        break  # quota/precondition: do not try a different device in this round
                    if code != 503:
                        return self._update(alias, status="failed")
                if stop.is_set():
                    break
                if n == opts["max_rounds"]:
                    return self._update(alias, status="exhausted")
                delay = timedelta(minutes=opts["interval_minutes"])
                self._update(alias, status="waiting", next_attempt_at=(datetime.now(timezone.utc)+delay).isoformat())
                if stop.wait(delay.total_seconds()):
                    break
            self._update(alias, status="stopped", next_attempt_at=None)
        except Exception as exc:
            self._update(alias, status="failed", last_result=getattr(exc, "error_code", "watch_failed"), next_attempt_at=None)
        finally:
            with self._lock:
                del self._running[alias]


def watch_request(action, port, payload):
    """The server owns all threads; CLI calls never leave this machine or follow redirects."""
    conn = HTTPConnection("127.0.0.1", port, timeout=60)
    path = "/api/v1/cli/watch"
    try:
        if action == "status":
            conn.request("GET", path)
        else:
            conn.request("POST", f"{path}/{action}", json.dumps(payload), {
                "Content-Type": "application/json", "Origin": f"http://127.0.0.1:{port}", "Sec-Fetch-Site": "same-origin"})
        response = conn.getresponse()
        data = json.loads(response.read())
        if response.status != 200:
            raise ValueError(data.get("error_code", "watch_request_failed"))
        return data
    except OSError:
        raise colab_cli.ColabError("dashboard_unavailable") from None
    finally:
        conn.close()
