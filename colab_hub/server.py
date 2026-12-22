"""Loopback-only browser console; all mutations require same-origin JSON requests."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import webbrowser
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import colab_cli
from .ledger import AuthorizationError, LeaseConflict, LedgerError
from .web_control import WebControl
from .watcher import GPUWatcherManager
from .models import to_jsonable, validate_id


HTML = Path(__file__).with_name("dashboard.html").read_text(encoding="utf8")


def bootstrap_payload(ledger, task_id, alias=None, worker_id=None):
    task = ledger.get_task(task_id)
    repo = ledger.store.repo_id if ledger.store else "${HF_REPO_ID}"
    repo_type = ledger.store.repo_type if ledger.store else "${HF_REPO_TYPE}"
    account = ledger.get_account(alias) if alias else None
    args = ["--task-id", task.task_id]
    if account:
        args += ["--account-alias", account.alias]
    if worker_id:
        args += ["--worker-id", validate_id(worker_id)]
    script = ("import os, subprocess, sys\nfrom google.colab import userdata\n"
              f"cmd = [sys.executable, str(script.with_name('w2s_colab_bootstrap.py')), *{args!r}]\n"
              f"subprocess.run(cmd, env={{**runtime_env(), 'HF_REPO_ID': {repo!r}, "
              f"'HF_REPO_TYPE': {repo_type!r}, 'COLAB_ACCOUNT_TYPE': {account.type if account else '${ACCOUNT_TYPE}'!r}, "
              "'HF_TOKEN': userdata.get('HF_TOKEN')}, check=True)")
    return dict(task_id=task_id, authorized=task.authorized, args=dict(task_id=task_id, hf_repo_id=repo, hf_repo_type=repo_type,
                account_alias=alias, worker_id=worker_id), script=script, command="python scripts/w2s_colab_bootstrap.py "+" ".join(args))


def _unique_fields(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate key")
    return result


def _invalid_constant(value):
    raise ValueError("invalid JSON constant")


def make_handler(ledger, manager=None):
    manager = manager or GPUWatcherManager(ledger)
    control = WebControl(ledger, manager)
    routes = {"/api/v1/" + key: action for key, action in control.actions.items()}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def reply(self, value, status=200, *, html=False):
            data = (value if html else json.dumps(to_jsonable(value), ensure_ascii=False, sort_keys=True, allow_nan=False)).encode()
            self.send_response(status)
            self.send_header("Content-Type", ("text/html" if html else "application/json")+"; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                             "style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _loopback(self):
            hosts = self.headers.get_all("Host", [])
            suffix = "" if self.server.server_port == 80 else f":{self.server.server_port}"
            return (self.client_address[0] == "127.0.0.1" and len(hosts) == 1 and
                    hosts[0].lower() in {h + suffix for h in ("127.0.0.1", "localhost")})

        def _drain(self):
            try:
                length = int(self.headers.get("Content-Length", 0))
                if 0 < length <= 8192:
                    self.rfile.read(length)
            except Exception:
                pass

        def do_POST(self):
            if (not self._loopback() or self.headers.get_all("Origin", []) != ["http://" + self.headers["Host"]]
                    or self.headers.get_all("Sec-Fetch-Site", []) != ["same-origin"]):
                self._drain()
                return self.reply({"error_code": "forbidden_origin"}, 403)
            if len(self.headers.get_all("Content-Type", [])) != 1 or self.headers.get_content_type() != "application/json":
                self._drain()
                return self.reply({"error_code": "json_required"}, 415)
            if self.path not in routes:
                self._drain()
                return self.reply({"error_code": "not_found"}, 404)
            try:
                length = int(self.headers.get("Content-Length", 0))
                if (not 0 < length <= 8192 or "Transfer-Encoding" in self.headers or
                        len(self.headers.get_all("Content-Length", [])) != 1):
                    raise ValueError
                body = json.loads(self.rfile.read(length).decode("utf8"), object_pairs_hook=_unique_fields,
                                  parse_constant=_invalid_constant)
                if not isinstance(body, dict):
                    raise ValueError
                return self.reply(routes[self.path](**body))
            except AuthorizationError:
                return self.reply({"error_code": "not_authorized"}, 403)
            except LeaseConflict:
                return self.reply({"error_code": "lease_conflict"}, 409)
            except (TypeError, ValueError, LedgerError, RecursionError):
                return self.reply({"error_code": "invalid_request"}, 400)
            except colab_cli.ColabError as exc:
                return self.reply({"error_code": exc.error_code}, 502)
            except Exception:
                return self.reply({"error_code": "sync_failed"}, 503)

        def do_GET(self):
            if not self._loopback():
                return self.reply({"error_code": "invalid_host"}, 403)
            parsed = urlparse(self.path)
            route = parsed.path.rstrip("/")
            try:
                if not route:
                    return self.reply(HTML, html=True)
                if route.startswith("/api/v1/bootstrap/"):
                    alias = parse_qs(parsed.query).get("account", [None])[0]
                    return self.reply(bootstrap_payload(ledger, route.rsplit("/", 1)[-1], alias))
                if route == "/api/v1/cli/watch":
                    return self.reply(dict(watchers=manager.snapshot(), warnings=ledger.cached_warnings()))
                if route == "/api/v1/status":
                    return self.reply(control.status())
                if route == "/api/v1/cli/launch":
                    return self.reply(dict(launches=control.launches(ledger.snapshot()["leases"].values())))
                if route in {"/api/v1/"+k for k in ("accounts", "tasks", "leases", "workers", "progress", "events")}:
                    key = route.rsplit("/", 1)[-1]
                    return self.reply({key: control.status()[key]})
                return self.reply({"error_code": "not_found"}, 404)
            except LedgerError:
                return self.reply({"error_code": "ledger_error"}, 404)
            except Exception:
                return self.reply({"error_code": "sync_failed"}, 503)
    return Handler


def serve(ledger, host="127.0.0.1", port=8765, *, open_browser=False):
    if host != "127.0.0.1":
        raise ValueError("dashboard requires 127.0.0.1")
    manager = GPUWatcherManager(ledger)
    with ThreadingHTTPServer((host, port), make_handler(ledger, manager)) as server:
        try:
            if open_browser:
                webbrowser.open(f"http://127.0.0.1:{server.server_port}")
            server.serve_forever()
        finally:
            manager.close()
