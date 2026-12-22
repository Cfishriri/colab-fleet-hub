"""Non-interactive bridge to the public `colab` CLI. Never log argv or raw CLI output."""
from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess

from .models import external_path, redact, utc_now, validate_id
from .profiles import configured, proxy_env

GPUS = ("H100", "A100", "G4", "L4", "T4")


def _colab_bin():
    explicit = os.environ.get("COLAB_CLI_BIN")
    if explicit and Path(explicit).is_file():
        return explicit
    found = shutil.which("colab")
    if found:
        return found
    for name in ("colab.exe", "colab"):
        candidate = Path.home() / ".local" / "bin" / name
        if candidate.is_file():
            return str(candidate)
    return "colab"


class ColabError(RuntimeError):
    def __init__(self, code="colab_failed", status=None):
        super().__init__(code)
        self.error_code, self.http_status = code, status


def _run(*args, config_path=None, account=None, runner=None, code=None, timeout=90):
    cmd = ["colab" if runner is not None else _colab_bin()]
    env = {k: v for k, v in os.environ.items() if not k.startswith("COLAB_HUB_PROXY_") and k not in {
        "HF_TOKEN", "HUGGINGFACE_TOKEN", "HUGGING_FACE_HUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN",
        "GOOGLE_APPLICATION_CREDENTIALS", "PASSWORD"}}
    if account:
        config_path = account.colab_config or config_path
        if account.colab_auth_mode == "adc":
            if not config_path or not account.colab_adc_file:
                raise ValueError("configure local ADC and sessions paths first")
            cmd.append("--auth=adc")
            env["GOOGLE_APPLICATION_CREDENTIALS"] = str(external_path(account.colab_adc_file))
        env.update(proxy_env(account))
    if config_path:
        path = external_path(str(config_path))  # the official CLI writes session credentials here
        cmd.extend(["--config", str(path)])
    if any(redact(value) != value for value in (*cmd, *args)):
        raise ValueError("secret-like CLI argument rejected")
    kwargs = dict(input=code) if code is not None else dict(stdin=subprocess.DEVNULL)
    try:
        result = (runner or subprocess.run)(cmd + list(args), capture_output=True, text=True, encoding="utf-8",
                                            errors="replace", check=False, env=env, timeout=timeout, **kwargs)
    except subprocess.TimeoutExpired:
        raise ColabError("colab_timeout") from None
    except FileNotFoundError:
        raise ColabError("colab_not_installed") from None
    except Exception:
        raise ColabError() from None
    detail = f"{result.stderr}\n{result.stdout}"
    if re.search(r"Enter the authorization code|No valid default credentials|invalid_grant", detail, re.I):
        raise ColabError("login_required")
    if result.returncode:
        if re.search(r"\b412\b|precondition failed|too many active sessions", detail, re.I):
            raise ColabError("session_limit", 412)
        if re.search(r"\b503\b", detail):
            raise ColabError("capacity_unavailable", 503)
        raise ColabError()
    return redact(result.stdout or "")


def usage(config_path=None, *, account=None, runner=None):
    text = _run("usage", config_path=config_path, account=account, runner=runner)
    def number(label):
        match = re.search(rf"(?im)^\s*{label}:\s*(-?[\d,]+(?:\.\d+)?)\b", text)
        if not match:
            raise ColabError("invalid_usage")
        return match[1].replace(",", "")
    return dict(balance_cu=float(number("Current balance")), rate_per_hour=float(number("Usage rate")),
                active_assignments=int(number("Active assignments")))


def sessions(config_path=None, *, account=None, runner=None):
    text = _run("sessions", config_path=config_path, account=account, runner=runner)
    rows = []
    for line in text.splitlines():
        match = re.fullmatch(r"\[([^\]]+)\]\s+([\w.:-]+)\s*\|\s*Hardware:\s*([^|]+)\|\s*Shape:\s*([^|]+)"
                             r"\|\s*Variant:\s*([^|]+)(?:\|\s*Status:.*)?", line.strip())
        if match:
            name, endpoint, hardware, shape, variant = (part.strip() for part in match.groups())
            rows.append(dict(name=name, orphan=name == "?", endpoint=endpoint, hardware=hardware,
                             shape=shape, variant=variant))
        elif "|" in line:
            raise ColabError("invalid_sessions")
    if not rows and "No active sessions found on server" not in text:
        raise ColabError("invalid_sessions")  # unknown output is never permission to allocate
    return rows


def provision(session_name, *, gpu="H100", high_mem=False, config_path=None, account=None, runner=None):
    if gpu not in GPUS:
        raise ValueError("unsupported GPU")
    args = ["new", "-s", validate_id(session_name, "session"), "--gpu", gpu]
    if high_mem and gpu in ("A100", "T4"):
        args.append("--high-mem")
    try:
        output = _run(*args, config_path=config_path, account=account, runner=runner, timeout=240)
    except ColabError as exc:
        return dict(ok=False, session=session_name, gpu=gpu, error_code=exc.error_code, http_status=exc.http_status)
    if "Session READY" not in output:
        raise ColabError("allocation_unconfirmed")
    return dict(ok=True, session=session_name, gpu=gpu)


def stop(session_name, *, config_path=None, account=None, runner=None):
    _run("stop", "-s", validate_id(session_name, "session"), config_path=config_path, account=account, runner=runner)
    return dict(ok=True, session=session_name)


def sync(ledger, alias=None, *, runner=None, include_default=False):
    accounts = [ledger.get_account(alias)] if alias else [a for a in ledger.list_accounts()
        if configured(a) or (include_default and a.status == "active" and a.colab_auth_mode == "oauth2")]
    results = []
    for account in accounts:
        if account.status != "active":
            raise ValueError("inactive account")
        try:
            if include_default and account.colab_auth_mode == "adc" and not Path(account.colab_adc_file).is_file():
                raise ColabError("login_required")
            info = usage(account=account, runner=runner)
            active = sessions(account=account, runner=runner)
        except ColabError as exc:
            if alias:
                raise
            results.append(dict(alias=account.alias, ok=False, error_code=exc.error_code))
            continue
        balance, rate = info["balance_cu"], info["rate_per_hour"]
        row = ledger.update_account(account.alias, cli_balance_cu=balance, cli_rate_per_hour=rate,
                                    cli_active_sessions=active, cli_synced_at=utc_now(),
                                    balance_note=f"{balance:.2f} CU · {rate:.2f} CU/h · {len(active)} 在线")
        results.append(dict(alias=row.alias, ok=True, **info, sessions=active, synced_at=row.cli_synced_at))
    return results[0] if alias else results


def check_launch(ledger, alias, task_id):
    from .ledger import AuthorizationError
    if not any(t.authorized and t.storage_policy != "drive_required" and (task_id is None or task_id == t.task_id)
               for t in ledger.candidates(alias)):
        raise AuthorizationError("no authorized, runnable task for this CLI account")
    if not ledger.store:
        raise ValueError("cli launch requires a shared HF ledger")


def launch_bootstrap(session_name, *, repo_url_or_zip, account_alias, account_type, hf_repo_id,
                     hf_repo_type="dataset", task_id=None, config_path=None, timeout=0, account=None, runner=None):
    from ._launch import launch
    from .hf_store import parse_repo
    if account_type not in ("white", "black") or timeout < 0:
        raise ValueError("invalid launch options")
    session_name = validate_id(session_name, "session")
    kind, repo = parse_repo(hf_repo_id, hf_repo_type)
    values = dict(HF_REPO_ID=repo, HF_REPO_TYPE=kind, COLAB_ACCOUNT_ALIAS=validate_id(account_alias),
                  COLAB_ACCOUNT_TYPE=account_type, COLAB_NO_DRIVE="1",
                  COLAB_TASK_ID=validate_id(task_id) if task_id is not None else "")
    def call(command, *args, **kwargs):
        return _run(command, "-s", session_name, *args, account=account, config_path=config_path,
                    runner=runner, **kwargs)
    launch(call, repo_url_or_zip, values, timeout)
    return dict(ok=True, session=session_name, task_id=task_id)
