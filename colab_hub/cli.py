"""Deterministic JSON CLI. With HF_REPO_ID set, all reads and mutations use the shared ledger."""
from __future__ import annotations

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
import sys

from . import colab_cli, local_config, profiles
from .bootstrap import claim_task
from .watcher import DEFAULT_GPUS, watch_request
from .hf_store import HFStore, sha256_file
from .ledger import Ledger, LedgerError, AuthorizationError, LeaseConflict
from .models import Account, HardwareInfo, TaskSpec, from_jsonable, redact, timestamp, to_jsonable, utc_now
from .server import bootstrap_payload, serve


class Parser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError("invalid command arguments; see --help")


def _parser():
    parser = Parser(prog="colab-hub")
    parser.add_argument("--root", default=os.getenv("COLAB_HUB_ROOT", str(local_config.default_root())))
    parser.add_argument("--hf-repo-id", default=os.getenv("HF_REPO_ID"))
    parser.add_argument("--hf-repo-type", choices=("model", "dataset"), default=os.getenv("HF_REPO_TYPE"))
    parser.add_argument("--json", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    def group(name, choices):
        p = sub.add_parser(name)
        p.add_argument("action", choices=choices.split())
        return p
    config = group("config", "set show")
    config.add_argument("--hf-repo-id", default=argparse.SUPPRESS)
    config.add_argument("--hf-repo-type", choices=("model", "dataset"), default=argparse.SUPPRESS)
    config.add_argument("--save-token", action="store_true")
    server = group("server", "start")
    server.add_argument("--open", action="store_true")
    server.add_argument("--host", default="127.0.0.1")
    server.add_argument("--port", type=int)
    sub.add_parser("status")
    account = group("accounts", "list add update retire")
    account.add_argument("--alias")
    account.add_argument("--type", choices=["white", "black"])
    account.add_argument("--connected-at")
    account.add_argument("--warranty-start")
    account.add_argument("--warranty-end")
    account.add_argument("--balance-note")
    account.add_argument("--no-drive", action="store_true")
    account.add_argument("--colab-config")
    account.add_argument("--colab-auth", choices=("adc", "oauth2"))
    account.add_argument("--colab-adc-file")
    account.add_argument("--proxy-url")
    queue = group("queue", "list add activate pause cancel requeue split-eval")
    queue.add_argument("--task-id")
    queue.add_argument("--spec", type=Path)
    queue.add_argument("--reason", default="")
    queue.add_argument("--count", type=int, default=1)
    queue.add_argument("--priority", type=int)
    group("leases", "list inspect reclaim").add_argument("--task-id")
    claim = group("claim", "preview cas")
    claim.add_argument("--worker-id", required=True)
    claim.add_argument("--account-alias", required=True)
    claim.add_argument("--hardware", type=Path, help="offline hardware snapshot, for preview only")
    claim.add_argument("--task-id")
    group("heartbeat", "inspect").add_argument("--worker-id", required=True)
    verify = group("checkpoint", "verify")
    verify.add_argument("--path", type=Path)
    verify.add_argument("--run-id")
    verify.add_argument("--arm")
    command = group("command", "bootstrap")
    command.add_argument("--task-id", required=True)
    command.add_argument("--account-alias", required=True)
    command.add_argument("--worker-id")
    group("hf", "sync-pull")
    cli = group("cli", "sync usage sessions login provision launch stop watch")
    cli.add_argument("watch_action", nargs="?", choices=("start", "status", "stop"))
    cli.add_argument("--alias")
    cli.add_argument("--session", "--session-name", dest="session")
    cli.add_argument("--gpu", choices=colab_cli.GPUS, default="H100")
    cli.add_argument("--high-mem", action="store_true")
    cli.add_argument("--repo-zip")
    cli.add_argument("--task-id")
    cli.add_argument("--gpus", default=",".join(DEFAULT_GPUS))
    cli.add_argument("--interval-minutes", type=int, default=12)
    cli.add_argument("--max-rounds", type=int, default=20)
    cli.add_argument("--port", type=int)
    return parser


def _verify_local(path):
    root = path if path.is_dir() else path.parent
    def read(rel):
        return json.loads((root/rel).read_bytes())
    pointer = read("latest.json")
    name = f"gen-{int(pointer['generation'])}"
    marker, manifest = read(name+"/COMMITTED"), read(name+"/manifest.json")
    if (pointer["sha256"] != sha256_file(root/name/"COMMITTED") or
        marker["sha256"] != sha256_file(root/name/"manifest.json") or manifest["run"] != pointer["run"] or
        manifest["generation"] != pointer["generation"] or len(manifest["shards"]) != manifest["world"] or not manifest["shards"]):
        raise ValueError("invalid checkpoint metadata")
    for i, record in enumerate(manifest["shards"]):
        part = root/name/f"rank-{i}.pt"
        if (record != read(f"{name}/rank-{i}.json") or part.stat().st_size != record["bytes"] or
                sha256_file(part) != record["sha256"]):
            raise ValueError("invalid checkpoint shard")
    return dict(verified=True, step=pointer["generation"])


def _cli(args, ledger):
    action, alias = args.action, args.alias
    if action == "watch":
        if not args.watch_action or (args.watch_action != "status" and not alias):
            raise ValueError("choose watch status or start/stop with --alias")
        payload = dict(alias=alias)
        if args.watch_action == "start":
            payload.update(gpus=args.gpus.split(","), interval_minutes=args.interval_minutes,
                           max_rounds=args.max_rounds, session_name=args.session)
        return watch_request(args.watch_action, args.port, payload)
    if args.watch_action:
        raise ValueError("unexpected CLI action")
    if action == "sync":
        return colab_cli.sync(ledger, alias)
    account = ledger.get_account(alias) if alias else None
    if action in ("sessions", "usage"):
        return getattr(colab_cli, action)(account=account)
    if not account or (action != "stop" and account.status != "active"):
        raise ValueError("an active --alias is required")
    if action == "login":
        return profiles.login(account)
    if not args.session:
        raise ValueError("--session is required")
    if action == "provision":
        return colab_cli.provision(args.session, gpu=args.gpu, high_mem=args.high_mem, account=account)
    if action == "stop":
        return colab_cli.stop(args.session, account=account)
    colab_cli.check_launch(ledger, alias, args.task_id)
    return colab_cli.launch_bootstrap(args.session, repo_url_or_zip=args.repo_zip, account_alias=account.alias,
        account_type=account.type, hf_repo_id=ledger.store.repo_id, hf_repo_type=ledger.store.repo_type,
        task_id=args.task_id, account=account)


def dispatch(args, ledger):
    cmd, action = args.command, getattr(args, "action", "")
    if cmd == "cli":
        return _cli(args, ledger)
    if cmd == "server":
        return serve(ledger, args.host, args.port, open_browser=args.open)
    if cmd == "status":
        return ledger.read_status()
    if cmd == "accounts":
        if action == "list":
            return ledger.list_accounts()
        if action == "add":
            connected = args.connected_at or utc_now()
            start, end = args.warranty_start, args.warranty_end
            if args.type == "black":
                start = start or connected
                end = end or (timestamp(start)+timedelta(days=3)).isoformat()
            return ledger.add_account(Account(args.alias, args.type, connected_at=connected, warranty_start_at=start,
                warranty_end_at=end, drive_trusted=args.type == "white" and not args.no_drive,
                balance_note=args.balance_note or "", **profiles.profile_options(args, root=ledger.root)))
        if action == "update":
            changes = dict(drive_trusted=False if args.no_drive else None, connected_at=args.connected_at, warranty_start_at=args.warranty_start,
                           balance_note=args.balance_note, warranty_end_at=args.warranty_end,
                           **profiles.profile_options(args, ledger.get_account(args.alias), root=ledger.root))
            return ledger.update_account(args.alias, **{k: v for k, v in changes.items() if v is not None})
        return ledger.retire_account(args.alias)
    if cmd == "queue":
        if action == "list":
            return ledger.list_tasks()
        if action == "add":
            if not args.spec:
                raise ValueError("--spec required")
            spec = json.loads(args.spec.read_text(encoding="utf-8-sig"))
            return ledger.add_task(from_jsonable(TaskSpec, spec))
        if action == "split-eval":
            return ledger.split_eval(args.task_id, args.count)
        if action == "activate":
            return ledger.activate_task(args.task_id, args.priority)
        if action == "requeue":
            return ledger.requeue_task(args.task_id, args.reason, args.priority)
        return (ledger.pause_task if action == "pause" else ledger.cancel_task)(args.task_id)
    if cmd == "leases":
        if action == "list":
            return ledger.list_leases()
        return (ledger.get_lease if action == "inspect" else ledger.reclaim_lease)(args.task_id)
    if cmd == "claim":
        if args.hardware and action != "preview":
            raise ValueError("synthetic hardware is preview-only")
        hw = HardwareInfo(**json.loads(args.hardware.read_bytes())) if args.hardware else None
        return claim_task(ledger, worker_id=args.worker_id, account_alias=args.account_alias,
                          hardware=hw, task_id=args.task_id, preview=action == "preview")
    if cmd == "heartbeat":
        return ledger.read_heartbeat(args.worker_id)
    if cmd == "checkpoint":
        if args.path:
            return _verify_local(args.path)
        if not ledger.store or not args.run_id or not args.arm:
            raise ValueError("specify --path or HF repository, --run-id and --arm")
        doc = ledger.store.verify_checkpoint(run_id=args.run_id, arm=args.arm)
        return dict(verified=True, step=doc["step"], files=len(doc["files"]))
    if cmd == "command":
        return bootstrap_payload(ledger, args.task_id, args.account_alias, args.worker_id)
    if cmd == "hf":
        if not ledger.store:
            raise ValueError("HF_REPO_ID required")
        return ledger.read_status()
    raise ValueError("unknown command")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    json_mode = "--json" in argv
    try:
        args = _parser().parse_args([arg for arg in argv if arg != "--json"])
        watch = args.command == "cli" and args.action == "watch"
        value = local_config.resolve(args)
        if watch:
            value = dispatch(args, None)
        elif args.command != "config":
            with local_config.runtime_token(args):
                store = HFStore(args.hf_repo_id, repo_type=args.hf_repo_type) if args.hf_repo_id else None
                value = dispatch(args, Ledger(args.root, store))
        if value is not None or args.command != "server":
            print(redact(json.dumps(to_jsonable(value), ensure_ascii=False, sort_keys=True,
                                    allow_nan=False, indent=None if json_mode else 2)))
        return 2 if isinstance(value, dict) and value.get("ok") is False else 0
    except Exception as exc:
        codes = {AuthorizationError: "not_authorized", LeaseConflict: "lease_conflict", LedgerError: "ledger_error",
                 FileNotFoundError: "not_found", ValueError: "invalid_input", TypeError: "invalid_input",
                 json.JSONDecodeError: "invalid_json", KeyError: "invalid_schema"}
        error = dict(error_code=getattr(exc, "error_code", codes.get(type(exc), "operation_failed")), message=redact(exc))
        print(json.dumps(error, ensure_ascii=False, sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
