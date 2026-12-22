from __future__ import annotations


from datetime import datetime, timedelta, timezone


import json


from pathlib import Path


import threading


import time


import pytest


from colab_hub.bootstrap import NO_MATCH_RELEASE, claim_task, match_tasks


from colab_hub.eta import eval_eta, session_countdown, train_eta, warranty_countdown


from colab_hub.hf_store import HFStore


from colab_hub.ledger import AuthorizationError, Ledger, LeaseConflict


from colab_hub.models import Account, HardwareInfo, Heartbeat, TaskSpec


from colab_hub.server import make_handler


from colab_hub.storage import DriveBackend, durable_due


class HubError(RuntimeError):
    def __init__(self, status_code: int, message: str = "failure"):
        super().__init__(message)
        self.status_code = status_code


class FakeHub:
    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.commits: list[dict] = []
        self.failures: list[int] = []
        self.head = "root"
        self.staging_seen = []
        self.lock = threading.Lock()
        self.history = {"root": {}}
        self.before_commit = None

    def repo_info(self, repo_id, revision=None):
        return {"sha": self.head, "private": True}

    def download_file(self, repo_id, path, revision=None):
        files = self.files if revision == self.head else self.history[revision]
        if path not in files:
            raise FileNotFoundError(path)
        return files[path]

    def list_files(self, repo_id, prefix=None, revision=None):
        return [path for path in sorted(self.files) if not prefix or path.startswith(prefix)]

    def create_commit(self, repo_id, operations, commit_message, repo_type="model", revision="control", parent_commit=None):
        if self.before_commit:
            self.before_commit(commit_message)
        with self.lock:
            return self._commit(operations, commit_message, parent_commit)

    def _commit(self, operations, commit_message, parent_commit):
        if self.failures:
            raise HubError(self.failures.pop(0))
        if parent_commit != self.head:
            raise HubError(409, "parent conflict")
        for op in operations:
            path = getattr(op, "path_in_repo", None) or op.path_in_repo
            if type(op).__name__ == "CommitOperationDelete":
                self.files.pop(path, None)
                continue
            source = getattr(op, "path_or_fileobj", None)
            if source is not None:
                if isinstance(source, str):
                    data = Path(source).read_bytes()
                else:
                    source.seek(0)
                    data = source.read()
            else:
                data = op.data
            self.files[path] = bytes(data)
        self.head = f"commit-{len(self.commits)+1}"
        self.history[self.head] = dict(self.files)
        result = {"oid": self.head}
        self.commits.append({"operations": operations, "message": commit_message, "parent": parent_commit})
        return result


def test_package_models_and_ledger_authorization_and_fence(tmp_path):
    ledger = Ledger(tmp_path)
    account = ledger.add_account(Account("black-1", "black", warranty_end_at="2099-01-01T00:00:00Z"))
    task = ledger.add_task(TaskSpec("task-1", "train", "run-1", requires_gpu_classes=("H100_80G",), min_vram_gib=1))
    hardware = HardwareInfo(gpu_class="H100_80G", vram_bytes=2**30, ram_bytes=200 * 2**30, local_free_bytes=100 * 2**30)
    assert claim_task(ledger, worker_id="worker-1", account_alias=account.alias, hardware=hardware) == NO_MATCH_RELEASE
    ledger.activate_task(task.task_id)
    lease = claim_task(ledger, worker_id="worker-1", account_alias=account.alias, hardware=hardware)
    assert lease.task_id == task.task_id
    with pytest.raises(LeaseConflict):
        ledger.claim_task(task.task_id, "worker-2", account.alias)
    with pytest.raises(LeaseConflict):
        ledger.renew_lease(task.task_id, lease.lease_id, lease.fencing_token + 1)


def test_ledger_expired_reclaim_increments_fence(tmp_path):
    ledger = Ledger(tmp_path)
    ledger.add_account(Account("black-1", "black", warranty_end_at="2099-01-01T00:00:00Z"))
    ledger.add_task(TaskSpec("task-1", "eval", "run-1"))
    ledger.activate_task("task-1")
    first = ledger.claim_task("task-1", "w1", "black-1", ttl_seconds=1, now="2020-01-01T00:00:00Z")
    ledger.reclaim_lease("task-1", now="2020-01-01T00:02:00Z")
    second = ledger.claim_task("task-1", "w2", "black-1", ttl_seconds=600, now="2020-01-01T00:02:01Z")
    assert second.fencing_token == first.fencing_token + 1


def test_eta_countdowns_and_stale():
    now = "2026-12-22T00:00:00Z"
    result = train_eta(50, 100, step_seconds=2, sync_seconds=1, now=now)
    assert result["remaining"] == 50 and not result["stale"]
    assert eval_eta(2, 4, block_seconds=3, now=now)["seconds"] == 6
    assert session_countdown(now, now=now)["seconds"] == 22.5 * 3600
    assert warranty_countdown("2026-12-23T00:00:00Z", now=now)["seconds"] == 24 * 3600


def test_durable_schedule():
    assert durable_due(10, last_durable_step=0, durable_every=50) is False
    assert durable_due(50, last_durable_step=0, durable_every=50) is True
    assert durable_due(100, last_durable_step=50, durable_every=50) is True
    assert durable_due(7, last_durable_step=1, durable_every=50, force=True) is True


def test_hf_store_chunk_resume_cas_and_restore(tmp_path):
    api = FakeHub()
    store = HFStore("org/private", api=api, chunk_bytes=64 * 1024, sleep=lambda _: None)
    source = tmp_path / "payload.bin"
    source.write_bytes(bytes(range(256)) * 1024)
    receipt = store.publish_file(source, "worker/w1/payload.bin")
    assert receipt.bytes_total == source.stat().st_size
    assert any(path == "worker/w1/payload.bin" for path in api.files)
    api.failures = [409, 429]
    assert store.publish_file(source, "worker/w1/payload.bin").verified

    generation = tmp_path / "gen-50"
    (generation / "rank-0").mkdir(parents=True)
    (generation / "rank-0" / "shard.pt").write_bytes(bytes(range(128)) * 2048)
    committed = store.publish_checkpoint(generation, run_id="run-1", arm="D0", step=50)
    assert committed.verified
    assert "runs/run-1/arms/D0/latest.json" in api.files
    assert not any("latest.json" in p and "/staging/" in p for p in api.files)
    restored = tmp_path / "restored"
    manifest = store.restore_latest(run_id="run-1", arm="D0", target=restored)
    assert manifest["step"] == 50
    assert (restored / "rank-0" / "shard.pt").read_bytes() == (generation / "rank-0" / "shard.pt").read_bytes()


def test_hf_store_rejects_tampered_chunk(tmp_path):
    api = FakeHub()
    store = HFStore("org/private", api=api, chunk_bytes=16, sleep=lambda _: None)
    generation = tmp_path / "gen-1"
    generation.mkdir()
    (generation / "state.bin").write_bytes(b"checkpoint")
    store.publish_checkpoint(generation, run_id="run-1", arm="L0", step=1)
    chunk = next(path for path in api.files if "/staging/" in path)
    api.files[chunk] = b"tampered"
    with pytest.raises(ValueError, match="checksum"):
        store.restore_latest(run_id="run-1", arm="L0", target=tmp_path / "bad")


def test_drive_backend_atomic(tmp_path):
    source = tmp_path / "source"; source.write_bytes(b"ok")
    backend = DriveBackend(tmp_path / "drive")
    receipt = backend.publish_file(source, "a/b.txt")
    assert receipt.verified and (tmp_path / "drive" / "a/b.txt").read_bytes() == b"ok"


def test_bootstrap_hardware_no_match():
    task = TaskSpec("t", "train", "r", authorized=True, status="active", requires_gpu_classes=("H100_80G",), min_vram_gib=80)
    assert match_tasks([task], HardwareInfo(gpu_class="L4_24G", vram_bytes=24 * 2**30), "white") == []


def test_server_status_tasks_bootstrap_and_dashboard(tmp_path):
    import urllib.request
    from http.server import ThreadingHTTPServer
    from threading import Thread
    ledger = Ledger(tmp_path)
    ledger.add_account(Account("white-1", "white"))
    ledger.add_task(TaskSpec("task-1", "train", "run-1"))
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(ledger))
    thread = Thread(target=server.serve_forever, daemon=True); thread.start()
    base = f"http://127.0.0.1:{server.server_port}"
    try:
        status = json.loads(urllib.request.urlopen(base + "/api/v1/status").read())
        assert len(status["tasks"]) == 1
        tasks = json.loads(urllib.request.urlopen(base + "/api/v1/tasks").read())
        assert tasks["tasks"] == status["tasks"]
        html = urllib.request.urlopen(base + "/").read().decode("utf8")
        assert "Colab Hub 多号多卡控制面" in html and "账号台账" in html
        bootstrap = json.loads(urllib.request.urlopen(base + "/api/v1/bootstrap/task-1").read())
        assert bootstrap["args"]["hf_repo_id"] == "${HF_REPO_ID}"
    finally:
        server.shutdown(); thread.join(timeout=2); server.server_close()


def test_streamed_interruption_retry_atomic_publish_and_retire(tmp_path):
    api, sleeps = FakeHub(), []
    store = HFStore("org/private", api=api, chunk_bytes=64*1024, sleep=sleeps.append)
    gen = tmp_path/"gen"
    gen.mkdir()
    payload = gen/"rank-0.pt"
    payload.write_bytes(bytes(range(256))*800)
    def fail_second(message):
        if message == "stage checkpoint chunk" and len(api.files) == 1:
            raise InterruptedError("interrupted")
    api.before_commit = fail_second
    opts = dict(run_id="r", arm="L0")
    with pytest.raises(InterruptedError):
        store.publish_checkpoint(gen, step=1, **opts)
    assert store.latest(**opts) is None and len(api.files) == 1
    api.before_commit = None
    api.failures = [409, 429, 503]
    result = store.publish_checkpoint(gen, step=1, **opts)
    assert len(sleeps) == 3 and result.bytes_uploaded == payload.stat().st_size-64*1024
    final = api.commits[-1]["operations"]
    assert {op.path_in_repo.split("/")[-1] for op in final} == {"manifest.json", "COMMITTED", "latest.json"}
    payload.write_bytes(b"new-state")
    store.publish_checkpoint(gen, step=2, **opts)
    assert store.verify_checkpoint(**opts)["step"] == 2
    assert not any("/gen-1/" in p for p in api.files)
    with pytest.raises(ValueError, match="current"):
        store.retire(generation="gen-2", **opts)
    assert all(c["parent"] for c in api.commits)


def test_bad_readback_cannot_publish_new_pointer(tmp_path):
    api = FakeHub()
    store = HFStore("org/private", api=api, chunk_bytes=8)
    root = tmp_path/"g"
    root.mkdir()
    (root/"state").write_bytes(b"old")
    store.publish_checkpoint(root, run_id="run", arm="D0", step=1)
    (root/"state").write_bytes(b"new")
    raw = api.download_file
    def corrupt(repo_id, path, revision):
        return b"bad" if "/staging/gen-2/" in path else raw(repo_id, path, revision)
    api.download_file = corrupt
    with pytest.raises(ValueError, match="checksum"):
        store.publish_checkpoint(root, run_id="run", arm="D0", step=2)
    assert store.verify_checkpoint(run_id="run", arm="D0")["step"] == 1


def test_concurrent_hf_workers_recompute_cas_and_fence(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from colab_hub.models import utc_now
    api = FakeHub()
    clients = [Ledger(tmp_path/str(i), HFStore("org/private", api=api, sleep=lambda _: None)) for i in range(2)]
    primary = clients[0]
    for i in range(2):
        primary.add_account(Account(f"a{i}", "white"))
    primary.add_task(TaskSpec("t", "train", "r", arm="D0", target_steps=100))
    with pytest.raises(AuthorizationError):
        primary.requeue_task("t")
    primary.activate_task("t")
    barrier = threading.Barrier(2)
    def rendezvous(message):
        if message == "lease.claim":
            barrier.wait(timeout=5)
    api.before_commit = rendezvous
    def attempt(i):
        try:
            return clients[i].claim_task("t", f"w{i}", f"a{i}")
        except LeaseConflict:
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(attempt, range(2)))
    api.before_commit = None
    winner, = [r for r in results if r]
    primary.reclaim_lease("t", now=(datetime.now(timezone.utc)+timedelta(hours=1)).isoformat())
    new = primary.claim_task("t", "next", "a0")
    assert new.fencing_token == winner.fencing_token + 1
    with pytest.raises(LeaseConflict):
        clients[1].store.publish_metadata("runs/r/files/D0/progress.json", {"step": 1}, lease=winner)
    with pytest.raises(LeaseConflict):
        clients[1].mark_failed(winner)
    assert primary.get_task("t").status == "running"
    assert primary.store.publish_metadata("runs/r/files/D0/progress.json", {"step": 1}, lease=new).verified
    hb = Heartbeat("next", "a0", "t", new.lease_id, new.fencing_token, HardwareInfo(), local_step=1,
                   target_steps=100, step_seconds=2, updated_at=utc_now())
    primary.write_heartbeat(hb)
    status = clients[1].read_status()
    assert status["progress"]["t"]["eta"]["at"].endswith("+08:00")
    assert status["progress"]["t"]["session"]["seconds"] > 0
    assert "workers/next/heartbeat.json" in api.files
    primary.retire_account("a0")
    assert clients[1].get_lease("t").state == "handoff"


def test_lease_change_during_final_commit_is_rechecked(tmp_path):
    api = FakeHub()
    store = HFStore("org/private", api=api, sleep=lambda _: None)
    admin = Ledger(tmp_path/"admin", HFStore("org/private", api=api))
    admin.add_account(Account("white", "white"))
    admin.add_task(TaskSpec("t", "train", "run", arm="L0"))
    admin.activate_task("t")
    old = admin.claim_task("t", "old", "white")
    store.lease = old
    gen = tmp_path/"gen"
    gen.mkdir()
    (gen/"x").write_bytes(b"abc")
    def steal(message):
        if message == "commit verified checkpoint":
            api.before_commit = None
            admin.reclaim_lease("t", now="2099-01-01T00:00:00Z")
            admin.claim_task("t", "new", "white")
    api.before_commit = steal
    with pytest.raises(LeaseConflict):
        store.publish_checkpoint(gen, run_id="run", arm="L0", step=8)
    assert store.latest("run", "L0") is None


def test_cli_json_queue_commands_and_local_gate(tmp_path, capsys, monkeypatch):
    from colab_hub.cli import main
    monkeypatch.delenv("HF_REPO_ID", raising=False)
    def cmd(*args, expected=0):
        assert main(["--root", str(tmp_path), *args, "--json"]) == expected
        return json.loads(capsys.readouterr().out)
    account = cmd("accounts", "add", "--type", "black", "--alias", "a")
    assert datetime.fromisoformat(account["warranty_end_at"]) - datetime.fromisoformat(account["warranty_start_at"]) == timedelta(days=3)
    spec = tmp_path/"task.json"
    spec.write_text(json.dumps({"task_id":"eval", "kind":"eval", "run_id":"run", "eval_task":"D0.early"}))
    assert not cmd("queue", "add", "--spec", str(spec))["authorized"]
    assert cmd("queue", "requeue", "--task-id", "eval", expected=2)["error_code"] == "not_authorized"
    shards = cmd("queue", "split-eval", "--task-id", "eval", "--count", "3")
    assert [s["shard"] for s in shards] == ["0/3", "1/3", "2/3"] and not any(s["authorized"] for s in shards)
    child = shards[1]["task_id"]
    assert cmd("queue", "activate", "--task-id", child, "--priority", "15")["priority"] == 15
    script = cmd("command", "bootstrap", "--task-id", child, "--account-alias", "a")["script"]
    compile(script, "bootstrap", "exec")
    assert child in script and "userdata.get" in script
    assert cmd("queue", "pause", "--task-id", child)["status"] == "paused"
    assert cmd("queue", "requeue", "--task-id", child)["status"] == "active"
    assert cmd("queue", "cancel", "--task-id", child)["status"] == "cancelled"
    assert cmd("hf", "sync-pull", expected=2)["error_code"] == "invalid_input"
    assert cmd("status")["accounts"][0]["warranty"]["seconds"] > 0
    assert cmd("accounts", "retire", "--alias", "a")["status"] == "retired"


def test_lease_failure_does_not_release_or_retry(tmp_path):
    from colab_hub.bootstrap import WorkerSession
    ledger = Ledger(tmp_path)
    ledger.add_account(Account("a", "white"))
    ledger.add_task(TaskSpec("t", "train", "r", arm="L0", target_steps=100))
    task = ledger.activate_task("t")
    lease = ledger.claim_task("t", "w", "a")
    worker = WorkerSession(ledger, lease, HardwareInfo(), task)
    def execute():
        raise ValueError("bad checksum")
    with pytest.raises(ValueError, match="checksum"):
        worker.run(execute)
    assert ledger.get_lease("t").state == "running"
    ledger.reclaim_lease("t", now="2099-01-01T00:00:00Z")
    assert ledger.get_task("t").status == "failed" and not ledger.candidates("a")


def test_local_lock_and_schema_secret_safety(tmp_path, monkeypatch):
    from colab_hub.models import from_jsonable, redact
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda i: Ledger(tmp_path).add_account(Account(f"a{i}", "white")), range(12)))
    assert len(Ledger(tmp_path).list_accounts()) == 12
    with pytest.raises(ValueError):
        from_jsonable(TaskSpec, dict(task_id="x", kind="train", run_id="r", authorized="false"))
    with pytest.raises(ValueError):
        from_jsonable(TaskSpec, dict(task_id="x", kind="train", run_id="r", unknown=True))
    with pytest.raises(ValueError):
        Account("../escape", "white")
    token = "hf_"+"Z"*25
    monkeypatch.setenv("HF_TOKEN", token)
    assert token not in redact(f"permission denied {token}")
    with pytest.raises(ValueError, match="secret"):
        Ledger(tmp_path).update_account("a0", balance_note=token)
    assert token not in next(tmp_path.glob("ledger-*.json")).read_text()


def test_dependencies_auto_reclaim_and_exclusive_arm(tmp_path):
    ledger = Ledger(tmp_path)
    for a in ('a', 'b'):
        ledger.add_account(Account(a,'white'))
    for spec in (TaskSpec('pr','prepare','r'),TaskSpec('a','train','r',depends_on=('pr',),arm='D0'),
                 TaskSpec('b','train','r',depends_on=('pr',),arm='D0')):
        ledger.add_task(spec)
        ledger.activate_task(spec.task_id)
    assert [t.task_id for t in ledger.candidates('a')] == ['pr']
    pr = ledger.claim_task('pr','w','a')
    ledger.release_lease('pr',pr.lease_id,pr.fencing_token,complete=True)
    a = ledger.claim_task('a','w','a',ttl_seconds=60,now='2020-01-01T00:00:00Z')
    with pytest.raises(LeaseConflict):
        ledger.claim_task('b','w2','b',now='2020-01-01T00:02:59Z')
    again = ledger.claim_task('a','w2','b',now='2020-01-01T00:03:00Z')
    assert again.fencing_token == a.fencing_token+1
    with pytest.raises(LeaseConflict):
        ledger.renew_lease('a',a.lease_id,a.fencing_token)


def test_private_only_and_fenced_arm_scope(tmp_path):
    api = FakeHub()
    store = HFStore('org/private',api=api)
    ledger = Ledger(tmp_path,store)
    ledger.add_account(Account('a','white'))
    ledger.add_task(TaskSpec('t','train','r',arm='L0'))
    ledger.activate_task('t')
    store.lease = ledger.claim_task('t','w','a')
    gen = tmp_path/'gen'
    gen.mkdir()
    (gen/'file').write_bytes(b'x')
    with pytest.raises(LeaseConflict):
        store.publish_checkpoint(gen,run_id='r',arm='D0',step=1)
    api.repo_info=lambda *a, **kw:dict(sha=api.head,private=False)
    with pytest.raises(ValueError,match='private'):
        ledger.list_tasks()


def test_local_cache_miss_is_not_an_empty_queue(tmp_path):
    from huggingface_hub.errors import LocalEntryNotFoundError
    api = FakeHub()
    ledger = Ledger(tmp_path, HFStore('org/private', api=api, max_retries=1, sleep=lambda _:None))
    def missing(*args, **kwargs):
        raise LocalEntryNotFoundError('offline')
    api.download_file = missing
    with pytest.raises(RuntimeError, match='network'):
        ledger.add_account(Account('a','white'))
    assert not api.commits


