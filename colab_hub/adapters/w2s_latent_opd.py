"""Only this adapter and the entry scripts know the Stage 1a file contract."""
from __future__ import annotations

from pathlib import Path

from ..hf_store import HFStore, RemoteMissing, parse_repo, sha256_file
from ..models import safe_path
from ..storage import DriveBackend, DriveMirrorBackend, NvmeHfBackend

EVAL_TASKS = ("S0.4.eval", "D0.early", "L0.early", "D0.end", "L0.end")


def build_backend(kind, *, root, hf_repo_id=None, hf_repo_type=None, store=None, worker=None, scratch=None):
    if kind == "drive":
        return DriveBackend(root)
    if kind not in ("hf-mirror", "hf-nvme"):
        raise ValueError("unsupported backend")
    cls = DriveMirrorBackend if kind == "hf-mirror" else NvmeHfBackend
    return cls(root, store or HFStore(hf_repo_id, repo_type=hf_repo_type, scratch=scratch), worker=worker)


def supported(task, hw, account):
    if task.storage_policy == "drive_required" and not account.drive_trusted:
        return False
    if task.model not in ("qwen4", "qwen17"):
        return False
    if task.kind == "train" and (task.arm not in ("D0", "L0") or task.target_steps not in (100, 300)):
        return False
    if task.kind == "eval" and task.eval_task not in EVAL_TASKS:
        return False
    if task.kind == "report" and task.target_steps not in (100, 300):
        return False
    if task.kind in ("train", "wave0"):
        large = task.model == "qwen4"
        vram, ram = (75, 145) if large else (38, 80)
        space = (132 if large else 76) if not account.drive_trusted else (85 if large else 52)
    elif task.kind == "eval":
        vram, ram, space = 21, 20, 25
    else:
        vram, ram, space = 0, 8, 24 if task.kind == "prepare" else 2
    return all(got >= need * 2**30 for got, need in zip((hw.vram_bytes, hw.ram_bytes, hw.local_free_bytes),
                                                       (vram, ram, space), strict=True))


def runner_args(task, account, lease, repo_id, *, repo_type=None, hours=22.5):
    repo_type, repo_id = parse_repo(repo_id, repo_type)
    nvme = not account.drive_trusted
    base = Path("/content/colab_hub_runs" if nvme else "/content/drive/MyDrive/ColabHub")
    args = [task.kind, "--drive-dir", str(base/task.run_id), "--model", task.model,
            "--storage-backend", "hf-nvme" if nvme else "hf-mirror", "--hf-repo-id", repo_id,
            "--hf-repo-type", repo_type,
            "--account-alias", account.alias, "--worker-id", lease.worker_id, "--max-wall-hours", str(hours),
            "--save-every", str(task.save_every), "--durable-every", str(task.durable_every)]
    if account.type == "black" and account.warranty_end_at:
        args.extend(["--warranty-end", account.warranty_end_at])
    if task.kind in ("train", "report"):
        args.extend(["--steps", str(task.target_steps)])
    if task.kind == "train":
        args.extend(["--arm", task.arm, "--resume"])
    if task.kind == "eval":
        args.extend(["--task", task.eval_task, "--shard", task.shard or "0/1", "--resume"])
    return args


def hydrate(backend, args):
    """Restore only the selected run and phase, pinned to a single immutable revision."""
    from w2s.latent_opd import checkpoint as cp
    from w2s.latent_opd.eval_runner import publish_file, read_json
    root, store = backend.root, backend.hf
    rev = store.head()
    command = args.command
    if (root/"run.json").exists():
        try:
            remote = store.read_json(f"runs/{root.name}/files/run.json", rev)
        except RemoteMissing:
            remote = None
        if remote and read_json(root/"run.json") != remote:
            raise ValueError("conflicting local and remote run identities")
    def include(rel):
        if rel == "run.json" or rel.startswith("inputs/") or rel == "receipts/data.json":
            return True
        if command in ("wave0", "train") and rel.removeprefix("receipts/").split(".")[0] in ("cal4", "plan4", "scale4", "fidelity"):
            return True
        if command == "train":
            return rel.startswith(args.arm+"/audit/") or rel == args.arm+"/progress.json"
        if command == "eval":
            name, suffix = args.task.split(".", 1)
            version = f"{name}@{100 if suffix == 'early' else 300}"
            return rel.startswith(f"exports/{version}/") or rel == f"receipts/{version}.json"
        if command == "report":
            return rel.startswith(("evaluation/", "D0/audit/", "L0/audit/", "receipts/")) or (
                rel.startswith("exports/") and rel.endswith(("/COMMITTED", "/manifest.json")))
        return False
    backend.restored = store.restore_files(f"runs/{root.name}/files", root, include=include, revision=rev)
    if command == "eval":
        from w2s.latent_opd import runtime_data as rd
        from w2s.latent_opd.spec import Protocol
        index, count = map(int, args.shard.split("/"))
        if count < 1 or not 0 <= index < count:
            raise ValueError("invalid evaluation shard")
        manifest = rd.eval_manifest(root, args.task, Protocol())
        prefix = f"evaluation/{args.task}/"
        wanted = {f"{prefix}{identity}/{kind}/{block.key}.json" for block in manifest.blocks[index::count]
                  for identity, kind in ((manifest.generation_id, "generated"), (manifest.grading_id, "graded"))}
        backend.restored.update(store.restore_files(f"runs/{root.name}/files", root,
                                                     include=wanted.__contains__, revision=rev))
    if command != "train":
        return
    doc = store.latest(root.name, args.arm, rev)
    if not doc:
        return
    step = backend.durable_step = doc["step"]
    checkpoints = root / args.arm / "checkpoints"
    if (checkpoints/"latest.json").is_file():
        local = read_json(checkpoints/"latest.json")
        if local["generation"] > step:
            if backend.kind == "hf-mirror":
                return  # white account's primary Drive checkpoint is ahead
            raise ValueError("NVMe ahead of HF: use a fresh session directory")
    dest = checkpoints / f"gen-{step}"
    if not dest.exists():
        backend.restore_latest(run_id=root.name, arm=args.arm, revision=rev, target=dest)
    elif any(sha256_file(dest/safe_path(r["path"])) != r["sha256"] for r in doc["files"]):
        raise ValueError("local checkpoint diverges from HF")
    run = doc["identity"]["arm_id"]
    cp._manifest(dest, run)
    publish_file(checkpoints/"latest.json", dict(generation=step, run=run, sha256=cp.digest(dest/"COMMITTED")))
    args.resume = True
