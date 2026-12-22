"""One private dataset or model repo. All visible changes are conditional on a pinned branch head."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import random
import tempfile
import time
from uuid import uuid4

from .models import SyncReceipt, redact, safe_path, utc_now, validate_id

DEFAULT_CHUNK_BYTES = 512 * 1024**2
BUFFER = 8 * 1024**2
CONTROL = "control/state.json"


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _status(exc):
    return getattr(exc, "status_code", None) or getattr(getattr(exc, "response", None), "status_code", 0) or 0


class RemoteMissing(FileNotFoundError):
    """Only a definitive server 404, never an offline SDK cache miss."""


def parse_repo(repo_id, repo_type=None):
    parts = repo_id.split("/") if isinstance(repo_id, str) else []
    if len(parts) == 3 and parts[0] in ("datasets", "models"):
        repo_type = parts.pop(0)[:-1]
    if repo_type is None:
        repo_type = os.getenv("HF_REPO_TYPE", "model")
    if repo_type not in ("model", "dataset") or len(parts) != 2:
        raise ValueError("expected a dataset or model repository: namespace/name")
    return repo_type, "/".join(validate_id(part, "repository name") for part in parts)


class HFStore:
    def __init__(self, repo_id, *, repo_type: str | None = None, api=None, branch="main", chunk_bytes=DEFAULT_CHUNK_BYTES,
                 max_retries=6, sleep=time.sleep, scratch=None):
        self.repo_type, self.repo_id = parse_repo(repo_id, repo_type)
        if chunk_bytes <= 0:
            raise ValueError("expected positive chunk size")
        self.branch, self.chunk_bytes = branch, chunk_bytes
        self.max_retries, self.sleep, self.scratch = max_retries, sleep, scratch
        self.lease = None
        if api is None:
            if not os.environ.get("HF_TOKEN"):
                raise ValueError("HF_TOKEN must be injected at runtime")
            from huggingface_hub import HfApi
            api = HfApi(token=os.environ["HF_TOKEN"])
        self.api = api

    def _retry(self, call):
        for attempt in range(self.max_retries + 1):
            try:
                return call()
            except Exception as exc:
                code = _status(exc)
                retry = code in (409, 412, 429) or 500 <= code < 600 or isinstance(exc, (ConnectionError, TimeoutError))
                retry |= type(exc).__name__ in {"ReadTimeout", "ConnectTimeout", "ConnectionError", "ChunkedEncodingError", "LocalEntryNotFoundError"}
                if not retry or attempt == self.max_retries:
                    if code or retry:
                        raise RuntimeError(f"HF operation failed ({code or 'network'})") from None
                    raise
                delay = getattr(getattr(exc, "response", None), "headers", {}).get("Retry-After", "0")
                self.sleep((float(delay) if str(delay).isdigit() else 0) + random.SystemRandom().uniform(0, min(30, .5 * 2**attempt)))

    def head(self):
        info = self._retry(lambda: self.api.repo_info(self.repo_id, repo_type=self.repo_type, revision=self.branch))
        if isinstance(info, dict):
            sha, private = info.get("sha"), info.get("private")
        else:
            sha, private = info.sha, info.private
        if private is not True or not sha:
            raise ValueError("a private, initialized HF repository is required")
        return sha

    @contextmanager
    def _stream(self, path, revision):
        safe_path(path)
        if hasattr(self.api, "download_file"):  # in-memory transport for offline tests
            try:
                data = self._retry(lambda: self.api.download_file(self.repo_id, path, repo_type=self.repo_type, revision=revision))
            except FileNotFoundError as e:
                if type(e) is not FileNotFoundError:
                    raise
                raise RemoteMissing(path) from None
            with BytesIO(data) as f:
                yield f
            return
        from huggingface_hub.errors import EntryNotFoundError
        with tempfile.TemporaryDirectory(dir=self.scratch) as tmp:
            def fetch():
                try:
                    return self.api.hf_hub_download(self.repo_id, path, repo_type=self.repo_type, revision=revision, local_dir=tmp)
                except EntryNotFoundError as e:
                    if _status(e) == 404:
                        raise RemoteMissing(path) from None
                    raise
            with open(self._retry(fetch), "rb") as f:
                yield f

    def read_json(self, path, revision=None):
        with self._stream(path, revision or self.head()) as f:
            return json.load(f)

    def state(self, revision):
        try:
            envelope = self.read_json(CONTROL, revision)
        except RemoteMissing:
            return None
        if sha256_bytes(encode(envelope["state"])) != envelope["sha256"]:
            raise ValueError("control checksum mismatch")
        return envelope["state"]

    def transact(self, build, message, *, lease=None, run_id=None, arm=None, control=False):
        """build(head) -> (additions, deletions, result). Re-evaluate, never replay a stale CAS."""
        from huggingface_hub import CommitOperationAdd, CommitOperationDelete
        from .ledger import assert_fence, LeaseConflict
        def attempt():
            parent = self.head()
            owner = None if control else lease or self.lease
            if owner or run_id:
                state = self.state(parent) or {}
                if owner:
                    assert_fence(state, owner.task_id, owner.lease_id, owner.fencing_token)
                    spec = state["tasks"][owner.task_id]
                    if arm is not None and (spec["kind"] != "train" or spec["arm"] != arm):
                        raise LeaseConflict("wrong checkpoint arm for lease")
                    if run_id and spec["run_id"] != run_id:
                        raise LeaseConflict("wrong run for lease")
                elif any(t["run_id"] == run_id for t in state.get("tasks", {}).values()):
                    raise LeaseConflict("managed runs require a queue lease")
            adds, deletes, result = build(parent)
            ops = [CommitOperationAdd(path_in_repo=safe_path(k), path_or_fileobj=BytesIO(v) if isinstance(v, bytes) else str(v))
                   for k, v in adds.items()]
            ops.extend(CommitOperationDelete(path_in_repo=safe_path(k), is_folder=False) for k in deletes)
            if not ops:
                return parent, result
            commit = self.api.create_commit(repo_id=self.repo_id, repo_type=self.repo_type, revision=self.branch,
                                            parent_commit=parent, operations=ops, commit_message=message)
            return (commit["oid"] if isinstance(commit, dict) else commit.oid), result
        return self._retry(attempt)

    def _verify_stream(self, path, revision, digest, size, *, target=None, aggregate=None):
        h = hashlib.sha256()
        count = 0
        with self._stream(path, revision) as src:
            for block in iter(lambda: src.read(BUFFER), b""):
                count += len(block)
                h.update(block)
                if target is not None:
                    target.write(block)
                if aggregate is not None:
                    aggregate.update(block)
        if count != size or h.hexdigest() != digest:
            raise ValueError("remote checksum mismatch")

    def publish_files(self, files, *, kind="artifact", lease=None):
        """Commit each batch with SHA sidecars; no whole-tensor read into memory."""
        adds, records = {}, {}
        run_ids = set()
        for remote, local in files.items():
            safe_path(remote)
            if remote.startswith("runs/"):
                run_ids.add(remote.split("/")[1])
            if remote == CONTROL or remote.endswith(".sha256.json"):
                raise ValueError("reserved artifact path")
            size = len(local) if isinstance(local, bytes) else Path(local).stat().st_size
            digest = sha256_bytes(local) if isinstance(local, bytes) else sha256_file(local)
            owner = lease or self.lease
            records[remote] = {"sha256": digest, "bytes": size,
                               "lease_id": getattr(owner, "lease_id", None),
                               "fencing_token": getattr(owner, "fencing_token", None)}
            adds[remote], adds[remote+".sha256.json"] = local, encode(records[remote])
        if len(run_ids) > 1:
            raise ValueError("mixed run batch")
        rev, _ = self.transact(lambda _: (adds, [], None), f"publish {kind}", lease=lease,
                               run_id=next(iter(run_ids), None))
        owner = lease or self.lease
        receipts = []
        for remote, item in records.items():
            self._verify_stream(remote, rev, item["sha256"], item["bytes"])
            receipts.append(SyncReceipt(remote, kind, item["bytes"], item["bytes"], item["sha256"], rev,
                                        utc_now(), getattr(owner, "lease_id", None), getattr(owner, "fencing_token", None)))
        return receipts

    def publish_file(self, local, remote_rel, *, kind="artifact", identity=None, lease=None):
        return self.publish_files({remote_rel: Path(local)}, kind=kind, lease=lease)[0]

    def publish_metadata(self, remote_rel, value, *, kind="metadata", lease=None):
        data = encode(value)
        if redact(data.decode()) != data.decode():
            raise ValueError("secret-like metadata rejected")
        return self.publish_files({remote_rel: data}, kind=kind, lease=lease)[0]

    def publish_tree(self, local_dir, remote_rel, *, kind="tree", identity=None, lease=None):
        root = Path(local_dir)
        paths = sorted(p for p in root.rglob("*") if p.is_file() and not p.name.endswith(".part"))
        receipts = []
        for i in range(0, len(paths), 32):
            batch = {f"{remote_rel}/{p.relative_to(root).as_posix()}": p for p in paths[i:i+32]}
            receipts.extend(self.publish_files(batch, kind=kind, lease=lease))
        return receipts

    def list_files(self, prefix, revision):
        if hasattr(self.api, "list_files"):
            return self.api.list_files(self.repo_id, repo_type=self.repo_type, prefix=prefix, revision=revision)
        from huggingface_hub.hf_api import RepoFile
        from huggingface_hub.errors import EntryNotFoundError
        def listing():
            try:
                return [p.path for p in self.api.list_repo_tree(self.repo_id, repo_type=self.repo_type, path_in_repo=prefix.rstrip("/"),
                            revision=revision, recursive=True) if isinstance(p, RepoFile)]
            except EntryNotFoundError as exc:
                if _status(exc) != 404:
                    raise
                return []
        return self._retry(listing)

    def restore_files(self, prefix, target, *, include=lambda _: True, revision=None):
        revision = revision or self.head()
        prefix = safe_path(prefix.rstrip("/")) + "/"
        root = Path(target).resolve()
        restored = set()
        for path in sorted(self.list_files(prefix, revision)):
            if not path.startswith(prefix) or path.endswith(".sha256.json"):
                continue
            rel = safe_path(path[len(prefix):])
            if not include(rel):
                continue
            restored.add(rel)
            dest = (root / rel).resolve()
            if root not in dest.parents:
                raise ValueError("unsafe hydration path")
            item = self.read_json(path+".sha256.json", revision)
            if dest.is_file() and sha256_file(dest) == item["sha256"]:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(uuid4().hex+".part")
            try:
                with tmp.open("xb") as out:
                    self._verify_stream(path, revision, item["sha256"], item["bytes"], target=out)
                os.replace(tmp, dest)
            finally:
                tmp.unlink(missing_ok=True)
        return restored

    @staticmethod
    def prefix(run_id, arm):
        return f"runs/{validate_id(run_id)}/arms/{validate_id(arm)}"

    def _manifest(self, prefix, generation, rev):
        path = f"{prefix}/generations/{validate_id(generation)}"
        obj = self.read_json(path+"/manifest.json", rev)
        digest = sha256_bytes(encode(obj))
        if self.read_json(path+"/COMMITTED", rev) != {"sha256": digest}:
            raise ValueError("manifest checksum mismatch")
        if prefix != self.prefix(obj["run_id"], obj["arm"]) or generation != f"gen-{obj['step']}":
            raise ValueError("generation identity mismatch")
        return obj, digest

    def latest(self, run_id, arm, revision=None):
        prefix, rev = self.prefix(run_id, arm), revision or self.head()
        try:
            ptr = self.read_json(prefix+"/latest.json", rev)
        except RemoteMissing:
            return None
        obj, digest = self._manifest(prefix, ptr["generation"], rev)
        if ptr["sha256"] != digest or ptr["step"] != obj["step"]:
            raise ValueError("pointer checksum mismatch")
        return obj

    def _stage(self, path, relative, prefix, existing, lease, run_id, arm):
        parts, uploaded, offset = [], 0, 0
        full = hashlib.sha256()
        with path.open("rb") as source, tempfile.TemporaryDirectory(dir=self.scratch) as tmp:
            piece = Path(tmp)/"chunk.bin"
            while offset < path.stat().st_size:
                h, length = hashlib.sha256(), 0
                with piece.open("wb") as out:
                    while length < self.chunk_bytes:
                        block = source.read(min(BUFFER, self.chunk_bytes-length))
                        if not block:
                            break
                        full.update(block)
                        h.update(block)
                        out.write(block)
                        length += len(block)
                if not length:
                    raise ValueError("checkpoint changed during upload")
                digest = h.hexdigest()
                remote = f"{prefix}/{relative}.part-{len(parts):06d}-{digest}.bin"
                if remote not in existing:
                    self.transact(lambda _: ({remote: piece}, [], None), "stage checkpoint chunk", lease=lease, run_id=run_id, arm=arm)
                    uploaded += length
                parts.append(dict(path=remote, offset=offset, length=length, sha256=digest))
                offset += length
        return dict(path=relative, bytes=offset, sha256=full.hexdigest(), chunks=parts), uploaded

    def _check(self, manifest, rev, target=None):
        prefix = self.prefix(manifest["run_id"], manifest["arm"]) + f"/staging/gen-{manifest['step']}/"
        seen = set()
        for record in manifest["files"]:
            relative = safe_path(record["path"])
            if relative in seen:
                raise ValueError("duplicate file")
            seen.add(relative)
            out = None
            if target is not None:
                dest = target / relative
                dest.parent.mkdir(exist_ok=True, parents=True)
                out = dest.open("xb")
            h, offset = hashlib.sha256(), 0
            try:
                for part in record["chunks"]:
                    if part["offset"] != offset or part["length"] <= 0 or not part["path"].startswith(prefix):
                        raise ValueError("invalid chunk order or path")
                    self._verify_stream(part["path"], rev, part["sha256"], part["length"], target=out, aggregate=h)
                    offset += part["length"]
                if offset != record["bytes"] or h.hexdigest() != record["sha256"]:
                    raise ValueError("file checksum mismatch")
            finally:
                if out:
                    out.close()
        if not seen:
            raise ValueError("empty checkpoint")

    def publish_checkpoint(self, local_generation, *, run_id, arm, step, identity=None, lease=None, force=True):
        if identity and redact(encode(identity).decode()) != encode(identity).decode():
            raise ValueError("secret-like metadata rejected")
        if not force or type(step) is not int or step <= 0:
            raise ValueError("expected a positive, durable checkpoint")
        owner, root = lease or self.lease, Path(local_generation)
        prefix = self.prefix(run_id, arm)
        stage = f"{prefix}/staging/gen-{step}"
        existing = set(self.list_files(stage+"/", self.head()))
        records, uploaded = [], 0
        for path in sorted(root.rglob("*")):
            if path.is_symlink():
                raise ValueError("symlink in checkpoint")
            if path.is_file() and not path.name.endswith(".part"):
                rec, count = self._stage(path, path.relative_to(root).as_posix(), stage, existing, owner, run_id, arm)
                records.append(rec)
                uploaded += count
        doc = dict(run_id=run_id, arm=arm, step=step, identity=identity or {}, files=records,
                   lease_id=getattr(owner, "lease_id", None), fencing_token=getattr(owner, "fencing_token", None))
        self._check(doc, self.head())  # full pinned readback BEFORE pointer visibility
        data = encode(doc)
        digest = sha256_bytes(data)
        gen = f"gen-{step}"
        base = f"{prefix}/generations/{gen}"
        def finalize(head):
            previous = self.latest(run_id, arm, head)
            if previous and previous["step"] >= step:
                if previous["step"] == step and previous["files"] == records:
                    return {}, [], (None, sha256_bytes(encode(previous)))
                raise ValueError("checkpoint rollback or divergent generation")
            pointer = dict(generation=gen, sha256=digest, step=step)
            adds = {base+"/manifest.json": data, base+"/COMMITTED": encode({"sha256": digest}),
                    prefix+"/latest.json": encode(pointer)}
            return adds, [], (previous, digest)
        rev, (old, digest) = self.transact(finalize, "commit verified checkpoint", lease=owner, run_id=run_id, arm=arm)
        if self.latest(run_id, arm, rev)["files"] != records:
            raise ValueError("checkpoint publication mismatch")
        if old:
            self.retire(run_id=run_id, arm=arm, generation=f"gen-{old['step']}", lease=owner)
        return SyncReceipt(base, "checkpoint", sum(r["bytes"] for r in records), uploaded, digest, rev,
                           utc_now(), doc["lease_id"], doc["fencing_token"], step)

    def retire(self, *, run_id, arm, generation, lease=None):
        prefix = self.prefix(run_id, arm)
        def build(head):
            current = self.latest(run_id, arm, head)
            if not current or generation == f"gen-{current['step']}":
                raise ValueError("cannot retire the current generation")
            old, _ = self._manifest(prefix, generation, head)
            if current["step"] <= old["step"]:
                raise ValueError("cannot retire newer generation")
            deletes = [c["path"] for f in old["files"] for c in f["chunks"]]
            if not all(safe_path(p).startswith(f"{prefix}/staging/{generation}/") for p in deletes):
                raise ValueError("unsafe retirement path")
            deletes.extend(f"{prefix}/generations/{generation}/{p}" for p in ("manifest.json", "COMMITTED"))
            return {}, deletes, None
        self.transact(build, "retire prior generation", lease=lease, run_id=run_id, arm=arm)

    def verify_checkpoint(self, *, run_id, arm, revision=None):
        rev = revision or self.head()
        doc = self.latest(run_id, arm, rev)
        if not doc:
            raise FileNotFoundError("no durable checkpoint")
        self._check(doc, rev)
        return doc

    def restore_latest(self, *, run_id, arm, target, revision=None):
        rev = revision or self.head()
        doc = self.latest(run_id, arm, rev)
        if not doc:
            raise FileNotFoundError("no durable checkpoint")
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            stage = Path(tmp)/"verified"
            stage.mkdir()
            self._check(doc, rev, stage)
            if target.exists() and not any(target.iterdir()):
                target.rmdir()
            if target.exists():
                raise FileExistsError("refusing to overwrite an existing checkpoint")
            os.replace(stage, target)
        return doc
