"""Send trusted source and a one-use sealed secret, never a plaintext --env token.

The official CLI persists both execution source (including --env) and outputs in its
history. Only public values, a public key and ciphertext may cross that boundary.
"""
from __future__ import annotations

import os
from pathlib import Path
import re
import tempfile
from urllib.parse import urlsplit
from uuid import uuid4
import zipfile

from .colab_cli import ColabError
from .models import redact, safe_path

ENTRY = "scripts/w2s_colab_bootstrap.py"
SOURCES = (ENTRY, "scripts/w2s_latent_opd_colab.py", "scripts/__init__.py", "w2s/__init__.py",
           "w2s/answers.py", "w2s/sympy_verifier.py")
FOLDERS = ("colab_hub", "colab_hub/adapters", "w2s/latent_opd")


def _bundle(source, target):
    """Repack only Python source; never recursively upload a workspace or a supplied ZIP."""
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as out:
        def add(name, data):
            text = data.decode("utf8")
            if redact(text) != text or name in out.namelist():
                raise ValueError("unsafe source archive")
            out.writestr(name, data)
        if source:
            with zipfile.ZipFile(source) as src:
                prefix, = [name[:-len(ENTRY)] for name in src.namelist() if name == ENTRY or name.endswith("/"+ENTRY)]
                for item in src.infolist():
                    if item.is_dir() or not item.filename.startswith(prefix):
                        continue
                    rel = safe_path(item.filename[len(prefix):])
                    if rel in SOURCES or (rel.endswith(".py") and rel.rpartition("/")[0] in FOLDERS):
                        if item.file_size > 5 * 1024**2:
                            raise ValueError("oversized source")
                        add(rel, src.read(item))
        else:
            root = Path(__file__).resolve().parents[1]
            if not (root/ENTRY).is_file():
                raise ValueError("host worker source required; pass --repo-zip")
            paths = [root/name for name in SOURCES]
            paths.extend(p for folder in FOLDERS for p in (root/folder).glob("*.py"))
            for path in paths:
                if path.is_symlink() or root not in path.resolve().parents:
                    raise ValueError("unsafe source path")
                add(path.relative_to(root).as_posix(), path.read_bytes())


def launch(call, source, values, timeout):
    secret = os.getenv("HF_TOKEN")
    if not secret:
        raise ValueError("HF_TOKEN must be injected at runtime")
    if any(redact(value) != value for value in values.values()):
        raise ValueError("secret-like bootstrap parameters rejected")
    try:
        from nacl.public import PublicKey, SealedBox
    except ImportError:
        raise ColabError("install_cli_extra") from None
    nonce = uuid4().hex
    folder = f"/content/colab_hub_{nonce}"
    url = str(source) if source and "://" in str(source) else ""
    if url:
        parsed = urlsplit(url)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None or parsed.query
                or parsed.fragment or redact(url) != url or any(c.isspace() for c in url)):
            raise ValueError("use a trusted credential-free HTTPS source or local ZIP")
    else:
        with tempfile.TemporaryDirectory() as tmp:
            bundle = Path(tmp)/"worker.zip"
            _bundle(source, bundle)
            call("upload", str(bundle), folder+".zip", timeout=180)
    prepare = f'''
import os, subprocess, sys, time, urllib.request, zipfile
from pathlib import Path
_hub_start = time.time()
_hub_dir = Path({folder!r})
_hub_url = {url!r}
if _hub_url.endswith(".git"):
    subprocess.run(["git", "clone", "--depth", "1", _hub_url, str(_hub_dir)], check=True,
                   env={{**os.environ, "GIT_TERMINAL_PROMPT":"0"}}, stdin=subprocess.DEVNULL)
else:
    _hub_zip = str(_hub_dir) + ".zip"
    if _hub_url:
        urllib.request.urlretrieve(_hub_url, _hub_zip)
    _hub_dir.mkdir()
    with zipfile.ZipFile(_hub_zip) as z:
        if any(_hub_dir not in (_hub_dir / i.filename).resolve().parents for i in z.infolist() if not i.is_dir()):
            raise ValueError("unsafe archive")
        z.extractall(_hub_dir)
    os.unlink(_hub_zip)
_hub_entry, = _hub_dir.rglob({ENTRY!r})
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-input", "PyNaCl>=1.5", "vllm==0.11.0",
                "transformers==4.57.6", "scipy", "sympy", "datasets", "pyarrow", "huggingface_hub>=0.36,<1"], check=True)
from nacl.public import PrivateKey, SealedBox
_hub_{nonce} = (PrivateKey.generate(), _hub_entry, _hub_start)
print("HUB_PUBLIC_KEY=" + bytes(_hub_{nonce}[0].public_key).hex())
'''
    response = call("exec", "--timeout", "1800", code=prepare, timeout=1860)
    keys = re.findall(r"HUB_PUBLIC_KEY=([0-9a-f]{64})\b", response)
    if len(keys) != 1:
        raise ColabError("bootstrap_key_missing")
    sealed = SealedBox(PublicKey(bytes.fromhex(keys[0]))).encrypt(secret.encode()).hex()
    # The kernel never gets HF_TOKEN in os.environ. No worker output (not even tracebacks)
    # is copied into Colab CLI history. The queue/heartbeat remains the source of progress.
    execute = f'''
def _hub_invoke(key, entry, start):
    env = dict(os.environ, COLAB_SESSION_START=str(start), VLLM_USE_FLASHINFER_SAMPLER="0",
               VLLM_USE_V1="1", VLLM_ENABLE_V1_MULTIPROCESSING="0")
    for k in ("GH_TOKEN", "GITHUB_TOKEN"):
        env.pop(k, None)
    env["HF_TOKEN"] = SealedBox(key).decrypt(bytes.fromhex({sealed!r})).decode()
    try:
        return subprocess.run([sys.executable, str(entry)], cwd=entry.parents[1], env=env,
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
    finally:
        env.clear()
try:
    _hub_rc = _hub_invoke(*globals().pop("_hub_{nonce}"))
except Exception:
    _hub_rc = -1
print("HUB_EXIT=" + str(_hub_rc))
'''
    args = [part for key, value in values.items() for part in ("--env", f"{key}={value}")]
    result = call("exec", "--timeout", str(timeout), *args, code=execute, timeout=timeout+60 if timeout else 24*3600)
    if "HUB_EXIT=3" in result:
        raise ColabError("NO_MATCH_RELEASE")
    if not re.search(r"HUB_EXIT=0\b", result):
        raise ColabError("bootstrap_failed")
