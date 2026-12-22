# Fishlab — Colab Fleet Hub

**Multi-account Google Colab experiment control plane with HuggingFace Private Repo durable persistence, local Web dashboard, and agent-ready JSON CLI.**

> Built by **Fishlab** for orchestrating parallel ML training & evaluation workloads across heterogeneous, multi-tier Colab accounts (durable accounts with trusted Drive storage + ephemeral short-lived compute accounts with zero Drive trust).

---

## Key Features / 核心特性

- **Two-Tier Account Management（白号 / 黑号分层管理）**
  - **Durable (`white`) accounts**: trusted Google Drive primary storage with optional HF Hub metadata/artifact mirroring (`drive` / `hf-mirror`).
  - **Ephemeral (`black`) accounts**: treated as stateless compute workers (`hf-nvme`) with explicit warranty countdown (default 72h). Never relies on the ephemeral account's Google Drive; checkpoints, exports, eval blocks, and handoff state persist atomically to a single **HuggingFace Private Repo**.
- **HF Private Repo Atomic Durability & CAS（大断点分片与并发原子提交）**
  - Streams large FP32 checkpoints (e.g., 45 GiB) in 512 MiB content-addressed chunks into `staging/`, supports resume-by-chunk on interruption, performs full readback SHA256 verification, and atomically publishes `manifest.json + COMMITTED + latest.json` in a single `parent_commit` CAS commit.
  - Separates fast local NVMe saves (`--save-every 10`) from remote durable uploads (`--durable-every 50`, plus forced upload at milestones, 22.5h session handoff, warranty handoff, and completion).
  - Single-writer lease fencing (`lease_id` + monotonic `fencing_token`) prevents stale workers from overwriting active runs or shards.
- **Zero-Build Local Web Dashboard + Agent CLI（本地监管面板 + Agent 编排脚手架）**
  - Standard-library HTTP server bound to `127.0.0.1:8765` (zero Node/frontend build chain) showing account ledger, warranty countdowns, 22.5h Colab session safety timers, live training/eval progress bars, Beijing-time ETAs, and secret-free Colab bootstrap snippets.
  - Deterministic `--json` CLI (`colab-hub`) designed for both humans and AI coding agents: `queue add` (planned/unauthorized) is strictly separated from explicit `queue activate` authorization.
- **Compliant Hardware Auto-Detect & Task Claiming（合规探卡自动认领）**
  - No browser automation, keep-alive tricks, CAPTCHA bypasses, or undocumented platform APIs. Once you connect a Colab GPU runtime, a single bootstrapper probes GPU/VRAM/RAM/disk, matches the highest-priority authorized task via HF `parent_commit` CAS, or prints `NO_MATCH_RELEASE` if the hardware cannot run any pending task.

---

## Installation

Requires Python 3.11+.

```bash
# Core local ledger, Web dashboard, and CLI (zero third-party deps)
pip install -e .

# With HuggingFace Private Repo persistence & CAS sync
pip install -e ".[hf]"
```

---

## Quick Start

1. **Create a private HuggingFace model repository** (initialized with a `main` branch) and export credentials at runtime only (never commit tokens):
   ```bash
   export HF_REPO_ID="your-namespace/your-private-hub"
   export HF_TOKEN="hf_..."
   ```
2. **Start the local Web dashboard** (`http://127.0.0.1:8765`):
   ```bash
   colab-hub server start --host 127.0.0.1 --port 8765
   ```
3. **Register accounts & queue tasks** (all commands support `--json`):
   ```bash
   colab-hub accounts add --alias white-01 --type white --json
   colab-hub accounts add --alias black-01 --type black --json
   colab-hub queue add --spec task.json --json
   colab-hub queue activate --task-id d0-100 --json
   colab-hub status --json
   ```
4. **Generate a secret-free Colab bootstrap snippet**:
   ```bash
   colab-hub command bootstrap --task-id d0-100 --account-alias black-01 --json
   ```

---

## Architecture Overview

```text
Local Control Plane (127.0.0.1:8765 Web UI + `colab-hub --json` CLI)
        │  (HF_TOKEN in env only, parent_commit CAS)
        ▼
HuggingFace Private Repo (control/state.json + workers/*/heartbeat.json + runs/*)
        ├── Durable (`white`) Colab Workers  ── Google Drive + optional HF mirror
        └── Ephemeral (`black`) Colab Workers ── /content NVMe -> 512 MiB chunked HF commit
```

### Package Layout

- `colab_hub/models.py`: Accounts, task specs, leases, heartbeats, hardware info, secret redaction
- `colab_hub/hf_store.py`: HF Private Repo CAS commits, 512 MiB chunked streaming upload/restore, readback SHA256 verify, explicit `retire`
- `colab_hub/storage.py`: `DriveBackend`, `DriveMirrorBackend`, `NvmeHfBackend`, durable checkpoint scheduling
- `colab_hub/ledger.py`: Atomic local/HF-backed ledger, `planned` vs `active` authorization boundary, lease fencing & reclaim
- `colab_hub/eta.py`: Training/eval ETA, 22.5h session countdown, and account warranty countdown (Asia/Shanghai display, UTC storage)
- `colab_hub/bootstrap.py`: Hardware matching, CAS claim/renew/release lifecycle (`WorkerSession`)
- `colab_hub/server.py`: Zero-dependency `http.server` Web dashboard & `/api/v1/*` JSON API
- `colab_hub/cli.py`: Agent-friendly deterministic CLI (`colab-hub`)
- `colab_hub/adapters/`: Reference runner adapters

---

## Testing

```bash
pip install pytest
pytest -q
```

---

## License

MIT License — Fishlab
