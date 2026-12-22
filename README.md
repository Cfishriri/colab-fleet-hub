# Fishlab — Colab Fleet Hub

**Multi-account Google Colab experiment control plane with HuggingFace Private Repo (Dataset / Model) durable persistence, official `google-colab-cli` multi-account bridge, local Web dashboard with polite GPU watcher, and agent-ready JSON CLI.**

> Built by **Fishlab** for orchestrating parallel ML training & evaluation workloads across heterogeneous, multi-tier Colab accounts (durable accounts with trusted Drive or CLI-only NVMe + ephemeral short-lived compute accounts with zero Drive trust).

---

## Key Features / 核心特性

- **Two-Tier Account Management（白号 / 黑号 & 纯 CLI 白号分层）**
  - **Durable (`white`) accounts**: trusted Google Drive primary storage (`drive` / `hf-mirror`), or headless CLI-only durable accounts (`--type white --no-drive`) using NVMe + HF Private Repo without a 3-day expiry timer.
  - **Ephemeral (`black`) accounts**: treated as stateless compute workers (`hf-nvme`) with explicit warranty countdown (default 72h). Never relies on the ephemeral account's Google Drive.
- **Official `google-colab-cli` Multi-Account Bridge & Isolation（官方 CLI 多号隔离与代理隔离）**
  - **Credential isolation (`--colab-auth adc`)**: bypasses `google-colab-cli`'s single shared OS Keyring slot by isolating each additional account under `~/.colab_hub/profiles/<alias>/{sessions.json,adc_credentials.json}` with per-subprocess `GOOGLE_APPLICATION_CREDENTIALS` and `--config`. Existing default `oauth2` login remains supported for a first account.
  - **Per-account proxy isolation (`--proxy-url`)**: injects `HTTP_PROXY` / `HTTPS_PROXY` / `ALL_PROXY` strictly into that account's `colab` subprocess (never polluting other accounts, parent shell, or HF traffic), with advisory conflict warnings when multiple active accounts share a proxy or Keyring.
  - **Live CU balance & sessions sync (`colab-hub cli sync`)** and **bounded polite GPU watcher (`colab-hub cli watch` + Web UI buttons)**: Start/Stop per-account GPU waiting (`H100 -> G4 -> A100`), live round/status/countdown display, automatic stop on allocation, minimum 3-minute interval (default 12m).
  - **Secret-safe remote launch (`colab-hub cli launch`)**: sends `HF_TOKEN` only via one-use sealed ciphertext into the remote kernel so `google-colab-cli`'s local `exec` history never stores plaintext tokens.
- **HF Private Repo (`dataset` / `model`) Atomic Durability & CAS**
  - Supports both private HuggingFace **Dataset** (`HF_REPO_TYPE=dataset` or `datasets/namespace/name`) and **Model** (`HF_REPO_TYPE=model`) repositories.
  - Streams large FP32 checkpoints (e.g., 45 GiB) in 512 MiB content-addressed chunks into `staging/`, supports resume-by-chunk on interruption, performs full readback SHA256 verification, and atomically publishes `manifest.json + COMMITTED + latest.json` in a single `parent_commit` CAS commit.
  - Separates fast local NVMe saves (`--save-every 10`) from remote durable uploads (`--durable-every 50`, plus milestones, 22.5h session handoff, warranty handoff, and completion).
  - Single-writer lease fencing (`lease_id` + monotonic `fencing_token`) prevents stale workers from overwriting active runs or shards.
- **Zero-Build Local Web Dashboard + Agent CLI (`http://127.0.0.1:8765`)**
  - Standard-library HTTP server bound strictly to `127.0.0.1` (zero Node/frontend build chain): account ledger, live CU balance & sessions, warranty & 22.5h session countdowns, training/eval progress bars, Beijing-time ETAs, per-account **Start/Stop Watcher & Refresh Balance** buttons, and secret-free bootstrap snippets.
  - Deterministic `--json` CLI (`colab-hub`) separating `queue add` (planned/unauthorized) from explicit `queue activate` authorization.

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

1. **Create a private HuggingFace Dataset (or Model) repository** (initialized with a `main` branch) and export runtime credentials (never commit tokens):
   ```bash
   export HF_REPO_ID="your-namespace/your-private-hub"
   export HF_REPO_TYPE="dataset"   # or "model" (also accepts HF_REPO_ID="datasets/ns/name")
   export HF_TOKEN="hf_..."
   ```
2. **Start the local Web dashboard** (`http://127.0.0.1:8765`):
   ```bash
   colab-hub server start --host 127.0.0.1 --port 8765
   ```
3. **Register accounts (single default OAuth2 account + unlimited isolated ADC accounts with per-account proxies)**:
   ```bash
   # Existing default google-colab-cli oauth2 account (CLI-only white account)
   colab-hub accounts add --alias white-cli-01 --type white --no-drive --colab-auth oauth2 --json
   colab-hub cli sync --alias white-cli-01 --json

   # Additional isolated account with its own proxy port & ADC credentials (never overwrites Keyring)
   colab-hub accounts add --alias acc-02 --type black --no-drive --colab-auth adc --proxy-url http://127.0.0.1:30809 --json
   colab-hub cli login --alias acc-02
   colab-hub cli sync --alias acc-02 --json
   ```
4. **Queue & authorize tasks, or start polite GPU watching (via Web UI buttons or CLI)**:
   ```bash
   colab-hub queue add --spec task.json --json
   colab-hub queue activate --task-id d0-100 --json
   colab-hub cli watch start --alias white-cli-01 --session w2s_gpu --gpus H100,G4,A100 --interval-minutes 12 --max-rounds 20 --json
   colab-hub cli watch status --json
   ```

---

## Package Layout

- `colab_hub/models.py`: Accounts, task specs, leases, heartbeats, hardware info, secret redaction
- `colab_hub/hf_store.py`: Private Dataset/Model HF CAS commits, 512 MiB chunked streaming upload/restore, readback SHA256 verify, explicit `retire`
- `colab_hub/storage.py`: `DriveBackend`, `DriveMirrorBackend`, `NvmeHfBackend`, durable checkpoint scheduling
- `colab_hub/ledger.py`: Atomic local/HF-backed ledger, `planned` vs `active` authorization boundary, lease fencing & reclaim
- `colab_hub/profiles.py`: Per-account ADC & proxy isolation, interactive `cli login`, conflict advisories
- `colab_hub/colab_cli.py`: Official `google-colab-cli` subprocess bridge (`usage`, `sessions`, `provision`, `stop`, `sync`)
- `colab_hub/_launch.py`: One-use sealed secret injection for `cli launch`
- `colab_hub/watcher.py`: Bounded per-account polite GPU allocation watcher
- `colab_hub/eta.py`: Training/eval ETA, 22.5h session & warranty countdowns
- `colab_hub/bootstrap.py`: Hardware matching, CAS claim/renew/release lifecycle
- `colab_hub/server.py`: Zero-dependency `http.server` Web dashboard & loopback-only JSON API
- `colab_hub/cli.py`: Agent-friendly deterministic CLI (`colab-hub`)
- `colab_hub/adapters/`: Reference runner adapters

---

## Testing

```bash
pip install -e ".[dev]"
pytest -q
```

---

## License

MIT License — Fishlab
