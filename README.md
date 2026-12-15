# compute-sched

[English](README.md) | [中文](README_zh.md)

A **zero-dependency** Python machine-wide **Google Colab + Kaggle GPU/CPU Compute Scheduler** daemon, CLI (`compute-sched`), and stdio **MCP server** (`compute-sched-mcp`) designed for safe multi-agent sharing across **Antigravity**, **Codex CLI**, **OpenCode**, **Claude Code**, **Cursor**, and local scripts.

## Why?

When multiple AI coding agents or projects submit remote GPU experiments concurrently:
- Direct Colab calls race for GPU quotas (`HTTP 412`), leak idle VMs burning Compute Units (CCU), or accidentally stop sibling sessions.
- Kaggle enforces a strict concurrent batch GPU cap and rejects macOS `._*` AppleDouble files from exFAT external drives.

`compute-sched` solves this with a single background daemon + cross-process file-locked state store:
- **Zero-contention multi-client MCP**: Multiple agents call `compute-sched-mcp` concurrently (only locked queue operations), while the single daemon exclusively owns [`colab-local-mcp`](https://github.com/Zhenqiang-Weng/colab-local-mcp) and the `kaggle` CLI.
- **Configurable GPU Auto-Fallback**: `backend="auto"` walks your configured tier list (default `L4 -> T4 -> G4 -> H100 -> A100`) with per-tier cooldown backoff, 15-minute keepalive, automatic preemption requeue, tarball output download, and 5-minute idle VM auto-stop.
- **Hard Safety Guardrails**:
  - Only manages Colab sessions matching `owned_session_prefix` (default `usched-`) and respects `protected_sessions` / `protected_endpoints`.
  - Forces `is_private=true` on pushed Kaggle kernels and blocks `kaggle competitions submit` by default.
  - Stages bundles/kernels in clean local temp directories (stripping `.git`, `.venv`, `.env`, and macOS `._*` files).

## MCP Tools (6 Tools)

| Tool | Description |
| :--- | :--- |
| `sched_status` | Inspect daemon liveness, owned Colab sessions, cooldowns, active & finished jobs (filterable by `project`) |
| `sched_submit_colab` | Queue a Colab command job (`auto` fallback or explicit `colab_h100`/`colab_a100`/`colab_g4`/`colab_l4`/`colab_t4`/`colab_cpu`) |
| `sched_submit_kaggle` | Queue a private Kaggle GPU (`2xT4`) or CPU kernel job (with optional private dataset push) |
| `sched_job_detail` | Retrieve full metadata, status, backend assignment, error, and downloaded files for a job |
| `sched_job_logs` | Read trailing remote or downloaded log lines for a job |
| `sched_cancel` | Cancel a queued job immediately or signal the daemon to stop a running owned job |

## Prerequisites

- **Python `>= 3.11`** (zero third-party runtime dependencies for `compute-sched` itself)
- For **Colab backend**: [`colab-local-mcp`](https://github.com/Zhenqiang-Weng/colab-local-mcp) installed and signed in
- For **Kaggle backend**: `kaggle` CLI installed and configured (`~/.kaggle/kaggle.json`)

## Quick Start

### 1. Install

```bash
uv tool install .
# or: pip install .
```

### 2. Initialize & Customize Configuration

```bash
compute-sched config init
compute-sched config show

# Optional: point to colab-local-mcp / kaggle if not on PATH
compute-sched config set colab_mcp_bin /path/to/colab-local-mcp
compute-sched config set kaggle_bin /path/to/kaggle

# Optional: customize auto GPU fallback order
compute-sched config set colab_auto_tiers colab_a100,colab_l4,colab_t4

# Optional: adjust concurrency or idle-stop timeout
compute-sched config set policy.max_colab_gpus 1
compute-sched config set policy.colab_idle_stop_minutes 5
```

### 3. Start the Background Daemon

```bash
compute-sched daemon start --interval 20
compute-sched status
```

### 4. Connect MCP Clients

```bash
compute-sched mcp-config --client antigravity
compute-sched mcp-config --client codex
compute-sched mcp-config --client opencode
compute-sched mcp-config --client claude
```

## Configuration Reference

Precedence (highest to lowest): **CLI flags (`--config`, `--sched-dir`) > Environment variables (`COMPUTE_SCHED_*`) > `~/.config/compute-sched/config.json` > Built-in defaults**.

| Config Key | Environment Variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `sched_dir` | `COMPUTE_SCHED_DIR` | `~/.local/state/compute-sched` | Persistent state, inbox, logs, and default output root |
| `preferred_storage_roots` | — | `[]` | Optional external SSD paths auto-used when mounted (if `sched_dir` unset) |
| `colab_mcp_bin` | `COMPUTE_SCHED_COLAB_MCP_BIN` | auto (`PATH`) | Path to `colab-local-mcp` binary |
| `kaggle_bin` | `COMPUTE_SCHED_KAGGLE_BIN` | auto (`PATH`) | Path to `kaggle` CLI binary |
| `owned_session_prefix` | `COMPUTE_SCHED_SESSION_PREFIX` | `usched-` | Required prefix for daemon-owned Colab sessions |
| `remote_workdir_root` | `COMPUTE_SCHED_REMOTE_WORKDIR_ROOT` | `/content/usched_jobs` | Remote Colab workdir parent |
| `colab_auto_tiers` | `COMPUTE_SCHED_COLAB_AUTO_TIERS` | `colab_l4,colab_t4,colab_g4,colab_h100,colab_a100` | Ordered GPU fallback sequence for `backend="auto"` |
| `protected_sessions` | — | `[]` | Extra Colab session names never touched by the daemon |
| `protected_endpoints` | — | `[]` | Extra Colab endpoint IDs never touched by the daemon |
| `protected_files` | — | `[]` | Additional JSON files merged with `<sched_dir>/protected_sessions.json` |
| `enable_colab` | `COMPUTE_SCHED_ENABLE_COLAB` | `true` | Enable/disable Colab backend |
| `enable_kaggle` | `COMPUTE_SCHED_ENABLE_KAGGLE` | `true` | Enable/disable Kaggle backend |
| `forbid_kaggle_competitions_submit` | `COMPUTE_SCHED_FORBID_KAGGLE_SUBMIT` | `true` | Block `kaggle competitions submit` |
| `force_kaggle_private` | `COMPUTE_SCHED_FORCE_KAGGLE_PRIVATE` | `true` | Force `is_private=true` on Kaggle kernels |

Policy keys (`compute-sched config set policy.<key> <value>`): `poll_interval_s`, `max_colab_gpus`, `max_colab_cpus`, `max_kaggle_gpus`, `max_kaggle_cpus`, `colab_create_timeout_s`, `colab_idle_stop_minutes`, `colab_keepalive_minutes`, `colab_token_rotate_margin_minutes`, `kaggle_gpu_full_cooldown_s`, `colab_h100_cooldown_s`, `colab_a100_cooldown_s`, `colab_g4_cooldown_s`, `colab_l4_cooldown_s`, `colab_t4_cooldown_s`.

Protect any running personal Colab session at any time:

```bash
compute-sched config protect-session my-interactive-session
compute-sched config protect-endpoint gpu-t4-s-example
```

## CLI Examples

```bash
# Submit a Colab job
compute-sched submit-colab \
  --job-id exp_01 \
  --project my-project \
  --backend auto \
  --bundle-dir ./src_pkg \
  --command "python3 run.py --out out/" \
  --out-dir ./runs/exp_01

# Submit a private Kaggle kernel
compute-sched submit-kaggle \
  --job-id kg_01 \
  --project my-project \
  --kernel-dir ./kaggle_kernel \
  --out-dir ./runs/kg_01

# Monitor, inspect logs, or cancel
compute-sched status --project my-project
compute-sched logs exp_01 --tail 80
compute-sched cancel exp_01
```

## Agent Skill

An optional Antigravity/agent skill template is bundled at [`skill/SKILL.md`](skill/SKILL.md).

## Testing

```bash
pytest -v
```

## License

[MIT](LICENSE)
