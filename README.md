<!-- mcp-name: io.github.Zhenqiang-Weng/compute-sched -->

# compute-sched

[English](README.md) | [中文](README_zh.md)

[![CI](https://github.com/Zhenqiang-Weng/compute-sched/actions/workflows/ci.yml/badge.svg)](https://github.com/Zhenqiang-Weng/compute-sched/actions/workflows/ci.yml) [![compute-sched MCP server](https://glama.ai/mcp/servers/Zhenqiang-Weng/compute-sched/badges/score.svg)](https://glama.ai/mcp/servers/Zhenqiang-Weng/compute-sched)

[![Indexed on TensorBlock MCP Index](https://mcp-index.tensorblock.co/v1/servers/github-zhenqiang-weng-compute-sched-45087e28/badge.svg)](https://www.tensorblock.co/mcp/servers/github-zhenqiang-weng-compute-sched-45087e28)

![compute-sched](docs/social-preview.png)

**Queue Google Colab and Kaggle GPU/CPU jobs from any AI coding agent (Antigravity, Codex CLI, Claude Code, Cursor, OpenCode) without quota races, leaked idle VMs, or cross-project collisions — zero third-party runtime dependencies.**

## Who This Is For

- ML researchers, Kaggle builders, and developers running multiple projects or AI coding agents against Google Colab and/or Kaggle GPUs.
- Anyone tired of `HTTP 412` quota races, forgotten Colab VMs burning Compute Units (CCU), or macOS `._*` AppleDouble failures on Kaggle uploads.

> **Architecture mental model:**
> ```text
> AI Clients (Antigravity / Codex / Claude Code / Cursor / OpenCode)
>     └── compute-sched-mcp (file-locked queue facade)
>             └── compute-sched daemon (single background owner)
>                     ├── colab-local-mcp ──▶ Google Colab (L4/T4/G4/H100/A100/CPU)
>                     └── kaggle CLI      ──▶ Kaggle (private 2xT4 GPU / CPU, 0 Colab CCU)
> ```
> If you only want queued Colab runs through `compute-sched`, you only need [`colab-local-mcp`](https://github.com/Zhenqiang-Weng/colab-local-mcp) **installed and authenticated** — you do not even need to register it separately in your AI client.

## 60-Second Quick Start

### 1. Install (no clone needed)

Requires **Python `>= 3.11`** (zero runtime dependencies).

```bash
uv tool install --python 3.12 git+https://github.com/Zhenqiang-Weng/compute-sched.git
```

Install at least one backend (you do not need both):
- **Colab backend**: `uv tool install --python 3.12 git+https://github.com/Zhenqiang-Weng/colab-local-mcp.git && colab-local-mcp auth login`
- **Kaggle backend**: `uv tool install kaggle` and save your API token to `~/.kaggle/kaggle.json` (`chmod 600`)

### 2. Start the Background Daemon & Verify

```bash
compute-sched daemon ensure
compute-sched doctor
```

Expected output:

```text
compute-sched doctor (OK) — v1.3.0
- Config file: ~/.config/compute-sched/config.json (exists=False)
- State dir:   ~/.local/state/compute-sched
- MCP binary:  ~/.local/bin/compute-sched-mcp
- Daemon:      alive=True (pid=12345)
- Backend [colab]: ok=True (executable=~/.local/bin/colab-local-mcp)
```

### 3. Connect Your MCP Client (1 Command, Safe Backup)

```bash
compute-sched install-mcp --client codex --dry-run
compute-sched install-mcp --client codex

# Also supported: antigravity, claude, cursor, opencode
compute-sched install-mcp --client antigravity
compute-sched install-mcp --client claude
compute-sched install-mcp --client cursor
compute-sched install-mcp --client opencode

# Optional: install bundled Antigravity SKILL.md from the installed wheel
compute-sched install-skill
```

## First Useful Example

```bash
# Submit a Colab job (backend="auto" tries your configured GPU tiers with cooldown backoff)
compute-sched submit-colab \
  --job-id exp_01 \
  --project my-project \
  --backend auto \
  --bundle-dir ./src_pkg \
  --command "python3 run.py --out out/" \
  --out-dir ./runs/exp_01 \
  --start-daemon

# Check status, explain why a job is waiting, tail logs, or cancel
compute-sched status --project my-project
compute-sched explain exp_01
compute-sched logs exp_01 --tail 80
compute-sched cancel exp_01
```

> Note: `backend="auto"` selects automatically across your configured **Colab** tiers (`colab_auto_tiers`). To run on Kaggle (`2xT4`, up to 12h, 0 Colab CCU), use `submit-kaggle` / `sched_submit_kaggle`. Jobs have **no forced timeout cap** by default (`max_minutes: null`).

## Troubleshooting

| Symptom | Likely cause | Resolution |
| :--- | :--- | :--- |
| Job stays `queued` | Daemon not running or tier in cooldown | Run `compute-sched explain <job_id>` and `compute-sched daemon ensure` |
| `colab-local-mcp` not found | Not installed or not on `PATH` | Run `compute-sched doctor --backend colab` and `compute-sched config set colab_mcp_bin /path/to/colab-local-mcp` |
| `daemon run-once --dry-run` shows skipped jobs | Concurrency cap or cooldown active | Inspect `skipped_queued` reasons (`--dry-run` never mutates queue state) |
| Corrupted `state.json` error | Disk interrupted mid-write | Scheduler preserves a `state.json.corrupt.<ts>` backup instead of wiping your queue; inspect/restore it |
| `command not found` | Tool bin dir not on `PATH` | Run `uv tool update-shell` and reopen your terminal |

## Companion Repositories

- [`colab-local-mcp`](https://github.com/Zhenqiang-Weng/colab-local-mcp) — Direct interactive Google Colab + native Google Drive mount MCP server (also serves as `compute-sched`'s Colab backend).

## MCP Tool Reference (6 Tools)

| Tool | Description |
| :--- | :--- |
| `sched_status` | Inspect daemon health, owned Colab sessions, cooldowns, active & finished jobs (filterable by `project`) |
| `sched_submit_colab` | Queue a Colab command job (`auto` or explicit `colab_h100`/`colab_a100`/`colab_g4`/`colab_l4`/`colab_t4`/`colab_cpu`) |
| `sched_submit_kaggle` | Queue a private Kaggle GPU (`2xT4`) or CPU kernel job (with optional private dataset push) |
| `sched_job_detail` | Retrieve full metadata, status, backend assignment, error, and downloaded files for a job |
| `sched_job_logs` | Read trailing remote or downloaded log lines for a job |
| `sched_cancel` | Cancel a queued job immediately or request confirmed stop of a running owned Colab job |

## Safety Guardrails & Reliability Guarantees

- **Protected Colab sessions**: Only manages sessions starting with `owned_session_prefix` (default `usched-`) and dynamically reloads `protected_sessions` / `protected_endpoints` before every tick (`compute-sched config protect-session <name>`).
- **Zero forgotten VMs**: Allocated Colab runtimes are persisted to `state.json` immediately on creation, before follow-up status probes.
- **Confirmed cancellation**: Failed remote cancels transition to `cancel_unconfirmed` rather than falsely reporting `cancelled`.
- **Kaggle guardrails**: Forces `is_private=true`, blocks `kaggle competitions submit`, and strips `.git`, `.venv`, `.env`, and macOS `._*` files via clean temp staging.

## Advanced Configuration

Precedence: **CLI flags (`--config`, `--sched-dir`) > Environment variables (`COMPUTE_SCHED_*`) > `~/.config/compute-sched/config.json` > Built-in defaults**.

```bash
compute-sched config init
compute-sched config show
compute-sched config set colab_auto_tiers colab_a100,colab_l4,colab_t4
compute-sched config set policy.max_colab_gpus 1
compute-sched config set policy.colab_idle_stop_minutes 5
compute-sched config protect-session my-interactive-session
compute-sched config keys
```

## Development & Testing

```bash
git clone https://github.com/Zhenqiang-Weng/compute-sched.git
cd compute-sched
uv sync
uv run pytest -v
```

## Inspect on Glama

View `compute-sched` on the [Glama MCP Server Directory](https://glama.ai/mcp/servers/Zhenqiang-Weng/compute-sched) to:

- browse the server's tools and check its quality score
- test the server online using [MCP Inspector](https://glama.ai/mcp/inspector)

## License

[MIT](LICENSE)
