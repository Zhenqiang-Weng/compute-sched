---
name: compute-sched
description: >-
  Submit, monitor, and cancel remote GPU/CPU compute jobs on Google Colab (with configurable
  auto-fallback tiers) and Kaggle (private GPU / CPU, 0 Colab CCU) across multiple projects
  via the unified `compute-sched` daemon, MCP server, or CLI.
---

# Machine-Wide Compute Scheduler (`compute-sched`)

All projects share a single background compute daemon (`compute-sched`) that serializes access to Google Colab (via `colab-local-mcp`) and Kaggle batch GPUs without quota races or clobbering sibling sessions.

## When to Use Which Backend
- **`backend="auto"` (Colab GPU)**: Tries your configured `colab_auto_tiers` (default: `L4 -> T4 High-RAM -> G4 -> H100 -> A100`) with automatic cooldown backoff, 15-min keepalive, preemption auto-requeue, automatic output tarball download, and 5-min idle VM auto-stop.
- **`backend="colab_cpu"`**: Remote high-RAM CPU validation/compilation without burning GPU CCU.
- **Kaggle (`submit-kaggle` / `sched_submit_kaggle`)**: Best for long unattended GPU runs (up to 12h, **0 Colab CCU**). Forces `is_private=true`, strips macOS `._*` files via clean temp staging, auto-retries when the batch GPU limit is full, and auto-downloads outputs on completion.

## Quick Usage (MCP Tools — Preferred Inside Agents)
1. **Check cluster & queue**: `sched_status(project="<your-project>")` (omit `project` to view all projects).
2. **Submit a Colab job**:
   ```json
   {
     "job_id": "train_exp_01",
     "project": "my-project",
     "command": "python3 train.py --out out/",
     "backend": "auto",
     "local_bundle_dir": "/path/to/src_pkg",
     "local_output_dir": "/path/to/outputs/train_exp_01",
     "submitted_by": "agent",
     "priority": 70
   }
   ```
3. **Submit a Kaggle kernel job**:
   ```json
   {
     "job_id": "kaggle_run_01",
     "project": "my-project",
     "kernel_dir": "/path/to/kernel_src",
     "dataset_dir": "/optional/path/to/dataset_src",
     "local_output_dir": "/path/to/outputs/kaggle_run_01",
     "submitted_by": "agent"
   }
   ```
4. **Inspect / logs / cancel**: `sched_job_detail(job_id=...)`, `sched_job_logs(job_id=..., tail_lines=80)`, `sched_cancel(job_id=...)`.

## Safety Guardrails
- **Protected sessions**: The daemon only manages sessions prefixed with `owned_session_prefix` (default `usched-`) and refuses to touch external/protected sessions. Protect extra sessions with `compute-sched config protect-session <name>`.
- **No competition submissions**: `kaggle competitions submit` is blocked by default at both queue and adapter layers.
- **No slug collisions**: Always give concurrent Kaggle kernels distinct `id` slugs in `kernel-metadata.json`.
