"""Pure-stdlib JSON-RPC 2.0 Stdio MCP Server for compute-sched.

Mountable directly by Antigravity, Codex CLI, OpenCode, Claude Code, Cursor, or
any stdio MCP client. Safe for arbitrary concurrent multi-agent clients because
this server ONLY performs file-locked queue/state operations while the single
scheduler daemon exclusively owns `colab-local-mcp` and Kaggle batch concurrency.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .cli import _daemon_alive, build_status_payload
from .config import load_config
from .store import SchedulerStore

SERVER_INFO = {
    "name": "compute-sched",
    "version": __version__,
}

TOOL_DEFS: list[dict[str, Any]] = [
    {
        "name": "sched_status",
        "description": (
            "Inspect machine-wide Colab + Kaggle compute scheduler daemon health, active owned Colab sessions, "
            "cooldowns, queued/running jobs across all projects (or filtered by project), and recent finished jobs."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "project": {
                    "type": "string",
                    "description": "Optional project name filter (e.g. 'ml-exp', 'demo'). Omit to see all projects.",
                },
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "sched_submit_colab",
        "description": (
            "Submit a remote command job from any project to the machine-wide Colab GPU/CPU scheduler. "
            "backend='auto' tries your configured GPU fallback tiers automatically with cooldown backoff, "
            "auto token rotation, 15-min keepalive, per-project workdir isolation, and automatic output download. "
            "Never touches protected/external sessions."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "description": "Unique ASCII job ID (alnum/._-, max 64 chars)."},
                "command": {"type": "string", "description": "Shell command executed inside remote workdir."},
                "project": {"type": "string", "default": "default", "description": "Project tag (e.g. 'ml-exp') for workdir/output isolation."},
                "backend": {
                    "type": "string",
                    "enum": ["auto", "colab_h100", "colab_a100", "colab_g4", "colab_l4", "colab_t4", "colab_cpu"],
                    "default": "auto",
                },
                "submitted_by": {"type": "string", "default": "mcp_agent"},
                "priority": {"type": "integer", "default": 50},
                "local_bundle_dir": {"type": "string", "description": "Optional local directory uploaded & unpacked to workdir."},
                "local_bundle_tar": {"type": "string", "description": "Optional pre-packed .tar.gz uploaded & unpacked to workdir."},
                "workdir": {"type": "string", "description": "Remote working dir (default <remote_workdir_root>/<project>/<job_id>)."},
                "remote_output_dir": {"type": "string", "description": "Remote output dir tarred & downloaded on exit."},
                "local_output_dir": {"type": "string", "description": "Local destination directory for downloaded outputs."},
                "resume_command": {"type": "string", "description": "Optional command used if requeued after VM preemption."},
                "high_mem": {"type": "boolean", "default": True},
                "max_minutes": {"type": ["integer", "null"], "default": None, "description": "Optional advisory runtime estimate (null = no timeout cap)."},
                "notes": {"type": "string", "default": ""},
            },
            "required": ["job_id", "command"],
            "additionalProperties": False,
        },
    },
    {
        "name": "sched_submit_kaggle",
        "description": (
            "Submit a private Kaggle GPU (2xT4, up to 12h, 0 Colab CCU) or CPU kernel job from any project. "
            "Enforces is_private=true, blocks 'kaggle competitions submit', automatically stages in temp dir "
            "(stripping macOS ._* files), auto-retries when the batch limit is full, and auto-downloads "
            "all outputs upon completion."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string", "description": "Unique ASCII job ID."},
                "kernel_dir": {"type": "string", "description": "Local directory containing kernel-metadata.json and script."},
                "project": {"type": "string", "default": "default", "description": "Project tag (e.g. 'ml-exp')."},
                "dataset_dir": {"type": "string", "description": "Optional private dataset dir to push/update before kernel."},
                "local_output_dir": {"type": "string", "description": "Local dir where outputs auto-download on completion."},
                "submitted_by": {"type": "string", "default": "mcp_agent"},
                "priority": {"type": "integer", "default": 50},
                "notes": {"type": "string", "default": ""},
            },
            "required": ["job_id", "kernel_dir"],
            "additionalProperties": False,
        },
    },
    {
        "name": "sched_job_detail",
        "description": "Retrieve full JSON metadata, status, backend assignment, error, and output file list for one job.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
            },
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "sched_job_logs",
        "description": "Read the latest remote or downloaded log tail for a scheduled job.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
                "tail_lines": {"type": "integer", "default": 80},
            },
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "sched_cancel",
        "description": "Cancel a queued job immediately or signal the daemon to stop a running owned job.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "job_id": {"type": "string"},
                "reason": {"type": "string", "default": "cancelled_via_mcp"},
            },
            "required": ["job_id"],
            "additionalProperties": False,
        },
    },
]


def dispatch_tool(store: SchedulerStore, name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "sched_status":
        return build_status_payload(store, project=args.get("project"))
    if name == "sched_submit_colab":
        rec = store.enqueue_colab_job(
            job_id=str(args["job_id"]),
            command=str(args["command"]),
            backend=str(args.get("backend", "auto")),
            project=str(args.get("project", "default")),
            submitted_by=str(args.get("submitted_by", "mcp_agent")),
            priority=int(args.get("priority", 50)),
            workdir=args.get("workdir"),
            local_bundle_dir=args.get("local_bundle_dir"),
            local_bundle_tar=args.get("local_bundle_tar"),
            remote_output_dir=args.get("remote_output_dir"),
            local_output_dir=args.get("local_output_dir"),
            resume_command=args.get("resume_command"),
            high_mem=bool(args.get("high_mem", True)),
            max_minutes=int(args["max_minutes"]) if args.get("max_minutes") is not None else None,
            notes=str(args.get("notes", "")),
        )
        alive, _ = _daemon_alive(store)
        rec["daemon_alive"] = alive
        if not alive:
            rec["warning"] = (
                "Scheduler daemon is not running; this job will stay queued until `compute-sched daemon ensure` is run."
            )
        return rec
    if name == "sched_submit_kaggle":
        rec = store.enqueue_kaggle_job(
            job_id=str(args["job_id"]),
            kernel_dir=str(args["kernel_dir"]),
            project=str(args.get("project", "default")),
            submitted_by=str(args.get("submitted_by", "mcp_agent")),
            priority=int(args.get("priority", 50)),
            dataset_dir=args.get("dataset_dir"),
            local_output_dir=args.get("local_output_dir"),
            notes=str(args.get("notes", "")),
        )
        alive, _ = _daemon_alive(store)
        rec["daemon_alive"] = alive
        if not alive:
            rec["warning"] = (
                "Scheduler daemon is not running; this job will stay queued until `compute-sched daemon ensure` is run."
            )
        return rec
    if name == "sched_job_detail":
        jid = str(args["job_id"])
        snap = store.read_snapshot()
        if jid not in snap["jobs"]:
            raise KeyError(f"Unknown job_id {jid!r}")
        return snap["jobs"][jid]
    if name == "sched_job_logs":
        jid = str(args["job_id"])
        n = int(args.get("tail_lines", 80))
        snap = store.read_snapshot()
        if jid not in snap["jobs"]:
            raise KeyError(f"Unknown job_id {jid!r}")
        jrec = snap["jobs"][jid]
        tail = str(jrec.get("last_log_tail") or "")
        lines = tail.splitlines()[-n:] if tail else []
        return {
            "job_id": jid,
            "status": jrec.get("status"),
            "lines": lines,
            "local_output_dir": jrec.get("local_output_dir"),
        }
    if name == "sched_cancel":
        return store.cancel_job(str(args["job_id"]), reason=str(args.get("reason", "cancelled_via_mcp")))
    raise ValueError(f"Unknown tool: {name!r}")


def handle_rpc_message(store: SchedulerStore, msg: dict[str, Any]) -> dict[str, Any] | None:
    req_id = msg.get("id")
    method = str(msg.get("method") or "")
    params = msg.get("params") or {}

    if method in ("notifications/initialized", "notifications/cancelled"):
        return None
    if method == "ping":
        return {"jsonrpc": "2.0", "id": req_id, "result": {}}
    if method == "initialize":
        proto = str(params.get("protocolVersion") or "2024-11-05")
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": proto,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_DEFS}}
    if method == "tools/call":
        tname = str(params.get("name") or "")
        targs = params.get("arguments") or {}
        try:
            payload = dispatch_tool(store, tname, targs)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(payload, indent=2, ensure_ascii=False)}],
                    "isError": False,
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)}],
                    "isError": True,
                },
            }
    if req_id is None:
        return None
    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_stdio(
    sched_dir: str | Path | None = None,
    *,
    config_path: str | Path | None = None,
) -> int:
    cfg = load_config(config_path, sched_dir_override=sched_dir)
    store = SchedulerStore(sched_dir, config=cfg)
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer
    while True:
        line = stdin.readline()
        if not line:
            break
        text = line.decode("utf-8", errors="replace").strip()
        if not text:
            continue
        use_content_length = False
        if text.lower().startswith("content-length:"):
            use_content_length = True
            length = int(text.split(":", 1)[1].strip())
            while True:
                hdr = stdin.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            body = stdin.read(length)
            if not body:
                break
            raw_msg = body.decode("utf-8", errors="replace")
        else:
            raw_msg = text
        try:
            msg = json.loads(raw_msg)
        except json.JSONDecodeError:
            continue
        resp = handle_rpc_message(store, msg)
        if resp is None:
            continue
        encoded = json.dumps(resp, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        if use_content_length:
            stdout.write(f"Content-Length: {len(encoded)}\r\n\r\n".encode("ascii") + encoded)
        else:
            stdout.write(encoded + b"\n")
        stdout.flush()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="compute-sched-mcp",
        description="Run the compute-sched stdio MCP server.",
    )
    parser.add_argument("--config", default=None, help="Override config.json path.")
    parser.add_argument("--sched-dir", default=None, help="Override persistent scheduler directory.")
    args = parser.parse_args(argv)
    return serve_stdio(args.sched_dir, config_path=args.config)


if __name__ == "__main__":
    raise SystemExit(main())
