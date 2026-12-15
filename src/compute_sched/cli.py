"""Unified CLI (`compute-sched`) for Antigravity, Codex CLI, OpenCode, Claude Code, and humans."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .config import (
    CONFIG_SCHEMA,
    DEFAULT_POLICY,
    add_protected_item,
    init_config,
    load_config,
    resolve_config_path,
    set_config_value,
    unset_config_value,
)
from .daemon import UnifiedSchedulerDaemon
from .store import (
    TERMINAL_STATUSES,
    VALID_BACKENDS,
    SchedulerStore,
    infer_project_from_cwd,
    validate_project,
)


def _pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False


def build_status_payload(store: SchedulerStore, *, project: str | None = None) -> dict[str, Any]:
    snap = store.read_snapshot()
    d = snap.get("daemon", {})
    pid = d.get("pid")
    alive = _pid_alive(pid)
    jobs = snap.get("jobs", {})
    proj_filter = validate_project(project) if project else None
    counts: dict[str, int] = {}
    projects_seen: set[str] = set()
    for j in jobs.values():
        p = str(j.get("project", "default"))
        projects_seen.add(p)
        if proj_filter and p != proj_filter:
            continue
        s = str(j.get("status", "unknown"))
        counts[s] = counts.get(s, 0) + 1
    active = [
        {
            "job_id": j["job_id"],
            "project": j.get("project", "default"),
            "kind": j["kind"],
            "backend": j["backend"],
            "assigned": j.get("assigned_backend"),
            "status": j["status"],
            "priority": j.get("priority"),
            "submitted_by": j.get("submitted_by"),
            "target": j.get("colab_session") or j.get("kaggle_slug"),
            "started_at": j.get("started_at"),
            "last_error": j.get("last_error"),
        }
        for j in sorted(jobs.values(), key=lambda x: (-int(x.get("priority", 50)), str(x.get("created_at", ""))))
        if j["status"] not in TERMINAL_STATUSES
        and (not proj_filter or str(j.get("project", "default")) == proj_filter)
    ]
    recent_done = [
        {
            "job_id": j["job_id"],
            "project": j.get("project", "default"),
            "kind": j["kind"],
            "status": j["status"],
            "exit_code": j.get("exit_code"),
            "finished_at": j.get("finished_at"),
            "local_output_dir": j.get("local_output_dir"),
            "output_count": len(j.get("output_files") or []),
            "last_error": j.get("last_error"),
        }
        for j in sorted(jobs.values(), key=lambda x: str(x.get("finished_at") or ""), reverse=True)
        if j["status"] in TERMINAL_STATUSES
        and (not proj_filter or str(j.get("project", "default")) == proj_filter)
    ][:10]
    now_ts = time.time()
    active_cooldowns = {
        k: round(v - now_ts, 1)
        for k, v in (snap.get("cooldowns") or {}).items()
        if float(v) > now_ts
    }
    payload: dict[str, Any] = {
        "sched_dir": str(store.root),
        "config_file": str(store.config.config_file),
        "daemon": {
            "alive": alive,
            "pid": pid if alive else None,
            "status": "running" if alive else "stopped",
            "started_at": d.get("started_at"),
            "last_heartbeat": d.get("last_heartbeat"),
            "tick_count": d.get("tick_count", 0),
        },
        "colab_auto_tiers": list(store.config.colab_auto_tiers),
        "policy": snap.get("policy", {}),
        "active_cooldowns_s": active_cooldowns,
        "owned_colab_sessions": snap.get("owned_colab_sessions", {}),
        "projects": sorted(projects_seen),
        "job_counts": counts,
        "active_jobs": active,
        "recent_finished": recent_done,
    }
    if proj_filter:
        payload["project_filter"] = proj_filter
    return payload


def _build_daemon_env(pkg_root: Path) -> dict[str, str]:
    """Build a clean environment for the detached daemon (strips ephemeral IDE proxy certs)."""
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{pkg_root}:{env.get('PYTHONPATH', '')}".rstrip(":")
    ephemeral_ca = any(
        "proxy_cert_" in str(env.get(k, ""))
        for k in ("REQUESTS_CA_BUNDLE", "SSL_CERT_FILE", "CURL_CA_BUNDLE")
    )
    if ephemeral_ca:
        for k in (
            "AWS_CA_BUNDLE",
            "CURL_CA_BUNDLE",
            "GIT_SSL_CAINFO",
            "GRPC_DEFAULT_SSL_ROOTS_FILE_PATH",
            "NODE_EXTRA_CA_CERTS",
            "PIP_CERT",
            "REQUESTS_CA_BUNDLE",
            "SSL_CERT_FILE",
            "npm_config_cafile",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "http_proxy",
            "https_proxy",
        ):
            env.pop(k, None)
        for k in [k for k in env if k.startswith("ANTIGRAVITY_")]:
            env.pop(k, None)
        if sys.platform == "darwin":
            try:
                out = subprocess.run(["scutil", "--proxy"], capture_output=True, text=True, timeout=3, check=False).stdout
                vals: dict[str, str] = {}
                for line in out.splitlines():
                    if ":" in line:
                        kk, vv = line.split(":", 1)
                        vals[kk.strip()] = vv.strip()
                if vals.get("HTTPEnable") == "1" and vals.get("HTTPProxy") and vals.get("HTTPPort"):
                    px = f"http://{vals['HTTPProxy']}:{vals['HTTPPort']}"
                    env["HTTP_PROXY"] = px
                    env["http_proxy"] = px
                if vals.get("HTTPSEnable") == "1" and vals.get("HTTPSProxy") and vals.get("HTTPSPort"):
                    pxs = f"http://{vals['HTTPSProxy']}:{vals['HTTPSPort']}"
                    env["HTTPS_PROXY"] = pxs
                    env["https_proxy"] = pxs
            except Exception:
                pass
    return env


def _cmd_daemon_start(args: argparse.Namespace, store: SchedulerStore) -> int:
    snap = store.read_snapshot()
    pid = snap.get("daemon", {}).get("pid")
    if _pid_alive(pid):
        print(json.dumps({"status": "already_running", "pid": pid, "sched_dir": str(store.root)}, indent=2))
        return 0
    pkg_name = __package__ or "compute_sched"
    pkg_root = Path(__file__).resolve().parents[len(pkg_name.split("."))]
    cmd = [
        sys.executable,
        "-m",
        pkg_name,
        "--sched-dir",
        str(store.root),
    ]
    if args.config:
        cmd.extend(["--config", str(Path(args.config).expanduser())])
    cmd.extend(["daemon", "serve", "--interval", str(args.interval)])
    if args.dry_run:
        cmd.append("--dry-run")
    log_file = store.logs_dir / "daemon_stdout.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    env = _build_daemon_env(pkg_root)
    with open(log_file, "a", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(pkg_root),
            stdin=subprocess.DEVNULL,
            stdout=lf,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env=env,
        )
    for _ in range(20):
        time.sleep(0.15)
        st = store.read_snapshot()
        if st.get("daemon", {}).get("pid") == proc.pid and _pid_alive(proc.pid):
            break
    alive = _pid_alive(proc.pid)
    print(
        json.dumps(
            {
                "status": "started" if alive else "failed_to_start",
                "pid": proc.pid if alive else None,
                "sched_dir": str(store.root),
                "daemon_log": str(store.logs_dir / "daemon.log"),
            },
            indent=2,
        )
    )
    return 0 if alive else 1


def _cmd_daemon_stop(store: SchedulerStore) -> int:
    snap = store.read_snapshot()
    pid = snap.get("daemon", {}).get("pid")
    if not _pid_alive(pid):
        with store.locked_state(write=True) as st:
            st["daemon"]["status"] = "stopped"
            st["daemon"]["pid"] = None
        print(json.dumps({"status": "not_running", "sched_dir": str(store.root)}, indent=2))
        return 0
    os.kill(int(pid), signal.SIGTERM)
    for _ in range(30):
        if not _pid_alive(pid):
            break
        time.sleep(0.2)
    alive = _pid_alive(pid)
    print(json.dumps({"status": "still_running" if alive else "stopped", "pid": pid}, indent=2))
    return 0 if not alive else 1


def _resolve_mcp_command() -> str:
    found = shutil.which("compute-sched-mcp")
    if found:
        return found
    candidate = Path(sys.executable).resolve().parent / "compute-sched-mcp"
    if candidate.is_file():
        return str(candidate)
    return "compute-sched-mcp"


def _render_mcp_snippet(client: str, command: str) -> str:
    if client == "codex":
        return f'[mcp_servers.compute-sched]\ncommand = "{command}"\nargs = []\n'
    if client == "opencode":
        return json.dumps(
            {"mcp": {"servers": {"compute-sched": {"type": "local", "command": [command]}}}},
            indent=2,
        )
    return json.dumps(
        {"mcpServers": {"compute-sched": {"command": command, "args": []}}},
        indent=2,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="compute-sched",
        description="Machine-wide Unified Colab + Kaggle Compute Scheduler CLI (Antigravity, Codex, OpenCode, Claude Code).",
    )
    ap.add_argument("--config", default=None, help="Override config.json path")
    ap.add_argument("--sched-dir", default=None, help="Override persistent scheduler state directory")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # daemon
    p_d = sub.add_parser("daemon", help="Manage the background scheduler daemon")
    dsub = p_d.add_subparsers(dest="dcmd", required=True)
    p_ds = dsub.add_parser("start", help="Start detached background daemon")
    p_ds.add_argument("--interval", type=float, default=20.0)
    p_ds.add_argument("--dry-run", action="store_true")
    p_dserve = dsub.add_parser("serve", help="Run daemon in foreground")
    p_dserve.add_argument("--interval", type=float, default=20.0)
    p_dserve.add_argument("--dry-run", action="store_true")
    dsub.add_parser("stop", help="Stop running background daemon")
    p_do = dsub.add_parser("run-once", help="Execute a single scheduling tick synchronously")
    p_do.add_argument("--dry-run", action="store_true")
    dsub.add_parser("status", help="Show daemon liveness & queue status")

    # submit-colab
    p_sc = sub.add_parser("submit-colab", help="Submit a Colab command job (auto fallback or explicit backend)")
    p_sc.add_argument("--job-id", required=True)
    p_sc.add_argument("--command", required=True)
    p_sc.add_argument("--backend", default="auto", choices=sorted(b for b in VALID_BACKENDS if not b.startswith("kaggle_")))
    p_sc.add_argument("--project", default=None, help="Project name tag (default: current directory name)")
    p_sc.add_argument("--submitted-by", default="cli")
    p_sc.add_argument("--priority", type=int, default=50)
    p_sc.add_argument("--workdir", default=None)
    p_sc.add_argument("--bundle-dir", default=None)
    p_sc.add_argument("--bundle-tar", default=None)
    p_sc.add_argument("--remote-out-dir", default=None)
    p_sc.add_argument("--out-dir", default=None)
    p_sc.add_argument("--resume-command", default=None)
    p_sc.add_argument("--no-high-mem", action="store_true")
    p_sc.add_argument("--max-minutes", type=int, default=360)
    p_sc.add_argument("--no-retry-preempt", action="store_true")
    p_sc.add_argument("--notes", default="")

    # submit-kaggle
    p_sk = sub.add_parser("submit-kaggle", help="Submit a private Kaggle GPU (2xT4) or CPU kernel job")
    p_sk.add_argument("--job-id", required=True)
    p_sk.add_argument("--kernel-dir", required=True, help="Directory with kernel-metadata.json + script")
    p_sk.add_argument("--dataset-dir", default=None, help="Optional private dataset dir to push/update before kernel")
    p_sk.add_argument("--out-dir", default=None, help="Local directory where outputs auto-download on completion")
    p_sk.add_argument("--project", default=None, help="Project name tag (default: current directory name)")
    p_sk.add_argument("--submitted-by", default="cli")
    p_sk.add_argument("--priority", type=int, default=50)
    p_sk.add_argument("--notes", default="")

    # status / job / logs / cancel
    p_st = sub.add_parser("status", help="Show unified queue, backends, and active jobs")
    p_st.add_argument("--project", default=None, help="Filter active/recent jobs by project name")
    p_st.add_argument("--compact", action="store_true")

    p_jb = sub.add_parser("job", help="Inspect one job's full record")
    p_jb.add_argument("job_id")

    p_lg = sub.add_parser("logs", help="Show latest remote/downloaded log tail for a job")
    p_lg.add_argument("job_id")
    p_lg.add_argument("--tail", type=int, default=80)

    p_cn = sub.add_parser("cancel", help="Cancel a queued or running job")
    p_cn.add_argument("job_id")
    p_cn.add_argument("--reason", default="user_cancelled")

    # config
    p_cfg = sub.add_parser("config", help="View or modify compute-sched configuration")
    csub = p_cfg.add_subparsers(dest="ccmd", required=True)
    csub.add_parser("show", help="Show active merged configuration")
    csub.add_parser("path", help="Print active config.json path")
    csub.add_parser("keys", help="List supported configuration and policy keys")
    p_cinit = csub.add_parser("init", help="Create a starter config.json")
    p_cinit.add_argument("--force", action="store_true")
    p_cset = csub.add_parser("set", help="Set a config or policy.<key> value")
    p_cset.add_argument("key")
    p_cset.add_argument("value")
    p_cunset = csub.add_parser("unset", help="Remove a config override")
    p_cunset.add_argument("key")
    p_ps = csub.add_parser("protect-session", help="Add a Colab session name to protected_sessions")
    p_ps.add_argument("name")
    p_pe = csub.add_parser("protect-endpoint", help="Add a Colab endpoint ID to protected_endpoints")
    p_pe.add_argument("endpoint")

    # mcp-config
    p_mcp = sub.add_parser("mcp-config", help="Print ready-to-paste MCP client configuration snippet")
    p_mcp.add_argument("--client", choices=("antigravity", "codex", "opencode", "claude", "cursor"), default="antigravity")
    p_mcp.add_argument("--command", default=None)

    args = ap.parse_args(argv)

    try:
        if args.cmd == "config":
            if args.ccmd == "path":
                print(str(resolve_config_path(args.config)))
                return 0
            if args.ccmd == "keys":
                print(
                    json.dumps(
                        {
                            "config_keys": CONFIG_SCHEMA,
                            "policy_keys": {f"policy.{k}": v for k, v in DEFAULT_POLICY.items()},
                        },
                        indent=2,
                        ensure_ascii=False,
                    )
                )
                return 0
            if args.ccmd == "show":
                cfg = load_config(args.config, sched_dir_override=args.sched_dir)
                print(json.dumps(cfg.to_dict(), indent=2, ensure_ascii=False))
                return 0
            if args.ccmd == "init":
                path = init_config(args.config, force=args.force)
                print(json.dumps({"ok": True, "config_file": str(path)}, indent=2))
                return 0
            if args.ccmd == "set":
                path, val = set_config_value(args.key, args.value, args.config)
                synced_state = False
                if args.key.startswith("policy."):
                    cfg = load_config(args.config, sched_dir_override=args.sched_dir)
                    st_store = SchedulerStore(args.sched_dir, config=cfg)
                    if st_store.state_path.is_file():
                        st_store.sync_policy({args.key.split(".", 1)[1]: val})
                        synced_state = True
                print(
                    json.dumps(
                        {
                            "ok": True,
                            "config_file": str(path),
                            "key": args.key,
                            "value": val,
                            "synced_live_state": synced_state,
                        },
                        indent=2,
                        ensure_ascii=False,
                    )
                )
                return 0
            if args.ccmd == "unset":
                path = unset_config_value(args.key, args.config)
                print(json.dumps({"ok": True, "config_file": str(path), "unset": args.key}, indent=2))
                return 0
            if args.ccmd == "protect-session":
                path, items = add_protected_item("protected_sessions", args.name, args.config)
                print(json.dumps({"ok": True, "config_file": str(path), "protected_sessions": items}, indent=2))
                return 0
            if args.ccmd == "protect-endpoint":
                path, items = add_protected_item("protected_endpoints", args.endpoint, args.config)
                print(json.dumps({"ok": True, "config_file": str(path), "protected_endpoints": items}, indent=2))
                return 0

        if args.cmd == "mcp-config":
            cmd = args.command or _resolve_mcp_command()
            print(_render_mcp_snippet(args.client, cmd))
            return 0

        cfg = load_config(args.config, sched_dir_override=args.sched_dir)
        store = SchedulerStore(args.sched_dir, config=cfg)

        if args.cmd == "daemon":
            if args.dcmd == "start":
                return _cmd_daemon_start(args, store)
            if args.dcmd == "serve":
                daemon = UnifiedSchedulerDaemon(store, dry_run=args.dry_run)
                daemon.run_forever(poll_interval_s=args.interval)
                return 0
            if args.dcmd == "stop":
                return _cmd_daemon_stop(store)
            if args.dcmd == "run-once":
                daemon = UnifiedSchedulerDaemon(store, dry_run=args.dry_run)
                res = daemon.run_once()
                print(json.dumps(res, indent=2, ensure_ascii=False))
                return 0
            if args.dcmd == "status":
                print(json.dumps(build_status_payload(store), indent=2, ensure_ascii=False))
                return 0

        if args.cmd == "submit-colab":
            rec = store.enqueue_colab_job(
                job_id=args.job_id,
                command=args.command,
                backend=args.backend,
                project=args.project or infer_project_from_cwd(),
                submitted_by=args.submitted_by,
                priority=args.priority,
                workdir=args.workdir,
                local_bundle_dir=args.bundle_dir,
                local_bundle_tar=args.bundle_tar,
                remote_output_dir=args.remote_out_dir,
                local_output_dir=args.out_dir,
                resume_command=args.resume_command,
                high_mem=not args.no_high_mem,
                max_minutes=args.max_minutes,
                retry_on_preempt=not args.no_retry_preempt,
                notes=args.notes,
            )
            print(json.dumps(rec, indent=2, ensure_ascii=False))
            return 0

        if args.cmd == "submit-kaggle":
            rec = store.enqueue_kaggle_job(
                job_id=args.job_id,
                kernel_dir=args.kernel_dir,
                project=args.project or infer_project_from_cwd(),
                submitted_by=args.submitted_by,
                priority=args.priority,
                dataset_dir=args.dataset_dir,
                local_output_dir=args.out_dir,
                notes=args.notes,
            )
            print(json.dumps(rec, indent=2, ensure_ascii=False))
            return 0

        if args.cmd == "status":
            payload = build_status_payload(store, project=args.project)
            print(json.dumps(payload, indent=None if args.compact else 2, ensure_ascii=False))
            return 0

        if args.cmd == "job":
            snap = store.read_snapshot()
            if args.job_id not in snap["jobs"]:
                print(json.dumps({"error": f"Unknown job_id {args.job_id!r}"}), file=sys.stderr)
                return 1
            print(json.dumps(snap["jobs"][args.job_id], indent=2, ensure_ascii=False))
            return 0

        if args.cmd == "logs":
            snap = store.read_snapshot()
            if args.job_id not in snap["jobs"]:
                print(f"Unknown job_id {args.job_id!r}", file=sys.stderr)
                return 1
            tail = str(snap["jobs"][args.job_id].get("last_log_tail") or "")
            lines = tail.splitlines()[-args.tail :] if tail else ["<no logs captured yet>"]
            print("\n".join(lines))
            return 0

        if args.cmd == "cancel":
            rec = store.cancel_job(args.job_id, reason=args.reason)
            print(json.dumps(rec, indent=2, ensure_ascii=False))
            return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
