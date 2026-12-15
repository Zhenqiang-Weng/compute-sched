"""Unified CLI (`compute-sched`) for Antigravity, Codex CLI, OpenCode, Claude Code, Cursor, and humans."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from importlib import resources
from pathlib import Path
from typing import Any

from . import __version__
from .backends import ColabMCPClient
from .client_config import (
    SUPPORTED_CLIENTS,
    install_mcp_client,
    render_snippet,
    resolve_executable,
    uninstall_mcp_client,
)
from .config import (
    CONFIG_SCHEMA,
    DEFAULT_POLICY,
    SchedulerConfig,
    add_protected_item,
    init_config,
    load_config,
    resolve_config_path,
    set_config_value,
    unset_config_value,
)
from .daemon import UnifiedSchedulerDaemon, is_daemon_lock_held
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


def _daemon_alive(store: SchedulerStore, snap: dict[str, Any] | None = None) -> tuple[bool, int | None]:
    cur = snap if snap is not None else store.read_snapshot()
    pid = cur.get("daemon", {}).get("pid")
    if not _pid_alive(pid):
        return False, None
    # Verify exclusive daemon lock is actually held to prevent stale-PID spoofing
    if not is_daemon_lock_held(store.root):
        return False, None
    return True, int(pid)


def build_status_payload(store: SchedulerStore, *, project: str | None = None) -> dict[str, Any]:
    snap = store.read_snapshot()
    d = snap.get("daemon", {})
    alive, pid = _daemon_alive(store, snap)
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
            "pid": pid,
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


def _start_daemon_process(
    store: SchedulerStore,
    *,
    config_arg: str | None = None,
    interval: float | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    alive, pid = _daemon_alive(store)
    if alive:
        return {"ok": True, "status": "already_running", "pid": pid, "sched_dir": str(store.root)}

    pkg_name = __package__ or "compute_sched"
    pkg_root = Path(__file__).resolve().parents[len(pkg_name.split("."))]
    cmd = [
        sys.executable,
        "-m",
        pkg_name,
        "--sched-dir",
        str(store.root),
    ]
    if config_arg:
        cmd.extend(["--config", str(Path(config_arg).expanduser().resolve())])
    cmd.extend(["daemon", "serve"])
    if interval is not None:
        cmd.extend(["--interval", str(interval)])
    if dry_run:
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

    ready = False
    for _ in range(30):
        time.sleep(0.15)
        if proc.poll() is not None:
            break
        st = store.read_snapshot()
        if st.get("daemon", {}).get("pid") == proc.pid and is_daemon_lock_held(store.root):
            ready = True
            break

    if ready:
        return {
            "ok": True,
            "status": "started",
            "pid": proc.pid,
            "sched_dir": str(store.root),
            "daemon_log": str(store.logs_dir / "daemon.log"),
        }

    tail = ""
    if log_file.is_file():
        tail = "\n".join(log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-15:])
    return {
        "ok": False,
        "status": "failed_to_start",
        "pid": None,
        "exit_code": proc.poll(),
        "sched_dir": str(store.root),
        "daemon_stdout_log": str(log_file),
        "stderr_tail": tail,
    }


def _cmd_daemon_stop(store: SchedulerStore) -> int:
    alive, pid = _daemon_alive(store)
    if not alive or pid is None:
        with store.locked_state(write=True) as st:
            st["daemon"]["status"] = "stopped"
            st["daemon"]["pid"] = None
        print(json.dumps({"ok": True, "status": "not_running", "sched_dir": str(store.root)}, indent=2))
        return 0
    os.kill(pid, signal.SIGTERM)
    for _ in range(30):
        if not _pid_alive(pid):
            break
        time.sleep(0.2)
    still_alive = _pid_alive(pid)
    print(json.dumps({"ok": not still_alive, "status": "still_running" if still_alive else "stopped", "pid": pid}, indent=2))
    return 0 if not still_alive else 1


def _check_executable(raw: str) -> str | None:
    p = Path(raw).expanduser()
    if p.is_file() and os.access(p, os.X_OK):
        return str(p.absolute())
    found = shutil.which(raw)
    if found and os.access(found, os.X_OK):
        return found
    return None


def _run_doctor(
    store: SchedulerStore,
    *,
    backend: str = "all",
    offline: bool = False,
) -> dict[str, Any]:
    cfg = store.config
    alive, pid = _daemon_alive(store)
    report: dict[str, Any] = {
        "ok": True,
        "version": __version__,
        "python": sys.version.split()[0],
        "config_file": str(cfg.config_file),
        "config_file_exists": cfg.config_file.is_file(),
        "sched_dir": str(store.root),
        "mcp_command": resolve_executable("compute-sched-mcp"),
        "daemon": {"alive": alive, "pid": pid},
        "backends": {},
        "warnings": [],
        "next_actions": [],
    }

    if backend in ("all", "colab") and cfg.enable_colab:
        colab_exe = _check_executable(cfg.colab_mcp_bin)
        colab_info: dict[str, Any] = {
            "configured": cfg.colab_mcp_bin,
            "executable": colab_exe,
            "installed": bool(colab_exe),
        }
        if not colab_exe:
            colab_info["ok"] = False
            colab_info["hint"] = (
                "Install colab-local-mcp (`uv tool install --python 3.12 "
                "git+https://github.com/Zhenqiang-Weng/colab-local-mcp.git`) or run "
                "`compute-sched config set colab_mcp_bin /path/to/colab-local-mcp`."
            )
            if backend == "colab":
                report["ok"] = False
            report["warnings"].append("Colab backend (`colab-local-mcp`) is not installed or not executable.")
            report["next_actions"].append(colab_info["hint"])
        elif not offline:
            client = ColabMCPClient(mcp_bin=colab_exe, owned_session_prefix=cfg.owned_session_prefix)
            try:
                hs = client.verify_handshake()
                colab_info["handshake"] = hs
                colab_info["ok"] = bool(hs["ok"])
                if not hs["ok"]:
                    report["ok"] = False
                    report["warnings"].append(
                        f"colab-local-mcp missing required tools: {hs['missing_required_tools']}"
                    )
            except Exception as exc:
                colab_info["ok"] = False
                colab_info["error"] = str(exc)
                if backend == "colab":
                    report["ok"] = False
                report["warnings"].append(f"colab-local-mcp handshake failed: {exc}")
            finally:
                client.close()
        else:
            colab_info["ok"] = True
        report["backends"]["colab"] = colab_info

    if backend in ("all", "kaggle") and cfg.enable_kaggle:
        kaggle_exe = _check_executable(cfg.kaggle_bin)
        kaggle_creds = (Path.home() / ".kaggle" / "kaggle.json").is_file() or bool(
            os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY")
        )
        kaggle_info: dict[str, Any] = {
            "configured": cfg.kaggle_bin,
            "executable": kaggle_exe,
            "installed": bool(kaggle_exe),
            "credentials_present": kaggle_creds,
            "ok": bool(kaggle_exe and kaggle_creds),
        }
        if not kaggle_exe:
            kaggle_info["hint"] = "Install `kaggle` (`uv tool install kaggle` or `pip install kaggle`)."
            if backend == "kaggle":
                report["ok"] = False
            report["warnings"].append("Kaggle CLI (`kaggle`) not found.")
        elif not kaggle_creds:
            kaggle_info["hint"] = "Place your Kaggle API token at ~/.kaggle/kaggle.json (chmod 600)."
            if backend == "kaggle":
                report["ok"] = False
            report["warnings"].append("Kaggle credentials (~/.kaggle/kaggle.json) not found.")
        report["backends"]["kaggle"] = kaggle_info

    if backend == "all":
        any_backend_ok = any(b.get("ok") for b in report["backends"].values())
        if not any_backend_ok and report["backends"]:
            report["ok"] = False
            report["next_actions"].append(
                "Configure at least one backend (colab-local-mcp or kaggle CLI) before submitting jobs."
            )

    if not alive:
        report["warnings"].append("Scheduler daemon is not running.")
        report["next_actions"].append("Run `compute-sched daemon ensure` to start the background daemon.")
    return report


def _print_doctor_human(report: dict[str, Any]) -> None:
    status = "OK" if report.get("ok") else "NEEDS ATTENTION"
    print(f"compute-sched doctor ({status}) — v{report['version']}")
    print(f"- Config file: {report['config_file']} (exists={report['config_file_exists']})")
    print(f"- State dir:   {report['sched_dir']}")
    print(f"- MCP binary:  {report['mcp_command']}")
    print(f"- Daemon:      alive={report['daemon']['alive']} (pid={report['daemon']['pid']})")
    for bname, binfo in (report.get("backends") or {}).items():
        print(f"- Backend [{bname}]: ok={binfo.get('ok')} (executable={binfo.get('executable') or 'not found'})")
    for w in report.get("warnings") or []:
        print(f"! Warning: {w}")
    for act in report.get("next_actions") or []:
        print(f"-> Next: {act}")


def _explain_job(store: SchedulerStore, job_id: str) -> dict[str, Any]:
    snap = store.read_snapshot()
    if job_id not in snap["jobs"]:
        raise KeyError(f"Unknown job_id {job_id!r}")
    job = snap["jobs"][job_id]
    alive, pid = _daemon_alive(store, snap)
    now_ts = time.time()
    policy = snap["policy"]
    reasons: list[str] = []

    if job["status"] == "queued":
        if not alive:
            reasons.append("Daemon is stopped — run `compute-sched daemon ensure`.")
        if job["kind"] == "colab_cmd":
            if not store.config.enable_colab:
                reasons.append("Colab backend is disabled in config.json (`enable_colab: false`).")
            want_cpu = job["backend"] == "colab_cpu"
            busy = sum(
                1
                for s in snap["owned_colab_sessions"].values()
                if ((s.get("hardware") == "CPU") == want_cpu) and s.get("current_job_id")
            )
            cap = int(policy.get("max_colab_cpus", 1) if want_cpu else policy.get("max_colab_gpus", 1))
            if busy >= cap:
                reasons.append(f"Colab concurrency cap reached ({busy}/{cap} busy).")
            tiers = [job["backend"]] if job["backend"] != "auto" else list(store.config.colab_auto_tiers)
            for t in tiers:
                cd_until = float(snap.get("cooldowns", {}).get(t, 0.0) or 0.0)
                if cd_until > now_ts:
                    reasons.append(f"Tier {t} in cooldown ({int(cd_until - now_ts)}s remaining).")
        else:
            if not store.config.enable_kaggle:
                reasons.append("Kaggle backend is disabled in config.json (`enable_kaggle: false`).")
            cd_key = "kaggle_gpu" if job.get("kaggle_gpu") else "kaggle_cpu"
            cd_until = float(snap.get("cooldowns", {}).get(cd_key, 0.0) or 0.0)
            if cd_until > now_ts:
                reasons.append(f"{cd_key} in cooldown ({int(cd_until - now_ts)}s remaining).")
        if not reasons:
            reasons.append("Ready to dispatch on the next daemon tick.")
    elif job["status"] == "running":
        reasons.append(f"Running on {job.get('colab_session') or job.get('kaggle_slug')}.")
    else:
        reasons.append(f"Job is in state `{job['status']}`.")

    return {
        "job_id": job_id,
        "project": job.get("project"),
        "kind": job.get("kind"),
        "status": job.get("status"),
        "backend": job.get("backend"),
        "assigned_backend": job.get("assigned_backend"),
        "daemon_alive": alive,
        "daemon_pid": pid,
        "last_error": job.get("last_error"),
        "reasons": reasons,
    }


def _build_mcp_args(config_arg: str | None, sched_dir_arg: str | None) -> list[str]:
    extra: list[str] = []
    if config_arg:
        extra.extend(["--config", str(Path(config_arg).expanduser().resolve())])
    if sched_dir_arg:
        extra.extend(["--sched-dir", str(Path(sched_dir_arg).expanduser().resolve())])
    return extra


def _install_bundled_skill(cfg: SchedulerConfig, *, gemini_dir: str | None = None, dry_run: bool = False) -> dict[str, Any]:
    gdir = Path(gemini_dir or os.environ.get("ANTIGRAVITY_GEMINI_DIR") or (Path.home() / ".gemini")).expanduser()
    target = gdir / "config" / "skills" / "compute-sched" / "SKILL.md"
    skill_text = resources.files("compute_sched.resources.skill").joinpath("SKILL.md").read_text(encoding="utf-8")
    if dry_run:
        return {"ok": True, "dry_run": True, "target": str(target), "bytes": len(skill_text)}
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(skill_text, encoding="utf-8")
    return {"ok": True, "target": str(target), "bytes": len(skill_text)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="compute-sched",
        description="Machine-wide Unified Colab + Kaggle Compute Scheduler CLI (Antigravity, Codex, OpenCode, Claude Code, Cursor).",
    )
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    ap.add_argument("--config", default=None, help="Override config.json path")
    ap.add_argument("--sched-dir", default=None, help="Override persistent scheduler state directory")
    sub = ap.add_subparsers(dest="cmd", required=True)

    # serve / doctor / explain
    sub.add_parser("serve", help="Run the JSON-RPC 2.0 stdio MCP server.")

    p_doc = sub.add_parser("doctor", help="Diagnose daemon liveness, Colab/Kaggle backends, and MCP wiring.")
    p_doc.add_argument("--backend", choices=("all", "colab", "kaggle"), default="all")
    p_doc.add_argument("--offline", action="store_true", help="Skip live backend MCP handshake.")
    p_doc.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")

    p_exp = sub.add_parser("explain", help="Explain why a job is queued, waiting, or blocked.")
    p_exp.add_argument("job_id")
    p_exp.add_argument("--json", action="store_true")

    # daemon
    p_d = sub.add_parser("daemon", help="Manage the background scheduler daemon")
    dsub = p_d.add_subparsers(dest="dcmd", required=True)
    p_ds = dsub.add_parser("start", help="Start detached background daemon")
    p_ds.add_argument("--interval", type=float, default=None, help="Poll interval override (defaults to policy.poll_interval_s)")
    p_ds.add_argument("--dry-run", action="store_true")
    p_de = dsub.add_parser("ensure", help="Idempotently start the daemon if not already running")
    p_de.add_argument("--interval", type=float, default=None)
    p_dserve = dsub.add_parser("serve", help="Run daemon in foreground")
    p_dserve.add_argument("--interval", type=float, default=None)
    p_dserve.add_argument("--dry-run", action="store_true")
    dsub.add_parser("stop", help="Stop running background daemon")
    p_do = dsub.add_parser("run-once", help="Execute a single scheduling tick synchronously (--dry-run plans without mutating)")
    p_do.add_argument("--dry-run", action="store_true")
    dsub.add_parser("status", help="Show daemon liveness & queue status")
    p_dlogs = dsub.add_parser("logs", help="Show trailing lines from daemon.log")
    p_dlogs.add_argument("--tail", type=int, default=80)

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
    p_sc.add_argument("--max-minutes", type=int, default=None, help="Optional advisory runtime limit (default: unlimited)")
    p_sc.add_argument("--no-retry-preempt", action="store_true")
    p_sc.add_argument("--start-daemon", action="store_true", help="Automatically start daemon if not running")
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
    p_sk.add_argument("--start-daemon", action="store_true", help="Automatically start daemon if not running")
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

    p_cn = sub.add_parser("cancel", help="Cancel a queued or running owned job")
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

    # install-skill / mcp-config / install-mcp / uninstall-mcp
    p_sk_inst = sub.add_parser("install-skill", help="Install the bundled compute-sched SKILL.md into ~/.gemini/config/skills/")
    p_sk_inst.add_argument("--gemini-dir", default=None)
    p_sk_inst.add_argument("--dry-run", action="store_true")

    p_mcp = sub.add_parser("mcp-config", help="Print ready-to-paste MCP client configuration snippet")
    p_mcp.add_argument("--client", choices=SUPPORTED_CLIENTS, default="antigravity")
    p_mcp.add_argument("--name", default="compute-sched")
    p_mcp.add_argument("--command", default=None)
    p_mcp.add_argument("--schema", choices=("auto", "v1", "v2"), default="v2")

    p_imcp = sub.add_parser("install-mcp", help="Safely register compute-sched into a local MCP client config")
    p_imcp.add_argument("--client", choices=SUPPORTED_CLIENTS, required=True)
    p_imcp.add_argument("--name", default="compute-sched")
    p_imcp.add_argument("--config-path", default=None)
    p_imcp.add_argument("--command", default=None)
    p_imcp.add_argument("--schema", choices=("auto", "v1", "v2"), default="auto")
    p_imcp.add_argument("--replace", action="store_true")
    p_imcp.add_argument("--dry-run", action="store_true")

    p_umcp = sub.add_parser("uninstall-mcp", help="Remove compute-sched from a local MCP client config")
    p_umcp.add_argument("--client", choices=SUPPORTED_CLIENTS, required=True)
    p_umcp.add_argument("--name", default="compute-sched")
    p_umcp.add_argument("--config-path", default=None)
    p_umcp.add_argument("--dry-run", action="store_true")

    args = ap.parse_args(argv)

    try:
        if args.cmd == "serve":
            from .mcp_server import serve_stdio

            return serve_stdio(args.sched_dir, config_path=args.config)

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
            cmd = resolve_executable("compute-sched-mcp", explicit=args.command)
            mcp_args = _build_mcp_args(args.config, args.sched_dir)
            print(
                render_snippet(
                    client=args.client,
                    server_name=args.name,
                    command=cmd,
                    args=mcp_args,
                    opencode_schema="v2" if args.schema == "auto" else args.schema,
                )
            )
            return 0

        if args.cmd == "install-mcp":
            cmd = resolve_executable("compute-sched-mcp", explicit=args.command, require_exists=bool(args.command))
            mcp_args = _build_mcp_args(args.config, args.sched_dir)
            res = install_mcp_client(
                client=args.client,
                server_name=args.name,
                command=cmd,
                args=mcp_args,
                config_path=args.config_path,
                opencode_schema=args.schema,
                replace=args.replace,
                dry_run=args.dry_run,
            )
            print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
            return 0 if res.ok else 1

        if args.cmd == "uninstall-mcp":
            res = uninstall_mcp_client(
                client=args.client,
                server_name=args.name,
                config_path=args.config_path,
                dry_run=args.dry_run,
            )
            print(json.dumps(res.to_dict(), indent=2, ensure_ascii=False))
            return 0 if res.ok else 1

        cfg = load_config(args.config, sched_dir_override=args.sched_dir)

        if args.cmd == "install-skill":
            res = _install_bundled_skill(cfg, gemini_dir=args.gemini_dir, dry_run=args.dry_run)
            print(json.dumps(res, indent=2, ensure_ascii=False))
            return 0

        store = SchedulerStore(args.sched_dir, config=cfg)

        if args.cmd == "doctor":
            report = _run_doctor(store, backend=args.backend, offline=args.offline)
            if args.json:
                print(json.dumps(report, indent=2, ensure_ascii=False))
            else:
                _print_doctor_human(report)
            return 0 if report.get("ok") else 1

        if args.cmd == "explain":
            info = _explain_job(store, args.job_id)
            if args.json:
                print(json.dumps(info, indent=2, ensure_ascii=False))
            else:
                print(f"Job: {info['job_id']} ({info['kind']}, project={info['project']})")
                print(f"Status: {info['status']} | Backend: {info['backend']} (assigned={info['assigned_backend']})")
                print(f"Daemon: {'healthy' if info['daemon_alive'] else 'stopped'} (pid={info['daemon_pid']})")
                for r in info["reasons"]:
                    print(f"- {r}")
                if info.get("last_error"):
                    print(f"Last error: {info['last_error']}")
            return 0

        if args.cmd == "daemon":
            if args.dcmd in ("start", "ensure"):
                out = _start_daemon_process(
                    store,
                    config_arg=args.config,
                    interval=args.interval,
                    dry_run=getattr(args, "dry_run", False),
                )
                print(json.dumps(out, indent=2, ensure_ascii=False))
                return 0 if out.get("ok") else 1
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
            if args.dcmd == "logs":
                log_p = store.logs_dir / "daemon.log"
                if not log_p.is_file():
                    print("<no daemon.log yet>")
                    return 0
                lines = log_p.read_text(encoding="utf-8", errors="replace").splitlines()[-args.tail :]
                print("\n".join(lines))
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
            alive, _ = _daemon_alive(store)
            if not alive and args.start_daemon:
                rec["daemon_start"] = _start_daemon_process(store, config_arg=args.config)
            elif not alive:
                rec["daemon_warning"] = (
                    "Scheduler daemon is not running; this job will stay queued until you run "
                    "`compute-sched daemon ensure`."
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
            alive, _ = _daemon_alive(store)
            if not alive and args.start_daemon:
                rec["daemon_start"] = _start_daemon_process(store, config_arg=args.config)
            elif not alive:
                rec["daemon_warning"] = (
                    "Scheduler daemon is not running; this job will stay queued until you run "
                    "`compute-sched daemon ensure`."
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
