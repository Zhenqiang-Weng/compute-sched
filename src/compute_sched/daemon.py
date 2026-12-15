"""Unified Colab + Kaggle Auto-Queueing & Auto-Routing Scheduler Daemon."""

from __future__ import annotations

import fcntl
import os
import shlex
import signal
import tarfile
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from .backends import (
    BackendCapacityFull,
    BackendUnavailableError,
    ColabMCPClient,
    KaggleCLIAdapter,
    pack_bundle_dir_clean,
)
from .store import (
    SchedulerStore,
    make_remote_job_id,
    stable_root_tag,
    utc_now_iso,
)


def daemon_lock_path(root: Path) -> Path:
    tag = stable_root_tag(root)
    return Path(tempfile.gettempdir()) / f"compute_sched_daemon_{tag}.lock"


def is_daemon_lock_held(root: Path) -> bool:
    """Return True iff another process currently holds the exclusive daemon flock."""
    lock_p = daemon_lock_path(root)
    if not lock_p.exists():
        return False
    try:
        with open(lock_p, "r+", encoding="utf-8") as fh:
            try:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            return False
    except OSError:
        return False

TIER_SPEC_MAP: dict[str, tuple[str, str | None, bool]] = {
    "colab_h100": ("colab_h100", "H100", False),
    "colab_a100": ("colab_a100", "A100", False),
    "colab_g4": ("colab_g4", "G4", False),
    "colab_l4": ("colab_l4", "L4", False),
    "colab_t4": ("colab_t4", "T4", True),
    "colab_cpu": ("colab_cpu", None, True),
}


def _parse_iso(ts: str | None) -> float | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def _in_cooldown(state: dict[str, Any], key: str, now_ts: float) -> bool:
    until = float(state.get("cooldowns", {}).get(key, 0.0) or 0.0)
    return now_ts < until


def _set_cooldown(state: dict[str, Any], key: str, seconds: float, now_ts: float) -> None:
    state.setdefault("cooldowns", {})[key] = now_ts + max(1.0, float(seconds))


class UnifiedSchedulerDaemon:
    """Single-instance daemon owning Colab MCP + Kaggle CLI job execution."""

    def __init__(
        self,
        store: SchedulerStore,
        *,
        colab: ColabMCPClient | None = None,
        kaggle: KaggleCLIAdapter | None = None,
        dry_run: bool = False,
        enable_colab: bool | None = None,
        enable_kaggle: bool | None = None,
    ) -> None:
        self.store = store
        self.config = store.config
        self.dry_run = dry_run
        self.enable_colab = self.config.enable_colab if enable_colab is None else enable_colab
        self.enable_kaggle = self.config.enable_kaggle if enable_kaggle is None else enable_kaggle
        prot_names, prot_eps = store.load_protected()
        self.colab = colab or ColabMCPClient(
            mcp_bin=self.config.colab_mcp_bin,
            owned_session_prefix=self.config.owned_session_prefix,
            protected_sessions=prot_names,
            protected_endpoints=prot_eps,
        )
        self.kaggle = kaggle or KaggleCLIAdapter(
            kaggle_bin=self.config.kaggle_bin,
            forbid_competitions_submit=self.config.forbid_kaggle_competitions_submit,
            force_private=self.config.force_kaggle_private,
        )
        self._stop_requested = False
        self._owns_daemon_lock = False
        self.log_path = self.store.logs_dir / "daemon.log"

    def _log(self, msg: str) -> None:
        line = f"[{utc_now_iso()}] {msg}\n"
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write(line)
        except Exception:
            pass

    def _acquire_daemon_lock(self) -> Any:
        lock_p = daemon_lock_path(self.store.root)
        fh = open(lock_p, "a+", encoding="utf-8")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            fh.close()
            raise RuntimeError(f"Another unified scheduler daemon is already running (lock: {lock_p})") from exc
        fh.seek(0)
        fh.truncate()
        fh.write(f"{os.getpid()}\n")
        fh.flush()
        return fh

    def run_forever(self, *, poll_interval_s: float | None = None) -> None:
        lock_fh = self._acquire_daemon_lock()
        self._owns_daemon_lock = True
        self._stop_requested = False

        def _handle_sig(_signum: int, _frame: Any) -> None:
            self._stop_requested = True

        old_term = signal.signal(signal.SIGTERM, _handle_sig)
        old_int = signal.signal(signal.SIGINT, _handle_sig)
        try:
            with self.store.locked_state(write=True) as st:
                st["daemon"]["pid"] = os.getpid()
                st["daemon"]["status"] = "running"
                st["daemon"]["started_at"] = utc_now_iso()
                st["daemon"]["last_heartbeat"] = utc_now_iso()
            self._log(f"Daemon started pid={os.getpid()} root={self.store.root} dry_run={self.dry_run}")
            while not self._stop_requested:
                self.run_once()
                interval = (
                    float(poll_interval_s)
                    if poll_interval_s is not None
                    else float(self.store.read_snapshot()["policy"].get("poll_interval_s", 20.0))
                )
                deadline = time.time() + max(1.0, interval)
                while not self._stop_requested and time.time() < deadline:
                    time.sleep(min(0.5, max(0.05, deadline - time.time())))
            self._log("Daemon stopping cleanly on signal.")
        finally:
            self._owns_daemon_lock = False
            try:
                with self.store.locked_state(write=True) as st:
                    st["daemon"]["status"] = "stopped"
                    st["daemon"]["pid"] = None
                    st["daemon"]["last_heartbeat"] = utc_now_iso()
            except Exception:
                pass
            self.colab.close()
            signal.signal(signal.SIGTERM, old_term)
            signal.signal(signal.SIGINT, old_int)
            try:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
                lock_fh.close()
            except Exception:
                pass

    def plan_once(self) -> dict[str, Any]:
        """Compute a strictly read-only scheduling plan without mutating state, inbox, or remote backends."""
        now_ts = time.time()
        snap = self.store.read_snapshot()
        policy = snap["policy"]
        jobs = list(snap["jobs"].values())
        inbox_files = (
            sorted(
                p.name
                for p in self.store.inbox_dir.glob("*.json")
                if not p.name.startswith("._") and not p.name.endswith(".template")
            )
            if self.store.inbox_dir.is_dir()
            else []
        )
        queued = [j for j in jobs if j["status"] == "queued"]
        queued.sort(key=lambda j: (-int(j.get("priority", 50)), str(j.get("created_at", ""))))

        running_k_gpu = sum(1 for j in jobs if j["kind"] == "kaggle_kernel" and j["status"] == "running" and j.get("kaggle_gpu"))
        running_k_cpu = sum(1 for j in jobs if j["kind"] == "kaggle_kernel" and j["status"] == "running" and not j.get("kaggle_gpu"))
        busy_c_gpu = sum(1 for s in snap["owned_colab_sessions"].values() if s.get("hardware") != "CPU" and s.get("current_job_id"))
        busy_c_cpu = sum(1 for s in snap["owned_colab_sessions"].values() if s.get("hardware") == "CPU" and s.get("current_job_id"))
        max_k_gpu = int(policy.get("max_kaggle_gpus", 2))
        max_k_cpu = int(policy.get("max_kaggle_cpus", 4))
        max_c_gpu = int(policy.get("max_colab_gpus", 1))
        max_c_cpu = int(policy.get("max_colab_cpus", 1))

        would_dispatch: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        for job in queued:
            jid = job["job_id"]
            if job["kind"] == "kaggle_kernel":
                if not self.enable_kaggle:
                    skipped.append({"job_id": jid, "reason": "kaggle_disabled"})
                    continue
                is_gpu = bool(job.get("kaggle_gpu"))
                cd_key = "kaggle_gpu" if is_gpu else "kaggle_cpu"
                if _in_cooldown(snap, cd_key, now_ts):
                    skipped.append({"job_id": jid, "reason": f"{cd_key}_in_cooldown"})
                elif is_gpu and running_k_gpu >= max_k_gpu:
                    skipped.append({"job_id": jid, "reason": "max_kaggle_gpus_reached"})
                elif not is_gpu and running_k_cpu >= max_k_cpu:
                    skipped.append({"job_id": jid, "reason": "max_kaggle_cpus_reached"})
                else:
                    would_dispatch.append({"job_id": jid, "kind": "kaggle_kernel", "backend": job["backend"]})
                    if is_gpu:
                        running_k_gpu += 1
                    else:
                        running_k_cpu += 1
            elif job["kind"] == "colab_cmd":
                if not self.enable_colab:
                    skipped.append({"job_id": jid, "reason": "colab_disabled"})
                    continue
                want_cpu = job["backend"] == "colab_cpu"
                if want_cpu and busy_c_cpu >= max_c_cpu:
                    skipped.append({"job_id": jid, "reason": "max_colab_cpus_reached"})
                    continue
                if not want_cpu and busy_c_gpu >= max_c_gpu:
                    skipped.append({"job_id": jid, "reason": "max_colab_gpus_reached"})
                    continue
                tiers = self._select_colab_tier_sequence(job["backend"], snap, now_ts)
                if not tiers:
                    skipped.append({"job_id": jid, "reason": "all_matching_tiers_in_cooldown"})
                    continue
                would_dispatch.append(
                    {"job_id": jid, "kind": "colab_cmd", "candidate_tiers": [t[0] for t in tiers]}
                )
                if want_cpu:
                    busy_c_cpu += 1
                else:
                    busy_c_gpu += 1

        idle_limit_s = float(policy.get("colab_idle_stop_minutes", 5.0)) * 60.0
        would_stop_idle = [
            sname
            for sname, srec in snap["owned_colab_sessions"].items()
            if sname.startswith(self.config.owned_session_prefix)
            and not srec.get("current_job_id")
            and (now_ts - (_parse_iso(srec.get("idle_since")) or _parse_iso(srec.get("created_at")) or now_ts)) >= idle_limit_s
        ]

        return {
            "ts": utc_now_iso(),
            "dry_run": True,
            "mutated": False,
            "pending_inbox_tickets": inbox_files,
            "running_kaggle": sum(1 for j in jobs if j["kind"] == "kaggle_kernel" and j["status"] == "running"),
            "running_colab": sum(1 for j in jobs if j["kind"] == "colab_cmd" and j["status"] == "running"),
            "would_dispatch": would_dispatch,
            "skipped_queued": skipped,
            "would_stop_idle_sessions": would_stop_idle,
        }

    def run_once(self) -> dict[str, Any]:
        """Execute a single deterministic scheduling tick (or non-mutating plan when dry_run=True)."""
        if self.dry_run:
            return self.plan_once()

        lock_fh: Any = None
        if not self._owns_daemon_lock:
            lock_fh = self._acquire_daemon_lock()
        try:
            # Refresh dynamically configured protected sessions/endpoints before any lifecycle decision
            prot_names, prot_eps = self.store.load_protected()
            if hasattr(self.colab, "protected_sessions"):
                self.colab.protected_sessions = set(prot_names)
            if hasattr(self.colab, "protected_endpoints"):
                self.colab.protected_endpoints = set(prot_eps)

            now_ts = time.time()
            summary: dict[str, Any] = {
                "ts": utc_now_iso(),
                "ingested": [],
                "polled_kaggle": 0,
                "polled_colab": 0,
                "dispatched": [],
                "requeued": [],
                "stopped_idle_sessions": [],
                "errors": [],
            }

            ingested = self.store.ingest_inbox_tickets()
            summary["ingested"] = ingested
            if ingested:
                self._log(f"Ingested inbox tickets: {ingested}")

            if self.enable_kaggle:
                self._poll_kaggle_jobs(summary, now_ts)

            if self.enable_colab:
                self._poll_colab_sessions_and_jobs(summary, now_ts)

            self._dispatch_queued_jobs(summary, now_ts)

            if self.enable_colab:
                self._gc_idle_colab_sessions(summary, now_ts)

            with self.store.locked_state(write=True) as st:
                st["daemon"]["last_heartbeat"] = utc_now_iso()
                st["daemon"]["tick_count"] = int(st["daemon"].get("tick_count", 0)) + 1
                st["daemon"]["last_tick_summary"] = summary
            return summary
        finally:
            if lock_fh is not None:
                try:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
                    lock_fh.close()
                except Exception:
                    pass

    def _poll_kaggle_jobs(self, summary: dict[str, Any], now_ts: float) -> None:
        snap = self.store.read_snapshot()
        running_k = [
            j for j in snap["jobs"].values() if j["kind"] == "kaggle_kernel" and j["status"] == "running"
        ]
        for job in running_k:
            jid = job["job_id"]
            slug = job["kaggle_slug"]
            summary["polled_kaggle"] += 1
            if self.dry_run:
                continue
            try:
                kst = self.kaggle.kernel_status(slug)
            except Exception as exc:
                summary["errors"].append(f"kaggle_status({jid}): {exc}")
                continue

            if kst in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"):
                out_dir = Path(job["local_output_dir"])
                files: list[str] = []
                dl_err: str | None = None
                try:
                    files = self.kaggle.download_output(slug, out_dir)
                except Exception as exc:
                    dl_err = str(exc)
                    summary["errors"].append(f"kaggle_download({jid}): {exc}")

                log_tail = _read_local_log_tail(out_dir)
                final_status = (
                    "completed"
                    if kst == "COMPLETE"
                    else ("cancelled" if kst == "CANCEL_ACKNOWLEDGED" else "failed")
                )
                with self.store.locked_state(write=True) as st:
                    jrec = st["jobs"][jid]
                    jrec["kaggle_status"] = kst
                    jrec["status"] = final_status
                    jrec["finished_at"] = utc_now_iso()
                    jrec["updated_at"] = utc_now_iso()
                    jrec["exit_code"] = 0 if kst == "COMPLETE" else 1
                    jrec["output_files"] = files[:200]
                    jrec["last_log_tail"] = log_tail
                    if dl_err:
                        jrec["last_error"] = f"download_err: {dl_err}"
                    elif kst != "COMPLETE":
                        jrec["last_error"] = f"Kaggle kernel ended with status {kst}"
                self._log(f"Kaggle job {jid} ({slug}) -> {final_status} ({len(files)} files)")
            else:
                with self.store.locked_state(write=True) as st:
                    jrec = st["jobs"][jid]
                    jrec["kaggle_status"] = kst
                    jrec["updated_at"] = utc_now_iso()

    def _poll_colab_sessions_and_jobs(self, summary: dict[str, Any], now_ts: float) -> None:
        snap = self.store.read_snapshot()
        policy = snap["policy"]
        rotate_margin_s = float(policy.get("colab_token_rotate_margin_minutes", 5.0)) * 60.0
        keepalive_s = float(policy.get("colab_keepalive_minutes", 15.0)) * 60.0

        running_c = [
            j for j in snap["jobs"].values() if j["kind"] == "colab_cmd" and j["status"] == "running"
        ]
        for job in running_c:
            jid = job["job_id"]
            sname = job.get("colab_session")
            c_jid = job.get("colab_job_id")
            if not sname or not c_jid:
                continue
            summary["polled_colab"] += 1
            if self.dry_run:
                continue

            if job.get("cancel_requested"):
                cancel_err: str | None = None
                try:
                    self.colab.job_cancel(sname, c_jid)
                except Exception as exc:
                    err_low = str(exc).lower()
                    if "not_found" not in err_low and "no longer active" not in err_low:
                        cancel_err = str(exc)
                if cancel_err is not None:
                    with self.store.locked_state(write=True) as st:
                        jrec = st["jobs"][jid]
                        jrec["status"] = "cancel_unconfirmed"
                        jrec["updated_at"] = utc_now_iso()
                        jrec["last_error"] = f"Remote cancel unconfirmed: {cancel_err}"
                    summary["errors"].append(f"colab_job_cancel({jid}): {cancel_err}")
                    self._log(f"Cancel UNCONFIRMED for Colab job {jid} on {sname}: {cancel_err}")
                else:
                    with self.store.locked_state(write=True) as st:
                        jrec = st["jobs"][jid]
                        jrec["status"] = "cancelled"
                        jrec["finished_at"] = utc_now_iso()
                        jrec["updated_at"] = utc_now_iso()
                        jrec["last_error"] = jrec.get("cancel_reason", "cancelled")
                        if sname in st["owned_colab_sessions"]:
                            st["owned_colab_sessions"][sname]["current_job_id"] = None
                            st["owned_colab_sessions"][sname]["idle_since"] = utc_now_iso()
                    self._log(f"Cancelled Colab job {jid} on {sname}")
                continue

            srec = snap["owned_colab_sessions"].get(sname, {})
            exp_ts = _parse_iso(srec.get("token_expires_at"))
            last_probe_ts = _parse_iso(srec.get("last_probe_at")) or 0.0
            need_probe = (
                (exp_ts is not None and (exp_ts - now_ts) <= rotate_margin_s)
                or (now_ts - last_probe_ts) >= keepalive_s
                or exp_ts is None
            )
            session_dead = False
            if need_probe:
                try:
                    st_res = self.colab.session_status(sname)
                    with self.store.locked_state(write=True) as st:
                        sr = st["owned_colab_sessions"].setdefault(sname, {})
                        sr["token_expires_at"] = st_res.get("token_expires_at")
                        sr["last_probe_at"] = utc_now_iso()
                        sr["gpu_telemetry"] = (st_res.get("vm_probe") or {}).get("gpu")
                    try:
                        self.colab.exec_code(sname, "print('usched_keepalive_ok')", timeout=20.0)
                    except Exception:
                        pass
                except Exception as exc:
                    err_s = str(exc)
                    if "no longer active" in err_s.lower() or "404" in err_s or "keyerror" in err_s.lower():
                        session_dead = True
                    else:
                        summary["errors"].append(f"colab_session_status({sname}): {exc}")

            if session_dead:
                self._handle_dead_colab_session(sname, jid, summary)
                continue

            try:
                jst = self.colab.job_status(sname, c_jid)
            except Exception as exc:
                err_s = str(exc)
                if "no longer active" in err_s.lower() or "404" in err_s:
                    self._handle_dead_colab_session(sname, jid, summary)
                else:
                    summary["errors"].append(f"colab_job_status({jid}): {exc}")
                continue

            log_tail = ""
            try:
                lres = self.colab.job_logs(sname, c_jid, tail_lines=60)
                log_tail = str(lres.get("logs") or lres.get("text") or lres.get("output") or "")
            except Exception:
                pass

            jinfo = jst.get("job") if isinstance(jst.get("job"), dict) else jst
            j_state = str(jinfo.get("status", "")).lower()
            exit_code = jinfo.get("exit_code")
            if "job" in jst and jst["job"] is None:
                j_state = "exited_unexpectedly"
            if (
                j_state in ("completed", "succeeded", "finished", "failed", "exited", "exited_unexpectedly", "cancelled")
                or exit_code is not None
            ):
                files, dl_err = self._download_colab_outputs(sname, job)
                final_status = (
                    "completed"
                    if (exit_code == 0 or (exit_code is None and j_state in ("completed", "succeeded", "finished")))
                    else "failed"
                )
                with self.store.locked_state(write=True) as st:
                    jrec = st["jobs"][jid]
                    jrec["status"] = final_status
                    jrec["exit_code"] = exit_code
                    jrec["finished_at"] = utc_now_iso()
                    jrec["updated_at"] = utc_now_iso()
                    jrec["last_log_tail"] = log_tail[-8000:]
                    jrec["output_files"] = files[:200]
                    if dl_err:
                        jrec["last_error"] = f"download_err: {dl_err}"
                    elif final_status != "completed":
                        jrec["last_error"] = f"Remote job exited with status={j_state}, rc={exit_code}"
                    if sname in st["owned_colab_sessions"]:
                        st["owned_colab_sessions"][sname]["current_job_id"] = None
                        st["owned_colab_sessions"][sname]["idle_since"] = utc_now_iso()
                self._log(f"Colab job {jid} on {sname} -> {final_status} rc={exit_code} ({len(files)} files)")
            else:
                with self.store.locked_state(write=True) as st:
                    jrec = st["jobs"][jid]
                    if log_tail:
                        jrec["last_log_tail"] = log_tail[-8000:]
                    jrec["updated_at"] = utc_now_iso()

    def _handle_dead_colab_session(self, sname: str, jid: str, summary: dict[str, Any]) -> None:
        self._log(f"Colab session {sname} vanished while running job {jid}")
        with self.store.locked_state(write=True) as st:
            st["owned_colab_sessions"].pop(sname, None)
            jrec = st["jobs"].get(jid)
            if jrec and jrec["status"] == "running":
                retries = int(jrec.get("retry_count", 0))
                max_r = int(jrec.get("max_retries", 2))
                if jrec.get("retry_on_preempt", True) and retries < max_r:
                    jrec["status"] = "queued"
                    jrec["retry_count"] = retries + 1
                    jrec["colab_session"] = None
                    jrec["colab_endpoint"] = None
                    jrec["colab_job_id"] = None
                    jrec["last_error"] = f"Colab session {sname} reclaimed; requeued (attempt {retries + 1}/{max_r})"
                    jrec["updated_at"] = utc_now_iso()
                    summary["requeued"].append(jid)
                else:
                    jrec["status"] = "failed"
                    jrec["finished_at"] = utc_now_iso()
                    jrec["updated_at"] = utc_now_iso()
                    jrec["last_error"] = f"Colab session {sname} reclaimed after {retries} retries"

    def _download_colab_outputs(self, sname: str, job: dict[str, Any]) -> tuple[list[str], str | None]:
        out_dir = Path(job["local_output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        remote_out = job["remote_output_dir"]
        remote_tar = f"/content/.usched_out_{job['job_id']}.tar.gz"
        local_tar = Path(tempfile.mkdtemp(prefix="csched_dl_")) / f"{job['job_id']}.tar.gz"
        try:
            pack_cmd = (
                f"%%bash\n"
                f"set -e\n"
                f"mkdir -p {shlex.quote(remote_out)}\n"
                f"tar -czf {shlex.quote(remote_tar)} -C {shlex.quote(remote_out)} .\n"
                f"ls -lh {shlex.quote(remote_tar)}\n"
            )
            self.colab.exec_code(sname, pack_cmd, timeout=90.0)
            self.colab.download(sname, remote_tar, str(local_tar))
            with tarfile.open(local_tar, "r:gz") as tf:
                for member in tf.getmembers():
                    if member.name.startswith("/") or ".." in Path(member.name).parts:
                        continue
                    if member.issym() or member.islnk():
                        continue
                    tf.extract(member, out_dir, filter="data")
            files = sorted(
                str(p.relative_to(out_dir))
                for p in out_dir.rglob("*")
                if p.is_file() and not p.name.startswith("._")
            )
            return files, None
        except Exception as exc:
            return [], str(exc)
        finally:
            try:
                if local_tar.parent.exists():
                    local_tar.unlink(missing_ok=True)
                    local_tar.parent.rmdir()
            except Exception:
                pass

    def _dispatch_queued_jobs(self, summary: dict[str, Any], now_ts: float) -> None:
        snap = self.store.read_snapshot()
        policy = snap["policy"]
        jobs = list(snap["jobs"].values())

        queued = [j for j in jobs if j["status"] == "queued"]
        queued.sort(key=lambda j: (-int(j.get("priority", 50)), str(j.get("created_at", ""))))
        if not queued:
            return

        running_k_gpu = sum(1 for j in jobs if j["kind"] == "kaggle_kernel" and j["status"] == "running" and j.get("kaggle_gpu"))
        running_k_cpu = sum(1 for j in jobs if j["kind"] == "kaggle_kernel" and j["status"] == "running" and not j.get("kaggle_gpu"))
        max_k_gpu = int(policy.get("max_kaggle_gpus", 2))
        max_k_cpu = int(policy.get("max_kaggle_cpus", 4))

        max_c_gpu = int(policy.get("max_colab_gpus", 1))
        max_c_cpu = int(policy.get("max_colab_cpus", 1))

        for job in queued:
            if job["kind"] == "kaggle_kernel":
                if not self.enable_kaggle:
                    continue
                is_gpu = bool(job.get("kaggle_gpu"))
                if is_gpu:
                    if running_k_gpu >= max_k_gpu or _in_cooldown(snap, "kaggle_gpu", now_ts):
                        continue
                else:
                    if running_k_cpu >= max_k_cpu or _in_cooldown(snap, "kaggle_cpu", now_ts):
                        continue
                if self._dispatch_kaggle_job(job, summary, now_ts):
                    if is_gpu:
                        running_k_gpu += 1
                    else:
                        running_k_cpu += 1
            elif job["kind"] == "colab_cmd":
                if not self.enable_colab:
                    continue
                want_cpu = job["backend"] == "colab_cpu"
                cur_snap = self.store.read_snapshot()
                busy_gpu = sum(
                    1
                    for s in cur_snap["owned_colab_sessions"].values()
                    if s.get("hardware") != "CPU" and s.get("current_job_id")
                )
                busy_cpu = sum(
                    1
                    for s in cur_snap["owned_colab_sessions"].values()
                    if s.get("hardware") == "CPU" and s.get("current_job_id")
                )
                if want_cpu and busy_cpu >= max_c_cpu:
                    continue
                if not want_cpu and busy_gpu >= max_c_gpu:
                    continue
                self._dispatch_colab_job(job, summary, now_ts)

    def _dispatch_kaggle_job(self, job: dict[str, Any], summary: dict[str, Any], now_ts: float) -> bool:
        jid = job["job_id"]
        if self.dry_run:
            with self.store.locked_state(write=True) as st:
                jrec = st["jobs"][jid]
                jrec["status"] = "running"
                jrec["assigned_backend"] = jrec["backend"]
                jrec["started_at"] = utc_now_iso()
                jrec["updated_at"] = utc_now_iso()
                jrec["kaggle_status"] = "RUNNING"
            summary["dispatched"].append(jid)
            return True

        try:
            if job.get("dataset_dir") and not job.get("dataset_pushed"):
                self._log(f"Pushing private Kaggle dataset {job['dataset_slug']} for {jid}")
                self.kaggle.push_private_dataset(Path(job["dataset_dir"]), job["dataset_slug"])
                with self.store.locked_state(write=True) as st:
                    st["jobs"][jid]["dataset_pushed"] = True

            push_out = self.kaggle.push_private_kernel(Path(job["kernel_dir"]))
            with self.store.locked_state(write=True) as st:
                jrec = st["jobs"][jid]
                jrec["status"] = "running"
                jrec["assigned_backend"] = jrec["backend"]
                jrec["started_at"] = utc_now_iso()
                jrec["updated_at"] = utc_now_iso()
                jrec["kaggle_status"] = "QUEUED"
                jrec["last_error"] = None
                jrec["last_log_tail"] = push_out[-2000:]
            summary["dispatched"].append(jid)
            self._log(f"Dispatched Kaggle job {jid} ({job['kaggle_slug']})")
            return True
        except BackendCapacityFull as exc:
            is_gpu = bool(job.get("kaggle_gpu"))
            cd_key = "kaggle_gpu" if is_gpu else "kaggle_cpu"
            with self.store.locked_state(write=True) as st:
                default_cd = float(st["policy"].get("kaggle_gpu_full_cooldown_s", 120.0)) if is_gpu else 60.0
                cd = 60.0 if ("429" in str(exc) or "rate limit" in str(exc).lower()) else default_cd
                _set_cooldown(st, cd_key, cd, now_ts)
                st["jobs"][jid]["last_error"] = f"Waiting for Kaggle slot/rate-limit (cooldown {int(cd)}s): {exc}"
                st["jobs"][jid]["updated_at"] = utc_now_iso()
            self._log(f"Kaggle {cd_key} backoff for {jid} ({int(cd)}s): {exc}")
            return False
        except Exception as exc:
            with self.store.locked_state(write=True) as st:
                jrec = st["jobs"][jid]
                jrec["status"] = "failed"
                jrec["finished_at"] = utc_now_iso()
                jrec["updated_at"] = utc_now_iso()
                jrec["last_error"] = str(exc)
            summary["errors"].append(f"kaggle_dispatch({jid}): {exc}")
            self._log(f"Kaggle dispatch FAILED for {jid}: {exc}")
            return False

    def _select_colab_tier_sequence(
        self, backend: str, state: dict[str, Any], now_ts: float
    ) -> list[tuple[str, str | None, bool]]:
        """Return ordered `(tier_label, gpu_arg, high_mem)` attempts respecting config and cooldowns."""
        if backend in TIER_SPEC_MAP:
            seq = [TIER_SPEC_MAP[backend]]
        else:
            seq = [TIER_SPEC_MAP[t] for t in self.config.colab_auto_tiers if t in TIER_SPEC_MAP]
        return [item for item in seq if not _in_cooldown(state, item[0], now_ts)]

    def _dispatch_colab_job(self, job: dict[str, Any], summary: dict[str, Any], now_ts: float) -> bool:
        jid = job["job_id"]
        snap = self.store.read_snapshot()
        policy = snap["policy"]
        tiers = self._select_colab_tier_sequence(job["backend"], snap, now_ts)
        if not tiers:
            return False

        prefix = self.config.owned_session_prefix
        chosen_session: str | None = None
        chosen_tier: str | None = None
        for tier_label, gpu_arg, _hm in tiers:
            want_hw = gpu_arg if gpu_arg else "CPU"
            for sname, srec in snap["owned_colab_sessions"].items():
                if not srec.get("current_job_id") and srec.get("hardware") == want_hw:
                    chosen_session = sname
                    chosen_tier = tier_label
                    break
            if chosen_session:
                break

        if self.dry_run:
            sname = chosen_session or f"{prefix}{tiers[0][0]}-dry"
            with self.store.locked_state(write=True) as st:
                st["owned_colab_sessions"][sname] = {
                    "name": sname,
                    "endpoint": "dry-run-endpoint",
                    "hardware": tiers[0][1] or "CPU",
                    "current_job_id": jid,
                    "created_at": utc_now_iso(),
                    "last_probe_at": utc_now_iso(),
                    "idle_since": None,
                }
                jrec = st["jobs"][jid]
                jrec["status"] = "running"
                jrec["assigned_backend"] = tiers[0][0]
                jrec["colab_session"] = sname
                jrec["colab_job_id"] = f"dry_{jid}"
                jrec["started_at"] = utc_now_iso()
                jrec["updated_at"] = utc_now_iso()
            summary["dispatched"].append(jid)
            return True

        if chosen_session is None:
            create_timeout = float(policy.get("colab_create_timeout_s", 40.0))
            for tier_label, gpu_arg, hm_default in tiers:
                hm = bool(job.get("high_mem", hm_default)) if gpu_arg in (None, "T4") else False
                sname = f"{prefix}{tier_label.replace('colab_', '')}-{int(time.time()) % 100000}"
                try:
                    self._log(f"Attempting Colab create {sname} (gpu={gpu_arg}, high_mem={hm}) for {jid}")
                    cres = self.colab.create_session(name=sname, gpu=gpu_arg, high_mem=hm, timeout=create_timeout)
                    # Persist the allocated runtime IMMEDIATELY before any follow-up status probe
                    # so a probe timeout can never leave an untracked billable VM behind.
                    with self.store.locked_state(write=True) as st:
                        st["owned_colab_sessions"][sname] = {
                            "name": sname,
                            "endpoint": cres.get("endpoint"),
                            "hardware": cres.get("hardware") or (gpu_arg or "CPU"),
                            "machine_shape": cres.get("machine_shape"),
                            "state": "provisioning",
                            "created_at": utc_now_iso(),
                            "token_expires_at": None,
                            "last_probe_at": None,
                            "current_job_id": None,
                            "idle_since": utc_now_iso(),
                        }
                    try:
                        st_res = self.colab.session_status(sname)
                        with self.store.locked_state(write=True) as st:
                            sr = st["owned_colab_sessions"][sname]
                            sr["state"] = "ready"
                            sr["token_expires_at"] = st_res.get("token_expires_at")
                            sr["last_probe_at"] = utc_now_iso()
                    except Exception as probe_exc:
                        # Runtime IS tracked; record warning and proceed or retry on next tick without allocating another VM.
                        summary["errors"].append(f"colab_session_status({sname}): {probe_exc}")
                        self._log(f"Status probe failed on newly allocated {sname} (tracked safely): {probe_exc}")
                        with self.store.locked_state(write=True) as st:
                            st["jobs"][jid]["last_error"] = (
                                f"Allocated {sname} but status probe failed ({probe_exc}); will retry on tracked session."
                            )
                            st["jobs"][jid]["updated_at"] = utc_now_iso()
                        return False
                    chosen_session = sname
                    chosen_tier = tier_label
                    break
                except BackendCapacityFull as exc:
                    cd_key = f"{tier_label}_cooldown_s"
                    cd_sec = float(policy.get(cd_key, 120.0))
                    with self.store.locked_state(write=True) as st:
                        _set_cooldown(st, tier_label, cd_sec, now_ts)
                        st["jobs"][jid]["last_error"] = f"{tier_label} busy ({exc}); trying fallback"
                        st["jobs"][jid]["updated_at"] = utc_now_iso()
                    self._log(f"Tier {tier_label} full/timed out for {jid}: {exc}")
                    self._adopt_or_cleanup_orphan(sname)
                except BackendUnavailableError as exc:
                    with self.store.locked_state(write=True) as st:
                        st["jobs"][jid]["last_error"] = f"Backend unavailable: {exc}"
                        st["jobs"][jid]["updated_at"] = utc_now_iso()
                    summary["errors"].append(f"colab_unavailable({jid}): {exc}")
                    self._log(f"Colab backend unavailable for {jid}; stopping tier attempts: {exc}")
                    return False
                except Exception as exc:
                    with self.store.locked_state(write=True) as st:
                        st["jobs"][jid]["last_error"] = f"colab_create({tier_label}) error: {exc}"
                        st["jobs"][jid]["updated_at"] = utc_now_iso()
                    summary["errors"].append(f"colab_create({tier_label}): {exc}")
                    self._log(f"Tier {tier_label} error (stopping fallback): {exc}")
                    return False

        if chosen_session is None or chosen_tier is None:
            return False

        tmp_tar: Path | None = None
        try:
            wdir = job["workdir"]
            rout = job["remote_output_dir"]
            prep_lines = [
                "%%bash",
                "set -e",
                f"mkdir -p {shlex.quote(wdir)} {shlex.quote(rout)}",
            ]
            upload_tar: Path | None = None
            if job.get("local_bundle_tar"):
                upload_tar = Path(job["local_bundle_tar"])
            elif job.get("local_bundle_dir"):
                tmp_tar = Path(tempfile.mkdtemp(prefix="csched_up_")) / f"{jid}.tar.gz"
                upload_tar = pack_bundle_dir_clean(Path(job["local_bundle_dir"]), tmp_tar)

            if upload_tar is not None:
                remote_tar = f"/content/.usched_in_{jid}.tar.gz"
                self.colab.upload(chosen_session, str(upload_tar), remote_tar)
                prep_lines.append(f"tar -xzf {shlex.quote(remote_tar)} -C {shlex.quote(wdir)}")
                prep_lines.append(f"rm -f {shlex.quote(remote_tar)}")

            self.colab.exec_code(chosen_session, "\n".join(prep_lines) + "\n", timeout=120.0)

            cmd_to_run = (
                job["resume_command"]
                if (int(job.get("retry_count", 0)) > 0 and job.get("resume_command"))
                else job["command"]
            )
            jname = make_remote_job_id(jid)
            jres = self.colab.job_start(
                chosen_session,
                job_name=jname,
                command=cmd_to_run,
                workdir=wdir,
                env=job.get("env") or None,
            )
            c_jid = str(jres.get("job_id") or jname)
            with self.store.locked_state(write=True) as st:
                srec = st["owned_colab_sessions"][chosen_session]
                srec["current_job_id"] = jid
                srec["idle_since"] = None
                jrec = st["jobs"][jid]
                jrec["status"] = "running"
                jrec["assigned_backend"] = chosen_tier
                jrec["colab_session"] = chosen_session
                jrec["colab_endpoint"] = srec.get("endpoint")
                jrec["colab_job_id"] = c_jid
                jrec["started_at"] = utc_now_iso()
                jrec["updated_at"] = utc_now_iso()
                jrec["last_error"] = None
            summary["dispatched"].append(jid)
            self._log(f"Dispatched Colab job {jid} -> {chosen_session} ({chosen_tier}) job_id={c_jid}")
            return True
        except Exception as exc:
            with self.store.locked_state(write=True) as st:
                jrec = st["jobs"][jid]
                jrec["status"] = "failed"
                jrec["finished_at"] = utc_now_iso()
                jrec["updated_at"] = utc_now_iso()
                jrec["last_error"] = f"Colab launch error on {chosen_session}: {exc}"
                if chosen_session in st["owned_colab_sessions"]:
                    st["owned_colab_sessions"][chosen_session]["current_job_id"] = None
                    st["owned_colab_sessions"][chosen_session]["idle_since"] = utc_now_iso()
            summary["errors"].append(f"colab_launch({jid}): {exc}")
            self._log(f"Colab launch FAILED for {jid} on {chosen_session}: {exc}")
            return False
        finally:
            if tmp_tar is not None:
                try:
                    tmp_tar.unlink(missing_ok=True)
                    tmp_tar.parent.rmdir()
                except Exception:
                    pass

    def _adopt_or_cleanup_orphan(self, expected_name: str) -> None:
        """If a timed-out `colab_session_create` silently succeeded, stop that orphan immediately."""
        if not expected_name.startswith(self.config.owned_session_prefix):
            return
        try:
            ls = self.colab.list_sessions()
            for s in ls.get("sessions", []) or []:
                if s.get("name") == expected_name:
                    self._log(f"Cleaning up timed-out orphan owned session {expected_name}")
                    self.colab.stop_session(expected_name)
        except Exception:
            pass

    def _gc_idle_colab_sessions(self, summary: dict[str, Any], now_ts: float) -> None:
        snap = self.store.read_snapshot()
        idle_limit_s = float(snap["policy"].get("colab_idle_stop_minutes", 5.0)) * 60.0
        prefix = self.config.owned_session_prefix
        for sname, srec in list(snap["owned_colab_sessions"].items()):
            if not sname.startswith(prefix):
                continue
            if srec.get("current_job_id"):
                continue
            idle_ts = _parse_iso(srec.get("idle_since")) or _parse_iso(srec.get("created_at")) or now_ts
            if (now_ts - idle_ts) < idle_limit_s:
                continue
            if not self.dry_run:
                try:
                    self.colab.stop_session(sname)
                except Exception as exc:
                    if "no longer active" not in str(exc).lower():
                        summary["errors"].append(f"idle_stop({sname}): {exc}")
                        continue
            with self.store.locked_state(write=True) as st:
                st["owned_colab_sessions"].pop(sname, None)
            summary["stopped_idle_sessions"].append(sname)
            self._log(f"Stopped idle owned Colab session {sname} (zero CCU leak)")


def _read_local_log_tail(out_dir: Path, max_chars: int = 6000) -> str:
    if not out_dir.is_dir():
        return ""
    logs = sorted(out_dir.rglob("*.log")) + sorted(out_dir.rglob("log.txt"))
    for p in logs:
        if p.name.startswith("._"):
            continue
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
            if text.strip():
                return text[-max_chars:]
        except Exception:
            continue
    return ""
