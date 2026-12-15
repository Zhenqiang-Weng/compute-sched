"""Cross-process file-locked, exFAT-safe job queue and state store for compute-sched."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import re
import tempfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .config import DEFAULT_POLICY, SchedulerConfig, load_config

JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$", re.ASCII)
PROJECT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,47}$", re.ASCII)

VALID_KINDS = frozenset({"colab_cmd", "kaggle_kernel"})
VALID_BACKENDS = frozenset(
    {
        "auto",
        "colab_h100",
        "colab_a100",
        "colab_g4",
        "colab_l4",
        "colab_t4",
        "colab_cpu",
        "kaggle_gpu",
        "kaggle_cpu",
    }
)
VALID_STATUSES = frozenset(
    {
        "queued",
        "dispatching",
        "running",
        "downloading",
        "cancel_unconfirmed",
        "completed",
        "failed",
        "cancelled",
    }
)
TERMINAL_STATUSES = frozenset({"completed", "failed", "cancelled"})


def make_remote_job_id(job_id: str, prefix: str = "usched_", max_len: int = 64) -> str:
    """Build a deterministic Colab remote job ID guaranteed to fit within `max_len` (64 chars)."""
    candidate = f"{prefix}{job_id}"
    if len(candidate) <= max_len:
        return candidate
    digest = hashlib.sha256(job_id.encode("utf-8")).hexdigest()[:8]
    keep = max(1, max_len - len(prefix) - 1 - len(digest))
    head = job_id[:keep].rstrip("._-") or "job"
    return f"{prefix}{head}_{digest}"


def stable_root_tag(root: Path) -> str:
    """Deterministic cross-process 12-hex tag (immune to PYTHONHASHSEED randomization)."""
    return hashlib.sha256(str(root.resolve()).encode("utf-8")).hexdigest()[:12]


def utc_now_iso() -> str:
    return datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def resolve_sched_dir(
    override: str | Path | None = None,
    *,
    config: SchedulerConfig | None = None,
) -> Path:
    """Resolve and initialize persistent scheduler directory."""
    if override is not None:
        root = Path(override).expanduser().resolve()
    elif config is not None:
        root = config.sched_dir
    else:
        root = load_config().sched_dir
    root.mkdir(parents=True, exist_ok=True)
    for sub in ("inbox", "inbox/processed", "outputs", "logs"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    return root


def validate_job_id(job_id: str) -> str:
    if not isinstance(job_id, str) or not JOB_ID_RE.match(job_id):
        raise ValueError(
            f"Invalid job_id {job_id!r}: must match {JOB_ID_RE.pattern} (1-64 ASCII alnum/._-)"
        )
    return job_id


def validate_project(project: str | None) -> str:
    if project is None or not str(project).strip():
        return "default"
    raw = str(project).strip()
    if ".." in raw or "/" in raw or "\\" in raw:
        raise ValueError(f"Invalid project name {project!r}: path separators/traversal not allowed")
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", raw).strip("-.")[:48]
    if not cleaned or not PROJECT_RE.match(cleaned):
        raise ValueError(
            f"Invalid project name {project!r}: must contain ASCII alphanumerics (max 48 chars)"
        )
    return cleaned


def infer_project_from_cwd() -> str:
    try:
        name = Path.cwd().name
        return validate_project(name)
    except Exception:
        return "default"


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Crash-safe exFAT-compatible atomic JSON write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    data = json.dumps(payload, indent=2, sort_keys=False, ensure_ascii=False) + "\n"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _default_state(policy: dict[str, float | int] | None = None) -> dict[str, Any]:
    now = utc_now_iso()
    merged_policy = dict(DEFAULT_POLICY)
    if policy:
        merged_policy.update(policy)
    return {
        "schema_version": 2,
        "created_at": now,
        "updated_at": now,
        "policy": merged_policy,
        "cooldowns": {},
        "daemon": {
            "pid": None,
            "status": "stopped",
            "started_at": None,
            "last_heartbeat": None,
            "tick_count": 0,
            "last_tick_summary": {},
        },
        "owned_colab_sessions": {},
        "jobs": {},
    }


class SchedulerStore:
    """Thread/process-safe JSON state store with local-temp flock."""

    def __init__(
        self,
        sched_dir: str | Path | None = None,
        lock_path: str | Path | None = None,
        *,
        config: SchedulerConfig | None = None,
    ) -> None:
        self.config = config or load_config(sched_dir_override=sched_dir)
        self.root = resolve_sched_dir(sched_dir, config=self.config)
        self.state_path = self.root / "state.json"
        self.inbox_dir = self.root / "inbox"
        self.processed_dir = self.inbox_dir / "processed"
        self.outputs_dir = self.root / "outputs"
        self.logs_dir = self.root / "logs"
        if lock_path is not None:
            self.lock_path = Path(lock_path)
        else:
            tag = stable_root_tag(self.root)
            self.lock_path = Path(tempfile.gettempdir()) / f"compute_sched_{tag}.lock"

    @contextlib.contextmanager
    def locked_state(self, *, write: bool = True) -> Iterator[dict[str, Any]]:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.lock_path, "a+", encoding="utf-8") as lfh:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX if write else fcntl.LOCK_SH)
            try:
                state = self._read_unlocked()
                yield state
                if write:
                    state["updated_at"] = utc_now_iso()
                    _atomic_write_json(self.state_path, state)
            finally:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)

    def _read_unlocked(self) -> dict[str, Any]:
        if not self.state_path.is_file():
            return _default_state(self.config.policy)
        try:
            raw_text = self.state_path.read_text(encoding="utf-8")
            data = json.loads(raw_text)
            if not isinstance(data, dict):
                raise ValueError("state.json root must be a JSON object")
        except Exception as exc:
            # Never silently discard a corrupted queue; preserve a forensic backup and fail loudly.
            ts = int(datetime.now(UTC).timestamp())
            backup = self.state_path.with_name(f"state.json.corrupt.{ts}")
            try:
                if not backup.exists():
                    backup.write_bytes(self.state_path.read_bytes())
            except Exception:
                pass
            raise RuntimeError(
                f"Corrupted scheduler state file {self.state_path}: {exc}. "
                f"Preserved backup at {backup}. Inspect or restore it before restarting compute-sched."
            ) from exc
        base = _default_state(self.config.policy)
        for k, v in base.items():
            data.setdefault(k, v)
        for k, v in base["policy"].items():
            data["policy"].setdefault(k, v)
        for k, v in base["daemon"].items():
            data["daemon"].setdefault(k, v)
        return data

    def read_snapshot(self) -> dict[str, Any]:
        with self.locked_state(write=False) as st:
            return json.loads(json.dumps(st))

    def sync_policy(self, policy_updates: dict[str, float | int]) -> dict[str, Any]:
        """Update live scheduler policy in state.json."""
        with self.locked_state(write=True) as st:
            st["policy"].update(policy_updates)
            return dict(st["policy"])

    def load_protected(self) -> tuple[set[str], set[str]]:
        """Union configured protected sessions/endpoints with `<sched_dir>/protected_sessions.json` and extra files."""
        names = set(self.config.protected_sessions)
        eps = set(self.config.protected_endpoints)
        files_to_check = [self.root / "protected_sessions.json", *self.config.protected_files]
        for extra_path in files_to_check:
            if not extra_path.is_file():
                continue
            try:
                data = json.loads(extra_path.read_text(encoding="utf-8"))
                names.update(str(x) for x in data.get("protected_sessions", []) if str(x).strip())
                eps.update(str(x) for x in data.get("protected_endpoints", []) if str(x).strip())
                for sname, srec in (data.get("colab", {}).get("sessions", {}) or {}).items():
                    if isinstance(srec, dict) and srec.get("hands_off"):
                        names.add(str(sname))
                        if srec.get("endpoint"):
                            eps.add(str(srec["endpoint"]))
            except Exception:
                pass
        return names, eps

    def is_protected_session(self, name: str | None, endpoint: str | None = None) -> bool:
        names, eps = self.load_protected()
        if name and (name in names or not name.startswith(self.config.owned_session_prefix)):
            return True
        if endpoint and endpoint in eps:
            return True
        return False

    def enqueue_colab_job(
        self,
        *,
        job_id: str,
        command: str,
        backend: str = "auto",
        project: str = "default",
        submitted_by: str = "agent",
        priority: int = 50,
        workdir: str | None = None,
        local_bundle_dir: str | None = None,
        local_bundle_tar: str | None = None,
        remote_output_dir: str | None = None,
        local_output_dir: str | None = None,
        resume_command: str | None = None,
        high_mem: bool = True,
        max_minutes: int | None = None,
        retry_on_preempt: bool = True,
        env: dict[str, str] | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        jid = validate_job_id(job_id)
        proj = validate_project(project)
        if backend not in VALID_BACKENDS or backend.startswith("kaggle_"):
            raise ValueError(
                f"Colab job backend must be one of auto|colab_h100|colab_a100|colab_g4|colab_l4|colab_t4|colab_cpu, got {backend!r}"
            )
        if not command or not command.strip():
            raise ValueError("command must be non-empty")
        if self.config.forbid_kaggle_competitions_submit:
            _forbid_kaggle_submit_text(command)
            if resume_command:
                _forbid_kaggle_submit_text(resume_command)

        wdir = workdir or f"{self.config.remote_workdir_root}/{proj}/{jid}"
        rout = remote_output_dir or f"{wdir}/out"
        lout = (
            str(Path(local_output_dir).expanduser().resolve())
            if local_output_dir
            else str(self.outputs_dir / proj / jid)
        )

        now = utc_now_iso()
        rec: dict[str, Any] = {
            "job_id": jid,
            "project": proj,
            "kind": "colab_cmd",
            "backend": backend,
            "submitted_by": submitted_by,
            "priority": int(priority),
            "status": "queued",
            "created_at": now,
            "updated_at": now,
            "started_at": None,
            "finished_at": None,
            "command": command.strip(),
            "resume_command": resume_command.strip() if resume_command else None,
            "workdir": wdir,
            "local_bundle_dir": str(Path(local_bundle_dir).expanduser().resolve()) if local_bundle_dir else None,
            "local_bundle_tar": str(Path(local_bundle_tar).expanduser().resolve()) if local_bundle_tar else None,
            "remote_output_dir": rout,
            "local_output_dir": lout,
            "high_mem": bool(high_mem),
            "max_minutes": int(max_minutes) if max_minutes is not None else None,
            "retry_on_preempt": bool(retry_on_preempt),
            "retry_count": 0,
            "max_retries": 2,
            "env": dict(env or {}),
            "notes": notes,
            "assigned_backend": None,
            "colab_session": None,
            "colab_endpoint": None,
            "colab_job_id": None,
            "exit_code": None,
            "last_error": None,
            "last_log_tail": "",
            "output_files": [],
        }

        with self.locked_state(write=True) as st:
            if jid in st["jobs"] and st["jobs"][jid]["status"] not in TERMINAL_STATUSES:
                raise ValueError(f"Active job {jid!r} already exists (status={st['jobs'][jid]['status']})")
            st["jobs"][jid] = rec
        return rec

    def enqueue_kaggle_job(
        self,
        *,
        job_id: str,
        kernel_dir: str,
        project: str = "default",
        submitted_by: str = "agent",
        priority: int = 50,
        dataset_dir: str | None = None,
        local_output_dir: str | None = None,
        notes: str = "",
    ) -> dict[str, Any]:
        jid = validate_job_id(job_id)
        proj = validate_project(project)
        kdir = Path(kernel_dir).expanduser().resolve()
        meta_path = kdir / "kernel-metadata.json"
        if not meta_path.is_file():
            raise ValueError(f"Missing kernel-metadata.json in {kdir}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        slug = str(meta.get("id", "")).strip()
        if "/" not in slug:
            raise ValueError(f"Invalid kernel id in {meta_path}: {slug!r}")
        code_file = kdir / str(meta.get("code_file", ""))
        if not code_file.is_file():
            raise ValueError(f"Missing code_file {code_file} referenced by {meta_path}")
        if self.config.forbid_kaggle_competitions_submit:
            _forbid_kaggle_submit_text(code_file.read_text(encoding="utf-8", errors="ignore"))

        enable_gpu = bool(meta.get("enable_gpu", False))
        backend = "kaggle_gpu" if enable_gpu else "kaggle_cpu"
        lout = (
            str(Path(local_output_dir).expanduser().resolve())
            if local_output_dir
            else str(self.outputs_dir / proj / jid)
        )

        ds_slug = None
        ds_dir_str = None
        if dataset_dir:
            ddir = Path(dataset_dir).expanduser().resolve()
            dmeta = ddir / "dataset-metadata.json"
            if not dmeta.is_file():
                raise ValueError(f"Missing dataset-metadata.json in {ddir}")
            ds_slug = str(json.loads(dmeta.read_text(encoding="utf-8")).get("id", "")).strip()
            if "/" not in ds_slug:
                raise ValueError(f"Invalid dataset id in {dmeta}: {ds_slug!r}")
            ds_dir_str = str(ddir)

        now = utc_now_iso()
        rec: dict[str, Any] = {
            "job_id": jid,
            "project": proj,
            "kind": "kaggle_kernel",
            "backend": backend,
            "submitted_by": submitted_by,
            "priority": int(priority),
            "status": "queued",
            "created_at": now,
            "updated_at": now,
            "started_at": None,
            "finished_at": None,
            "kernel_dir": str(kdir),
            "kaggle_slug": slug,
            "kaggle_gpu": enable_gpu,
            "dataset_dir": ds_dir_str,
            "dataset_slug": ds_slug,
            "dataset_pushed": False,
            "local_output_dir": lout,
            "notes": notes,
            "assigned_backend": None,
            "kaggle_status": None,
            "exit_code": None,
            "last_error": None,
            "last_log_tail": "",
            "output_files": [],
        }

        with self.locked_state(write=True) as st:
            if jid in st["jobs"] and st["jobs"][jid]["status"] not in TERMINAL_STATUSES:
                raise ValueError(f"Active job {jid!r} already exists (status={st['jobs'][jid]['status']})")
            st["jobs"][jid] = rec
        return rec

    def cancel_job(self, job_id: str, reason: str = "user_cancelled") -> dict[str, Any]:
        with self.locked_state(write=True) as st:
            if job_id not in st["jobs"]:
                raise KeyError(f"Unknown job_id {job_id!r}")
            job = st["jobs"][job_id]
            if job["status"] in TERMINAL_STATUSES:
                return dict(job)
            if job["status"] == "queued":
                job["status"] = "cancelled"
                job["finished_at"] = utc_now_iso()
                job["last_error"] = reason
            elif job.get("kind") == "kaggle_kernel":
                raise RuntimeError(
                    f"Cannot cancel running Kaggle kernel job {job_id!r} ({job.get('kaggle_slug')}): "
                    "Kaggle CLI does not expose remote kernel cancellation. Cancel it from the Kaggle web UI."
                )
            else:
                job["cancel_requested"] = True
                job["cancel_reason"] = reason
            job["updated_at"] = utc_now_iso()
            return dict(job)

    def ingest_inbox_tickets(self) -> list[str]:
        """Ingest zero-conflict JSON tickets dropped into `<sched_dir>/inbox/*.json`."""
        ingested: list[str] = []
        if not self.inbox_dir.is_dir():
            return ingested
        for p in sorted(self.inbox_dir.glob("*.json")):
            if p.name.startswith("._") or p.name.endswith(".template"):
                continue
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
                kind = raw.get("kind") or ("kaggle_kernel" if raw.get("kernel_dir") else "colab_cmd")
                if kind == "kaggle_kernel":
                    self.enqueue_kaggle_job(
                        job_id=raw["job_id"],
                        kernel_dir=raw["kernel_dir"],
                        project=raw.get("project", "default"),
                        submitted_by=raw.get("submitted_by", "inbox"),
                        priority=int(raw.get("priority", 50)),
                        dataset_dir=raw.get("dataset_dir"),
                        local_output_dir=raw.get("local_output_dir"),
                        notes=raw.get("notes", ""),
                    )
                else:
                    self.enqueue_colab_job(
                        job_id=raw["job_id"],
                        command=raw["command"],
                        backend=raw.get("backend") or raw.get("preferred_backend", "auto"),
                        project=raw.get("project", "default"),
                        submitted_by=raw.get("submitted_by", "inbox"),
                        priority=int(raw.get("priority", 50)),
                        workdir=raw.get("workdir"),
                        local_bundle_dir=raw.get("local_bundle_dir"),
                        local_bundle_tar=raw.get("local_bundle_tar"),
                        remote_output_dir=raw.get("remote_output_dir") or raw.get("checkpoint_remote_dir"),
                        local_output_dir=raw.get("local_output_dir"),
                        resume_command=raw.get("resume_command"),
                        high_mem=bool(raw.get("high_mem", True)),
                        max_minutes=(
                            int(raw["max_minutes"])
                            if raw.get("max_minutes") is not None
                            else (int(raw["estimated_minutes"]) if raw.get("estimated_minutes") is not None else None)
                        ),
                        env=raw.get("env"),
                        notes=raw.get("notes", ""),
                    )
                dest = self.processed_dir / f"{p.stem}.{int(datetime.now(UTC).timestamp())}.json"
                os.replace(p, dest)
                ingested.append(str(raw["job_id"]))
            except Exception as exc:
                err_dest = self.processed_dir / f"{p.stem}.ERROR.json"
                try:
                    _atomic_write_json(err_dest, {"source": p.name, "error": str(exc)})
                    p.unlink(missing_ok=True)
                except Exception:
                    pass
        return ingested


def _forbid_kaggle_submit_text(text: str) -> None:
    lowered = text.lower()
    if "competitions submit" in lowered or "competition_submit" in lowered:
        raise PermissionError(
            "Security guardrail: 'kaggle competitions submit' is strictly prohibited in scheduled jobs."
        )
