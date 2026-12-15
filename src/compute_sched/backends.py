"""Guarded Colab (stdio MCP) and Kaggle (CLI) backend adapters for compute-sched."""

from __future__ import annotations

import collections
import json
import os
import queue
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from . import __version__
from .config import (
    DEFAULT_OWNED_SESSION_PREFIX,
    discover_colab_mcp_bin,
    discover_kaggle_bin,
)

EXCLUDED_BUNDLE_NAMES = frozenset(
    {
        ".git",
        ".venv",
        "__pycache__",
        ".pytest_cache",
        ".mypy_cache",
        ".ruff_cache",
        ".DS_Store",
        ".env",
    }
)


class BackendError(RuntimeError):
    """Generic remote backend execution error."""


class BackendCapacityFull(BackendError):
    """Temporary capacity / concurrency limit (HTTP 412, timeout, or Kaggle 2-GPU cap)."""


class BackendSecurityError(PermissionError):
    """Raised when an operation violates protected-instance or submission guardrails."""


class BackendUnavailableError(BackendError):
    """Raised when a backend binary or authentication is missing/misconfigured (not capacity)."""


REQUIRED_COLAB_TOOLS = frozenset(
    {
        "colab_session_list",
        "colab_session_create",
        "colab_session_status",
        "colab_session_stop",
        "colab_exec",
        "colab_upload",
        "colab_download",
        "colab_job_start",
        "colab_job_status",
        "colab_job_logs",
        "colab_job_cancel",
    }
)


def _is_excluded_relpath(rel_parts: tuple[str, ...]) -> bool:
    for part in rel_parts:
        if part in EXCLUDED_BUNDLE_NAMES or part.startswith(("._", ".env.")):
            return True
    return False


def pack_bundle_dir_clean(src_dir: Path, out_tar_gz: Path) -> Path:
    """Pack `src_dir` cleanly without `.git`/`.venv`/`.env`/`._*`."""
    src_dir = src_dir.resolve()
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Bundle directory not found: {src_dir}")
    out_tar_gz.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(out_tar_gz, "w:gz") as tf:
        for root, dirs, files in os.walk(src_dir):
            rel_root = Path(root).relative_to(src_dir)
            dirs[:] = [d for d in sorted(dirs) if not _is_excluded_relpath(rel_root.parts + (d,))]
            for fn in sorted(files):
                rel_p = rel_root / fn
                if _is_excluded_relpath(rel_p.parts):
                    continue
                full_p = Path(root) / fn
                if full_p.is_symlink():
                    continue
                tf.add(full_p, arcname=str(rel_p))
    return out_tar_gz


def stage_dir_clean(src_dir: Path, dst_dir: Path) -> Path:
    """Copy a Kaggle dataset or kernel directory into local temp dir, stripping `._*` and caches."""
    src_dir = src_dir.resolve()
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    for root, dirs, files in os.walk(src_dir):
        rel_root = Path(root).relative_to(src_dir)
        dirs[:] = [d for d in sorted(dirs) if not _is_excluded_relpath(rel_root.parts + (d,))]
        for fn in sorted(files):
            rel_p = rel_root / fn
            if _is_excluded_relpath(rel_p.parts):
                continue
            full_p = Path(root) / fn
            if full_p.is_symlink():
                continue
            target = dst_dir / rel_p
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(full_p, target)
    return dst_dir


class ColabMCPClient:
    """Pure-stdlib serialized JSON-RPC 2.0 stdio client for `colab-local-mcp`.

    Strictly enforces ownership & protected-session guardrails before sending any
    mutating command to Colab.
    """

    def __init__(
        self,
        mcp_bin: str | None = None,
        *,
        owned_session_prefix: str = DEFAULT_OWNED_SESSION_PREFIX,
        protected_sessions: set[str] | None = None,
        protected_endpoints: set[str] | None = None,
    ) -> None:
        self.mcp_bin = discover_colab_mcp_bin(
            mcp_bin or os.environ.get("COMPUTE_SCHED_COLAB_MCP_BIN")
        )
        self.owned_session_prefix = owned_session_prefix
        self.protected_sessions = set(protected_sessions or ())
        self.protected_endpoints = set(protected_endpoints or ())
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._reader_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=40)
        self._responses: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._resp_lock = threading.Lock()
        self._next_id = 1
        self._initialized = False
        self._server_info: dict[str, Any] = {}

    def _assert_owned_session(self, session: str | None) -> None:
        if not session or not session.startswith(self.owned_session_prefix):
            raise BackendSecurityError(
                f"Refusing to operate on non-owned Colab session {session!r} "
                f"(must start with {self.owned_session_prefix!r})."
            )
        if session in self.protected_sessions:
            raise BackendSecurityError(f"Refusing to touch protected Colab session {session!r}.")

    def _resolve_executable(self) -> str:
        candidate = Path(self.mcp_bin).expanduser()
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
        found = shutil.which(self.mcp_bin)
        if found and os.access(found, os.X_OK):
            return found
        raise BackendUnavailableError(
            f"colab-local-mcp binary not found or not executable: {self.mcp_bin}. "
            "Install colab-local-mcp (`uv tool install git+https://github.com/Zhenqiang-Weng/colab-local-mcp.git`) "
            "or set `colab_mcp_bin` via `compute-sched config set colab_mcp_bin /path/to/colab-local-mcp`."
        )

    def _stderr_summary(self) -> str:
        lines = [ln for ln in self._stderr_tail if ln.strip()]
        return " | ".join(lines[-5:]) if lines else ""

    def _read_stderr_loop(self, proc: subprocess.Popen[bytes]) -> None:
        assert proc.stderr is not None
        try:
            for raw in proc.stderr:
                line = raw.decode("utf-8", errors="replace").strip()
                if line:
                    self._stderr_tail.append(line)
        except Exception:
            pass

    def _start_locked(self) -> None:
        if self._proc is not None and self._proc.poll() is None and self._initialized:
            return
        self._close_locked()
        exe = self._resolve_executable()
        self._stderr_tail.clear()
        self._proc = subprocess.Popen(
            [exe],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self._reader_thread = threading.Thread(
            target=self._read_loop, args=(self._proc,), daemon=True, name="colab-mcp-reader"
        )
        self._reader_thread.start()
        self._stderr_thread = threading.Thread(
            target=self._read_stderr_loop, args=(self._proc,), daemon=True, name="colab-mcp-stderr"
        )
        self._stderr_thread.start()
        try:
            init_res = self._rpc_locked(
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "compute-sched", "version": __version__},
                },
                timeout=20.0,
            )
        except Exception as exc:
            stderr_msg = self._stderr_summary()
            self._close_locked()
            detail = f" (stderr: {stderr_msg})" if stderr_msg else ""
            raise BackendUnavailableError(f"colab-local-mcp failed during initialize: {exc}{detail}") from exc
        if "error" in init_res:
            stderr_msg = self._stderr_summary()
            self._close_locked()
            detail = f" (stderr: {stderr_msg})" if stderr_msg else ""
            raise BackendUnavailableError(f"MCP initialize failed: {init_res['error']}{detail}")
        self._server_info = dict((init_res.get("result") or {}).get("serverInfo") or {})
        self._send_notification_locked("notifications/initialized", {})
        self._initialized = True

    def verify_handshake(self) -> dict[str, Any]:
        """Verify MCP initialization and required Colab tool availability."""
        with self._lock:
            self._start_locked()
            resp = self._rpc_locked("tools/list", {}, timeout=20.0)
        if "error" in resp:
            raise BackendUnavailableError(f"colab-local-mcp tools/list failed: {resp['error']}")
        tools = {str(t.get("name")) for t in ((resp.get("result") or {}).get("tools") or []) if isinstance(t, dict)}
        missing = sorted(REQUIRED_COLAB_TOOLS - tools)
        return {
            "ok": not missing,
            "executable": self._resolve_executable(),
            "server_info": self._server_info,
            "tool_count": len(tools),
            "missing_required_tools": missing,
        }

    def _read_loop(self, proc: subprocess.Popen[bytes]) -> None:
        assert proc.stdout is not None
        try:
            while True:
                line = proc.stdout.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                if text.lower().startswith("content-length:"):
                    length = int(text.split(":", 1)[1].strip())
                    while True:
                        hdr = proc.stdout.readline()
                        if not hdr or hdr in (b"\r\n", b"\n"):
                            break
                    body = proc.stdout.read(length)
                    if not body:
                        break
                    msg = json.loads(body.decode("utf-8", errors="replace"))
                else:
                    try:
                        msg = json.loads(text)
                    except json.JSONDecodeError:
                        continue
                req_id = msg.get("id")
                if req_id is not None:
                    with self._resp_lock:
                        q = self._responses.get(int(req_id))
                    if q is not None:
                        q.put(msg)
        except Exception:
            pass

    def _send_notification_locked(self, method: str, params: dict[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        payload = {"jsonrpc": "2.0", "method": method, "params": params}
        raw = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        self._proc.stdin.write(raw)
        self._proc.stdin.flush()

    def _rpc_locked(self, method: str, params: dict[str, Any], *, timeout: float = 60.0) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdin is not None
        req_id = self._next_id
        self._next_id += 1
        q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=1)
        with self._resp_lock:
            self._responses[req_id] = q
        try:
            payload = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
            raw = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
            self._proc.stdin.write(raw)
            self._proc.stdin.flush()
            try:
                return q.get(timeout=timeout)
            except queue.Empty as exc:
                self._close_locked()
                raise TimeoutError(f"colab-local MCP call {method} timed out after {timeout:.1f}s") from exc
        finally:
            with self._resp_lock:
                self._responses.pop(req_id, None)

    def _close_locked(self) -> None:
        self._initialized = False
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=3.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            self._proc = None

    def close(self) -> None:
        with self._lock:
            self._close_locked()

    def call_tool(self, name: str, arguments: dict[str, Any], *, timeout: float = 60.0) -> dict[str, Any]:
        """Invoke one `colab-local` MCP tool synchronously with guardrail enforcement."""
        mutating = {
            "colab_session_stop",
            "colab_exec",
            "colab_exec_file",
            "colab_upload",
            "colab_download",
            "colab_rm",
            "colab_job_start",
            "colab_job_cancel",
            "colab_session_restart_kernel",
        }
        if name in mutating:
            self._assert_owned_session(arguments.get("session"))
        if name == "colab_session_create":
            self._assert_owned_session(arguments.get("name"))
        if name == "colab_session_attach":
            raise BackendSecurityError("Unified scheduler never attaches to external sessions.")

        with self._lock:
            self._start_locked()
            resp = self._rpc_locked(
                "tools/call",
                {"name": name, "arguments": arguments},
                timeout=timeout,
            )
        if "error" in resp:
            raise BackendError(f"MCP error in {name}: {resp['error']}")
        result = resp.get("result", {})
        parsed: dict[str, Any] = {}
        if isinstance(result.get("structuredContent"), dict):
            parsed = dict(result["structuredContent"])
        else:
            content = result.get("content", [])
            if isinstance(content, list) and content:
                txt = "\n".join(
                    str(c.get("text", "")) for c in content if isinstance(c, dict) and c.get("type") == "text"
                ).strip()
                if txt:
                    try:
                        obj = json.loads(txt)
                        parsed = obj if isinstance(obj, dict) else {"value": obj}
                    except json.JSONDecodeError:
                        parsed = {"text": txt}
            elif isinstance(result, dict):
                parsed = result

        if result.get("isError") or parsed.get("ok") is False:
            err_msg = str(parsed.get("error") or parsed.get("text") or result)
            low_err = err_msg.lower()
            if "412" in err_msg or "capacity" in low_err or "too many active" in low_err:
                raise BackendCapacityFull(err_msg)
            if "auth" in low_err and ("login" in low_err or "credential" in low_err or "oauth" in low_err):
                raise BackendUnavailableError(err_msg)
            raise BackendError(f"{name} failed: {err_msg}")
        return parsed

    def list_sessions(self) -> dict[str, Any]:
        return self.call_tool("colab_session_list", {}, timeout=30.0)

    def usage(self) -> dict[str, Any]:
        return self.call_tool("colab_usage", {}, timeout=20.0)

    def create_session(
        self,
        *,
        name: str,
        gpu: str | None,
        high_mem: bool = True,
        timeout: float = 40.0,
    ) -> dict[str, Any]:
        self._assert_owned_session(name)
        args: dict[str, Any] = {
            "name": name,
            "high_mem": bool(high_mem),
            "reuse_if_exists": False,
        }
        if gpu:
            args["gpu"] = gpu
        try:
            res = self.call_tool("colab_session_create", args, timeout=timeout)
        except TimeoutError as exc:
            raise BackendCapacityFull(str(exc)) from exc
        ep = res.get("endpoint")
        if ep and ep in self.protected_endpoints:
            raise BackendSecurityError(f"Allocated endpoint {ep} is in protected list!")
        return res

    def session_status(self, session: str) -> dict[str, Any]:
        return self.call_tool("colab_session_status", {"session": session}, timeout=30.0)

    def stop_session(self, session: str) -> dict[str, Any]:
        self._assert_owned_session(session)
        return self.call_tool("colab_session_stop", {"session": session}, timeout=30.0)

    def upload(self, session: str, local_path: str, remote_path: str) -> dict[str, Any]:
        self._assert_owned_session(session)
        return self.call_tool(
            "colab_upload",
            {"session": session, "local_path": local_path, "remote_path": remote_path},
            timeout=180.0,
        )

    def download(self, session: str, remote_path: str, local_path: str) -> dict[str, Any]:
        self._assert_owned_session(session)
        return self.call_tool(
            "colab_download",
            {"session": session, "remote_path": remote_path, "local_path": local_path},
            timeout=180.0,
        )

    def exec_code(self, session: str, code: str, *, timeout: float = 90.0) -> dict[str, Any]:
        self._assert_owned_session(session)
        return self.call_tool(
            "colab_exec",
            {"session": session, "code": code, "timeout_seconds": int(timeout)},
            timeout=timeout + 15.0,
        )

    def job_start(
        self,
        session: str,
        *,
        job_name: str,
        command: str,
        workdir: str = "/content",
        env: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        self._assert_owned_session(session)
        args: dict[str, Any] = {
            "session": session,
            "job_name": job_name,
            "command": command,
            "workdir": workdir,
        }
        if env:
            args["env"] = env
        return self.call_tool("colab_job_start", args, timeout=45.0)

    def job_status(self, session: str, job_id: str) -> dict[str, Any]:
        return self.call_tool(
            "colab_job_status",
            {"session": session, "job_id": job_id},
            timeout=30.0,
        )

    def job_logs(self, session: str, job_id: str, *, tail_lines: int = 80) -> dict[str, Any]:
        return self.call_tool(
            "colab_job_logs",
            {"session": session, "job_id": job_id, "tail_lines": int(tail_lines)},
            timeout=30.0,
        )

    def job_cancel(self, session: str, job_id: str) -> dict[str, Any]:
        self._assert_owned_session(session)
        return self.call_tool(
            "colab_job_cancel",
            {"session": session, "job_id": job_id},
            timeout=30.0,
        )


class KaggleCLIAdapter:
    """Safe Kaggle CLI wrapper enforcing `is_private=true`, clean staging, and optional submit block."""

    def __init__(
        self,
        kaggle_bin: str | None = None,
        *,
        forbid_competitions_submit: bool = True,
        force_private: bool = True,
    ) -> None:
        self.kaggle_bin = discover_kaggle_bin(
            kaggle_bin or os.environ.get("COMPUTE_SCHED_KAGGLE_BIN")
        )
        self.forbid_competitions_submit = forbid_competitions_submit
        self.force_private = force_private

    def _run(self, args: list[str], *, timeout: float = 120.0) -> subprocess.CompletedProcess[str]:
        if self.forbid_competitions_submit:
            joined = " ".join(args).lower()
            if ("competitions" in args and "submit" in args) or "competitions submit" in joined:
                raise BackendSecurityError(
                    "Security guardrail: 'kaggle competitions submit' is forbidden."
                )
        env = os.environ.copy()
        env["COPYFILE_DISABLE"] = "1"
        return subprocess.run(
            [self.kaggle_bin, *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            check=False,
        )

    def push_private_dataset(self, dataset_dir: Path, dataset_slug: str) -> None:
        """Create or version a private Kaggle dataset via clean temp staging."""
        stage = Path(tempfile.mkdtemp(prefix="csched_kds_"))
        try:
            stage_dir_clean(dataset_dir, stage)
            res = self._run(["datasets", "create", "-p", str(stage), "--dir-mode", "zip"], timeout=180.0)
            out = (res.stdout + "\n" + res.stderr).strip()
            if res.returncode != 0 or "already" in out.lower():
                res2 = self._run(
                    ["datasets", "version", "-p", str(stage), "-m", "compute-sched auto update", "--dir-mode", "zip"],
                    timeout=180.0,
                )
                out2 = (res2.stdout + "\n" + res2.stderr).strip()
                if res2.returncode != 0:
                    raise BackendError(f"Kaggle dataset upload failed: {out} | {out2}")
            deadline = time.time() + 90.0
            while time.time() < deadline:
                st = self._run(["datasets", "status", dataset_slug], timeout=20.0)
                if "ready" in (st.stdout + st.stderr).lower():
                    return
                time.sleep(3.0)
        finally:
            shutil.rmtree(stage, ignore_errors=True)

    def push_private_kernel(self, kernel_dir: Path) -> str:
        """Stage kernel in local temp dir, optionally force `is_private=true`, and push."""
        stage = Path(tempfile.mkdtemp(prefix="csched_kkern_"))
        try:
            stage_dir_clean(kernel_dir, stage)
            meta_p = stage / "kernel-metadata.json"
            if self.force_private:
                meta = json.loads(meta_p.read_text(encoding="utf-8"))
                meta["is_private"] = True
                meta_p.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

            res = self._run(["kernels", "push", "-p", str(stage)], timeout=120.0)
            combined = (res.stdout + "\n" + res.stderr).strip()
            low = combined.lower()
            if (
                "maximum batch gpu session count" in low
                or "maximum batch" in low
                or "quota" in low
                or "429" in low
                or "too many requests" in low
                or "rate limit" in low
            ):
                raise BackendCapacityFull(combined)
            if res.returncode != 0 or ("error" in low and "successfully pushed" not in low):
                raise BackendError(f"Kaggle kernel push failed (rc={res.returncode}): {combined}")
            return combined
        finally:
            shutil.rmtree(stage, ignore_errors=True)

    def kernel_status(self, slug: str) -> str:
        """Return normalized status string: RUNNING | QUEUED | COMPLETE | ERROR | CANCEL_ACKNOWLEDGED | UNKNOWN."""
        res = self._run(["kernels", "status", slug], timeout=30.0)
        text = (res.stdout + "\n" + res.stderr).strip()
        upper = text.upper()
        for key in ("COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED", "RUNNING", "QUEUED"):
            if key in upper:
                return key
        return f"UNKNOWN:{text[:120]}"

    def download_output(self, slug: str, out_dir: Path) -> list[str]:
        out_dir.mkdir(parents=True, exist_ok=True)
        res = self._run(["kernels", "output", slug, "-p", str(out_dir)], timeout=300.0)
        if res.returncode != 0:
            raise BackendError(f"Kaggle output download failed: {(res.stdout + res.stderr).strip()}")
        return sorted(
            str(p.relative_to(out_dir))
            for p in out_dir.rglob("*")
            if p.is_file() and not p.name.startswith("._")
        )
