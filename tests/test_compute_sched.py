"""Unit and integration tests for compute-sched."""

from __future__ import annotations

import json
import tarfile
from pathlib import Path
from typing import Any

import pytest

from compute_sched.backends import (
    BackendCapacityFull,
    BackendSecurityError,
    BackendUnavailableError,
    ColabMCPClient,
    KaggleCLIAdapter,
    pack_bundle_dir_clean,
)
from compute_sched.cli import main as cli_main
from compute_sched.config import (
    add_protected_item,
    init_config,
    load_config,
    set_config_value,
    unset_config_value,
)
from compute_sched.daemon import UnifiedSchedulerDaemon
from compute_sched.mcp_server import TOOL_DEFS, handle_rpc_message
from compute_sched.store import SchedulerStore, make_remote_job_id


def test_config_init_set_policy_and_protected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_file = tmp_path / "config.json"
    sched_dir = tmp_path / "state"
    monkeypatch.delenv("COMPUTE_SCHED_DIR", raising=False)
    monkeypatch.delenv("COMPUTE_SCHED_COLAB_AUTO_TIERS", raising=False)

    init_config(cfg_file)
    set_config_value("sched_dir", str(sched_dir), cfg_file)
    set_config_value("colab_auto_tiers", "colab_a100,colab_l4,colab_t4", cfg_file)
    set_config_value("policy.max_colab_gpus", "2", cfg_file)
    set_config_value("policy.colab_idle_stop_minutes", "7.5", cfg_file)
    add_protected_item("protected_sessions", "manual-session", cfg_file)
    add_protected_item("protected_endpoints", "gpu-t4-manual", cfg_file)

    cfg = load_config(cfg_file)
    assert cfg.sched_dir == sched_dir.resolve()
    assert cfg.colab_auto_tiers == ("colab_a100", "colab_l4", "colab_t4")
    assert cfg.policy["max_colab_gpus"] == 2
    assert cfg.policy["colab_idle_stop_minutes"] == 7.5
    assert "manual-session" in cfg.protected_sessions
    assert "gpu-t4-manual" in cfg.protected_endpoints

    monkeypatch.setenv("COMPUTE_SCHED_COLAB_AUTO_TIERS", "colab_t4")
    assert load_config(cfg_file).colab_auto_tiers == ("colab_t4",)

    monkeypatch.delenv("COMPUTE_SCHED_COLAB_AUTO_TIERS", raising=False)
    unset_config_value("policy.max_colab_gpus", cfg_file)
    assert load_config(cfg_file).policy["max_colab_gpus"] == 1

    with pytest.raises(ValueError):
        set_config_value("colab_auto_tiers", "invalid_tier", cfg_file)


def test_guardrails_protected_sessions_and_kaggle_submit_block(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.json"
    init_config(cfg_file)
    add_protected_item("protected_sessions", "usched-hands-off", cfg_file)
    cfg = load_config(cfg_file, sched_dir_override=tmp_path / "state")
    store = SchedulerStore(config=cfg)

    assert store.is_protected_session("external-notebook") is True
    assert store.is_protected_session("usched-hands-off") is True
    assert store.is_protected_session("usched-worker-1") is False

    client = ColabMCPClient(
        owned_session_prefix="usched-",
        protected_sessions={"usched-hands-off"},
    )
    with pytest.raises(BackendSecurityError):
        client.call_tool("colab_session_stop", {"session": "external-notebook"})
    with pytest.raises(BackendSecurityError):
        client.call_tool("colab_session_stop", {"session": "usched-hands-off"})
    with pytest.raises(BackendSecurityError):
        client.call_tool("colab_session_attach", {"endpoint": "ep1", "name": "usched-x"})

    with pytest.raises(PermissionError):
        store.enqueue_colab_job(
            job_id="bad_job",
            command="kaggle competitions submit -c demo -f sub.csv -m hi",
        )
    adapter = KaggleCLIAdapter(kaggle_bin="kaggle", forbid_competitions_submit=True)
    with pytest.raises(BackendSecurityError):
        adapter._run(["competitions", "submit", "-c", "demo"])


def test_dry_run_is_strictly_non_mutating(tmp_path: Path) -> None:
    cfg = load_config(tmp_path / "missing.json", sched_dir_override=tmp_path / "state")
    store = SchedulerStore(config=cfg)
    store.enqueue_colab_job(job_id="dry_check", command="echo ok", project="demo")
    (store.inbox_dir / "ticket.json").write_text(
        json.dumps({"job_id": "inbox_1", "command": "echo hi"}), encoding="utf-8"
    )
    before = store.read_snapshot()

    daemon = UnifiedSchedulerDaemon(store, dry_run=True)
    plan = daemon.run_once()
    assert plan["dry_run"] is True
    assert plan["mutated"] is False
    assert [d["job_id"] for d in plan["would_dispatch"]] == ["dry_check"]
    assert plan["pending_inbox_tickets"] == ["ticket.json"]

    after = store.read_snapshot()
    assert after["jobs"]["dry_check"]["status"] == "queued"
    assert after["owned_colab_sessions"] == {}
    assert after["daemon"]["pid"] is None
    assert (store.inbox_dir / "ticket.json").is_file()
    assert before["jobs"] == after["jobs"]


def test_allocation_tracked_immediately_when_status_probe_fails(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.json"
    init_config(cfg_file)
    set_config_value("colab_auto_tiers", "colab_l4,colab_t4,colab_a100", cfg_file)
    cfg = load_config(cfg_file, sched_dir_override=tmp_path / "state")
    store = SchedulerStore(config=cfg)

    class ProbeFailColab:
        def __init__(self) -> None:
            self.create_calls = 0

        def close(self) -> None:
            return

        def create_session(self, *, name: str, gpu: str | None, high_mem: bool = True, timeout: float = 40.0) -> dict[str, Any]:
            self.create_calls += 1
            return {"endpoint": "ep-billable-1", "hardware": gpu or "CPU", "machine_shape": "STANDARD"}

        def session_status(self, session: str) -> dict[str, Any]:
            raise TimeoutError("status probe timed out")

    fake = ProbeFailColab()
    daemon = UnifiedSchedulerDaemon(store, colab=fake, enable_kaggle=False)  # type: ignore[arg-type]
    store.enqueue_colab_job(job_id="exp_probe", command="python3 run.py", backend="auto")
    daemon.run_once()

    # Must NOT cascade into 3 allocations and MUST record the billable endpoint immediately
    assert fake.create_calls == 1
    snap = store.read_snapshot()
    assert len(snap["owned_colab_sessions"]) == 1
    srec = next(iter(snap["owned_colab_sessions"].values()))
    assert srec["endpoint"] == "ep-billable-1"
    assert srec["state"] == "provisioning"
    assert snap["jobs"]["exp_probe"]["last_error"] is not None


def test_cancel_unconfirmed_when_remote_cancel_fails_and_unavailable_backend_stops_fast(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.json"
    init_config(cfg_file)
    set_config_value("colab_auto_tiers", "colab_l4,colab_t4,colab_a100", cfg_file)
    cfg = load_config(cfg_file, sched_dir_override=tmp_path / "state")
    store = SchedulerStore(config=cfg)

    # 1. Missing backend stops on first attempt instead of looping all tiers
    class MissingColab:
        def __init__(self) -> None:
            self.calls = 0

        def close(self) -> None:
            return

        def create_session(self, **kwargs: Any) -> dict[str, Any]:
            self.calls += 1
            raise BackendUnavailableError("colab-local-mcp not installed")

    missing = MissingColab()
    store.enqueue_colab_job(job_id="j_missing", command="echo hi", backend="auto")
    UnifiedSchedulerDaemon(store, colab=missing, enable_kaggle=False).run_once()  # type: ignore[arg-type]
    assert missing.calls == 1
    assert "Backend unavailable" in (store.read_snapshot()["jobs"]["j_missing"]["last_error"] or "")

    # 2. Failed remote job_cancel records cancel_unconfirmed instead of false cancelled
    with store.locked_state(write=True) as st:
        st["owned_colab_sessions"]["usched-t4-1"] = {
            "name": "usched-t4-1",
            "endpoint": "ep1",
            "hardware": "T4",
            "current_job_id": "j_run",
        }
        st["jobs"]["j_run"] = {
            "job_id": "j_run",
            "project": "demo",
            "kind": "colab_cmd",
            "backend": "colab_t4",
            "status": "running",
            "colab_session": "usched-t4-1",
            "colab_job_id": "usched_j_run",
            "cancel_requested": True,
            "cancel_reason": "user_cancelled",
            "created_at": "2026-12-15T00:00:00Z",
            "updated_at": "2026-12-15T00:00:00Z",
        }

    class FailCancelColab:
        def close(self) -> None:
            return

        def job_cancel(self, session: str, job_id: str) -> dict[str, Any]:
            raise TimeoutError("cancel RPC timeout")

    summary = UnifiedSchedulerDaemon(store, colab=FailCancelColab(), enable_kaggle=False).run_once()  # type: ignore[arg-type]
    assert store.read_snapshot()["jobs"]["j_run"]["status"] == "cancel_unconfirmed"
    assert any("colab_job_cancel" in e for e in summary["errors"])


def test_bounded_remote_job_id_and_corrupt_state_backup(tmp_path: Path) -> None:
    # 64-char job ID stays <= 64 chars after prefixing
    long_id = "a" * 64
    remote_id = make_remote_job_id(long_id)
    assert len(remote_id) <= 64
    assert remote_id.startswith("usched_")
    assert remote_id == make_remote_job_id(long_id)  # deterministic

    # Corrupt state.json is preserved, never silently reset
    cfg = load_config(tmp_path / "missing.json", sched_dir_override=tmp_path / "corrupt_state")
    store = SchedulerStore(config=cfg)
    store.state_path.write_text("{corrupt json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Corrupted scheduler state"):
        store.read_snapshot()
    backups = list(store.root.glob("state.json.corrupt.*"))
    assert len(backups) == 1


def test_colab_auto_tier_fallback_completion_and_preemption(tmp_path: Path) -> None:
    cfg_file = tmp_path / "config.json"
    init_config(cfg_file)
    set_config_value("colab_auto_tiers", "colab_l4,colab_t4", cfg_file)
    cfg = load_config(cfg_file, sched_dir_override=tmp_path / "state")
    store = SchedulerStore(config=cfg)

    class FakeColab:
        def __init__(self) -> None:
            self.created: list[tuple[str, str | None]] = []
            self.stopped: list[str] = []
            self.job_done = False

        def close(self) -> None:
            return

        def list_sessions(self) -> dict[str, Any]:
            return {"sessions": []}

        def create_session(self, *, name: str, gpu: str | None, high_mem: bool = True, timeout: float = 40.0) -> dict[str, Any]:
            self.created.append((name, gpu))
            if gpu == "L4":
                raise BackendCapacityFull("HTTP 412 L4 busy")
            return {"endpoint": f"ep-{name}", "hardware": gpu or "CPU", "machine_shape": "HIGH_RAM"}

        def session_status(self, session: str) -> dict[str, Any]:
            return {"token_expires_at": "2099-01-01T00:00:00Z", "vm_probe": {"gpu": "T4"}}

        def exec_code(self, session: str, code: str, *, timeout: float = 90.0) -> dict[str, Any]:
            return {"ok": True}

        def upload(self, session: str, local_path: str, remote_path: str) -> dict[str, Any]:
            return {"ok": True}

        def download(self, session: str, remote_path: str, local_path: str) -> dict[str, Any]:
            with tarfile.open(local_path, "w:gz") as tf:
                f = tmp_path / "result.txt"
                f.write_text("done\n", encoding="utf-8")
                tf.add(f, arcname="result.txt")
            return {"ok": True}

        def job_start(self, session: str, **kwargs: Any) -> dict[str, Any]:
            assert len(kwargs["job_name"]) <= 64
            return {"job_id": kwargs["job_name"]}

        def job_status(self, session: str, job_id: str) -> dict[str, Any]:
            if self.job_done:
                return {"job": {"status": "completed", "exit_code": 0}}
            return {"job": {"status": "running", "exit_code": None}}

        def job_logs(self, session: str, job_id: str, *, tail_lines: int = 80) -> dict[str, Any]:
            return {"logs": "epoch 1 ok\n"}

        def stop_session(self, session: str) -> dict[str, Any]:
            self.stopped.append(session)
            return {"ok": True}

    fake_colab = FakeColab()
    daemon = UnifiedSchedulerDaemon(store, colab=fake_colab, enable_kaggle=False)  # type: ignore[arg-type]

    store.enqueue_colab_job(job_id="exp1", command="python3 train.py", project="demo", backend="auto")
    s1 = daemon.run_once()
    assert s1["dispatched"] == ["exp1"]
    assert [g for _, g in fake_colab.created] == ["L4", "T4"]
    snap = store.read_snapshot()
    assert snap["jobs"]["exp1"]["assigned_backend"] == "colab_t4"
    assert snap["jobs"]["exp1"]["max_minutes"] is None
    assert "colab_l4" in snap["cooldowns"]

    fake_colab.job_done = True
    daemon.run_once()
    snap2 = store.read_snapshot()
    assert snap2["jobs"]["exp1"]["status"] == "completed"
    assert "result.txt" in snap2["jobs"]["exp1"]["output_files"]


def test_pack_bundle_excludes_secrets_and_appledouble(tmp_path: Path) -> None:
    src = tmp_path / "pkg"
    (src / ".git").mkdir(parents=True)
    (src / ".git" / "config").write_text("git-secret", encoding="utf-8")
    (src / ".env").write_text("API_KEY=123", encoding="utf-8")
    (src / "._train.py").write_text("appledouble", encoding="utf-8")
    (src / "train.py").write_text("print('hi')\n", encoding="utf-8")

    tar_path = tmp_path / "bundle.tar.gz"
    pack_bundle_dir_clean(src, tar_path)
    with tarfile.open(tar_path, "r:gz") as tf:
        names = tf.getnames()
    assert names == ["train.py"]


def test_mcp_rpc_and_cli_explain_doctor_install_skill_and_mcp(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_file = tmp_path / "config.json"
    sched_dir = tmp_path / "state"

    assert cli_main(["--config", str(cfg_file), "config", "init"]) == 0
    capsys.readouterr()
    assert cli_main(["--config", str(cfg_file), "--sched-dir", str(sched_dir), "config", "set", "policy.max_colab_gpus", "3"]) == 0
    capsys.readouterr()

    cfg = load_config(cfg_file, sched_dir_override=sched_dir)
    store = SchedulerStore(config=cfg)

    init_resp = handle_rpc_message(store, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "compute-sched"

    list_resp = handle_rpc_message(store, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert list_resp is not None
    assert len(list_resp["result"]["tools"]) == len(TOOL_DEFS) == 6

    sub_resp = handle_rpc_message(
        store,
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "sched_submit_colab",
                "arguments": {"job_id": "mcp_job_1", "command": "echo ok", "project": "demo"},
            },
        },
    )
    assert sub_resp is not None
    assert sub_resp["result"]["isError"] is False
    sub_payload = json.loads(sub_resp["result"]["content"][0]["text"])
    assert sub_payload["daemon_alive"] is False
    assert "warning" in sub_payload

    # explain tells user daemon is stopped
    assert cli_main(["--config", str(cfg_file), "--sched-dir", str(sched_dir), "explain", "mcp_job_1", "--json"]) == 0
    exp = json.loads(capsys.readouterr().out)
    assert any("Daemon is stopped" in r for r in exp["reasons"])

    # install-skill dry-run reads bundled wheel resource
    assert cli_main(["install-skill", "--gemini-dir", str(tmp_path / ".gemini"), "--dry-run"]) == 0
    sk = json.loads(capsys.readouterr().out)
    assert sk["ok"] is True and sk["bytes"] > 100

    # install-mcp writes clean JSON config
    mc = tmp_path / "mcp_config.json"
    assert cli_main(["install-mcp", "--client", "antigravity", "--config-path", str(mc), "--command", "/bin/sh"]) == 0
    im = json.loads(capsys.readouterr().out)
    assert im["ok"] is True and im["action"] == "created"
