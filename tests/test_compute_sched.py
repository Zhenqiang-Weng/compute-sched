"""Unit and integration tests for compute-sched."""

from __future__ import annotations

import tarfile
from pathlib import Path
from typing import Any

import pytest

from compute_sched.backends import (
    BackendCapacityFull,
    BackendSecurityError,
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
from compute_sched.store import SchedulerStore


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

    # Env overrides config file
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

    # ColabMCPClient enforces prefix and protected lists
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

    # Kaggle submit blocked at both queue and adapter layers
    with pytest.raises(PermissionError):
        store.enqueue_colab_job(
            job_id="bad_job",
            command="kaggle competitions submit -c demo -f sub.csv -m hi",
        )
    adapter = KaggleCLIAdapter(kaggle_bin="kaggle", forbid_competitions_submit=True)
    with pytest.raises(BackendSecurityError):
        adapter._run(["competitions", "submit", "-c", "demo"])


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
            return {"job_id": "remote_1"}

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
    assert "colab_l4" in snap["cooldowns"]

    # Complete job on next tick and verify output download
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


def test_mcp_rpc_and_cli_config_commands(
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

    assert cli_main(["mcp-config", "--client", "antigravity"]) == 0
    assert "compute-sched" in capsys.readouterr().out
