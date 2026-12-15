"""Configuration loader and persistence helpers for compute-sched.

Precedence (highest to lowest):
1. Explicit overrides passed programmatically / via CLI flags
2. Environment variables (`COMPUTE_SCHED_*`)
3. JSON config file (`$COMPUTE_SCHED_CONFIG` or `~/.config/compute-sched/config.json`)
4. Built-in defaults
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path.home() / ".config" / "compute-sched" / "config.json"
DEFAULT_STATE_DIR = Path.home() / ".local" / "state" / "compute-sched"
DEFAULT_OWNED_SESSION_PREFIX = "usched-"
DEFAULT_REMOTE_WORKDIR_ROOT = "/content/usched_jobs"

VALID_COLAB_AUTO_TIERS: tuple[str, ...] = (
    "colab_h100",
    "colab_a100",
    "colab_g4",
    "colab_l4",
    "colab_t4",
    "colab_cpu",
)
DEFAULT_COLAB_AUTO_TIERS: tuple[str, ...] = (
    "colab_l4",
    "colab_t4",
    "colab_g4",
    "colab_h100",
    "colab_a100",
)

DEFAULT_POLICY: dict[str, float | int] = {
    "poll_interval_s": 20.0,
    "max_colab_gpus": 1,
    "max_colab_cpus": 1,
    "max_kaggle_gpus": 2,
    "max_kaggle_cpus": 4,
    "colab_create_timeout_s": 40.0,
    "colab_idle_stop_minutes": 5.0,
    "colab_keepalive_minutes": 15.0,
    "colab_token_rotate_margin_minutes": 5.0,
    "kaggle_gpu_full_cooldown_s": 120.0,
    "colab_a100_cooldown_s": 180.0,
    "colab_h100_cooldown_s": 180.0,
    "colab_g4_cooldown_s": 180.0,
    "colab_l4_cooldown_s": 180.0,
    "colab_t4_cooldown_s": 120.0,
}

POLICY_INT_KEYS = frozenset({"max_colab_gpus", "max_colab_cpus", "max_kaggle_gpus", "max_kaggle_cpus"})

CONFIG_SCHEMA: dict[str, dict[str, Any]] = {
    "sched_dir": {
        "type": "optional_path",
        "env": "COMPUTE_SCHED_DIR",
        "description": "Persistent scheduler state/logs/outputs directory (default: ~/.local/state/compute-sched).",
    },
    "preferred_storage_roots": {
        "type": "list[str]",
        "env": None,
        "description": "Optional list of external volume paths (e.g. ['/Volumes/MySSD/compute-sched']) auto-selected when mounted if sched_dir is unset.",
    },
    "colab_mcp_bin": {
        "type": "optional_path",
        "env": "COMPUTE_SCHED_COLAB_MCP_BIN",
        "description": "Path to `colab-local-mcp` executable (auto-discovered on PATH if omitted).",
    },
    "kaggle_bin": {
        "type": "optional_path",
        "env": "COMPUTE_SCHED_KAGGLE_BIN",
        "description": "Path to `kaggle` CLI executable (auto-discovered on PATH or sibling venv if omitted).",
    },
    "owned_session_prefix": {
        "type": "str",
        "env": "COMPUTE_SCHED_SESSION_PREFIX",
        "description": "Prefix required on Colab sessions managed by the daemon (default: 'usched-').",
    },
    "remote_workdir_root": {
        "type": "str",
        "env": "COMPUTE_SCHED_REMOTE_WORKDIR_ROOT",
        "description": "Default remote workdir parent on Colab VMs (default: '/content/usched_jobs').",
    },
    "colab_auto_tiers": {
        "type": "list[tier]",
        "env": "COMPUTE_SCHED_COLAB_AUTO_TIERS",
        "description": "Ordered Colab fallback tiers for backend='auto' (comma-separated in env/CLI).",
    },
    "protected_sessions": {
        "type": "list[str]",
        "env": None,
        "description": "Colab session names that the daemon must never touch or stop.",
    },
    "protected_endpoints": {
        "type": "list[str]",
        "env": None,
        "description": "Colab endpoint IDs that the daemon must never touch or stop.",
    },
    "protected_files": {
        "type": "list[str]",
        "env": None,
        "description": "Additional JSON files declaring protected_sessions / protected_endpoints.",
    },
    "enable_colab": {
        "type": "bool",
        "env": "COMPUTE_SCHED_ENABLE_COLAB",
        "description": "Enable Google Colab job dispatch and polling (default: true).",
    },
    "enable_kaggle": {
        "type": "bool",
        "env": "COMPUTE_SCHED_ENABLE_KAGGLE",
        "description": "Enable Kaggle kernel job dispatch and polling (default: true).",
    },
    "forbid_kaggle_competitions_submit": {
        "type": "bool",
        "env": "COMPUTE_SCHED_FORBID_KAGGLE_SUBMIT",
        "description": "Block `kaggle competitions submit` in scheduled jobs and CLI calls (default: true).",
    },
    "force_kaggle_private": {
        "type": "bool",
        "env": "COMPUTE_SCHED_FORCE_KAGGLE_PRIVATE",
        "description": "Always force `is_private=true` before pushing Kaggle kernels (default: true).",
    },
}


def resolve_config_path(config_path: str | Path | None = None) -> Path:
    if config_path is not None and str(config_path).strip():
        return Path(config_path).expanduser()
    env_cfg = os.environ.get("COMPUTE_SCHED_CONFIG", "").strip()
    if env_cfg:
        return Path(env_cfg).expanduser()
    return Path.home() / ".config" / "compute-sched" / "config.json"


def _parse_bool(raw: Any, name: str) -> bool:
    if isinstance(raw, bool):
        return raw
    s = str(raw).strip().lower()
    if s in {"1", "true", "yes", "on"}:
        return True
    if s in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean (true/false), got {raw!r}")


def _parse_positive_float(raw: Any, name: str) -> float:
    if isinstance(raw, bool):
        raise ValueError(f"{name} must be a number, got {raw!r}")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a positive number, got {raw!r}") from exc
    if not math.isfinite(val) or val <= 0:
        raise ValueError(f"{name} must be finite and > 0, got {raw!r}")
    return val


def _parse_nonneg_int(raw: Any, name: str) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"{name} must be an integer, got {raw!r}")
    try:
        val = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc
    if val < 0:
        raise ValueError(f"{name} must be >= 0, got {val}")
    return val


def _parse_str_list(raw: Any) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return [str(x).strip() for x in raw if str(x).strip()]
    s = str(raw).strip()
    if not s:
        return []
    if s.startswith("["):
        parsed = json.loads(s)
        if not isinstance(parsed, list):
            raise ValueError(f"Expected JSON list, got {raw!r}")
        return [str(x).strip() for x in parsed if str(x).strip()]
    return [part.strip() for part in s.split(",") if part.strip()]


def _validate_tiers(tiers: list[str]) -> tuple[str, ...]:
    if not tiers:
        raise ValueError("colab_auto_tiers must contain at least one tier")
    invalid = [t for t in tiers if t not in VALID_COLAB_AUTO_TIERS]
    if invalid:
        raise ValueError(
            f"Invalid Colab tier(s) {invalid}. Valid tiers: {', '.join(VALID_COLAB_AUTO_TIERS)}"
        )
    return tuple(dict.fromkeys(tiers))


def _read_config_file(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Config file {path} must contain a JSON object")
    return raw


def discover_colab_mcp_bin(explicit: str | None = None) -> str:
    if explicit:
        return str(Path(explicit).expanduser())
    # Preserve venv symlink (do NOT call .resolve() on sys.executable)
    py_sibling = Path(sys.executable).parent / "colab-local-mcp"
    if py_sibling.is_file() and os.access(py_sibling, os.X_OK):
        return str(py_sibling.absolute())
    found = shutil.which("colab-local-mcp")
    if found:
        return found
    return "colab-local-mcp"


def discover_kaggle_bin(explicit: str | None = None) -> str:
    if explicit:
        return str(Path(explicit).expanduser())
    py_sibling = Path(sys.executable).parent / "kaggle"
    if py_sibling.is_file() and os.access(py_sibling, os.X_OK):
        return str(py_sibling.absolute())
    found = shutil.which("kaggle")
    if found:
        return found
    return "kaggle"


@dataclass(frozen=True)
class SchedulerConfig:
    """Resolved runtime configuration for compute-sched."""

    sched_dir: Path
    colab_mcp_bin: str
    kaggle_bin: str
    owned_session_prefix: str = DEFAULT_OWNED_SESSION_PREFIX
    remote_workdir_root: str = DEFAULT_REMOTE_WORKDIR_ROOT
    colab_auto_tiers: tuple[str, ...] = DEFAULT_COLAB_AUTO_TIERS
    protected_sessions: tuple[str, ...] = ()
    protected_endpoints: tuple[str, ...] = ()
    protected_files: tuple[Path, ...] = ()
    preferred_storage_roots: tuple[Path, ...] = ()
    enable_colab: bool = True
    enable_kaggle: bool = True
    forbid_kaggle_competitions_submit: bool = True
    force_kaggle_private: bool = True
    policy: dict[str, float | int] = None  # type: ignore[assignment]
    config_file: Path = DEFAULT_CONFIG_PATH

    def __post_init__(self) -> None:
        if self.policy is None:
            object.__setattr__(self, "policy", dict(DEFAULT_POLICY))

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_file": str(self.config_file),
            "config_file_exists": self.config_file.is_file(),
            "sched_dir": str(self.sched_dir),
            "preferred_storage_roots": [str(p) for p in self.preferred_storage_roots],
            "colab_mcp_bin": self.colab_mcp_bin,
            "kaggle_bin": self.kaggle_bin,
            "owned_session_prefix": self.owned_session_prefix,
            "remote_workdir_root": self.remote_workdir_root,
            "colab_auto_tiers": list(self.colab_auto_tiers),
            "protected_sessions": list(self.protected_sessions),
            "protected_endpoints": list(self.protected_endpoints),
            "protected_files": [str(p) for p in self.protected_files],
            "enable_colab": self.enable_colab,
            "enable_kaggle": self.enable_kaggle,
            "forbid_kaggle_competitions_submit": self.forbid_kaggle_competitions_submit,
            "force_kaggle_private": self.force_kaggle_private,
            "policy": dict(self.policy),
        }


def default_config_template() -> dict[str, Any]:
    """Return a clean, portable starter config.json dict."""
    return {
        "sched_dir": None,
        "preferred_storage_roots": [],
        "colab_mcp_bin": None,
        "kaggle_bin": None,
        "owned_session_prefix": DEFAULT_OWNED_SESSION_PREFIX,
        "remote_workdir_root": DEFAULT_REMOTE_WORKDIR_ROOT,
        "colab_auto_tiers": list(DEFAULT_COLAB_AUTO_TIERS),
        "protected_sessions": [],
        "protected_endpoints": [],
        "protected_files": [],
        "enable_colab": True,
        "enable_kaggle": True,
        "forbid_kaggle_competitions_submit": True,
        "force_kaggle_private": True,
        "policy": dict(DEFAULT_POLICY),
    }


def _resolve_preferred_storage_dir(preferred_roots: list[Path]) -> Path:
    for root in preferred_roots:
        parent = root.parent
        # Check if parent volume/dir exists and is mounted (if under /Volumes or /mnt)
        if parent.is_dir():
            return root
    return DEFAULT_STATE_DIR


def load_config(
    config_path: str | Path | None = None,
    *,
    sched_dir_override: str | Path | None = None,
    **overrides: Any,
) -> SchedulerConfig:
    """Load merged SchedulerConfig from defaults < config.json < env vars < overrides."""
    cfg_path = resolve_config_path(config_path)
    file_data = _read_config_file(cfg_path)

    def _pick(key: str, env_name: str | None, default: Any = None) -> Any:
        if key in overrides and overrides[key] is not None:
            return overrides[key]
        if env_name:
            env_val = os.environ.get(env_name)
            if env_val is not None and env_val.strip():
                return env_val.strip()
        if key in file_data and file_data[key] is not None:
            val = file_data[key]
            if not isinstance(val, str) or val.strip():
                return val
        return default

    preferred_roots = [
        Path(p).expanduser() for p in _parse_str_list(file_data.get("preferred_storage_roots"))
    ]

    if sched_dir_override is not None and str(sched_dir_override).strip():
        sched_dir = Path(sched_dir_override).expanduser().resolve()
    else:
        raw_sched = _pick("sched_dir", "COMPUTE_SCHED_DIR", None)
        if raw_sched:
            sched_dir = Path(str(raw_sched)).expanduser().resolve()
        else:
            sched_dir = _resolve_preferred_storage_dir(preferred_roots).expanduser().resolve()

    colab_mcp_raw = _pick("colab_mcp_bin", "COMPUTE_SCHED_COLAB_MCP_BIN", None)
    colab_mcp_bin = discover_colab_mcp_bin(str(colab_mcp_raw) if colab_mcp_raw else None)

    kaggle_raw = _pick("kaggle_bin", "COMPUTE_SCHED_KAGGLE_BIN", None)
    kaggle_bin = discover_kaggle_bin(str(kaggle_raw) if kaggle_raw else None)

    prefix = str(_pick("owned_session_prefix", "COMPUTE_SCHED_SESSION_PREFIX", DEFAULT_OWNED_SESSION_PREFIX)).strip()
    if not prefix:
        raise ValueError("owned_session_prefix must not be empty")

    remote_workdir_root = str(
        _pick("remote_workdir_root", "COMPUTE_SCHED_REMOTE_WORKDIR_ROOT", DEFAULT_REMOTE_WORKDIR_ROOT)
    ).strip().rstrip("/")
    if not remote_workdir_root.startswith("/"):
        raise ValueError("remote_workdir_root must be an absolute POSIX path")

    raw_tiers = _pick("colab_auto_tiers", "COMPUTE_SCHED_COLAB_AUTO_TIERS", list(DEFAULT_COLAB_AUTO_TIERS))
    colab_auto_tiers = _validate_tiers(_parse_str_list(raw_tiers))

    protected_sessions = tuple(dict.fromkeys(_parse_str_list(file_data.get("protected_sessions"))))
    protected_endpoints = tuple(dict.fromkeys(_parse_str_list(file_data.get("protected_endpoints"))))
    protected_files = tuple(Path(p).expanduser() for p in _parse_str_list(file_data.get("protected_files")))

    enable_colab = _parse_bool(_pick("enable_colab", "COMPUTE_SCHED_ENABLE_COLAB", True), "enable_colab")
    enable_kaggle = _parse_bool(_pick("enable_kaggle", "COMPUTE_SCHED_ENABLE_KAGGLE", True), "enable_kaggle")
    forbid_submit = _parse_bool(
        _pick("forbid_kaggle_competitions_submit", "COMPUTE_SCHED_FORBID_KAGGLE_SUBMIT", True),
        "forbid_kaggle_competitions_submit",
    )
    force_private = _parse_bool(
        _pick("force_kaggle_private", "COMPUTE_SCHED_FORCE_KAGGLE_PRIVATE", True),
        "force_kaggle_private",
    )

    policy: dict[str, float | int] = dict(DEFAULT_POLICY)
    file_policy = file_data.get("policy")
    if isinstance(file_policy, dict):
        for k, v in file_policy.items():
            if k not in DEFAULT_POLICY:
                continue
            if k in POLICY_INT_KEYS:
                policy[k] = _parse_nonneg_int(v, f"policy.{k}")
            else:
                policy[k] = _parse_positive_float(v, f"policy.{k}")

    return SchedulerConfig(
        sched_dir=sched_dir,
        colab_mcp_bin=colab_mcp_bin,
        kaggle_bin=kaggle_bin,
        owned_session_prefix=prefix,
        remote_workdir_root=remote_workdir_root,
        colab_auto_tiers=colab_auto_tiers,
        protected_sessions=protected_sessions,
        protected_endpoints=protected_endpoints,
        protected_files=protected_files,
        preferred_storage_roots=tuple(preferred_roots),
        enable_colab=enable_colab,
        enable_kaggle=enable_kaggle,
        forbid_kaggle_competitions_submit=forbid_submit,
        force_kaggle_private=force_private,
        policy=policy,
        config_file=cfg_path,
    )


def save_config_dict(data: dict[str, Any], config_path: str | Path | None = None) -> Path:
    path = resolve_config_path(config_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return path


def init_config(config_path: str | Path | None = None, *, force: bool = False) -> Path:
    path = resolve_config_path(config_path)
    if path.exists() and not force:
        raise FileExistsError(f"Config file already exists at {path} (pass --force to overwrite)")
    return save_config_dict(default_config_template(), path)


def parse_config_key_value(key: str, raw_value: str) -> tuple[str, str | None, Any]:
    """Parse `<key>` or `policy.<key>` and coerce value with validation."""
    if key.startswith("policy."):
        pkey = key.split(".", 1)[1]
        if pkey not in DEFAULT_POLICY:
            valid = ", ".join(f"policy.{k}" for k in sorted(DEFAULT_POLICY))
            raise ValueError(f"Unknown policy key {key!r}. Valid policy keys: {valid}")
        val = (
            _parse_nonneg_int(raw_value, key)
            if pkey in POLICY_INT_KEYS
            else _parse_positive_float(raw_value, key)
        )
        return "policy", pkey, val

    if key not in CONFIG_SCHEMA:
        valid = ", ".join(sorted(CONFIG_SCHEMA)) + ", policy.<key>"
        raise ValueError(f"Unknown config key {key!r}. Valid keys: {valid}")

    kind = CONFIG_SCHEMA[key]["type"]
    stripped = raw_value.strip()
    if kind == "optional_path":
        if stripped.lower() in ("", "null", "none"):
            return key, None, None
        return key, None, stripped
    if kind == "bool":
        return key, None, _parse_bool(stripped, key)
    if kind == "list[str]":
        return key, None, _parse_str_list(stripped)
    if kind == "list[tier]":
        return key, None, list(_validate_tiers(_parse_str_list(stripped)))
    if not stripped:
        raise ValueError(f"{key!r} cannot be empty")
    return key, None, stripped


def set_config_value(key: str, raw_value: str, config_path: str | Path | None = None) -> tuple[Path, Any]:
    section, subkey, parsed = parse_config_key_value(key, raw_value)
    path = resolve_config_path(config_path)
    data = _read_config_file(path) if path.is_file() else default_config_template()
    if section == "policy" and subkey is not None:
        data.setdefault("policy", dict(DEFAULT_POLICY))[subkey] = parsed
    else:
        data[section] = parsed
    save_config_dict(data, path)
    load_config(path)
    return path, parsed


def unset_config_value(key: str, config_path: str | Path | None = None) -> Path:
    path = resolve_config_path(config_path)
    data = _read_config_file(path) if path.is_file() else {}
    if key.startswith("policy."):
        pkey = key.split(".", 1)[1]
        if pkey not in DEFAULT_POLICY:
            raise ValueError(f"Unknown policy key {key!r}")
        if isinstance(data.get("policy"), dict):
            data["policy"].pop(pkey, None)
    else:
        if key not in CONFIG_SCHEMA:
            raise ValueError(f"Unknown config key {key!r}")
        data.pop(key, None)
    return save_config_dict(data, path)


def add_protected_item(
    kind: str, value: str, config_path: str | Path | None = None
) -> tuple[Path, list[str]]:
    if kind not in ("protected_sessions", "protected_endpoints"):
        raise ValueError(f"Invalid protected kind: {kind!r}")
    cleaned = value.strip()
    if not cleaned:
        raise ValueError("Value must be non-empty")
    path = resolve_config_path(config_path)
    data = _read_config_file(path) if path.is_file() else default_config_template()
    items = list(dict.fromkeys(_parse_str_list(data.get(kind)) + [cleaned]))
    data[kind] = items
    save_config_dict(data, path)
    return path, items
