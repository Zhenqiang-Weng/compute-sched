"""Safe, idempotent MCP client registration and snippet rendering.

Supports:
  - Antigravity (`~/.gemini/config/mcp_config.json`)
  - Codex CLI (`$CODEX_HOME/config.toml` or `~/.codex/config.toml`)
  - Claude Code (`~/.claude.json`, plus native `claude mcp add` hint)
  - Cursor (`~/.cursor/mcp.json`)
  - OpenCode (`~/.config/opencode/opencode.json`, schema v2 `mcp.servers` and v1 `mcp`)

Safety invariants:
  - Resolves executables without dereferencing venv symlinks (`Path(sys.executable).parent`).
  - Never clobbers unrelated servers, custom env blocks, or comments in TOML files.
  - Creates a timestamped 0600 backup before modifying any existing config file.
  - Performs atomic writes (same-directory temp file + fsync + os.replace).
  - Refuses to overwrite an existing server with a different command unless `replace=True`.
  - No-op (zero writes, zero backups) when an identical registration already exists.
  - `--dry-run` performs zero filesystem mutations.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SUPPORTED_CLIENTS = ("antigravity", "codex", "opencode", "claude", "cursor")


def resolve_executable(
    binary_name: str,
    *,
    explicit: str | None = None,
    require_exists: bool = False,
) -> str:
    """Resolve an installed CLI/MCP executable reliably across venvs and GUI environments.

    Precedence:
    1. Explicit `--command` (validated executable if path or found on PATH).
    2. Sibling binary in `Path(sys.executable).parent` (preserving venv symlink!).
    3. `shutil.which(binary_name)`.
    4. Bare `binary_name` (or FileNotFoundError when `require_exists=True`).
    """
    if explicit is not None and explicit.strip():
        raw = explicit.strip()
        expanded = Path(raw).expanduser()
        has_sep = os.path.sep in raw or (os.path.altsep and os.path.altsep in raw) or raw.startswith(".")
        if has_sep:
            if expanded.is_file() and os.access(expanded, os.X_OK):
                return str(expanded.absolute())
            raise FileNotFoundError(f"Executable not found or not executable: {raw}")
        found = shutil.which(raw)
        if found and os.access(found, os.X_OK):
            return found
        raise FileNotFoundError(f"Executable not found on PATH: {raw}")

    # Do NOT call .resolve() on sys.executable: resolving a venv Python symlink drops .venv/bin!
    venv_bin = Path(sys.executable).parent / binary_name
    if venv_bin.is_file() and os.access(venv_bin, os.X_OK):
        return str(venv_bin.absolute())

    which_bin = shutil.which(binary_name)
    if which_bin and os.access(which_bin, os.X_OK):
        return which_bin

    if require_exists:
        raise FileNotFoundError(
            f"Could not locate executable {binary_name!r} in {Path(sys.executable).parent} or on PATH. "
            "Install the package first or pass --command /absolute/path/to/binary."
        )
    return binary_name


def _toml_quote(value: str) -> str:
    """Encode a string safely as a TOML basic string (JSON escaping is a strict subset)."""
    return json.dumps(value, ensure_ascii=False)


def _toml_key(name: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9_-]+", name):
        return name
    return _toml_quote(name)


def default_client_config_path(client: str) -> Path:
    home = Path.home()
    if client == "antigravity":
        gemini_dir = Path(os.environ.get("ANTIGRAVITY_GEMINI_DIR") or (home / ".gemini")).expanduser()
        return gemini_dir / "config" / "mcp_config.json"
    if client == "codex":
        codex_home = Path(os.environ.get("CODEX_HOME") or (home / ".codex")).expanduser()
        return codex_home / "config.toml"
    if client == "opencode":
        return home / ".config" / "opencode" / "opencode.json"
    if client == "claude":
        return home / ".claude.json"
    if client == "cursor":
        return home / ".cursor" / "mcp.json"
    raise ValueError(f"Unsupported client {client!r}. Choose from: {', '.join(SUPPORTED_CLIENTS)}")


def detect_opencode_schema(data: dict[str, Any] | None, requested: str = "auto") -> str:
    if requested in ("v1", "v2"):
        return requested
    if isinstance(data, dict):
        mcp = data.get("mcp")
        if isinstance(mcp, dict):
            has_servers = isinstance(mcp.get("servers"), dict)
            direct_entries = [k for k, v in mcp.items() if k != "servers" and isinstance(v, dict)]
            if has_servers and direct_entries:
                raise ValueError(
                    "Ambiguous OpenCode config: contains both `mcp.servers` (v2) and direct `mcp.<name>` (v1) entries. "
                    "Pass --schema v2 or --schema v1 explicitly."
                )
            if direct_entries and not has_servers:
                return "v1"
    return "v2"


def render_snippet(
    *,
    client: str,
    server_name: str,
    command: str,
    args: list[str] | None = None,
    env: dict[str, str] | None = None,
    opencode_schema: str = "v2",
    codex_startup_timeout_sec: int | None = None,
    codex_tool_timeout_sec: int | None = None,
) -> str:
    """Render a valid, properly escaped configuration snippet for the target MCP client."""
    eff_args = list(args or [])
    if client == "codex":
        lines = [
            f"[mcp_servers.{_toml_key(server_name)}]",
            f"command = {_toml_quote(command)}",
            f"args = [{', '.join(_toml_quote(a) for a in eff_args)}]",
        ]
        if codex_startup_timeout_sec is not None:
            lines.append(f"startup_timeout_sec = {int(codex_startup_timeout_sec)}")
        if codex_tool_timeout_sec is not None:
            lines.append(f"tool_timeout_sec = {int(codex_tool_timeout_sec)}")
        if env:
            lines.append(f"[mcp_servers.{_toml_key(server_name)}.env]")
            for k, v in sorted(env.items()):
                lines.append(f"{_toml_key(k)} = {_toml_quote(str(v))}")
        return "\n".join(lines) + "\n"

    if client == "opencode":
        entry: dict[str, Any] = {
            "type": "local",
            "command": [command, *eff_args],
        }
        if env:
            entry["environment"] = dict(env)
        if opencode_schema == "v1":
            payload: dict[str, Any] = {"mcp": {server_name: entry}}
        else:
            payload = {"mcp": {"servers": {server_name: entry}}}
        return json.dumps(payload, indent=2, ensure_ascii=False)

    entry_std: dict[str, Any] = {"command": command, "args": eff_args}
    if env:
        entry_std["env"] = dict(env)
    return json.dumps({"mcpServers": {server_name: entry_std}}, indent=2, ensure_ascii=False)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())
    if path.exists():
        try:
            os.chmod(tmp, path.stat().st_mode & 0o777)
        except OSError:
            pass
    os.replace(tmp, path)


def _create_backup(path: Path) -> Path:
    ts = time.strftime("%Y%m%d-%H%M%S")
    backup = path.with_name(f"{path.name}.bak.{ts}.{os.getpid()}")
    backup.write_bytes(path.read_bytes())
    try:
        os.chmod(backup, 0o600)
    except OSError:
        pass
    return backup


def _toml_section_bounds(lines: list[str], server_name: str) -> tuple[int, int] | None:
    """Locate the line span [start, end) of `[mcp_servers.<name>]` (and optional `.env` subtable)."""
    key_plain = f"mcp_servers.{server_name}"
    key_quoted = f"mcp_servers.{_toml_quote(server_name)}"
    header_re = re.compile(r"^\s*\[([^\]]+)\]\s*(?:#.*)?$")
    start: int | None = None
    for idx, line in enumerate(lines):
        m = header_re.match(line)
        if not m:
            continue
        hdr = m.group(1).strip()
        if start is None:
            if hdr in (key_plain, key_quoted):
                start = idx
        else:
            if hdr in (f"{key_plain}.env", f"{key_quoted}.env"):
                continue
            return start, idx
    if start is not None:
        return start, len(lines)
    return None


@dataclass(frozen=True)
class ClientInstallResult:
    ok: bool
    action: str  # created | updated | unchanged | removed | dry_run | conflict | not_found
    client: str
    server_name: str
    config_path: str
    backup_path: str | None = None
    preview: str | None = None
    existing: Any = None
    proposed: Any = None
    next_step: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v is not None or k in ("ok", "action")}


def install_mcp_client(
    *,
    client: str,
    server_name: str,
    command: str,
    args: list[str] | None = None,
    env: dict[str, str] | None = None,
    config_path: str | Path | None = None,
    opencode_schema: str = "auto",
    codex_startup_timeout_sec: int | None = None,
    codex_tool_timeout_sec: int | None = None,
    replace: bool = False,
    dry_run: bool = False,
) -> ClientInstallResult:
    """Safely register an MCP server into a local client's configuration file."""
    if client not in SUPPORTED_CLIENTS:
        raise ValueError(f"Unsupported client {client!r}. Choose from: {', '.join(SUPPORTED_CLIENTS)}")
    target = Path(config_path).expanduser() if config_path else default_client_config_path(client)
    eff_args = list(args or [])

    if target.is_symlink():
        raise ValueError(f"Refusing to modify symlinked config file: {target}")

    if client == "codex":
        return _install_codex_toml(
            target=target,
            server_name=server_name,
            command=command,
            args=eff_args,
            env=env,
            startup_timeout_sec=codex_startup_timeout_sec,
            tool_timeout_sec=codex_tool_timeout_sec,
            replace=replace,
            dry_run=dry_run,
        )

    return _install_json_client(
        client=client,
        target=target,
        server_name=server_name,
        command=command,
        args=eff_args,
        env=env,
        opencode_schema=opencode_schema,
        replace=replace,
        dry_run=dry_run,
    )


def _install_json_client(
    *,
    client: str,
    target: Path,
    server_name: str,
    command: str,
    args: list[str],
    env: dict[str, str] | None,
    opencode_schema: str,
    replace: bool,
    dry_run: bool,
) -> ClientInstallResult:
    existed = target.is_file()
    orig_bytes = target.read_bytes() if existed else b""
    orig_digest = hashlib.sha256(orig_bytes).hexdigest()

    if existed:
        try:
            data = json.loads(orig_bytes.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"Existing config file {target} is not valid JSON (or contains JSONC comments): {exc}. "
                "Refusing to overwrite; use `mcp-config` to copy the snippet manually."
            ) from exc
        if not isinstance(data, dict):
            raise ValueError(f"Existing config file {target} must contain a JSON object")
    else:
        data = {}

    if client == "opencode":
        schema = detect_opencode_schema(data, opencode_schema)
        proposed: dict[str, Any] = {"type": "local", "command": [command, *args]}
        if env:
            proposed["environment"] = dict(env)
        mcp_root = data.setdefault("mcp", {})
        if not isinstance(mcp_root, dict):
            raise ValueError(f"Unexpected non-object 'mcp' key in {target}")
        if schema == "v1":
            container = mcp_root
        else:
            container = mcp_root.setdefault("servers", {})
            if not isinstance(container, dict):
                raise ValueError(f"Unexpected non-object 'mcp.servers' key in {target}")
    else:
        proposed = {"command": command, "args": args}
        if env:
            proposed["env"] = dict(env)
        container = data.setdefault("mcpServers", {})
        if not isinstance(container, dict):
            raise ValueError(f"Unexpected non-object 'mcpServers' key in {target}")

    existing = container.get(server_name)
    if existing == proposed:
        return ClientInstallResult(
            ok=True,
            action="unchanged",
            client=client,
            server_name=server_name,
            config_path=str(target),
            existing=existing,
            next_step=f"Already registered in {target}. Reload {client} if it has not picked up the server yet.",
        )

    if existing is not None and not replace:
        return ClientInstallResult(
            ok=False,
            action="conflict",
            client=client,
            server_name=server_name,
            config_path=str(target),
            existing=existing,
            proposed=proposed,
            error=(
                f"Server {server_name!r} already exists in {target} with a different configuration. "
                "Re-run with --replace to overwrite (a backup will be created automatically)."
            ),
        )

    # Preserve custom env fields if replacing and caller didn't pass env
    if isinstance(existing, dict) and not env:
        for env_key in ("env", "environment"):
            if env_key in existing and env_key not in proposed:
                proposed[env_key] = existing[env_key]

    container[server_name] = proposed
    rendered = json.dumps(data, indent=2, ensure_ascii=False) + "\n"

    if dry_run:
        return ClientInstallResult(
            ok=True,
            action="dry_run",
            client=client,
            server_name=server_name,
            config_path=str(target),
            existing=existing,
            proposed=proposed,
            preview=json.dumps({server_name: proposed}, indent=2, ensure_ascii=False),
            next_step=f"Re-run without --dry-run to write {target}.",
        )

    if existed and hashlib.sha256(target.read_bytes()).hexdigest() != orig_digest:
        raise RuntimeError(f"Config file {target} changed concurrently; please retry.")

    backup_path = str(_create_backup(target)) if existed else None
    _atomic_write_text(target, rendered)
    return ClientInstallResult(
        ok=True,
        action="updated" if existed else "created",
        client=client,
        server_name=server_name,
        config_path=str(target),
        backup_path=backup_path,
        proposed=proposed,
        next_step=f"Reload or restart {client} to activate MCP server '{server_name}'.",
    )


def _install_codex_toml(
    *,
    target: Path,
    server_name: str,
    command: str,
    args: list[str],
    env: dict[str, str] | None,
    startup_timeout_sec: int | None,
    tool_timeout_sec: int | None,
    replace: bool,
    dry_run: bool,
) -> ClientInstallResult:
    existed = target.is_file()
    orig_text = target.read_text(encoding="utf-8") if existed else ""
    orig_digest = hashlib.sha256(orig_text.encode("utf-8")).hexdigest()

    # Validate existing TOML syntax when tomllib is available (Python >=3.11)
    if existed:
        try:
            import tomllib

            tomllib.loads(orig_text)
        except ImportError:
            pass
        except Exception as exc:
            raise ValueError(
                f"Existing Codex TOML file {target} failed to parse: {exc}. "
                "Refusing to modify; use `mcp-config --client codex` instead."
            ) from exc

    block = render_snippet(
        client="codex",
        server_name=server_name,
        command=command,
        args=args,
        env=env,
        codex_startup_timeout_sec=startup_timeout_sec,
        codex_tool_timeout_sec=tool_timeout_sec,
    ).rstrip("\n")

    lines = orig_text.splitlines()
    bounds = _toml_section_bounds(lines, server_name)
    existing_block: str | None = None
    if bounds is not None:
        s, e = bounds
        existing_block = "\n".join(lines[s:e]).strip()
        if existing_block == block.strip():
            return ClientInstallResult(
                ok=True,
                action="unchanged",
                client="codex",
                server_name=server_name,
                config_path=str(target),
                existing=existing_block,
                next_step=f"Already registered in {target}. Restart Codex CLI to reload if needed.",
            )
        if not replace:
            return ClientInstallResult(
                ok=False,
                action="conflict",
                client="codex",
                server_name=server_name,
                config_path=str(target),
                existing=existing_block,
                proposed=block,
                error=(
                    f"Server {server_name!r} already exists in {target} with a different configuration. "
                    "Re-run with --replace to overwrite (comments in the rest of the file will be preserved)."
                ),
            )
        new_lines = lines[:s] + block.splitlines() + ([""] if e < len(lines) else []) + lines[e:]
        new_text = "\n".join(new_lines).rstrip("\n") + "\n"
    else:
        sep = "\n\n" if orig_text.strip() else ""
        new_text = orig_text.rstrip() + sep + block + "\n"

    # Validate resulting TOML before touching disk
    try:
        import tomllib

        tomllib.loads(new_text)
    except ImportError:
        pass
    except Exception as exc:
        raise RuntimeError(f"Generated invalid TOML for {target}: {exc}") from exc

    if dry_run:
        return ClientInstallResult(
            ok=True,
            action="dry_run",
            client="codex",
            server_name=server_name,
            config_path=str(target),
            existing=existing_block,
            preview=block,
            next_step=f"Re-run without --dry-run to write {target}.",
        )

    if existed and hashlib.sha256(target.read_text(encoding="utf-8").encode("utf-8")).hexdigest() != orig_digest:
        raise RuntimeError(f"Config file {target} changed concurrently; please retry.")

    backup_path = str(_create_backup(target)) if existed else None
    _atomic_write_text(target, new_text)
    return ClientInstallResult(
        ok=True,
        action="updated" if existed else "created",
        client="codex",
        server_name=server_name,
        config_path=str(target),
        backup_path=backup_path,
        preview=block,
        next_step=f"Restart Codex CLI to activate MCP server '{server_name}'.",
    )


def uninstall_mcp_client(
    *,
    client: str,
    server_name: str,
    config_path: str | Path | None = None,
    dry_run: bool = False,
) -> ClientInstallResult:
    """Safely remove only the targeted MCP server registration from a client's config."""
    if client not in SUPPORTED_CLIENTS:
        raise ValueError(f"Unsupported client {client!r}. Choose from: {', '.join(SUPPORTED_CLIENTS)}")
    target = Path(config_path).expanduser() if config_path else default_client_config_path(client)
    if not target.is_file():
        return ClientInstallResult(
            ok=True,
            action="not_found",
            client=client,
            server_name=server_name,
            config_path=str(target),
        )
    if target.is_symlink():
        raise ValueError(f"Refusing to modify symlinked config file: {target}")

    if client == "codex":
        orig_text = target.read_text(encoding="utf-8")
        lines = orig_text.splitlines()
        bounds = _toml_section_bounds(lines, server_name)
        if bounds is None:
            return ClientInstallResult(
                ok=True,
                action="not_found",
                client="codex",
                server_name=server_name,
                config_path=str(target),
            )
        s, e = bounds
        removed = "\n".join(lines[s:e]).strip()
        new_lines = lines[:s] + lines[e:]
        new_text = "\n".join(new_lines).strip()
        new_text = (new_text + "\n") if new_text else ""
        if dry_run:
            return ClientInstallResult(
                ok=True,
                action="dry_run",
                client="codex",
                server_name=server_name,
                config_path=str(target),
                existing=removed,
            )
        backup_path = str(_create_backup(target))
        _atomic_write_text(target, new_text)
        return ClientInstallResult(
            ok=True,
            action="removed",
            client="codex",
            server_name=server_name,
            config_path=str(target),
            backup_path=backup_path,
        )

    orig_bytes = target.read_bytes()
    data = json.loads(orig_bytes.decode("utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Existing config file {target} must contain a JSON object")

    found_entry: Any = None
    if client == "opencode":
        mcp = data.get("mcp")
        if isinstance(mcp, dict):
            if isinstance(mcp.get("servers"), dict) and server_name in mcp["servers"]:
                found_entry = mcp["servers"].pop(server_name)
            elif server_name in mcp:
                found_entry = mcp.pop(server_name)
    else:
        servers = data.get("mcpServers")
        if isinstance(servers, dict) and server_name in servers:
            found_entry = servers.pop(server_name)

    if found_entry is None:
        return ClientInstallResult(
            ok=True,
            action="not_found",
            client=client,
            server_name=server_name,
            config_path=str(target),
        )
    if dry_run:
        return ClientInstallResult(
            ok=True,
            action="dry_run",
            client=client,
            server_name=server_name,
            config_path=str(target),
            existing=found_entry,
        )
    backup_path = str(_create_backup(target))
    _atomic_write_text(target, json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    return ClientInstallResult(
        ok=True,
        action="removed",
        client=client,
        server_name=server_name,
        config_path=str(target),
        backup_path=backup_path,
    )
