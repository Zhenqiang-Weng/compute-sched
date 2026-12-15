"""Unified Colab + Kaggle Compute Scheduler Daemon, CLI, and Stdio MCP Server.

Designed for safe multi-agent sharing across Antigravity, Codex CLI, OpenCode,
Claude Code, Cursor, and local scripts:
- Single daemon exclusively owns `colab-local-mcp` and Kaggle batch GPU/CPU caps.
- Cross-process file-locked, exFAT-safe state store (locks live on local temp dir).
- Configurable protected-session guardrails, private Kaggle enforcement, and
  hard prohibition of `kaggle competitions submit`.
"""

from __future__ import annotations

__all__ = ["__version__"]
__version__ = "1.2.0"
