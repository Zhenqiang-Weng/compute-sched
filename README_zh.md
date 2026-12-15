# compute-sched

[English](README.md) | [中文](README_zh.md)

[![CI](https://github.com/Zhenqiang-Weng/compute-sched/actions/workflows/ci.yml/badge.svg)](https://github.com/Zhenqiang-Weng/compute-sched/actions/workflows/ci.yml) [![compute-sched MCP server](https://glama.ai/mcp/servers/Zhenqiang-Weng/compute-sched/badges/score.svg)](https://glama.ai/mcp/servers/Zhenqiang-Weng/compute-sched)

[![Indexed on TensorBlock MCP Index](https://mcp-index.tensorblock.co/v1/servers/github-zhenqiang-weng-compute-sched-45087e28/badge.svg)](https://www.tensorblock.co/mcp/servers/github-zhenqiang-weng-compute-sched-45087e28)

![compute-sched](docs/social-preview.png)

**零第三方运行时依赖的跨项目 Google Colab + Kaggle GPU/CPU 统一算力调度守护进程、CLI 与 Stdio MCP Server，让 Antigravity、Codex CLI、Claude Code、Cursor、OpenCode 等多个 AI Agent 并发安全共享远程 GPU，不撞配额、不泄漏空闲 VM。**

## 架构关系（先看一眼）

```text
AI 客户端（Antigravity / Codex / Claude Code / Cursor / OpenCode）
    └── compute-sched-mcp（只读写带锁队列，多客户端并发零冲突）
            └── compute-sched daemon（单后台守护进程独占执行）
                    ├── colab-local-mcp ──▶ Google Colab（L4/T4/G4/H100/A100/CPU）
                    └── kaggle CLI      ──▶ Kaggle（私有 2xT4 GPU / CPU，0 Colab CCU）
```

> 如果你只通过 `compute-sched` 排队跑 Colab 任务，只需安装并登录 [`colab-local-mcp`](https://github.com/Zhenqiang-Weng/colab-local-mcp) 即可，无需在 AI 客户端里重复挂载它。

## 60 秒快速上手

### 1. 一行安装（无需 clone）

需要 **Python `>= 3.11`**（零运行时依赖）：

```bash
uv tool install --python 3.12 git+https://github.com/Zhenqiang-Weng/compute-sched.git
```

按需准备至少一个后端（不强制两者都装）：
- **Colab 后端**：`uv tool install --python 3.12 git+https://github.com/Zhenqiang-Weng/colab-local-mcp.git && colab-local-mcp auth login`
- **Kaggle 后端**：`uv tool install kaggle`，并将 Token 放到 `~/.kaggle/kaggle.json`（`chmod 600`）

### 2. 启动后台守护进程并自检

```bash
compute-sched daemon ensure
compute-sched doctor
```

### 3. 一键接入 MCP 客户端（自动备份，安全幂等）

```bash
compute-sched install-mcp --client codex --dry-run
compute-sched install-mcp --client codex

# 支持 antigravity / claude / cursor / opencode
compute-sched install-mcp --client antigravity

# 可选：一键安装内置的 Antigravity SKILL.md
compute-sched install-skill
```

## 常用命令示例

```bash
# 提交 Colab 任务（默认不设任务超时上限；--start-daemon 可自动拉起守护进程）
compute-sched submit-colab \
  --job-id exp_01 \
  --project my-project \
  --backend auto \
  --bundle-dir ./src_pkg \
  --command "python3 run.py --out out/" \
  --out-dir ./runs/exp_01 \
  --start-daemon

# 查状态 / 诊断为什么还在排队 / 看日志 / 取消任务
compute-sched status --project my-project
compute-sched explain exp_01
compute-sched logs exp_01 --tail 80
compute-sched cancel exp_01
compute-sched daemon logs --tail 50
```

## 常见问题排查

| 现象 | 常见原因 | 解决方法 |
| :--- | :--- | :--- |
| 任务一直 `queued` | 守护进程未启动或 GPU 阶梯在冷却中 | 运行 `compute-sched explain <job_id>` 与 `compute-sched daemon ensure` |
| 找不到 `colab-local-mcp` | 未安装或不在 `PATH` | 运行 `compute-sched doctor --backend colab`，并用 `config set colab_mcp_bin` 指定路径 |
| 提示 `state.json` 损坏 | 磁盘写入中断 | 调度器会自动备份为 `state.json.corrupt.<ts>` 而不会静默清空队列 |

## 安全护栏与高可靠设计
- **非侵入式 dry-run**：`daemon run-once --dry-run` 严格只读规划，不修改 `state.json` 或消费 inbox。
- **零遗漏计费 VM**：`create_session` 返回后立即落盘跟踪，即使后续状态探测超时也不会漏记或重复多开。
- **取消状态强确认**：远程取消失败会标记 `cancel_unconfirmed`，绝不误报已取消；运行中的 Kaggle Kernel 不支持远程取消会明确报错提示。
- **保护个人会话**：`compute-sched config protect-session <name>` 实时生效，绝不触碰非 `usched-` 或受保护实例。

## 在 Glama 上浏览与测试

访问 [Glama MCP 服务器页面](https://glama.ai/mcp/servers/Zhenqiang-Weng/compute-sched) 即可：

- 浏览全部工具定义并查看质量评分
- 使用 [MCP Inspector](https://glama.ai/mcp/inspector) 在线检查工具结构

## 开源协议

[MIT](LICENSE)
