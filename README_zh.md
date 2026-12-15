# compute-sched

[English](README.md) | [中文](README_zh.md)

一个**零第三方运行时依赖**的 Python 跨项目 **Google Colab + Kaggle GPU/CPU 统一算力调度守护进程**、CLI（`compute-sched`）与 Stdio **MCP Server**（`compute-sched-mcp`），专为 **Antigravity**、**Codex CLI**、**OpenCode**、**Claude Code**、**Cursor** 等多 Agent 并发安全共享算力而设计。

## 解决什么问题？

当多个 AI Agent 或多个项目同时提交远程 GPU 任务时：
- 直接并发调用 Colab 容易撞上配额冲突（`HTTP 412`）、泄漏空闲 VM 浪费 Compute Units（CCU），甚至误停其他会话。
- Kaggle 对并发 GPU 批处理有严格上限，且在 macOS 外置 exFAT 磁盘上容易混入 `._*` 文件导致打包失败。

`compute-sched` 通过单守护进程 + 跨进程文件锁状态库解决以上问题：
- **多客户端零冲突 MCP**：多个 Agent 可并发调用 `compute-sched-mcp`（仅操作带锁队列），由单个后台守护进程独占管理 [`colab-local-mcp`](https://github.com/Zhenqiang-Weng/colab-local-mcp) 和 `kaggle` CLI。
- **可配置 GPU 自动回退**：`backend="auto"` 按你配置的阶梯顺序尝试（默认 `L4 -> T4 -> G4 -> H100 -> A100`），内置分阶梯冷却退避、15 分钟保活、抢占自动重试、结果自动打包回传，以及 5 分钟空闲自动释放 VM。
- **安全护栏**：
  - 仅操作带 `owned_session_prefix`（默认 `usched-`）前缀的 Colab 会话，严格避开 `protected_sessions` / `protected_endpoints`。
  - 默认强制 Kaggle Kernel `is_private=true`，并在队列层和适配器层双层拦截 `kaggle competitions submit`。
  - 在干净临时目录中打包上传代码包与 Kaggle 目录（自动剔除 `.git`、`.venv`、`.env` 和 macOS `._*` 文件）。

## MCP 工具清单（6 个工具）

| 工具名 | 说明 |
| :--- | :--- |
| `sched_status` | 查看守护进程状态、当前托管 Colab 会话、冷却倒计时、排队/运行/近期完成任务（支持按 `project` 过滤） |
| `sched_submit_colab` | 提交 Colab 命令任务（`auto` 自动回退或指定 `colab_h100`/`colab_a100`/`colab_g4`/`colab_l4`/`colab_t4`/`colab_cpu`） |
| `sched_submit_kaggle` | 提交私有 Kaggle GPU（`2xT4`）或 CPU Kernel 任务（支持自动先推私有数据集） |
| `sched_job_detail` | 查看单个任务的完整元信息、状态、分配后端、错误与已下载文件列表 |
| `sched_job_logs` | 查看任务最新远程日志或已下载日志尾部 |
| `sched_cancel` | 立即取消排队任务，或通知守护进程停止运行中的托管任务 |

## 快速上手

### 1. 安装

```bash
uv tool install .
# 或 pip install .
```

### 2. 初始化与自定义配置

```bash
compute-sched config init
compute-sched config show

# 如 colab-local-mcp 或 kaggle 不在 PATH 中，可显式指定
compute-sched config set colab_mcp_bin /path/to/colab-local-mcp
compute-sched config set kaggle_bin /path/to/kaggle

# 自定义 backend="auto" 的 GPU 尝试顺序
compute-sched config set colab_auto_tiers colab_a100,colab_l4,colab_t4

# 调整并发数或空闲回收时间（会自动同步到运行中的 state.json）
compute-sched config set policy.max_colab_gpus 1
compute-sched config set policy.colab_idle_stop_minutes 5

# 保护不想被调度器触碰的个人 Colab 会话
compute-sched config protect-session my-interactive-session
```

### 3. 启动守护进程并接入 MCP

```bash
compute-sched daemon start --interval 20
compute-sched status

# 打印各客户端 MCP 配置片段
compute-sched mcp-config --client antigravity
compute-sched mcp-config --client codex
compute-sched mcp-config --client opencode
```

## 配置优先级与常用配置项

优先级（从高到低）：**CLI 参数（`--config`、`--sched-dir`）> 环境变量（`COMPUTE_SCHED_*`）> `~/.config/compute-sched/config.json` > 内置默认值**。

查看全部支持的配置键与策略键：

```bash
compute-sched config keys
```

也可在 `config.json` 中配置 `preferred_storage_roots`（例如 `["/Volumes/MySSD/compute-sched"]`），外接硬盘挂载时自动优先存储状态与大体积输出，拔出时自动回退到 `~/.local/state/compute-sched`。

## 测试

```bash
pytest -v
```

## 开源协议

[MIT](LICENSE)
