# 个人模块  — B1 Agent Runtime + Web 前后端

---

## 1. 模块概述

### 1.1 模块名称

`B1 Agent Runtime + Web 前后端`

### 1.2 模块说明

本模块是 B 方向的**核心调度层 + 用户交互层**，负责：

- **B1 Runtime**：协调 B3（工具执行）、B4（LLM 推理）、B5（记忆系统）完成单轮/多轮 Agent 对话循环
- **B1 Web API**：提供 FastAPI 异步 REST 接口，支撑前端实时对话、批量任务、记忆管理、历史压缩
- **B1 Web 前端**：对话界面 + 模型/模式切换 + 规划确认卡片 + Token 统计 + 批量任务面板

模块在项目中的位置：

```
用户 (浏览器)
    ↓ HTTP (FastAPI)
Web API (agent_api.py)
    ↓ asyncio.to_thread
Runtime (b1_agent_runtime.py)
    ↓ 调用
B3 工具层 ←→ B4 LLM 推理 ←→ B5 记忆系统
```

**主要输入**：用户自然语言消息（通过 Web 或 API）
**主要输出**：Agent 最终回答 + 工具调用过程 + Token 统计

### 1.3 完成情况概览

| 类型 | 完成情况 |
|---|---|
| 基础要求 | ✅ 单轮 Agent 循环（LLM→工具→LLM→答案）、记忆注入与检索、批量任务、FastAPI 异步接口 |
| 进阶要求 | ✅ 多轮规划-执行模式（用户确认卡片）、对话中实时切换模型、Session 累积 Token 统计、历史压缩摘要、KV 混合记忆检索展示 |
| 可独立运行的演示 | `python agent_api.py` 启动后访问 `http://localhost:8000` |
| 与团队系统集成情况 | Web API 是 B 方向的完整入口；B2 技能发现、B3/B4/B5 模块均被 B1 Runtime 调用；批量任务可独立提交 |

---

## 2. 环境、模型与数据依赖

### 2.1 运行环境

| 项目 | 要求 |
|---|---|
| Python 版本 | 3.10+ |
| 必要依赖 | fastapi, uvicorn, pydantic, pyyaml, openai, transformers, torch（本地 Qwen）|
| 是否需要模型 | 需要（本地 Qwen 或 DeepSeek API）|
| 是否需要 GPU | 可选（本地 Qwen 需要 GPU；DeepSeek API 模式不需要）|
| 是否需要外部数据集 | 不需要 |

### 2.2 模型依赖

| 模型 | 来源 | 项目内相对路径 | 用途 |
|---|---|---|---|
| Qwen3.5-4B | 本地已有 | `/home/czc/agent/Qwen3.5-4B` | 默认本地推理后端 |
| deepseek-v4-flash | API | `configs/model.yaml` 配置 | 云端推理（轻量任务）|
| deepseek-v4-pro | API | `configs/model.yaml` 配置 | 云端推理（复杂任务）|

```bash
# DeepSeek 模式不需要下载，只需在 configs/model.yaml 配置 api_key
# Qwen 本地模型需要提前放到指定路径
```

### 2.3 数据集或样例数据依赖

| 数据或文件 | 来源 | 项目内相对路径 | 用途 |
|---|---|---|---|
| batch_input.json | 项目自带 | `data/batchTask/` | 批量任务示例 |
| agent_intro.txt | 项目自带 | `data/docs/` | 工具调用测试文档 |
| memory.yaml | 项目自带 | `configs/memory.yaml` | 记忆系统配置 |

### 2.4 安装步骤

```bash
# 创建虚拟环境
python -m venv agent && source agent/bin/activate

# 安装依赖
pip install fastapi uvicorn pydantic pyyaml openai transformers torch

# 启动 Web 服务
cd agent && python agent_api.py
# 浏览器访问 http://localhost:8000
```

---

## 3. 文件结构与接口边界

### 3.1 文件结构

```text
agent/
├── agent_api.py              # FastAPI Web 入口（异步 HTTP + polling）
├── agent_chat.html           # 前端对话界面（原生 HTML/JS）
├── code/
│   ├── b1_agent_runtime.py   # ★ 核心调度层（单轮循环、批量、压缩）
│   ├── b3_tool_layer.py      # B3 工具执行
│   ├── b4_local_agent_llm.py # B4 LLM 推理
│   ├── b5_memory.py          # B5 记忆系统
│   └── common/               # 公共工具库
├── configs/
│   ├── model.yaml            # 模型配置（本地 Qwen + DeepSeek）
│   ├── tools.yaml            # 工具定义
│   └── memory.yaml           # 记忆配置
├── data/
│   ├── batchTask/            # 批量任务 JSON
│   └── docs/                 # 工具调用测试文档
└── outputs/
    ├── sessions/             # 对话持久化（CLI & Web 共享）
    ├── batch/                # 批量任务结果
    ├── format_converter_files/ # 格式转换输出
    └── read_and_convert/     # 读取转换输出
```

### 3.2 接口边界

| 类型 | 来源 / 去向 | 数据格式 | 说明 |
|---|---|---|---|
| 输入 | Web 前端 / API 调用 | JSON `{user_input, model_name, mode}` | 用户消息 + 模型 + 模式选择 |
| 输出 | Web 前端 | SSE 流式事件（JSON） | llm_start / tool_call / tool_result / final_answer / done |
| 输入 | B5 记忆检索 | 对话 history | 每轮动态检索相关记忆注入 system prompt |
| 输出 | B5 记忆保存 | Markdown | 成功对话后自动存档 |
| 输入 | B4 LLM 推理 | messages + tools_schema | 一次完整对话上下文 |
| 输出 | B3 工具执行 | tool_calls 列表 | 模型请求的工具调用 |
| 输出 | 前端 polling | task_id + events 增量 | 批量任务进度 |

---

## 4. 基础要求实现与演示

### 4.1 基础功能说明

本模块完成了 PPT Slide 8 规定的全部基础要求：

1. **接收一个用户问题**：通过 CLI 读取 `runtime_input.json`，支持单个用户问题的输入
2. **调用 B5 获取全局 memory 与用户所选 memory**：`load_memory()` 按 ID 加载对话记忆 + 全局记忆
3. **构造初始 messages**：将 system prompt、memory context、用户输入拼接为 `[SystemMessage, HumanMessage]`
4. **调用 B3 获取 tools_schema**：`get_tools_schema()` 从 `tools.yaml` 加载工具说明，传给 B4 完成工具绑定
5. **调用 B4 获得 AIMessage**：`generate_ai_message()` 解析模型输出，判断是否包含 tool_calls
6. **闭环工具执行**：支持至少一次 "LLM → Tool → LLM" 闭环，`max_turns` 限制轮次避免死循环
7. **消息角色说明**：
   - SystemMessage：系统提示词 + memory 注入
   - HumanMessage：用户输入
   - AIMessage：LLM 输出（含 tool_calls 或最终 content）
   - ToolMessage：工具执行结果

### 4.2 基础功能实现路径

| 文件 / 函数 / 脚本 | 作用 |
|---|---|
| `b1_agent_runtime.py:run_agent` | ★ 基础入口：读 JSON → 构造 messages → Agent 循环 → 保存结果 |
| `b1_agent_runtime.py:_validate_runtime_input` | 校验输入 JSON 格式 |
| `b5_memory.py:load_memory` | 按 ID + 全局标志加载记忆文档 |
| `b3_tool_layer.py:get_tools_schema` | 读取 tools.yaml 生成 tools_schema |
| `b4_local_agent_llm.py:generate_ai_message` | 调用 LLM 生成 AIMessage |
| `b3_tool_layer.py:execute_tool_calls` | 执行工具调用，返回 ToolMessage |

流程（对齐 PPT Slide 9）：

```text
读取 runtime_input.json → 读取 system prompt
    ↓
调用 B5 获取 memory → 合并 memory context 到 system prompt
    ↓
构造初始 messages = [SystemMessage, HumanMessage]
    ↓
调用 B3 获取 tools_schema → 传给 B4 绑定工具
    ↓
调用 B4 LLM → 判断 AIMessage：
    ├─ 有 tool_calls → 调用 B3 执行工具 → ToolMessage 追加到 messages → 再次调用 B4
    └─ 无 tool_calls → final_answer
    ↓
保存 messages.json、trace.json、final_answer.md
    ↓
可选调用 B5 保存本轮对话记忆
```

### 4.3 基础功能输入格式与样例

`runtime_input.json` 输入格式：

| 字段 | 类型 | 是否必需 | 说明 |
|---|---|---|---|
| `conversation_id` | string | 是 | 会话 ID |
| `user_input` | string | 是 | 用户问题 |
| `system_prompt_path` | string | 是 | 系统提示词路径 |
| `selected_memory_ids` | list[string] | 否 | 选中的记忆文档 ID |
| `use_global_memory` | bool | 否 | 是否加载全局记忆 |
| `toolset` | string | 是 | 工具集名 |
| `max_turns` | int | 是 | 最大工具调用轮次 |
| `save_memory` | string | 是 | 记忆保存类型：none / conversation / global |

样例输入：

| 样例文件 | 用途 |
|---|---|
| `cli_io/baseline_input.json` | 基础单轮演示输入 |

### 4.4 基础功能演示命令

```bash
cd agent/code
python b1_agent_runtime.py \
  --input ../cli_io/baseline_input.json \
  --tools_config ../configs/tools.yaml \
  --memory_config ../configs/memory.yaml \
  --model_config ../configs/model.yaml \
  --llm_mode prompt_json \
  --outdir ../cli_io/results/baseline
```

说明该命令运行后应该观察什么现象：

- 终端打印 `user_input` 和 `content: xxx`（最终回答）
- 生成 `cli_io/results/baseline/messages.json`（完整消息序列）
- 生成 `cli_io/results/baseline/trace.json`（运行 trace，含每轮 tool_calls）
- 生成 `cli_io/results/baseline/final_answer.md`（最终回答）
- 如使用 mock 模式，还会生成 `tool_messages.json`、`tool_call_log.jsonl`

### 4.5 基础功能输出格式

| 输出文件 | 格式 | 说明 |
|---|---|---|
| `messages.json` | JSON | 完整消息序列（System + Human + AI + Tool）|
| `trace.json` | JSON | 运行 trace（每轮的 ai_message + tool_messages + latency）|
| `final_answer.md` | Markdown | Agent 最终回答 |
| `tool_messages.json` | JSON | 所有工具执行结果 |
| `tool_call_log.jsonl` | JSONL | 工具调用日志（时间、参数、结果）|
| `runtime_log.jsonl` | JSONL | 运行总览（状态、轮次、耗时）|

### 4.6 基础功能结果截图

个人演示运行后终端输出：

![B1 基础运行截图](picture/B1基础.png)

---

## 5. 进阶要求实现与演示

### 5.1 选择的进阶要求

| 进阶要求 | 是否完成 | 对应文件 / 函数 | 简要说明 |
|---|---|---|---|
| 多轮用户输入 + 多次 tool_calls 循环 | ✅ | Web API + CLI REPL | 前端 polling 或终端实时输出，均支持多轮累积 |
| 断点续跑（Session 恢复）| ✅ | `save_session` / `list_sessions` / `load_session` | 共享 `outputs/sessions/`，Web/CLI 互通恢复 |
| 批量任务运行 | ✅ | `run_batch_tasks` + Web 📋 + CLI `/batchtask` | 串行列执行，结果保存 `outputs/batch/` |
| 历史消息压缩为摘要 | ✅ | `_compress_messages()` + Web 按钮 + CLI `/compress` | LLM 把旧对话压成摘要存回 system，两端逻辑对齐 |
| system prompt 模板切换 | ✅ | `_handle_command`(/switch /add) + Web 下拉框 | 对话中实时切换模板或追加约束 |
| 规划-执行模式（Plan-Execute）| ✅ | `plan_execute` 模式 + 前端确认卡片 | planning phase 暂停，用户确认后才执行工具 |
| 对话中实时切换模型 | ✅ | `update_session_config` + 前端下拉框 | Qwen3.5-4B ↔ DeepSeek flash/pro |
| Token 统计 + KV 记忆检索 | ✅ | 前端侧栏 + `_do_search` | 累积 Token 展示 + 关键词/向量分数 |

**扩展功能**：Web 可视化交互界面（`agent_chat.html`）—— 流式展示 + 规划卡片 + 批量任务 + 记忆管理面板；CLI REPL 内置命令（`/compress` `/resume` `/switch` `/add` `/batchtask` 等）

### 5.2 进阶功能 1：多轮对话

#### 功能说明

基础 CLI 仅支持单轮问题。Web 版本和 CLI REPL 都实现了真正的多轮对话：每条消息触发一次独立的 `run_single_turn`，messages 列表持续累积。

- **Web 版**：前端通过 polling 流式展示 LLM 思考过程和工具调用结果
- **CLI 版**：终端直接对话，支持 `/switch`、`/add`、`/compress`、`/resume`、`/batchtask` 等内置命令

#### 实现路径

| 文件 / 函数 / 脚本 | 作用 |
|---|---|
| `agent_api.py:post_message` | 接收用户消息，创建异步 task，立即返回 task_id |
| `agent_api.py:_run_turn` | 后台线程池调 run_single_turn，累积 token，持久化 session |
| `agent_api.py:poll_session` | 前端轮询读取增量事件（llm_start / tool_result / final_answer）|
| `agent_chat.html` | 发送消息 + polling + 渲染工具调用/结果 |
| `b1_agent_runtime.py:run_single_turn` | 核心循环：LLM → 解析 → 执行工具 → 再次 LLM → 直到得到答案 |
| `b1_agent_runtime.py:run_repl` | ★ CLI REPL 主循环：读取 stdin → 命令/问题 → 自动保存 session |
| `b1_agent_runtime.py:_handle_command` | 内置命令处理：/switch /add /compress /resume /batchtask 等 |

流程（Web）：

```text
用户发送消息 → POST /api/sessions/{sid}/messages
    ↓ asyncio.create_task
_run_turn() → asyncio.to_thread(run_single_turn)
    ↓ while True 循环
    ├── B4.generate_ai_message(messages, tools_schema) → LLM 响应
    ├── 有 tool_calls → B3.execute_tool_calls() → 结果回传 messages
    └── 无 tool_calls → final_answer → break
    ↓
返回 {status, final_answer, token_stats, turns}
    ↓
前端 polling 读到 done 事件 → 渲染最终回答 → 恢复输入框
```

流程（CLI）：

```text
启动 REPL → 创建 session → 打印命令清单
    ↓
[you] 输入消息或 /命令
    ├── 普通消息 → run_single_turn → 打印回答 → 自动保存 session.json
    └── /命令 → _handle_command → 执行（如 /compress 压缩历史）
    ↓
/quit → 保存 session → 退出
```

#### 演示命令

```bash
# Web
cd agent && python agent_api.py
# 浏览器打开 http://localhost:8000
# 输入 "计算 (100 + 200) * 3" → 观察计算器工具调用和最终回答

# CLI REPL
cd agent/code && python b1_agent_runtime.py --mode advanced_repl
# [you] 你好
# [agent] 你好！有什么我可以帮助你的吗？
# [you] 计算 (100 + 200) * 3
# [agent] 900
```

#### 输出格式

| 输出文件 / 返回字段 | 格式 | 说明 |
|---|---|---|
| HTTP response | JSON `{task_id, status}` | 立即返回，前端拿 task_id 去 polling |
| polling events | JSON array | 流式事件：llm_start / llm_end / tool_call_start / tool_result / final_answer / done |
| `outputs/sessions/{sid}/session.json` | JSON | 持久化对话历史 + Token 统计 |

#### 示例图片

**Web 版：**

![B1 多轮对话截图](picture/b1多轮对话.png)

**CLI 版：**

![B1 CLI 多轮对话](picture/b1CLI多轮对话.png)

### 5.3 进阶功能 2：断点续跑与 Session 恢复

#### 功能说明

Agent 运行过程中如果中断（Ctrl+C / 崩溃），可以恢复对话状态继续执行，避免重复推理。

- **Web 版**：服务启动时自动扫描 `outputs/sessions/` 恢复历史 session，前端可选历史会话继续
- **CLI 版**：每轮对话自动保存 session，支持 `--resume` 启动恢复或在 REPL 内 `/resume` 交互式切换

#### 实现路径

| 文件 / 函数 / 脚本 | 作用 |
|---|---|
| `b1_agent_runtime.py:save_session` | 按 session_id 分目录写入 `outputs/sessions/{sid}/session.json` |
| `b1_agent_runtime.py:load_session` | 读取 session → 补齐字段（兼容 Web/CLI 旧 session）|
| `b1_agent_runtime.py:list_sessions` | 扫描 session 目录 → 返回摘要列表（按更新时间倒序）|
| `b1_agent_runtime.py:_resume_session_interactive` | CLI 交互式选择历史 session |
| `agent_api.py:_load_sessions_from_disk` | 服务启动时委托 list_sessions 恢复内存 |
| CLI `/resume` 命令 | REPL 内无需退出即可切换到任意历史 session |

**关键设计**：CLI 和 Web 共享同一 `outputs/sessions/` 目录和同一 session 格式（字段超集），在 Web 开的 session CLI 也能 `/resume`，反之亦然。

#### 演示命令

```bash
# CLI 启动时恢复（交互式选择）
python code/b1_agent_runtime.py --mode advanced_repl --resume

# CLI REPL 内切换 session
[you] /resume
#   1. [abc12345]  msgs=5  updated=2026-07-14T00:11:32
#   select [0-1]: 1

# Web：重启服务 → 前端显示历史会话列表 → 点击继续
```

#### 示例图片

**Web 恢复（启动自动加载）：**

![B1 进阶 checkpoint](picture/b1进阶checkpoint保存.png)

**CLI 恢复（/resume 命令）：**

![B1 CLI checkpoint 恢复](picture/b1CLIcheckpoint恢复.png)

### 5.4 进阶功能 3：批量任务运行

#### 功能说明

读取一个包含多个独立问题的 JSON 文件，串行执行每个任务，逐条返回结果。

- **Web 版**：前端 📋 面板 → 选文件 → 后台执行 → 绿灯/红灯逐条显示
- **CLI 版**：REPL 内 `/batchtask` 命令 → 自动列出 `data/batchTask/` 下所有 JSON → 选一个执行 → 结果保存到 `outputs/batch/`

#### 实现路径

| 文件 / 函数 / 脚本 | 作用 |
|---|---|
| `b1_agent_runtime.py:run_batch_tasks` | ★ 核心函数：遍历任务列表 → 独立 messages → run_single_turn |
| `b1_agent_runtime.py:_handle_batchtask_command` | ★ CLI /batchtask：列文件 → 选 → 执行 → 保存 JSON |
| `agent_api.py:batch / _run_batch` | Web 入口：接收任务列表 → 后台执行 → polling 返回结果 |
| `agent_chat.html` 📋 按钮 | 前端批量任务面板 |
| `data/batchTask/` | 批处理 JSON 输入目录 |
| `outputs/batch/` | 执行结果输出目录（文件名带时间戳）|

#### 输入格式

```json
{
  "tasks": [
    {"task_id": "task_01", "user_input": "计算 (23 * 17 + 9)"},
    {"task_id": "task_02", "user_input": "读取 docs/agent_intro.txt"}
  ],
  "shared_defaults": {"model_name": "deepseek-v4-flash"}
}
```

#### 演示命令

```bash
# CLI REPL 内执行
[you] /batchtask
#   1. batch_input.json  (3 tasks)
#   select (empty to cancel): 1
# [batch] === task_01 === status: success  final_answer: 320
# [batch] === task_02 === status: success  final_answer: ...
#   result saved to outputs/batch/batch_input_2026-07-14T00-34-56.json

# Web 批量：浏览器 → 点击 📋 → 选择 batch_input.json → 开始执行
```

#### 示例图片

**Web 版：**

![B1 进阶批量任务](picture/b1进阶批量任务.png)

**CLI 版（/batchtask）：**

![B1 CLI 批量任务](picture/b1CLI批量任务.png)

### 5.5 进阶功能 4：历史压缩摘要

#### 功能说明

当对话轮次增多，messages 列表越来越长，会占用大量 Token 甚至超出模型窗口。压缩功能把旧消息喂给 LLM，生成一段摘要存回 system，大幅缩减上下文长度。

- **Web 版**：前端侧栏"压缩历史"按钮 → 异步执行 → 消息区变成一条摘要
- **CLI 版**：`/compress` 命令 → 实时压缩 → 打印摘要内容

#### 实现路径

| 文件 / 函数 / 脚本 | 作用 |
|---|---|
| `b1_agent_runtime.py:_compress_messages` | ★ 主函数：解析 system 分段 → 格式化旧消息 → 合并旧摘要 → 重建单个 system |
| `b1_agent_runtime.py:_summarise_messages_with_model` | 调 B4(Qwen) 生成摘要，重试 3 次 |
| `agent_api.py:_run_compress` | Web 版压缩（委托同一个 _compress_messages）|
| CLI `/compress` 命令 | REPL 内手动触发，压缩完显示摘要内容 |

**对齐说明**：CLI 和 Web 共用同一个 `_compress_messages` 核心函数，压缩逻辑完全一致（system 分段解析、旧摘要合并、畸形 assistant 过滤），保证两端对相同历史消息产出相同结果。默认 `compress_keep_last=0`（全部压成一条摘要）。

#### 演示命令

```bash
# Web：多轮对话后，点击侧边栏 "压缩历史" 按钮

# CLI REPL
[you] /compress
#   compressing history ...
#   compressed: 5 -> 1 messages
#   summary: 用户询问助手功能，助手介绍自己为本地工具使用代理...
```

#### 示例图片

**Web 版：**

![B1 进阶压缩](picture/b1进阶压缩.png)

**CLI 版（/compress）：**

![B1 CLI 压缩](picture/B1CLI压缩.png)

### 5.6 进阶功能 5：System Prompt 模板切换

#### 功能说明

对话中可以实时切换不同的 system prompt 模板（如 tool_master / teacher / concise），Agent 的行为风格随之改变。

- **Web 版**：前端 system prompt 下拉框
- **CLI 版**：`/switch <template>` 命令即时切换；`/add <text>` 追加额外指令

#### 实现路径

| 文件 / 函数 / 脚本 | 作用 |
|---|---|
| `b1_agent_runtime.py:_handle_command` | 内置命令：/switch（替换模板）、/add（追加 system content）|
| `b1_agent_runtime.py:_compose_system_content` | 从模板池构造 system content |
| `agent_api.py:update_session_config` | Web PATCH 接口 |
| 前端 system prompt 下拉框 | 选择模板 → 调 PATCH /switch-template |
| `prompts/advanced/*.txt` | 静态模板文件（tool_master / teacher / concise）|

#### 演示命令

```bash
# Web：浏览器 → 对话中切换 system prompt 下拉框

# CLI REPL
[you] /switch teacher              ← 切换到 teacher 模板
[you] /add 请用中文回答，不超过100字   ← 追加约束
[you] /status                      ← 查看当前模板
```

#### 示例图片

**Web 版：**

![B1 模板切换](picture/b1模板切换.png)

**CLI 版（/switch）：**

![B1 CLI 模板切换](picture/b1CLI模板切换.png)

### 5.7 进阶功能 6：规划-执行模式（Plan-Execute）

#### 功能说明

标准模式下，LLM 生成 tool_calls 后直接自动执行。规划模式（`plan_execute`）将其拆为两阶段：

1. **Planning Phase**：LLM 生成完整的执行计划（一组 tool_calls）
2. **用户确认**：前端渲染"执行计划卡片"，列出每个工具的参数
3. **Execute / Cancel**：用户点 [确认执行] 后才真正跑工具；[取消] 则中断

解决了什么问题：用户可以在工具执行前预览和干预，避免模型"偷偷"执行错误操作（对应 PPT Slide 36 Plan-and-Execute）。

#### 实现路径

| 文件 / 函数 / 脚本 | 作用 |
|---|---|
| `b1_agent_runtime.py:run_single_turn` | planning phase 检测 → `plan_state["event"].wait()` 阻塞等用户 |
| `agent_api.py:confirm_plan / cancel_plan` | 用户点击后 set event，唤醒暂停中的线程 |
| `agent_chat.html:render_plan_proposed` | 渲染计划卡片（含确认/取消按钮）|
| `agent_chat.html:render_plan_cancelled` | 处理取消/超时状态 |

流程：

```text
用户选"规划模式" → 发消息
    ↓
B1: planning phase 生成 tool_calls
    ↓ _emit({type:"plan_proposed", tool_calls})
前端：渲染计划卡片 → [确认执行] / [取消]
    ↓
[确认] → POST /confirm-plan → ps["event"].set() → 唤醒 B1 → 执行工具 → 汇总
[取消] → POST /cancel-plan → ps["cancelled"]=True → 唤醒 B1 → break → "已取消"
```

#### 演示命令

```bash
cd agent && python agent_api.py
# 浏览器 → mode 选"规划模式" → 发"计算 123+456 并搜索 README"
# 观察计划卡片 → 点 [确认执行] → 工具执行 → 汇总回答
```

#### 示例图片

![B1 规划模式](picture/b1plan模式.png)

### 5.8 进阶功能 7：对话中实时切换模型

#### 功能说明

支持在**同一次对话**中实时切换底层模型，无需重新创建 Session。用户可以根据任务难度灵活选择：

- **Qwen3.5-4B**：本地推理，无网络依赖，适合简单任务
- **DeepSeek V4 Flash**：云端轻量模型，速度快
- **DeepSeek V4 Pro**：云端复杂模型，能力强

#### 实现路径

| 文件 / 函数 / 脚本 | 作用 |
|---|---|
| `agent_api.py:update_session_config` | PATCH 接口：改 session["model_name"] |
| 前端 modelSelect 下拉框 | 选择模型 → 调 PATCH /config → 后端更新 session |
| `b4_local_agent_llm.py:_get_model_config_by_name` | 根据 model_name 选具体模型配置 |
| `b1_agent_runtime.py:_step_generate_ai_message` | 把 model_name 透传给 B4 |

流程：

```text
前端选模型 → PATCH /api/sessions/{sid}/config {"model_name": "deepseek-v4-flash"}
    ↓
session["model_name"] = "deepseek-v4-flash"
    ↓
下次 run_single_turn → _step_generate_ai_message(model_name=...) → B4 切换模型
```

#### 演示命令

```bash
# 浏览器 → 对话中途切换顶部 model 下拉框
# 从 "qwen3.5-4b" 切到 "deepseek-v4-flash" → 继续发消息 → 模型切换
```

#### 示例图片

![B1 模型切换](picture/b1模型切换.png)

### 5.9 进阶功能 8：Token 统计 + KV 记忆检索可视化

#### 功能说明

**Token 统计**：前端侧边栏实时显示当前 Session 的累积 Token 用量（In / Out 分开），帮助用户了解模型消耗。

**KV 记忆检索**：在记忆管理面板输入关键词，系统同时使用关键词匹配（Keyword）和向量相似度（Vector）两种方式检索记忆，前端展示每条记忆的 `kw_score` 和 `vec_score`，并用颜色区分检索来源（双命中 / 仅关键词 / 仅向量）。

#### 实现路径

| 文件 / 函数 / 脚本 | 作用 |
|---|---|
| `agent_api.py:_run_turn` | 每轮结束后累加 token_stats 到 session |
| `agent_api.py:_do_search` | 关键词 + 向量混合检索，返回 kw_score / vec_score |
| 前端侧栏 | 实时显示 Token In/Out 统计 |
| 前端记忆面板 | 展示搜索结果 + 颜色标签（双命中/关键词/向量）|

#### 演示命令

```bash
# Token 统计：浏览器发消息后观察侧边栏 Token 数字变化
# 记忆搜索：左侧齿轮 → 记忆面板 → 输入 "Agent" 搜索 → 看 kw/vec 分数
```

#### 示例图片

![B1 Token 统计](picture/b1token统计.png)

![B1 记忆搜索](picture/b1记忆搜索.png)

---

## 6. 与团队系统的集成说明

- **团队系统从哪里调用本模块**：浏览器直接访问 `agent_api.py` 提供的 HTTP 接口
- **调用时传入什么参数或文件**：用户消息（JSON）、模型选择、模式选择；B1 内部调用 B3/B4/B5 各模块
- **本模块返回什么结果**：最终回答 + 工具调用日志 + Token 统计；批量任务返回 `outputs/batch/` 下的 JSON 结果
- **联调接口不一致问题及解决**：
  - B4 返回格式不统一（DeepSeek vs Qwen）：在 `_step_generate_ai_message` 中统一返回 `{ai_message, status, token_stats}` 结构
  - B3 tool_calls 参数缺字段：`normalize_tool_call` 自动补全 id
  - OpenAI API 不接受空 tool_calls 数组：`_openai_generate` 中清洗消息（LW B4 移植修复）

---

## 7. 已知问题与后续改进

| 问题 | 当前原因 | 后续改进 |
|---|---|---|
| 批量任务只能串行 | 当前实现为 for 循环串行 | 可改为 `asyncio.gather` 或线程池并行 |
| 压缩时如果 LLM 失败则保留原文 | _summarise_messages_with_model 失败时 raise | 可加兜底：截断旧消息（目前已移除，可恢复为 graceful fallback）|
| retry 消息不在 conversation 历史 | 设计如此（不污染 session）| 可选开关：让高级用户看到 retry 过程 |
