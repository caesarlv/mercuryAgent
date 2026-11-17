# 从 mercuryAgent 逐步演进到 Agent Platform

这份计划以当前练手项目为起点，对照本机 `/Users/duxiao/workSpace/aira-agent-platform`，把“企业级 Agent 平台”拆成能逐次完成、每一步都能单独理解的小练习。目标不是复制整个平台，而是沿着它的关键设计逐层增加能力。

## 先看懂两边分别是什么

### mercuryAgent 当前链路

```text
HTTP 请求
  → FastAPI 路由和 Pydantic 校验
  → Depends 注入 ApplicationServices
  → LangChain 单轮 chain，或 DeepAgents 多轮 graph
  → ChatOpenAI / MCP 工具
  → LangGraph SQLite checkpointer 保存 Agent 状态
```

现在的项目已经有标准 `src/` 布局、应用工厂、lifespan、版本化 APIRouter、依赖注入、统一错误响应、请求 ID、单轮 LangChain、多轮 DeepAgents/ReAct、SQLite checkpoint、MCP 和 Skill。它是一个**本地定义驱动、单进程、学习用的 API 服务**，不是一个“按定义运行任意 Agent”的平台。

### Aira Agent Platform 增加了什么

对照重点可以从以下文件开始读：

- `app.py`：平台 FastAPI 装配、路由和 lifespan。
- `api/loop.py`：call、stream、stop 等 Agent Loop HTTP 边界。
- `agent_runtime.py`：Agent/Skill 解析、模型解析、工具解析和 runtime 路由的核心装配。
- `agent_definitions/`、`skill_definitions/`：Agent 和 Skill 定义的发现、校验与解析。
- `kernel/`：隔离运行进程使用的独立执行接口。
- `docs/architecture.md`：平台架构和目录职责总览。

它不是“FastAPI 写法更复杂一些”而已，而是多了几层平台职责：Agent 定义与运行时分离、按 `runtime_type` 选择引擎、插件发现、统一事件、流式执行和中断、数据库/Redis/ES 等后端、运行进程隔离以及部署运维。

## 演进原则

1. **FastAPI 基础层先保持稳定。** 现在的 HTTP 分层已经够好；以后增加能力时仍然沿用 Router → Service → Infrastructure，不把模型或 MCP 启动逻辑塞进路由。
2. **每次只引入一个平台概念。** 先让配置能描述一个 Agent，再让 runtime 按配置构造它；不要第一步就做数据库、插件市场和多进程。
3. **每一步留下可运行的小例子。** 保留当前 `llm/invoke` 和 `agent/chat`，新能力以新模块或新接口加入，比较前后行为。
4. **SQLite 和本地配置先做教学实现。** 对照项目的 ES、MySQL、Redis、Nacos 等可作为后续选修，不是学习 Agent Runtime 的前置条件。

## 路线总览

```mermaid
flowchart LR
    A[当前：固定 LangChain / DeepAgents] --> B[1 会话服务边界]
    B --> C[2 AgentDefinition 配置]
    C --> D[3 RuntimeFactory 路由]
    D --> E[4 Tool 与 MCP Registry]
    E --> F[5 Skill Registry]
    F --> G[6 统一事件与流式/中断]
    G --> H[7 插件发现]
    H --> I[8 多进程与生产基础设施]
```

## 分阶段迭代

### 第 0 阶段：建立现状地图（不改代码）

**练习目标：** 能从一个 HTTP 请求追到 Agent 的执行位置。

先按这个顺序阅读：

1. `src/mercury_agent/main.py`：应用工厂和启动/关闭资源。
2. `src/mercury_agent/api/v1/routes/agent.py`：HTTP 入参如何交给服务。
3. `src/mercury_agent/api/dependencies.py`：路由如何取得服务。
4. `src/mercury_agent/application/services.py`：一次请求如何调用已构建的 Agent。
5. `src/mercury_agent/infra/runtime.py`：模型、chain、DeepAgent 如何组装。
6. `src/mercury_agent/infra/mcp.py`：MCP 子进程连接配置。

**完成标志：** 能解释请求体里的 `thread_id` 怎么经应用服务映射到 `configurable.thread_id`，以及为什么后续请求能恢复状态。随后在 Aira 项目读 `api/loop.py → agent_runtime.py`，对照“HTTP 调用固定服务”与“按 Agent 定义选择运行时”的差别。

### 第 1 阶段：把“对话”建模成应用层概念 ✅ 已完成

**对照 Aira：** `api/loop.py`、`agent_runtime.py`、`session_registry.py`。

**已完成：** 沿用现有 `AgentTurn` 和 Agent 执行服务，没有重复增加 service 或 `Conversation` 对象。代码注释和 Swagger schema 已说明 ID 由应用服务生成/沿用、传给 LangGraph 并由响应返回；SQLite checkpointer 保持不变。教学说明见 [`docs/learning/session-and-thread-id.md`](learning/session-and-thread-id.md)。

**要理解：** 第 1 阶段只有一个 Agent 时，API 的 `thread_id` 和图状态检查点键相同。第 2 阶段支持多个 Agent 后，应用服务会给内部 checkpoint ID 加上 Agent 名称前缀，防止不同 Agent 读写同一图状态。API schema 仍是 HTTP 边界，应用服务负责 ID 映射。

**完成标志：** 新会话会获得 ID；复用 ID 能接续上下文；不同 ID 隔离；路由不直接接触 Agent graph/checkpointer。这里是梳理和验证现有边界，不是为了多几个类而重构。本阶段已完成；进入第 2 阶段前，先能按教学说明讲清楚一次请求的完整链路。

### 第 2 阶段：用 AgentDefinition 描述 Agent ✅ 已完成

**对照 Aira：** `agent_definitions/` 与 `AgentDefinition`。

**已完成：** 使用本地 TOML 配置和 Pydantic `AgentDefinition`，字段包括 `name`、`version`、`runtime_type`、`system_prompt`、`model`、`tool_names`、`skill_names`。原来写在 `runtime.py` 中的 DeepAgents 名称、提示词和工具选择已迁移到 `agent_definitions/learning-agent.toml`。启动时加载并检查定义、工具和 Skill；`agent/chat` 可用 `agent_name` 选择 Agent，未找到时返回 `404 agent_not_found`。详见 [`docs/learning/agent-definition.md`](learning/agent-definition.md)。

**要理解：** 定义回答“这个 Agent 是什么”；运行时回答“怎样执行这个 Agent”。把定义从代码构造逻辑中拿出来后，同一个服务才有可能运行多个配置不同的 Agent。

**完成标志：** 至少有 `learning-agent` 定义；启动时校验缺字段和错误 runtime；请求能指定 Agent 名称；不存在的名称有明确错误。本阶段已完成。多个 Agent 的内部 checkpoint ID 使用 Agent 名称隔离，客户端 API 保持简单的 `thread_id`。

### 第 3 阶段：加入 RuntimeFactory ✅ 已完成

**对照 Aira：** `agent_runtime.py` 中的 `RoutingRuntimeFactory`，以及 `langgraph.deepagents` / `langgraph.react` 等运行时。

**已完成：** 增加只有 `ainvoke` 的 `AgentRuntime` 协议和 `RuntimeFactory` 协议。`RuntimeFactoryRegistry` 根据 `runtime_type` 选择 `DeepAgentsRuntimeFactory` 或 `ReActRuntimeFactory`；`learning-agent` 使用 DeepAgents，`writing-coach` 使用 LangChain `create_agent` 提供的基础 ReAct 循环。两者通过编译图适配器提供同一接口，共用 `/api/v1/agent/chat`、会话 ID 和 checkpointer。ReAct 不支持 DeepAgents Skill，错误组合会在启动时明确失败。教学说明见 [`docs/learning/runtime-factory.md`](learning/runtime-factory.md)。

**要理解：** factory 把“选择实现”和“使用实现”分开；应用服务依赖统一接口，具体运行引擎可以变化。不要为尚未实现的引擎假装成功，遇到未知类型应报清楚的配置错误。

**完成标志：** 同一 HTTP 接口可以运行两种 runtime；增加一种 runtime 时，不需要修改 API 路由；未知类型不会静默回退到错误的 Agent。本阶段已完成。

### 第 4 阶段：把 Tool 和 MCP 做成可选择的 Registry ✅ 已完成

**对照 Aira：** `mcp_definitions/`、`skill_definitions/`、`agent_runtime.py` 的工具解析。

**已完成：** 增加内存版 `ToolRegistry`，将 Python `count_words` 和 MCPAdapter 发现的工具按公开名登记，并记录 Python 模块或 MCP server/原始工具名、描述和 JSON 输入 schema。`learning-agent.toml` 已把 `mcp:*` 换成逐项清单；`writing-coach` 只获得 `count_words`。新增 `GET /api/v1/tools` 可在 Swagger 检查工具目录，启动时也会明确报告注册清单或配置中缺失的工具。教学说明见 [`docs/learning/tool-registry.md`](learning/tool-registry.md)。

**要理解：** MCP 是工具的连接/发现协议；Agent 的工具列表是授权与能力配置。连接了 MCP 服务器，不等于每个 Agent 都应该拿到它的所有工具。MCP server 配置、工具发现结果、Registry 目录、Agent 可用工具是四个不同对象。

**完成标志：** 能在配置里为不同 Agent 指定不同工具；工具缺失时启动检查或调用时返回明确错误；工具说明和参数 schema 可以检查；不在定义中的 MCP 工具不会被 Agent 调用。本阶段已完成。

**安全边界：** 当前项目只连接本地配置的 MCP。不要为了“插件化”允许任意用户上传命令并启动子进程；MCP 命令和可访问目录应由可信配置控制。

### 第 5 阶段：把 Skill 加入定义解析流程 ✅ 已完成

**对照 Aira：** `skill_definitions/`、`agent_definitions/`。

**要做的练习：** 保留 `skills/<skill-name>/SKILL.md` 这种易读格式，增加一个简单的 Skill 元数据模型/Registry。AgentDefinition 按名称引用 skill；启动或执行前校验文件存在、名称唯一、来源明确。先不做数据库和在线市场。

**已完成：** 新增 Pydantic `SkillDefinition`、进程内 `SkillRegistry` 和 `skill_definitions/*.toml`。启动时校验来源必须位于 `skills/` 内、目录名与 Skill 名一致、`SKILL.md` 存在且 frontmatter 名称匹配，并拒绝重名或重复来源。应用装配时按每个 Agent 的 `skill_names` 单独解析来源，再交给 DeepAgents 的 `skills` 参数；`/skills/**` 写操作被拒绝。增加 `python-coach` 与 Python 概念 Skill，和 K-12 Skill 示例组成不同 Agent 选择不同 Skill 的演示。详细链路见 [`docs/learning/skill-registry.md`](learning/skill-registry.md)。

**要理解：** Tool 是模型能调用的动作；Skill 是按需给 Agent 的操作知识/流程。Skill 装进目录不代表模型一定会读它，Agent 构建时必须把可发现的 Skill 来源正确配置进去。

**完成标志：** 不同 Agent 可选择不同 Skill；缺失 Skill 有可读错误；Skill 文件只读；README 里能从 Agent 配置追到实际加载路径。本阶段已完成。

### 第 6 阶段：引入统一事件、流式输出和中断 ✅ 已完成

**对照 Aira：** `api/loop.py` 的 stream/stop、`agent_runtime.py`、`kernel/execute.py`、事件存储。

**要做的练习：** 不一开始就照搬 Aira 的事件系统。先将一轮执行的重要变化表达为少量事件：`turn_started`、`assistant_message`、`tool_started`、`tool_finished`、`turn_finished`、`turn_failed`。随后增加一个 SSE 接口，最后增加本进程内的停止信号。

**已完成：** `AgentRuntime` 增加异步事件流接口，`CompiledGraphRuntime` 转发 LangGraph v2 事件；应用服务把模型文本、工具开始/结束和执行生命周期统一为 `AgentEvent`。新增 `POST /api/v1/agent/chat/stream` SSE 与 `POST /api/v1/agent/stop`，通过 `run_id` 取消当前进程内的后台任务；SSE 断开也会清理任务。非流式 `/agent/chat` 保持原样。结构化执行日志用 request、run、agent、thread ID 关联，不把 checkpoint 当事件日志。停止场景额外使用 `turn_cancelled` 终止事件。教学说明见 [`docs/learning/agent-events-streaming.md`](learning/agent-events-streaming.md)。

**HITL 扩展：** `learning-agent` 在调用本地文件写入和创建目录工具前使用 `HumanInTheLoopMiddleware` 暂停。SSE 发布 `approval_required` 和 `turn_waiting_approval`；H5 显示批准/拒绝卡片；`POST /api/v1/agent/approval` 用 `Command(resume=...)` 和原 thread ID 从 SQLite checkpoint 继续。具体链路见 [`docs/learning/hitl.md`](learning/hitl.md)。

**要理解：** 普通 JSON 只在结束时返回结果；事件流可以让客户端看到执行进度。事件日志回答“发生过什么”；LangGraph checkpoint 回答“图状态如何恢复”。二者相关，但不能当成同一个存储。

**完成标志：** 非流式接口仍可用；流式接口按顺序输出事件并明确结束；客户端断开或请求 stop 时能够取消当前运行；日志中能用 request ID / session ID 关联一次执行。HITL 扩展补充了“等待人工决定后，从同一 checkpoint 继续”的路径。

本阶段已完成。事件写入应用日志，不做持久化；stop 只作用于当前进程，多 worker 取消留作后续平台化内容。

### 第 7 阶段：用 Python entry point 做插件发现

**对照 Aira：** `agent_definitions/entrypoints.py`、`skill_definitions/`、`definition_plugins/`、`docs/plugin-development.md`。

**要做的练习：** 先让独立的本地 Python 包通过 `pyproject.toml` entry point 提供 Agent 定义；启动时发现并校验。然后再考虑 Skill / Tool 插件。先只读发现，不做在线安装、热更新或数据库 fallback。

**要理解：** entry point 是已安装 Python 包声明“我提供某种扩展”的标准机制；它不是远程代码执行，也不等于 MCP。插件安装意味着代码进入当前 Python 环境，信任边界与远程工具服务不同。

**完成标志：** 插件定义可被发现；重复名称、无效定义会在预检中报告；核心服务不需要 import 每个业务插件模块。

### 第 8 阶段：再讨论生产化存储、身份和进程隔离

**对照 Aira：** `infra/database.py`、`infra/redis_client.py`、`infra/health.py`、`process_mode.py`、`kernel/app.py`、部署文件。

按需求逐个选做，不要一次性引入：

1. **持久化**：先将本地 SQLite checkpoint 做成接口边界；需要多机共享时再评估 PostgreSQL。平台的 Elasticsearch 事件日志也不是 checkpoint 的替代品。
2. **并发控制**：一个进程内做 session lock；多 worker 再考虑 Redis 分布式锁/广播。
3. **身份和租户**：确认用户身份来自可信网关；在读取会话、Skill、工具时做归属校验。加上 API Key/JWT 不等于完成授权。
4. **隔离执行**：只有当工具会运行不可信代码或需要独立扩缩容时，才把执行移到单独 Runtime 服务。使用明确的 `TurnSpec` 输入/事件输出作为两个进程之间的契约。
5. **部署观测**：结构化日志、可用性探测、指标、追踪、容器化和部署配置逐项增加。

**本轮已完成的部分：** 对照 Aira 的 `EventStore` / Elasticsearch、`AgentSession` 上下文重建和 LangGraph checkpointer，明确 mercuryAgent 下一步先做独立的 SQLite `AgentEventStore`，与现有 SQLite checkpoint 并存；先持久化少量业务事件，不记录逐 token SSE delta；不接 ES、不替换 checkpoint。设计、边界和验收建议见 [`docs/learning/event-log-and-checkpoint-plan.md`](learning/event-log-and-checkpoint-plan.md)。本项是架构方案，不代表 EventStore 代码已经实现。

**完成标志：** 你能说明每项设施解决的具体问题、何时需要，以及不启用时如何降级，而不是只为了目录看起来像平台而安装依赖。

## 建议的实际学习节奏

建议每个阶段单独开一个小迭代：先读对照源码，再写一页“概念说明”，再实现最小改动，最后用 mock/fake 服务验证接口。第 1～6 阶段已把项目推进到“本地定义驱动、可观察并可中断的 Agent Runtime”，同时仍然容易本地运行。第 7～8 阶段属于插件化和生产部署专题。

每个迭代的代码审查问题固定为：

- 新概念放在哪一层？路由是否仍只处理 HTTP？
- 配置、Agent 定义和实际运行对象是否分清楚？
- 外部资源由谁创建、复用、关闭？
- 出错时是否返回稳定错误，而不是泄露堆栈或 API Key？
- 不接真实模型/MCP 时，是否能用测试替身验证主要行为？

## 当前建议先做的下一步

第 1～6 阶段已完成。下一步进入第 7 阶段：用 Python entry point 做只读的本地插件发现。


duxiao@duxiaodeMacBook-Pro mercuryAgent % ./.venv/bin/fastapi dev src/mercury_agent/main.py
