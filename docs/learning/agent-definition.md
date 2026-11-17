# 学习说明：AgentDefinition 描述什么

本章对应迭代计划第 2 阶段。目标是把“Agent 是什么”从 Python 构造代码中拆出来，让本地配置描述 Agent。第 3 阶段又增加了 RuntimeFactory：定义现在可以选择 DeepAgents 或基础 ReAct，完整链路见[RuntimeFactory 教学说明](runtime-factory.md)。

## 一句话理解

`AgentDefinition` 是 Agent 的说明书，RuntimeFactory 创建的是运行中的 Agent。TOML 里写配置，不会自动产生 Agent；启动流程会先把 TOML 解析成 Pydantic 对象，再按 `runtime_type` 选择工厂装配 graph。

```mermaid
flowchart LR
    T[agent_definitions/*.toml] --> L[本地定义加载器]
    L --> V[Pydantic AgentDefinition 校验]
    V --> B[infra/runtime.py 组装模型和工具]
    B --> F{RuntimeFactoryRegistry}
    F -->|deepagents| G[DeepAgents graph]
    F -->|react| R[ReAct graph]
    Q[请求 agent_name] --> S[AgentService 查找]
    S --> A[AgentRuntimeService]
    A --> G
    A --> G
    A --> R
```

## 请求到 Agent 的完整链路

### 服务启动时：定义变成可运行对象

1. `main.py` 的 FastAPI lifespan 创建 SQLite checkpointer，并连接 MCP 服务发现工具。
2. `infra/runtime.py` 根据 `AGENT_DEFINITIONS_DIR` 找到 TOML 文件。默认目录为项目根目录下的 `agent_definitions/`。
3. `agent_definitions/loader.py` 用 Python 标准库 `tomllib` 读取配置，再用 `AgentDefinition` 校验必需字段、类型和运行时名称。
4. `infra/runtime.py` 从 `skill_definitions/` 加载 `SkillRegistry`，检查工具和 Skill 引用，为每个定义创建对应模型，再根据 `runtime_type` 从工厂注册表选择构造器。
5. `AgentService` 保存 `Agent 名称 → AgentRuntimeService` 映射，并由 `main.py` 放到 `app.state.services`。

这是**启动阶段**工作：graph 不会每个 HTTP 请求都重建。定义格式错误、Agent 名重复、runtime 不支持、工具不存在、Skill 未登记或来源文件缺失时，服务启动会失败并显示对应配置错误。

### 每次请求时：名称选择运行对象

请求：

```json
{
  "agent_name": "learning-agent",
  "message": "帮我解释什么是 Python 函数。"
}
```

`AgentChatRequest` 先校验 HTTP 字段；`agent.py` 把 Agent 名称和消息交给 `AgentService`；`AgentService` 按名称查找启动阶段构造的 `AgentRuntimeService`；后者通过统一的 `AgentRuntime.ainvoke()` 把消息交给 graph。HTTP 路由不读取 TOML，也不直接接触模型、工具、工厂或 checkpoint。

如果省略 `agent_name`，使用 `learning-agent`。如果请求一个未加载的名字，统一错误处理返回 HTTP `404`：

```json
{
  "error": {
    "code": "agent_not_found",
    "message": "The requested agent does not exist."
  },
  "request_id": "..."
}
```

## AgentDefinition 文件

当前定义在 `agent_definitions/learning-agent.toml`：

```toml
name = "learning-agent"
version = "1.0.0"
runtime_type = "deepagents"
model = "deepseek-flash"

system_prompt = """
你是一个耐心、清晰的 AI 学习助手。
用户询问单词数量时，使用 count_words 工具。
用户询问天气时，使用天气 MCP 工具。
"""

tool_names = [
    "count_words",
    "local_filesystem_list_directory",
    "mind_map_generate_mindmap",
    "weather_get_forecast",
]
skill_names = ["k12-edu-tutor"]
approval_required_tools = ["local_filesystem_write_file"]
```

| 字段 | 含义 | 当前规则 |
| --- | --- | --- |
| `name` | 请求使用的稳定名称 | 小写字母开头，只允许小写字母、数字和连字符；不同文件不能重名 |
| `version` | Agent 定义版本 | 当前只记录，不自动切换或迁移会话 |
| `runtime_type` | Agent 使用的执行引擎 | 当前支持 `deepagents` 和 `react`；未知值在启动时因找不到工厂而明确失败 |
| `system_prompt` | 传给模型的 Agent 角色和行为说明 | 每个 Agent 可以不同 |
| `model` | 当前定义选择的模型名称 | API key 和 base URL 仍从 `.env` 读取；模型名可与单轮 LangChain 的 `OPENAI_MODEL` 不同 |
| `tool_names` | 允许该 Agent 使用的工具 | 必须是 ToolRegistry 中的精确公开名 |
| `skill_names` | 该 Agent 可发现的 Skill 名称 | 必须精确对应 `SkillRegistry` 中的唯一名称 |
| `approval_required_tools` | 调用前必须等待人工批准的工具子集 | 每个名称都必须同时出现在 `tool_names`；默认为空 |

定义用 Pydantic `AgentDefinition` 校验，额外字段会报错。`runtime_type` 是有格式约束的字符串；支持范围由 RuntimeFactory 注册表决定。未知名称会显示当前可用类型，不会静默退回 DeepAgents。

## 工具名和 Skill 名如何生效

`tool_names` 是工具注册表里的工具名称，不是 MCP 服务器名称。当前可在 `GET /api/v1/tools` 查询名字、来源和参数 schema。项目使用 `MCP服务名_原始工具名` 作为 MCP 工具公开名，例如 `weather_get_forecast`：

`approval_required_tools` 不会增加 Agent 的工具权限；它只为已授权的工具增加审批门槛。人工审批如何暂停 Runtime、保存 checkpoint 并恢复执行，见[HITL 人工审批说明](hitl.md)。

- `count_words` 是本地 Python 函数工具。
- `count_words` 来自 `mercury_agent.tools.word_count`。
- `weather_get_forecast` 来自 `weather` MCP server；Registry 还保存 MCP 返回的原始名称 `get_forecast`。
- `mind_map_generate_mindmap` 来自 `mind_map` MCP server。

每个名称都必须在 Registry 中存在；拼错或 MCP server 当前没有公布该工具时，启动错误会同时列出缺失名称与已注册工具。`mcp:*` 不再支持，避免某个 Agent 因通配符突然获得 MCP 新增的高权限工具。

`skill_names = ["k12-edu-tutor"]` 不会被当作文件夹名直接拼路径。启动时 `SkillRegistry` 先用 `skill_definitions/k12-edu-tutor.toml` 找到明确来源，再检查该目录有 `SKILL.md`，并核对 frontmatter 中的 Skill 名。通过后，Registry 将名称解析为 DeepAgents 可扫描的 `/skills/k12-edu-tutor/` 来源。完整流程见[Skill Registry 教学说明](skill-registry.md)。

DeepAgents 使用渐进式披露：启动后模型先看到 Skill 名称和简介，只有用户任务符合时才通过 `read_file` 读取完整 `SKILL.md`。Skill 不是 Python 工具；它提供完成任务的知识或流程，本身不会赋予 Agent 新的操作权限。需要调用动作时，仍必须使用 Agent `tool_names` 明确授权的工具。

## 如何增加第二个 Agent

项目还提供 `agent_definitions/python-coach.toml` 和 `agent_definitions/writing-coach.toml`。`python-coach` 与 `learning-agent` 都使用 DeepAgents，但前者选择 `python-concept-tutor`，后者选择 `k12-edu-tutor`；`writing-coach` 使用 `react` runtime，只选择 `count_words` 工具，不加载 Skill 或 MCP。

再复制配置并换一个唯一名称、提示词、模型、工具或 Skill，也可以自行创建新的 `.toml` 文件：

```toml
name = "writing-coach"
version = "1.0.0"
runtime_type = "react"
model = "deepseek-flash"
system_prompt = "你是一名中文写作教练。先指出文章的结构问题，再给出可执行的修改建议。"
tool_names = ["count_words"]
skill_names = []
```

重启 FastAPI 后即可请求：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/agent/chat \
  -H 'Content-Type: application/json' \
  -d '{"agent_name":"writing-coach","message":"帮我修改这段文字。"}'
```

当前 Agent 定义只在启动时加载；新增或修改 TOML 后需要重启服务。由于每个 Agent 的图状态必须隔离，API 返回的对话 `thread_id` 会被服务转换成内部 checkpoint ID：

```text
内部 checkpoint ID = agent_name + ":" + API thread_id
```

同一个 API `thread_id` 给 `learning-agent` 和 `writing-coach` 使用时，二者不会读取对方的消息。这个前缀映射由 `AgentService` 完成，HTTP 路由和客户端不需要了解它。升级前已经保存的旧 checkpoint 使用未加前缀的 ID，不会被新映射命中；原数据仍在 SQLite 中，没有被删除。

## 代码阅读顺序

1. `agent_definitions/learning-agent.toml`：先读配置文件，理解要描述什么。
2. `src/mercury_agent/agent_definitions/models.py`：看 Pydantic 如何限制字段和 runtime。
3. `src/mercury_agent/agent_definitions/loader.py`：看本地文件如何加载、按名称登记、拒绝重名。
4. `src/mercury_agent/infra/runtime.py`：看配置如何变成 ChatOpenAI 和工具，以及怎样选择 RuntimeFactory。
5. `src/mercury_agent/infra/runtime_factories.py`：比较 DeepAgents 和 ReAct 图的构造及统一适配。
6. `src/mercury_agent/application/services.py`：看 `AgentService` 如何按名称找到统一运行服务并隔离 checkpoint。
7. `src/mercury_agent/api/v1/routes/agent.py` 和 `schemas.py`：看 HTTP 层怎样提供名称输入和 404 错误契约。

## 这一阶段先不做什么

本地 TOML 足以学习“定义与运行时分离”。当前还没有 Agent 插件发现、数据库定义管理、热更新或定义版本迁移；这些属于后续阶段。当前所有 Agent 共用应用级模型凭据和 base URL，但可各自指定模型名称。`react` 暂时不加载 DeepAgents Skill；有 Skill 的定义应使用 `deepagents`。工具选择与来源的完整说明见[Tool Registry 教学说明](tool-registry.md)。
