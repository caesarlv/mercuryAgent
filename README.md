# mercuryAgent

一个用于学习 **LangChain、DeepAgents、ReAct 和 FastAPI** 的小型 Python 项目。启动一次即可使用三种对话方式。

1. 单轮请求：用 LangChain PromptTemplate、ChatOpenAI 和输出解析器组成一个简单 chain。
2. 多轮 Agent：用本地 Agent 定义和 RuntimeFactory 选择 DeepAgents 或 ReAct，并用 LangGraph SQLite checkpointer 按内部 checkpoint ID 保存对话状态。
3. 知识库问答。在[知识库](http://127.0.0.1:8000/knowledge)上传资料、检查切片、切换版本和调试检索。在[工作台](http://127.0.0.1:8000/)选择知识库提问，点击引用可核对原文。索引和问答都由本进程处理。详见[知识库的索引、检索与评测](docs/learning/knowledge.md)。

此外，项目提供本地用户、会话和消息管理：聊天记录保存在 SQLite 业务表，LangGraph checkpoint 继续只保存 Agent 图状态。H5 左侧可以切换本地用户、打开历史会话、重命名或删除会话。实现和边界见[用户、会话和消息管理说明](docs/learning/user-conversation-message-management.md)。

从后端开发转向 AI 架构，可以先看 [AI 架构师知识体系与八周路线](docs/learning/ai-architect-knowledge-map.md)，再用[架构实战手册](docs/learning/ai-architect-practice.md)练习运行时选型、Aira 源码对照和连接器线索提取设计。

想按步骤把本项目演进到平台级 Agent Runtime，可先阅读[对照 Aira Agent Platform 的迭代计划](docs/AGENTPLATFORM_EVOLUTION_PLAN.md)。计划按“会话 → Agent 定义 → Runtime 路由 → Tool/MCP → Skill → 事件流 → 插件 → 生产基础设施”递进，每一步都说明学习目标和完成标志。

第一至第六阶段已完成，并开始引入第八阶段的记忆能力。阅读[会话链路教学说明](docs/learning/session-and-thread-id.md)了解客户端对话 ID 与内部 checkpoint ID 的映射；阅读[AgentDefinition 教学说明](docs/learning/agent-definition.md)理解本地配置，再看[Agent 声明可视化与存储说明](docs/learning/agent-definition-visualization.md)；然后阅读[RuntimeFactory 教学说明](docs/learning/runtime-factory.md)、[Tool Registry 教学说明](docs/learning/tool-registry.md)、[Skill Registry 教学说明](docs/learning/skill-registry.md)、[Agent 事件与流式输出说明](docs/learning/agent-events-streaming.md)、[HITL 人工审批说明](docs/learning/hitl.md)、[Agent Middleware 与 Token 统计说明](docs/learning/agent-middleware-token-usage.md)和[Mem0 长期记忆接入说明](docs/learning/memory-with-mem0.md)。另外，[Aira 的 Elasticsearch 事件日志说明](docs/learning/aira-elasticsearch-event-log.md)沿着平台源码讲清楚 ES 怎样支撑事件持久化、管理查询和平台级会话恢复。记忆章节则讲请求如何“检索 → 注入 → 执行 → 提取 → 保存”，以及 Mem0 与 checkpoint、事件日志的区别。

## 环境要求

- Python 3.12 或更高版本；当前仓库通过 `.python-version` 选择 Python 3.12 系列（由 uv 管理，不需要替换系统 Python）
- [uv](https://docs.astral.sh/uv/)
- 一个支持 OpenAI Chat Completions API 的对话模型服务和对应 API key
- 火山方舟 Embedding 模型的 API Key；聊天模型与 Embedding 模型可以来自不同服务

## 安装与启动

```bash
cd mercuryAgent
cp .env.example .env
# 编辑 .env，填写 OPENAI_API_KEY、ARK_API_KEY 和 VOLCENGINE_SEARCH_API_KEY；按需设置模型地址
# 本机 uv 管理的 Python 位于 ~/.local/share/uv-python
UV_PYTHON_INSTALL_DIR="$HOME/.local/share/uv-python" python3 -m uv sync --python 3.12 --all-groups
./.venv/bin/python --version
./.venv/bin/fastapi dev src/mercury_agent/main.py
```

在已配置 `mercury` 专用 Colima 环境的 Mac 上，将 `.env` 中的 `MEMORY_MILVUS_URI` 设为 `http://127.0.0.1:19530` 即可随应用启动 Milvus。启用长期记忆时，FastAPI 会调用 `deploy/milvus.sh`，等记忆集合可查后再连接。开发热重载会复用已有实例，退出应用后 Milvus 继续运行。

在工作台右上角点击 **Milvus**，可以停止或重新启动本机向量库。停库期间可以继续聊天，长期记忆暂停读写，DBX 会断开连接。记忆数据会保留，专用虚拟机里没有其他容器运行时也会一起关闭。若已退出工作台，可在 Finder 中双击项目根目录的 **停止 Milvus.app**，确认后即可停库。

项目要求 Python 3.12 或更高版本；`.python-version` 让 uv 选择 Python 3.12 系列，并创建/同步对应的 `.venv`。这里的 `python3 -m uv` 只运行 uv 包管理器；服务由 `./.venv/bin/fastapi` 使用项目虚拟环境的 Python。若 `uv` 命令已在 PATH，也可以用 `uv sync` 和 `uv run fastapi dev src/mercury_agent/main.py`。裸跑 `python3 --version` 可能仍显示系统 Python 3.9.6，这是正常的。

filesystem、思维导图和天气 MCP 通过本地 `npx` 进程以 stdio 方式连接；火山引擎搜索 MCP 通过 `uvx` 启动隔离的 Python 3.12 MCP 进程。首次启动时对应的包管理器会下载 MCP 服务依赖。天气服务使用 Node.js 24.18 的绝对 `npx` 路径，以确保 FastAPI 能在当前环境找到它。

打开 <http://127.0.0.1:8000/docs> 查看 Swagger API 文档；OpenAPI JSON 位于 <http://127.0.0.1:8000/openapi.json>，ReDoc 位于 <http://127.0.0.1:8000/redoc>。服务首次启动会创建业务数据与 LangGraph checkpoint 共用的 SQLite 文件 `data/mercury_agent.sqlite3`，其中业务侧有 `users`、`conversations`、`conversation_messages` 表；Mem0 历史 SQLite 位于 `data/mem0_history.db`，向量文件位于 `data/mem0_milvus.db`。三类存储各自有独立用途。

启动服务后打开 <http://127.0.0.1:8000/> 使用 H5 对话工作台；`/app` 是同一页面的别名。页面可在 Agent 流式、Agent 普通对话和 LangChain 单轮调用间切换。输入框支持 Enter 发送、Shift+Enter 换行，并避免中文输入法确认候选词时误发；Agent 回答支持常用 Markdown（标题、列表、引用、表格、链接和可复制代码块）。Agent 列表由 `GET /api/v1/agents` 动态提供；选择 Agent 后可点“查看 Agent 声明”，检查模型、Runtime、系统提示词、工具、Skills 和审批配置。声明当前只读，仍以 TOML 为唯一来源。流式模式展示文本和工具事件，并可停止本进程内的运行。`learning-agent` 修改本地文件前会暂停，页面展示工具参数供用户批准或拒绝，随后从 checkpoint 继续。

模型名必须是 `OPENAI_BASE_URL` 对应服务支持的 API 模型名。本项目的 Agent 定义默认使用 `deepseek-flash`；要切换 Agent 模型，修改 `agent_definitions/*.toml` 中的 `model`。单轮 LangChain 接口则读取 `.env` 中的 `OPENAI_MODEL`，它与 Agent 定义互不覆盖。若服务只支持 DeepSeek 模型，请把 `OPENAI_MODEL` 也设为 `deepseek-flash` 或该服务公布的其他模型名。

长期记忆默认启用。Mem0 使用对话模型提取事实，使用火山方舟 Embedding 向量化，并将向量保存在本地 Milvus Lite。`.env` 中需要配置 `ARK_API_KEY`；当前默认模型为 `doubao-embedding-vision-251215`，输出维度为 2048。项目把聊天模型与 Embedding 模型分开配置，所以 DeepSeek API Key 只负责聊天/记忆提取，不能替代方舟 Embedding Key。记忆配置、管理接口和调用链详见[Mem0 长期记忆接入说明](docs/learning/memory-with-mem0.md)。

### TOS Skill 管理

Skill 正文由火山引擎 TOS 存放，Skill 元数据及 Agent 绑定关系由项目 SQLite 管理。首次配置时，在 `.env` 填写有目标 bucket 读写权限的 TOS Access Key/Secret Key：

```dotenv
TOS_ACCESS_KEY=你的子用户AccessKey
TOS_SECRET_KEY=你的子用户SecretKey
TOS_ENDPOINT=https://tos-cn-beijing.volces.com
TOS_REGION=cn-beijing
TOS_SKILL_BUCKET=skill-container
```

请使用最小权限的子用户密钥，仅授予 `skill-container` bucket 对象读取、写入权限；不要把密钥提交到 Git。没有配置 TOS 凭据时，服务仍能使用项目自带的本地 Skills，但上传/下载管理接口会返回 `503 tos_credentials_missing`。上传只接受不超过 64 KiB 的 UTF-8 `SKILL.md`，必须有 `name` 和 `description` YAML frontmatter；压缩包和可执行代码不会被解包或执行。

Swagger 中可操作 `POST /api/v1/skills` 上传文件、`GET /api/v1/skills` 查看目录、`GET /api/v1/skills/{name}/download` 下载托管 Skill，以及通过 `PUT /api/v1/skills/agents/{agent_name}` 替换 Agent 的 Skill 清单。绑定成功后立即重建该 Agent Runtime；已经开始的请求继续使用旧 Runtime，下一次请求使用新清单。详细的对象、缓存、Registry 与绑定链路见[TOS Skill 管理教学说明](docs/learning/tos-skill-management.md)。

用户、会话和消息 API 的端点与调用示例见[用户、会话和消息管理说明](docs/learning/user-conversation-message-management.md)。本地用户 API 当前没有登录认证；`user_id` 仅用于学习数据归属，不要直接暴露到公网。

FastAPI 层按常见服务端项目方式组织：应用工厂负责装配应用，lifespan 统一创建和关闭共享资源，版本化路由使用 `APIRouter` 聚合，路由通过 `Depends` 访问服务，统一错误响应和请求 ID 中间件处理横切逻辑。模型与 Agent 的实现仍刻意保持精简，便于跟读。

## API 示例

### 健康检查

```bash
curl http://127.0.0.1:8000/health
```

`/health` 是存活检查；`/health/ready` 是就绪检查。

### LangChain 单轮调用

```bash
curl -X POST http://127.0.0.1:8000/api/v1/llm/invoke \
  -H 'Content-Type: application/json' \
  -d '{"message":"用一句话解释什么是 LangChain。"}'
```

响应：`{"answer":"..."}`。此路径不保存对话历史，每次请求都是独立调用。

### 多轮 Agent 对话

第一次请求省略 `thread_id`，服务会生成并返回一个 ID：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/agent/chat \
  -H 'Content-Type: application/json' \
  -d '{"agent_name":"learning-agent","message":"记住我正在学习 Python agent。"}'
```

把响应中的 `thread_id` 传入后续请求以继续该会话：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/agent/chat \
  -H 'Content-Type: application/json' \
  -d '{"agent_name":"learning-agent","message":"我正在学习什么？","thread_id":"上一步返回的 ID"}'
```

正常完成时响应包含 `thread_id` 和 `answer`。如果 Agent 要调用需审批的工具，响应会是 `status: "waiting_approval"`，并返回 `approval` 请求；批准或拒绝后调用下方审批接口。客户端复用同一个 `thread_id` 可接续同一个 Agent 的对话；服务会在内部 checkpoint ID 前加上 Agent 名称，确保不同 Agent 的状态相互隔离。所有响应会带有 `X-Request-ID`，请求可传入一个安全字符组成的 ID 用于关联日志；未传或格式不合法时由服务生成。

### Agent 前沿手记

在首页点「前沿手记」进入 `/frontier`，或打开[离线精选页](src/mercury_agent/web/frontier.html)。每条都有一手来源、适用场景、局限、上手步骤和可替换任务的提示词。在线查新完成后按用户累积到 SQLite，可从「查新记录」回看。展开「查看过程」能看到搜索词、用过的来源、耗时和未采用的原因。收藏、评价和笔记保存在当前浏览器，离线精选无需 API 密钥。

在线查新复用 `POST /api/v1/agent/chat/stream`，也可以在聊天页选择 `web-search-agent`。例如询问“最近 7 天有哪些 Agent 工具值得 Python 团队试用？请给出限制与上手步骤”。启动条件、工具授权和四张时序图见[实现说明](docs/AGENT_FRONTIER.md)与[离线图文版](docs/AGENT_FRONTIER.html)。

### 工具调用人工审批（HITL）

`learning-agent` 的 `local_filesystem_write_file` 和 `local_filesystem_create_directory` 需要人工审批。Agent 生成工具调用后会先暂停，不会立刻改动文件。H5 会展示工具名和参数，并在当前浏览器标签页刷新后尝试找回待审批卡片；也可使用 JSON 接口：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/agent/approval \
  -H 'Content-Type: application/json' \
  -d '{"agent_name":"learning-agent","thread_id":"上一步返回的 ID","interrupt_id":"approval 中的 ID","decision":"approve"}'
```

把 `decision` 改成 `reject` 可以拒绝执行。工具审批列表由 `agent_definitions/learning-agent.toml` 的 `approval_required_tools` 控制。执行时序、LangGraph interrupt 和 `Command(resume=...)` 的对应关系见[HITL 人工审批说明](docs/learning/hitl.md)。

### 流式 Agent 对话与停止

如需边生成边接收进度，使用 SSE 接口：

```bash
curl -i -N -X POST http://127.0.0.1:8000/api/v1/agent/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"agent_name":"learning-agent","message":"解释一下 Python 的生成器。"}'
```

事件包括 `turn_started`、`memory_retrieved`、`assistant_message`、`tool_started`、`tool_finished`、`memory_saved`、`memory_save_failed` 和 `approval_required`，并以 `turn_finished`、`turn_waiting_approval`、`turn_failed` 或 `turn_cancelled` 结束。客户端按顺序拼接 `assistant_message.data.delta`。每条事件包含 `request_id`、`run_id`、`agent_name` 和 `thread_id`。响应头 `X-Agent-Run-ID` 可用于请求停止：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/agent/stop \
  -H 'Content-Type: application/json' \
  -d '{"run_id":"替换成 X-Agent-Run-ID 的值"}'
```

停止信号和执行任务保存在当前进程内；客户端断开 SSE 时服务也会取消对应执行。普通 `/agent/chat` JSON 接口也能返回待审批状态。完整事件顺序、字段含义和代码路径见[Agent 事件与流式输出说明](docs/learning/agent-events-streaming.md)。

`agent_name` 选择本地 Agent 定义，默认值是 `learning-agent`。提交未加载的名称会返回 `404 agent_not_found`。Agent 定义文件位于 `agent_definitions/`，格式和字段解释见[AgentDefinition 教学说明](docs/learning/agent-definition.md)。

当前 `learning-agent` 使用 `deepagents` runtime 和 K-12 Skill；`python-coach` 使用同一 runtime 和 Python 概念辅导 Skill；`writing-coach` 使用 `react` runtime，展示基础的模型与工具循环。它们共用这个 API、模型配置和 checkpoint 接口。`react` 暂不支持 DeepAgents Skill；若配置了 `skill_names`，服务启动时会明确报错。

### 查看已登记工具

```bash
curl http://127.0.0.1:8000/api/v1/tools
```

响应包含工具公开名、Python/MCP 来源、说明和 JSON 参数 schema。这个目录表示服务发现并登记了哪些工具；每个 Agent 实际能调用哪些工具，仍由其 TOML 的 `tool_names` 精确决定。

应用错误使用统一 JSON 结构，例如模型服务调用失败时返回：

```json
{
  "error": {
    "code": "upstream_model_error",
    "message": "The model provider request failed."
  },
  "request_id": "响应中的请求 ID"
}
```

## 项目结构

```text
.
├── pyproject.toml
├── .env.example
├── agent_definitions/
│   ├── learning-agent.toml  # 学习助手：启用示例工具、MCP 和 K-12 Skill
│   ├── python-coach.toml    # Python 教练：选择 Python 概念辅导 Skill
│   └── writing-coach.toml   # 写作教练：只启用单词统计工具
├── skill_definitions/
│   ├── k12-edu-tutor.toml   # Skill 的版本和本地来源
│   └── python-concept-tutor.toml
├── src/mercury_agent/
│   ├── agent_definitions/   # Pydantic 定义模型和本地 TOML 加载器
│   ├── skill_definitions/   # Skill 元数据模型、加载校验和内存 Registry
│   ├── runtime/             # AgentRuntime 与 RuntimeFactory 协议
│   ├── api/
│   │   ├── dependencies.py  # 从 app.state 提供服务依赖
│   │   ├── error_handlers.py
│   │   ├── web.py           # 首页与 /app H5 页面入口
│   │   └── v1/               # 版本化路由、schemas、Agent/Tool endpoints
│   ├── application/
│   │   ├── events.py        # 流式 Agent 的统一事件模型
│   │   ├── memory.py        # Mem0 长期记忆应用服务与用户范围隔离
│   │   ├── skills.py        # Skill 上传、下载、缓存和 Agent 绑定用例
│   │   └── services.py      # Agent 名称分派、单轮链与统一 Runtime 调用
│   ├── core/                # 配置、应用错误、请求上下文
│   ├── infra/
│   │   ├── tos.py           # 火山引擎 TOS 对象存储适配器
│   │   ├── memory.py        # 方舟 Embedding 适配器和 Mem0/Milvus Lite 装配
│   │   ├── runtime.py       # 按定义组装服务并从注册表选 RuntimeFactory
│   │   ├── runtime_factories.py # DeepAgents、ReAct 工厂和已编译 graph 适配器
│   │   └── mcp.py           # filesystem MCP 子进程配置
│   ├── middleware/
│   │   └── request_id.py
│   ├── tools/
│   │   ├── registry.py      # Python/MCP 工具注册、来源和参数 schema
│   │   └── word_count.py    # 确定性 Python 工具
│   ├── web/
│   │   └── index.html       # 移动端适配的对话工作台
│   └── main.py              # 应用工厂和异步资源生命周期
├── skills/
│   ├── k12-edu-tutor/
│   │   └── SKILL.md         # DeepAgents 按需加载的 K-12 辅导流程
│   └── python-concept-tutor/
│       └── SKILL.md         # Python 概念辅导流程
└── tests/                   # 注入 fake 服务的 API 契约测试
```

## 一次请求从进入到返回

先看服务启动，再沿着接口调用往下追。FastAPI 层负责 HTTP 边界和资源生命周期；具体的模型调用代码留在应用服务与组装模块中。

```mermaid
sequenceDiagram
    participant U as 客户端
    participant M as 请求 ID 中间件
    participant R as FastAPI 路由与校验
    participant D as Depends 服务注入
    participant S as 应用服务
    participant T as Tool Registry
    participant L as LangChain、DeepAgents 或 ReAct
    participant P as 模型服务
    participant F as 本地 filesystem MCP
    participant C as SQLite Checkpointer
    participant MM as Mem0 记忆服务
    participant E as 方舟 Embedding
    participant V as Milvus Lite

    U->>M: HTTP 请求
    M->>M: 校验或生成 X-Request-ID
    M->>R: 将请求交给路由
    R->>R: Pydantic 校验请求体
    R->>D: 解析 ApplicationServices
    D->>S: 从 app.state.services 取得服务
    S->>MM: 用当前问题检索用户记忆
    MM->>E: 将查询转成向量
    E-->>MM: 返回查询向量
    MM->>V: 向量相似度搜索
    V-->>MM: 返回相关记忆
    MM-->>S: 返回短文本上下文
    S->>T: 按 Agent 清单解析工具
    T-->>S: 返回获准的工具对象
    S->>L: 执行 chain 或 Agent graph，附带本轮记忆 context
    Note over L: dynamic_prompt 在调用模型时注入；记忆不进入 checkpoint
    L->>P: 发送消息并请求模型
    P-->>L: 返回文本或工具调用
    opt Agent选择本地文件工具
        L->>F: 通过stdio发送MCP工具请求
        F->>F: 只在允许目录内读写
        F-->>L: 返回文件操作结果
        L->>P: 将工具结果交回模型
        P-->>L: 生成最终回答
    end
    opt 多轮 Agent 对话
        L->>C: 按 thread_id 读取并保存对话状态
    end
    L-->>S: 返回运行结果
    S->>MM: 将成功的 user/assistant 对话交给 Mem0 提取事实
    MM->>E: 将新事实转成向量
    E-->>MM: 返回事实向量
    MM->>V: 新增或更新长期记忆
    S-->>R: 返回 answer 和 thread_id
    R-->>M: 生成 JSON 响应
    M-->>U: 加入 X-Request-ID 后返回
```

### 1. 服务启动与资源创建

启动命令加载 `mercury_agent.main:app`。`main.py` 中的 `create_app()` 创建 FastAPI 应用，挂载中间件、总路由和错误处理器。真正启动服务时，FastAPI 执行 lifespan：从 `.env` 读取 `Settings`，打开 SQLite 异步 checkpointer，创建受限的文件目录，然后通过 `infra/mcp.py` 连接已配置的 MCP 服务并发现工具。应用将 Python 工具和 MCP 工具登记到 `ToolRegistry`，附上来源、说明和参数 schema。接着读取 `agent_definitions/` 下的 TOML，检查每个 `tool_names` 都已登记，再按 `runtime_type` 从 factory 注册表选出 DeepAgents 或 ReAct 工厂；单轮 LangChain chain 仍使用 `OPENAI_MODEL`。最后把应用服务放到 `app.state.services`。服务关闭时退出 MCPAdapter 上下文并关闭 SQLite 连接。

### 2. 请求进入 FastAPI

以 `POST /api/v1/agent/chat` 为例，请求先经过 `RequestIdMiddleware`。中间件会校验客户端传入的 `X-Request-ID`；没有传入或格式不合法时生成 UUID，并在响应头中返回同一个 ID。接着总路由把 `/api/v1` 请求交给版本路由，再由 `agent.py` 处理 `/agent/chat`。`AgentChatRequest` 会检查 `agent_name`、`message`、可选的 `thread_id` 和多余字段；输入不合规时 FastAPI 自动返回 `422`。

### 3. 路由如何找到应用服务

路由函数通过 `ApplicationServicesDep` 声明需要服务。FastAPI 调用 `get_application_services()`，从 `request.app.state.services` 取得 lifespan 启动时创建的 `ApplicationServices`。这样路由只需要处理 HTTP 请求和响应，不必自己创建模型客户端或数据库连接。

### 4. 单轮 LangChain 调用

`POST /api/v1/llm/invoke` 将 `message` 交给 `LangChainService.invoke()`。它调用在启动阶段组装好的 LCEL chain：

```text
PromptTemplate → ChatOpenAI → StrOutputParser → answer
```

这条链每次独立运行，不保存历史。路由把结果包装为 `InvokeResponse`，返回 `{"answer":"..."}`。

### 5. 多轮 Agent 对话与 RuntimeFactory

`POST /api/v1/agent/chat` 把 `agent_name`、`message` 和可选的 `thread_id` 交给 `AgentService`。服务先按名称找到启动时构造的 `AgentRuntimeService`；它通过统一 `AgentRuntime.ainvoke()` 调用选中的图。找不到 Agent 时返回 `404 agent_not_found`。如果没有会话 ID，`AgentService` 生成 UUID，并将 Agent 名称加到内部 checkpoint ID 前面。LangGraph checkpointer 按内部 ID 读取和保存状态；客户端只需保存响应里的 API `thread_id`，下一轮原样传回即可。

### 6. 错误与响应

成功结果由 Pydantic 响应模型限制字段形状，再转换成 JSON。应用服务遇到模型调用失败时抛出 `UpstreamModelError`；统一错误处理器将它映射为 `502` 和稳定的错误结构。未预期异常映射为不暴露内部细节的 `500`。请求 ID 中间件最终把关联 ID 写入响应头，并记录请求耗时和状态码。

## 接入 MCP 服务

项目当前配置了四项 MCP 能力：[filesystem](https://modelscope.cn/mcp/servers/@modelcontextprotocol/filesystem)、[mind-map-mcp](https://modelscope.cn/mcp/servers/WEIAIb/mind-map-mcp)、[`@dangahagan/weather-mcp`](https://www.npmjs.com/package/%40dangahagan/weather-mcp) 和火山引擎豆包搜索。前三项通过本机 `npx` 启动；豆包搜索使用火山引擎官方 MCP 源码，由 `uvx` 在隔离环境运行。MCP 进程提供标准工具协议，天气和搜索的实际数据仍来自各自的在线服务。

### MCP 服务和 Agent 可用工具

| MCP 服务 | 启动配置 | Agent 可调用的工具 | 工具用途 |
| --- | --- | --- | --- |
| 思维导图 `mind_map` | `npx --yes @lucianaib/mind-map-mcp@3.0.0` | `mind_map_generate_mindmap(content)` | 把主题或说明文字交给服务生成思维导图，返回生成状态和导图链接。服务使用 Coze 工作流，因此需要网络。 |
| 天气 `weather` | `/Users/duxiao/.nvm/versions/node/v24.18.0/bin/npx -y @dangahagan/weather-mcp@latest` | `weather_get_weather_summary`、`weather_get_forecast`、`weather_get_current_conditions`、`weather_get_alerts`、`weather_search_location` | Agent 只获得 TOML 列出的五个天气工具。MCP 服务可公布更多工具；`ENABLED_TOOLS=all` 不会自动把它们交给 Agent。 |
| 火山引擎搜索 `volcengine_search` | `uvx --python 3.12 --from 'mcp-server-askecho-search-infinity>=0.2.0' mcp-server-askecho-search-infinity` | `volcengine_search_web_search` | 通过火山引擎豆包搜索查询实时网页信息。Agent 被授权使用网页搜索工具，并应在回答时保留结果来源。 |

豆包搜索 API Key 在火山引擎联网搜索控制台创建，放入本机 `.env` 的 `VOLCENGINE_SEARCH_API_KEY`。这个密钥只通过子进程环境变量传给搜索 MCP，不写进 Agent TOML、日志或工具目录接口。`.env` 已被 Git 忽略，`.env.example` 只包含空占位。搜索服务由火山引擎按其账号和搜索产品规则计量；请在控制台查看当前额度及计费说明。

### MCP 与 Registry 的关系

`MCPAdapter` 依据启动配置连接 MCP 服务、读取服务公布的工具定义，并把工具转换成 LangChain 工具。`ToolRegistry` 登记工具公开名、来源、原始工具名、说明和参数 schema。当前公开名称使用 `服务名_工具名`，例如 `weather_get_forecast` 和 `volcengine_search_web_search`。Agent 定义必须按完整工具名精确选择；连接服务器或发现工具，不等于每个 Agent 都自动拥有该工具。

天气 MCP 作为本机子进程启动。`npx` 按需下载并运行 npm 包；天气数据请求由该服务访问上游数据源。配置中的 `WEATHER_UNITS=metric` 将默认单位设为公制单位；`ENABLED_TOOLS=all` 要求服务公布全部工具，Agent 实际可用范围仍由 TOML 决定。

### 本地文件访问范围

默认只允许访问项目根目录下的 `mcp_workspace/`。服务启动时会自动创建这个目录；filesystem MCP 只把这个目录作为允许目录传入，因此它不能通过正常工具访问桌面、下载目录或项目中的其他位置。要换成其他目录，在 `.env` 中设置：

```dotenv
MCP_FILESYSTEM_ROOT=/Users/你的用户名/Documents/AgentFiles
```

只设置你愿意让 Agent 读取和修改的目录。filesystem 服务有写入、移动和删除工具；系统提示要求 Agent 仅按你的明确要求修改或删除文件，但真正的硬边界是这里配置的允许目录。对重要文件，建议指定专门的练习文件夹。

DeepAgents 自带的 `read_file`、`write_file` 等工具操作的是 Agent 图状态里的虚拟文件，不是 Mac 磁盘。filesystem MCP 工具名前缀为 `local_filesystem_`，用于区分本地文件操作。

思维导图 MCP 原始工具名为 `generate_mindmap`，接收 `content` 文本并返回生成状态和思维导图链接；经 Registry 命名后 Agent 使用 `mind_map_generate_mindmap`。它由 `npx --yes @lucianaib/mind-map-mcp@3.0.0` 启动；服务需要访问 Coze 工作流。天气和思维导图工具名称及参数也可从服务启动时的 MCP 工具发现日志核对。

### 火山引擎搜索是怎样接入的

主项目与火山搜索 MCP 都要求 Python 3.12 或更高版本。主项目的 `.python-version` 选择 Python 3.12 系列并运行在 `.venv`；搜索 MCP 由 `uvx --python 3.12` 在独立缓存环境启动，因此它的依赖不会装进主项目环境。`uvx` 从 PyPI 下载官方发布包及依赖；首次启动需要网络，首次解析或下载依赖可能需要一些时间。当前项目使用本机 stdio MCP，不需要额外创建云端网关。

接入链路可以按以下顺序阅读：

1. 在火山引擎豆包搜索控制台创建搜索 API Key，将它填入 `.env` 的 `VOLCENGINE_SEARCH_API_KEY`。
2. `core/config.py` 用 Pydantic Settings 读取密钥，并以 `SecretStr` 避免普通字符串展示密钥。
3. `infra/mcp.py` 从可信配置启动火山引擎官方 MCP 包，只把搜索 API Key 作为子进程环境变量传入。
4. FastAPI lifespan 在 `main.py` 中进入 `MCPAdapter` 生命周期并调用 `list_tools()`；Adapter 连接 stdio 子进程并发现工具。
5. `tools/registry.py` 为每个工具登记来源和 JSON Schema。`learning-agent.toml` 精确授权 `volcengine_search_web_search` 后，运行时工厂才会把此工具交给 DeepAgents。
6. Agent 模型判断何时需要联网；调用时 LangChain 工具把参数传给 MCP，MCP 再通过豆包搜索服务取得结果并返回。FastAPI 关闭时，Adapter 释放子进程。

如果没有设置 `VOLCENGINE_SEARCH_API_KEY`，搜索 MCP 不会启动；由于 `learning-agent.toml` 明确要求这个搜索工具，应用启动时会报告缺失工具名称。请先填写有效 API Key，再启动服务。检查工具是否已发现，可看启动日志 `MCP 工具发现完成`，或调用 `GET /api/v1/tools` / 打开 Swagger 查看来源、说明和参数 schema。首次连接时，`uvx` 会从 PyPI 下载官方发布包及依赖，并在隔离环境中使用 Python 3.12；不再从 GitHub 克隆源码。

按代码阅读顺序，可以先看 `infra/mcp.py` 的可信启动配置，再看 `main.py` 如何发现工具，之后看 `tools/registry.py` 如何记录工具来源和参数，最后看 `agent_definitions/learning-agent.toml` 如何精确授权以及 `infra/runtime.py` 如何解析清单。若某个 TOML 工具名不在当前服务公布的目录中，应用会列出缺失名称和可用工具，不会自动放宽授权。

可按以下方式试用：把文本文件放在 `mcp_workspace/`，启动服务后，在 `/docs` 调用 `/api/v1/agent/chat`，例如提问“列出练习目录里的文件”；也可以提问“调用天气工具查一下上海静安未来一周天气”，或“搜索最近的 Python 3.13 新闻并给我来源链接”。需要创建或编辑文件时，明确写出目标相对路径和内容。

首次启动若提示找不到 `npx`，确认 Node.js 与 npm 已安装，并确保启动 FastAPI 的终端能找到 `npx`。若提示找不到 `uvx`，确认已安装 `uv` 并确保它位于启动服务的 `PATH` 中。火山搜索首次启动需要从 PyPI 下载包和依赖；若下载失败，检查 PyPI 网络访问或配置可用的包镜像。MCP 工具的实际名称和参数以启动时发现的工具列表为准。

## 核心组件速读

- **`ChatOpenAI`**：模型凭据和可选服务地址来自 `OPENAI_API_KEY`、`OPENAI_BASE_URL`；单轮链使用 `OPENAI_MODEL`，每个 Agent 使用自己 TOML 定义里的 `model`。
- **`AgentDefinition`**：Pydantic 模型校验 TOML 中的 Agent 名称、版本、runtime、提示词、模型、工具名和 Skill 名称。它描述 Agent 配置，不负责执行。
- **Agent 声明查看器**：H5 通过 `/api/v1/agents` 读取启动时加载的 AgentDefinition，以只读卡片显示 system prompt、模型、Runtime、Tools、Skills 和审批清单；TOML 仍是唯一事实来源。
- **本地 Agent 定义加载器**：启动时读取 `agent_definitions/*.toml`，校验重复名称和字段；工具或 Skill 引用不存在时阻止应用启动。
- **`ToolRegistry`**：内存登记 Python 和 MCP `BaseTool`，保存公开名、来源、说明与 JSON Schema；`resolve()` 只返回 Agent 清单中精确指定的对象。
- **`SkillRegistry`**：读取 `skill_definitions/*.toml`，校验 Skill 名唯一、来源目录和 `SKILL.md` frontmatter，再把 Agent 的 Skill 名称解析成 DeepAgents 可发现的虚拟目录。
- **`AgentRuntime`**：应用服务调用的运行时接口，包括异步执行、生命周期流和读取 checkpoint 状态；实现可以是 DeepAgents 或基础 ReAct 图。
- **`RuntimeFactory`**：`infra/runtime.py` 按 `runtime_type` 从注册表选择工厂；工厂负责创建具体引擎，未知类型在启动时明确失败。
- **`AgentService`**：根据请求的 `agent_name` 找到统一的 `AgentRuntimeService`；HTTP 路由不需要知道执行引擎。
- **基础 ReAct Agent**：`langchain.agents.create_agent` 创建模型与工具循环；它共享 LangGraph checkpoint，但不包含 DeepAgents 的 Skills 和虚拟文件后端。
- **LangChain Runnable/LCEL**：`PromptTemplate | model | StrOutputParser()` 表达“提示模板 → 模型 → 文本输出”的单轮数据流。
- **DeepAgents `create_deep_agent`**：创建带 agent harness 的可运行 graph；每个本地 Agent 定义决定使用哪个模型、系统提示词、工具和 Skill。
- **DeepAgents Skills**：`skills/<name>/SKILL.md` 保存具体流程；`skill_definitions/<name>.toml` 说明版本和来源；Agent 的 `skill_names` 经 Registry 校验后变成 `/skills/<name>/`。DeepAgents 先看到名称和简介，任务相关时再读取正文。`CompositeBackend` 把 `/skills/` 映射到本地 Skills 文件夹，其余虚拟文件仍走默认 `StateBackend`；文件工具的权限规则禁止 Agent 写入 `/skills/**`。
- **`@tool`**：将带类型注解和说明的 Python 函数暴露给模型供其选择调用。`count_words` 是确定性工具，便于观察 tool calling。
- **LangGraph checkpointer**：`AsyncSqliteSaver` 将 Agent 的图状态持久化；每轮运行通过 `configurable.thread_id` 选择状态线程，内部 ID 带 Agent 名称前缀。
- **HITL 中间件**：`HumanInTheLoopMiddleware` 在定义指定的工具执行前发起 LangGraph interrupt；用户决定通过 `Command(resume=...)` 送回原 thread checkpoint。
- **Token 统计 middleware**：`TokenUsageMiddleware` 继承 LangChain `AgentMiddleware`，在模型调用返回后累计 `AIMessage.usage_metadata`；每个请求通过自己的 runtime context 携带统计器，普通 API 返回统计，流式 API 发 `token_usage` 事件，H5 页面显示输入、输出和总量。
- **FastAPI 应用结构**：`main.py` 负责应用创建和 lifespan；`api/v1` 只处理 HTTP 输入输出；`Depends` 将请求转给应用服务；错误处理器和请求 ID 中间件集中处理通用行为。
- **FastAPI lifespan**：在应用启动时创建模型、agent 和数据库连接，在关闭时释放 checkpoint 资源。健康检查分为存活和就绪两种。

DeepAgents 自带文件工具和 `task` 子 Agent 工具；本项目使用默认 state backend，不配置 shell sandbox，因此 `execute` 不具备实际执行环境。请把本项目当作本地学习示例。SQLite saver 适用于轻量开发和小型项目；高并发或生产环境需要评估 PostgreSQL checkpoint。

## Skill 如何从 Agent 配置进入 DeepAgents

项目保留易读的 `skills/<name>/SKILL.md` 正文，同时在 `skill_definitions/` 为每个 Skill 建立本地 TOML 元数据。例如，`learning-agent.toml` 引用 `k12-edu-tutor`；`skill_definitions/k12-edu-tutor.toml` 将它映射到 `skills/k12-edu-tutor/`；Registry 校验 `SKILL.md` 的存在、名称和简介；DeepAgents 工厂再把来源配置为 `/skills/k12-edu-tutor/`。`CompositeBackend` 将这个虚拟路径映射回项目的 `skills/` 目录。

目前 `learning-agent` 使用 ModelScope 的 [`k12-edu-tutor`](https://modelscope.cn/skills/kissstrong/k12-edu-tutor)，`python-coach` 使用项目内的 `python-concept-tutor`。DeepAgents 会先发现 Skill 的名称和简介；用户问题符合简介时，再按需读取完整 `SKILL.md`。Skill 是指导模型如何完成任务的内容，不会自动增加工具；模型要执行操作，仍必须使用 Agent `tool_names` 中明确授权的工具。ReAct Runtime 当前不支持 DeepAgents Skill。

完整代码追踪和配置示例见[Skill Registry 教学说明](docs/learning/skill-registry.md)。Skill 正文通过 `/skills/**` 的写权限拒绝规则保护，Agent 可以读取并遵循内容，不能通过 DeepAgents 内置文件工具修改它。

## 检查与测试

```bash
./.venv/bin/pytest -q
./.venv/bin/ruff check .
```

测试通过注入 fake 应用服务验证 API 契约、请求校验和 `thread_id` 的复用，不需要配置有效的模型密钥，也不会调用模型提供方。
