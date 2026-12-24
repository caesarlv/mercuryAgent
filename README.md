# mercuryAgent

mercuryAgent 将对话、知识库和文档索引放在同一个 FastAPI 进程中。[对话工作台](http://127.0.0.1:8000/)默认使用**知识库问答 Agent**。原来的 `learning-agent` 已移除。

给自己的 Agent 配置资料时，打开[知识库](http://127.0.0.1:8000/knowledge)，搜索 Agent 并点击「配置知识库」。在可编辑的普通 Agent 对话中，顶部「知识库」会直接进入该 Agent 的配置。启用「Agent 专属知识库」可上传专属文件。需要复用已有资料时，打开「引用已有知识库」，选择库并填写查询时机。刚在新标签页建好库时，点击「刷新列表」即可，无需重填表单。

要单独体验知识库问答，可以按以下步骤操作。

1. 打开[全部资料库](http://127.0.0.1:8000/knowledge?view=libraries)，选择已有库，或点[新建通用知识库](http://127.0.0.1:8000/knowledge?view=create)创建并上传资料，也可以导入「检索实验」示例库。确认「允许知识库问答 Agent 读取」已开启，用「检索调试」检查原文。
2. 选择「带着这个问题去对话」，或回到工作台选择 `knowledge-agent` 和目标知识库。选择「智能问答」可让它查找关联条款、追问缺失条件、核对引用。选择「原文摘录」可直接阅读命中的原句。
3. 点击回答中的引用编号核对文档、版本和原文位置。详见[知识库的索引、检索与评测](docs/learning/knowledge.md)。

销售政策可按[一份手册、四种商户情况](docs/learning/knowledge.md#用一份销售手册验收后台)试用。在「元数据模型」点「从资料发现字段」，核对引文后保存。整篇共用的条件设在「适用范围」，差异条款可在原文的「章节范围」按章节提取。两类提取都可能向已配置的对话模型发送原文片段。对话里可选「业务条件」，展开回答中的「文档筛选」查看条件来源、章节过滤和缺失必填值的影响。详见[字段配置与提取](docs/learning/knowledge.md#库级字段与原文提取)和[适用日期](docs/learning/knowledge.md#文档适用范围与日期)。

[Agentic RAG 面试讲解](docs/learning/agentic-rag-interview.md)从两份容易混淆的通知讲解知识归属、召回前过滤、跨段取证、时效判断和评测。

工作台还提供 Python 教练、写作教练和联网搜索。它们使用各自的工具和运行时，无法借用知识库问答 Agent 的检索范围。需要无历史的单轮调用时，可使用 LangChain 接口。

点击顶部头像可查看当前用户。对话、知识库、连接器、管理后台和 Agent 编辑页都按这个身份加载。历史会话和消息保存在 SQLite 业务表，普通 Agent 的 LangGraph checkpoint 用于续聊和恢复审批。详见[用户、Agent 和会话归属](docs/learning/user-conversation-message-management.md)。

从后端开发转向 AI 架构，可以先看 [AI 架构师知识体系与八周路线](docs/learning/ai-architect-knowledge-map.md)，再用[架构实战手册](docs/learning/ai-architect-practice.md)练习运行时选型、Aira 源码对照和连接器线索提取设计。

想按步骤把本项目演进到平台级 Agent Runtime，可先阅读[对照 Aira Agent Platform 的迭代计划](docs/AGENTPLATFORM_EVOLUTION_PLAN.md)。计划按“会话 → Agent 定义 → Runtime 路由 → Tool/MCP → Skill → 事件流 → 插件 → 生产基础设施”递进，每一步都说明学习目标和完成标志。

第一至第六阶段已完成，并开始引入第八阶段的记忆能力。阅读[当前会话与 checkpoint 映射](docs/learning/user-conversation-message-management.md#普通-agent-怎样续聊)了解客户端对话 ID 与内部线程的关系；阅读[AgentDefinition 教学说明](docs/learning/agent-definition.md)理解本地配置，再看[Agent 声明可视化与存储说明](docs/learning/agent-definition-visualization.md)；然后阅读[RuntimeFactory 教学说明](docs/learning/runtime-factory.md)、[Tool Registry 教学说明](docs/learning/tool-registry.md)、[Skill Registry 教学说明](docs/learning/skill-registry.md)、[Agent 事件与流式输出说明](docs/learning/agent-events-streaming.md)、[HITL 人工审批说明](docs/learning/hitl.md)、[Agent Middleware 与 Token 统计说明](docs/learning/agent-middleware-token-usage.md)和[Mem0 长期记忆接入说明](docs/learning/memory-with-mem0.md)。另外，[Aira 的 Elasticsearch 事件日志说明](docs/learning/aira-elasticsearch-event-log.md)沿着平台源码讲清楚 ES 怎样支撑事件持久化、管理查询和平台级会话恢复。记忆章节则讲请求如何“检索 → 注入 → 执行 → 提取 → 保存”，以及 Mem0 与 checkpoint、事件日志的区别。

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

FastAPI 启动只读连接器目录。第一次调用对应工具或点击“同步目录”时，文件、导图和天气才通过 `npx` 启动，火山搜索才通过 `uvx` 启动。命令从启动终端的 PATH 获取，首次拉取包可能需要联网。服务就绪不代表所有外部工具都已连通。

[Swagger](http://127.0.0.1:8000/docs) 提供在线调试，[OpenAPI JSON](http://127.0.0.1:8000/openapi.json) 和 [ReDoc](http://127.0.0.1:8000/redoc) 提供接口说明。启动时，服务在 `data/mercury_agent.sqlite3` 保存本地用户、会话、消息和普通 Agent 的 LangGraph checkpoint，在 `data/knowledge.sqlite3` 保存知识库原件、版本、切片及全文索引。知识库问答与其他 Agent 共用会话列表，独立处理取证和历史记录。

[工作台](http://127.0.0.1:8000/)也可通过 `/app` 打开。输入框支持 Enter 发送、Shift+Enter 换行和中文输入法确认。Agent 选择列表由 `GET /api/v1/agents` 提供。打开「查看 Agent 声明」可以核对当前模型、运行时、系统提示词、工具、Skill 和审批配置。

顶部的[管理后台](http://127.0.0.1:8000/admin)可以查看 Agent、调整 DeepAgents 的 Skill 绑定、浏览 Skill 目录和进入知识库管理。选择「创建 Agent」，填写模型和系统提示词，打开「知识库」面板。启用「Agent 专属知识库」后，可在同一面板选择文件，点「发布并添加资料」后直接查看上传与索引状态，或先发布再添加。Agent 显示名可以使用中文。要同时查询已有的共享资料，勾选「引用已有知识库」，选库并说明何时查询。停用专属库会保留资料，再次启用会接回原库。已应用的配置在当前标签页暂存，刷新可以继续编辑。点击「发布并进入对话」后，新 Agent 的定义会保存在本机。在父 Agent 的「私有子 Agent」区可以创建、编辑和移除私有子 Agent。名称只需在当前父级内唯一。在「子 Agent 权限」里点「选择工具」，从完整工具目录勾选操作，并为每项设置「调用前确认」。点「应用选择」后再点「应用到父 Agent」，最后发布或保存父 Agent。创建页的列表和配置预览会列出各自的绑定。

**子 Agent 单独管理工具、审批和 Skill。** 例如父级负责拆分任务，工具列表留空。子级「统计员」绑定 `count_words` 并勾选「调用前确认」。父级可以委派给统计员，自己无法直接调用 `count_words`。统计员调用时会暂停等待用户确认。父级即使后来也启用该工具，两边的审批设置仍互不影响。绑定 Skill 不会授予工具权限，连接器仍需当前用户授权。

配置保存在同一个 TOML 的 `[[private_agents]]` 中，子级的 `tool_names`、`approval_required_tools`、`skill_names` 都是独立清单。审批清单只能包含子级自己启用的工具。新建时三个清单默认均为空。旧 TOML 缺少子级审批字段时，会按旧规则取子级工具与父级审批清单的交集，下一次保存时写入独立配置。显式的 `approval_required_tools = []` 表示该子级无需额外的调用确认。

列表右侧的「编辑」可以修改配置并立即应用。修改工具权限、Skill 或知识库绑定时，该 Agent 从新的模型上下文继续，原对话记录仍可查看。

请使用 `OPENAI_BASE_URL` 对应服务支持的模型名。普通 Agent 在 `agent_definitions/*.toml` 中声明模型。单轮 LangChain 接口和知识库问答读取 `.env` 的 `OPENAI_MODEL`。知识库问答的[专用 TOML 声明](agent_definitions/knowledge-agent.toml)指定 `runtime_type = "agentic_rag"`。模型只能在选中的库内请求补查，没有网页搜索、文件操作、Skill、长期记忆或工具审批权限。

### 让 Agent 在新对话里记得你

1. 右上角确认当前账号，点击顶部 [记忆与偏好](http://127.0.0.1:8000/memories)。「个人指令」决定怎么回答，例如“讲 Python 时对照 Java”。「个人记忆」统一查看你要求记住的事、自动整理出的事实和旧记忆，默认按更新时间倒序。你可以直接添加一句话。新建的普通文本默认按需参考。后台任务就在个人记忆上方。天气地点和范围收在「更多设置与历史」里。
2. 在管理后台编辑普通 Agent，选择「个人记忆」。读取与写入分别控制，默认都开。挂专属知识库、委派共享问答都能同时用个人记忆。专用的 `knowledge-agent` 和 `web-search-agent` 关闭个人记忆。
3. 同一账号选同一个普通 Agent，先问「北京明天下雨吗」，再开新对话问「未来一星期下不下雨」。未设默认城市时，可参考近 7 天同一 Agent 的天气查询。流式回答展开「查看过程」可看来源。指定其他地点时按当次要求查询。
4. 同一段对话里先说「本项目周报先列风险，最后写进度」，再说「这两点都给我记下来」。助手会结合前文整理成一条记忆。卡片会显示保存范围和正文，核对后点「确认保存」或「取消」。无需重复粘贴，也不用特定开头。
5. 以后说「在周报规则里补上负责人」或「把周报规则删掉」，助手会先查当前版本。更新和删除都需确认。直接要求新增本轮原话时，系统可直接保存。默认天气城市和个人指令属于账号设置，也能在记忆页编辑。
6. 在「更多设置与历史」里的「范围与历史」选择新会话默认的账号、助手或项目范围。已有会话沿用创建时的设置。可以在对话中要求「仅在本项目中保存」，项目须已绑定。同账号下绑定相同项目的助手可共享。
7. 看「查看过程」里的执行回执。「已参考」表示本轮读过记忆。主动要求保存时，以工具提交成功的回执为准。普通聊天的自动整理在回复完成后运行，进度显示在记忆页。
8. 试着在同一对话先说「我在学法语」，再说「这门语言每天练半小时」。打开[个人记忆](http://127.0.0.1:8000/memories)，选择相同的 Agent，点击「立即整理新对话」。在「后台整理任务」看处理轮数和变更，结果出现后展开「查看整理依据」核对两句原话。只说一句稳定偏好也能整理。模型可能因依据不足跳过，排队成功并不保证新增。
9. 默认空闲 10 分钟或攒满 24 轮触发，通常一批调用一次抽取模型。SQLite 提交后可查，向量索引单独同步。30 天内至少 3 个不同会话的一致回答偏好可生成待确认建议。相同工具顺序在 30 天内成功两次，也可在每 6 小时的「清理与归纳」中生成经验建议。两者都需要本人确认，后台不会修改个人指令。

**开关和边界**　`MEMORY_SESSION_IDLE_SECONDS=0` 只做单轮整理。`MEMORY_AUTO_CAPTURE_ENABLED=false` 关闭普通聊天自动整理，取消未完成的提取，仍允许主动保存。修改 `.env` 后重启服务。只处理新登记的对话，不迁移或回填历史数据。明确拒绝或删除会挡住匹配的旧证据和任务，同句里能独立定位的其他事实仍可整理。

[后台整理流程](docs/learning/memory-background-plan.md)用学习 Python 的例子串起整个流程。[显式操作、审批与 Java 类比](docs/learning/memory-consolidation.md)和[存储与查询 SQL](docs/learning/memory-with-mem0.md#按时序看写入)可对照源码阅读。执行 `.venv/bin/python eval/memory/inspect_policy.py` 可在临时库观察模拟对话，与[改造前的评审](docs/learning/memory-architecture-review.md)对照。

本地演示默认可以切换用户。多人共用服务前应配置 `CONNECTOR_ACCESS_KEYS`，服务端会校验请求身份。删除长期记忆不会改写原会话、checkpoint 或 SDK 历史文件。请勿把个人密钥发给模型。

长期记忆默认启用。后台模型提取事实，业务 SQLite 管理生效版本，Mem0 通过火山方舟生成向量，SDK 历史保存在 `data/mem0_history.db`。向量存储由 `MEMORY_MILVUS_URI` 控制，可连接标准版 Milvus，也可使用本地文件模式。知识库混合检索使用本机标准版 Milvus 的独立集合，和 Mem0 分开。正常上传默认建立 BM25 和稠密向量索引，调试页可逐路检查召回。默认向量模型为 `doubao-embedding-vision-251215`，输出 2048 维，需配置 `ARK_API_KEY`。详见[Mem0 长期记忆接入说明](docs/learning/memory-with-mem0.md)。

### TOS Skill 管理

托管 Skill 的正文存放在火山引擎 TOS，目录元数据保存在 SQLite。后台修改的 Skill 绑定随 Agent 配置保存，快捷绑定和完整编辑共用配置版本。首次配置时，在 `.env` 填写有目标 bucket 读写权限的 TOS Access Key/Secret Key：

```dotenv
TOS_ACCESS_KEY=你的子用户AccessKey
TOS_SECRET_KEY=你的子用户SecretKey
TOS_ENDPOINT=https://tos-cn-beijing.volces.com
TOS_REGION=cn-beijing
TOS_SKILL_BUCKET=skill-container
```

请使用最小权限的子用户密钥，仅授予 `skill-container` bucket 对象读取、写入权限；不要把密钥提交到 Git。没有配置 TOS 凭据时，服务仍能使用项目自带的本地 Skills，但上传/下载管理接口会返回 `503 tos_credentials_missing`。上传只接受不超过 64 KiB 的 UTF-8 `SKILL.md`，必须有 `name` 和 `description` YAML frontmatter；压缩包和可执行代码不会被解包或执行。

Swagger 中可操作 `POST /api/v1/skills` 上传文件、`GET /api/v1/skills` 查看目录、`GET /api/v1/skills/{name}/download` 下载托管 Skill，以及通过 `PUT /api/v1/skills/agents/{agent_name}` 替换 Agent 的 Skill 清单。绑定成功后立即重建该 Agent Runtime；已经开始的请求继续使用旧 Runtime，下一次请求使用新清单。详细的对象、缓存、Registry 与绑定链路见[TOS Skill 管理教学说明](docs/learning/tos-skill-management.md)。

### 用两个账号验证 Agent 归属

1. 在[管理后台](http://127.0.0.1:8000/admin)以 `local-user` 创建一个 Agent 并发布。服务端把创建者的用户 ID 写入 TOML 的 `owner_id`。即使没有专属知识库，创建的 Agent 也只对本人可见。
2. 默认本机演示模式下，点击右上角头像，新建或切换用户。新账号可使用系统共享的 `python-coach` 和 `connector-demo`，看不到上一步创建的 Agent。共享定义由管理员维护，使用时仍按每个人的权限筛选工具。
3. 切回 `local-user`，打开[连接器](http://127.0.0.1:8000/connectors)。管理员选择「授权对象」只改变给谁分配权限，页面顶部的当前用户保持不变。用「仅查询」把该账号的天气权限限制为只读。

**默认没有登录校验，只适合受信任的本机演示。** 使用个人资料前建议按 [.env.example](.env.example) 设置 `CONNECTOR_ACCESS_KEYS`，每个用户使用独立 Bearer 密钥。网页只把密钥保存在当前页面内存中，刷新或跳转后需要重新登录。详见[用户与会话接口](docs/learning/user-conversation-message-management.md)。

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

### 知识库问答 Agent

先用 `GET /api/v1/knowledge/bases` 查到当前用户可见且 `agent_enabled` 为真的库，取其 `id`。下例假设已经导入「检索实验」示例库，替换 `kb_id` 后即可试用。

```bash
curl -X POST http://127.0.0.1:8000/api/v1/agent/chat \
  -H 'Content-Type: application/json' \
  -d '{"agent_name":"knowledge-agent","kb_id":"替换为库ID","message":"支付超时能直接再下一单吗？"}'
```

`kb_id` 和 `message` 必填。首次请求省略 `thread_id`，后续在同一用户和库下传回响应中的 `thread_id`。换库时请新建对话。新用户尚未建库时，先[新建通用知识库](http://127.0.0.1:8000/knowledge?view=create)。

正常完成后，顶层返回 `thread_id`、`answer`、`status: "completed"` 和 `knowledge`。其中 `knowledge.kb_id` 标识本次查询的库。客户端要读取 `knowledge.status` 区分有依据的答案、追问、缺少资料、冲突和核验失败。引文及定位信息在 `knowledge.sources`。例如用户没有说明适用日期时，系统可能返回 `clarify`，这时应在原会话继续补充条件。

若需要 SSE 响应，请向 `POST /api/v1/agent/chat/stream` 发送相同的请求体。智能问答用 `knowledge_step` 报告进度。正文通过核验后一次发出，最终的 `turn_finished` 事件含 `data.answer` 和 `data.knowledge`。

```bash
curl -N -X POST http://127.0.0.1:8000/api/v1/agent/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"agent_name":"knowledge-agent","kb_id":"替换为库ID","message":"PAY-409 是什么意思？","strategy":"direct"}'
```

这两个 Agent 接口的 `strategy` 默认是 `agentic`，可改为 `direct` 只摘录原文。兼容入口 `POST /api/v1/knowledge/bases/{kb_id}/ask` 沿用 `query` 字段，默认 `direct`。两种策略都可能调用对话模型。若只想检查排序，请用知识库的 `/search` 接口。

配置了字段的库支持用 `scope.filters` 显式指定比较条件。检查 `knowledge.query_plan.filters` 可区分指定条件、原话或别名、语义推断。详见[自查询与筛选接口](docs/learning/knowledge.md#自查询与筛选接口)。

### 普通 Agent 多轮对话

明确指定普通 Agent 的名称，首轮省略 `thread_id`，续聊时传回同一 ID。

```bash
curl -X POST http://127.0.0.1:8000/api/v1/agent/chat \
  -H 'Content-Type: application/json' \
  -d '{"agent_name":"python-coach","message":"Python 的生成器如何工作？"}'

curl -X POST http://127.0.0.1:8000/api/v1/agent/chat \
  -H 'Content-Type: application/json' \
  -d '{"agent_name":"python-coach","message":"给一个简短的例子。","thread_id":"上一步返回的 ID"}'
```

普通 Agent 的内部线程格式为 `@长度:用户:agent[@revision]:thread`，例如 `@10:local-user:python-coach:t1`。方括号表示可选段。客户端只回传 `t1`。响应头中的 `X-Request-ID` 用于关联本次请求日志。

### 联网搜索

配置 `VOLCENGINE_SEARCH_API_KEY` 后，在对话页选择「联网搜索」。[web-search-agent](agent_definitions/web-search-agent.toml) 使用 `search_web` 检索公开关键词，按需用 `read_source` 核对本轮来源并给出出处。请勿提交内部材料或凭据。

### 工具调用人工审批（HITL）

普通 Agent 可以在 TOML 的 `approval_required_tools` 中指定需要审批的工具。工具请求暂停后，客户端可对 `status` 为 `waiting_approval` 的响应使用 `POST /api/v1/agent/approval`，传回原始 Agent 名、会话 ID、审批 ID 及 `approve` 或 `reject` 决定。旧版[审批教学示例](docs/learning/hitl.md)展示了 LangGraph interrupt 和 `Command(resume=...)` 的执行时序，文中的旧学习助手已停止提供。

### 普通 Agent 的流式对话与停止

如需边生成边接收进度，使用 SSE 接口：

```bash
curl -i -N -X POST http://127.0.0.1:8000/api/v1/agent/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"agent_name":"python-coach","message":"解释一下 Python 的生成器。"}'
```

事件包括 `turn_started`、`memory_retrieved`、`assistant_message`、`tool_started`、`tool_finished`、`memory_unchanged`、`memory_saved`、`memory_save_failed` 和 `approval_required`，并以 `turn_finished`、`turn_waiting_approval`、`turn_failed` 或 `turn_cancelled` 结束。客户端按顺序拼接 `assistant_message.data.delta`。每条事件包含 `request_id`、`run_id`、`agent_name` 和 `thread_id`。响应头 `X-Agent-Run-ID` 可用于请求停止：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/agent/stop \
  -H 'Content-Type: application/json' \
  -d '{"run_id":"替换成 X-Agent-Run-ID 的值"}'
```

停止信号和执行任务保存在当前进程内；客户端断开 SSE 时服务也会取消对应执行。普通 `/agent/chat` JSON 接口也能返回待审批状态。完整事件顺序、字段含义和代码路径见[Agent 事件与流式输出说明](docs/learning/agent-events-streaming.md)。

`agent_name` 选择本地 Agent 定义。请以 `GET /api/v1/agents` 的 `agents` 和 `definitions` 为准。遇到旧客户端保存的已下线名称，请重新选择可用的 Agent。

`python-coach` 使用 DeepAgents 和 Python 概念辅导 Skill。`writing-coach` 使用 ReAct，提供基础的模型与工具循环。知识库问答专用的 `agentic_rag` 运行时独立于这两条图执行路径。

### 查看已登记工具

```bash
curl http://127.0.0.1:8000/api/v1/tools
```

响应包含工具公开名、Python/MCP/CLI 来源、说明和 JSON 参数 schema。查看当前用户、Agent 和问题共同决定的候选工具，请用 [连接器管理](http://127.0.0.1:8000/connectors) 的检索预览。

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
│   ├── knowledge-agent.toml # 知识库问答，使用 agentic_rag
│   ├── web-search-agent.toml # 联网搜索与来源核对
│   ├── connector-demo.toml   # 共享示例，查询天气与工作目录
│   ├── feishu-assistant.toml # local-user 的只读飞书助手
│   ├── python-coach.toml    # Python 教练：选择 Python 概念辅导 Skill
│   └── writing-coach.toml   # 写作教练：只启用单词统计工具
├── skill_definitions/
│   ├── k12-edu-tutor.toml   # 保留的教学 Skill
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
│   ├── connectors/          # 连接池、工具目录、用户授权、凭据和检索中间件
│   ├── knowledge/           # 索引、检索、时效判断、问答与引文校验
│   ├── core/                # 配置、应用错误、请求上下文
│   ├── infra/
│   │   ├── tos.py           # 火山引擎 TOS 对象存储适配器
│   │   ├── memory.py        # 方舟 Embedding 适配器和 Mem0/Milvus Lite 装配
│   │   ├── runtime.py       # 按定义组装服务并从注册表选 RuntimeFactory
│   │   ├── runtime_factories.py # DeepAgents、ReAct 工厂和已编译 graph 适配器
│   │   └── mcp.py           # 内置 MCP 子进程的可信配置
│   ├── middleware/
│   │   └── request_id.py
│   ├── tools/
│   │   ├── registry.py      # Python/MCP/CLI 工具注册、来源和参数 schema
│   │   └── word_count.py    # 确定性 Python 工具
│   ├── web/
│   │   ├── knowledge.html   # 知识库管理和检索调试
│   │   └── index.html       # 移动端适配的对话工作台
│   └── main.py              # 应用工厂和异步资源生命周期
├── skills/
│   ├── k12-edu-tutor/       # 现有 Agent 均未绑定
│   └── python-concept-tutor/
│       └── SKILL.md         # Python 概念辅导流程
└── tests/                   # 注入 fake 服务的 API 契约测试
```

## 一次请求从进入到返回

下图以 `knowledge-agent` 的智能问答为例。客户端选择用户和库，服务端在每轮补检及保存前检查资料是否仍然有效。

```mermaid
sequenceDiagram
    participant U as 工作台
    participant A as Agent 接口
    participant K as 知识库问答
    participant S as SQLite
    participant V as Milvus
    participant M as 对话模型
    U->>A: 发送 kb_id、message 和可选的 thread_id
    A->>K: 核对本地用户、库和会话
    K->>S: 读取历史问题，校验问答授权与文档适用条件
    loop 在检索和模型调用预算内
        alt 已启用并可使用混合检索
            K->>V: 发送词元和方舟生成的查询向量
            V-->>K: 返回原生 RRF 候选
        else 向量生成失败且原生索引完整
            K->>V: 仅查询 BM25
        else 本地关键词库或 Milvus 不可用
            K->>S: 检索 FTS5
        end
        K->>S: 核对原文、关联章节与适用范围
        K->>M: 审查证据，必要时补查或追问
        M-->>K: 提交动作或带逐字引文的候选结论
    end
    opt 有候选结论
        K->>M: 再次核验结论与引用
    end
    K->>S: 核对索引代次和来源，记录会话
    K-->>A: 返回结果与状态
    A-->>U: 展示答复及可用的出处
```

### 1. 服务启动与资源创建

`main.py` 的 `create_app()` 创建应用并挂载路由。lifespan 从 `.env` 读取配置，打开本地记录库和 SQLite checkpointer，从内置 JSON 或 SQLite 加载 MCP 元数据，登记飞书 CLI 的帮助与执行两个入口，注册代理并加载 Agent 定义。DeepAgents 和 ReAct 由工厂创建图。知识库问答使用单独的服务实例，索引线程随应用启动和退出。路由通过 `app.state.services` 访问这些资源。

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

知识库问答根据 `kb_id` 校验访问范围，在知识库模块中执行检索、证据核对与会话保存。普通 Agent 根据名称找到 `AgentRuntimeService`，通过 `AgentRuntime.ainvoke()` 执行选中的图。LangGraph 以用户、Agent、上下文版本和会话 ID 区分普通 Agent 图状态，客户端只需保留返回的 `thread_id`。

### 6. 错误与响应

成功结果由 Pydantic 响应模型限制字段形状，再转换成 JSON。应用服务遇到模型调用失败时抛出 `UpstreamModelError`；统一错误处理器将它映射为 `502` 和稳定的错误结构。未预期异常映射为不暴露内部细节的 `500`。请求 ID 中间件最终把关联 ID 写入响应头，并记录请求耗时和状态码。

## 接入 MCP 服务

**先试一次。** 打开 [连接器管理](http://127.0.0.1:8000/connectors)，选择 `connector-demo`，在检索预览输入“北京明天天气预报”。留意天气预报工具的排名与连接池计数。然后在 [聊天工作台](http://127.0.0.1:8000/) 选择“连接器练习”，发送相同问题，再回管理页刷新。模型真正调用工具后，才会有调用记录。这个示例只绑定天气查询和工作目录的只读工具，不依赖专属知识库。

[按四个阶段读代码，附 Java 对照和时序图](docs/learning/connectors.md) · [OAuth 和个人令牌配置](docs/learning/connector-oauth.md) · [Swagger](http://127.0.0.1:8000/docs)

| 阶段 | 现在做了什么 | 从哪里看 |
| --- | --- | --- |
| 一 | 按需连接、复用、超时、空闲淘汰 | `connectors/pool.py` |
| 二 | 内置目录、SQLite 缓存、手动与定时同步、更新运行时 | `connectors/registry.py`、`connectors/service.py` |
| 三 | 用户授权、OAuth、加密的个人令牌、撤销 | `api/identity.py`、`connectors/credentials.py` |
| 四 | 授权后用 BM25、向量、RRF 选工具，显示调用耗时与状态 | `connectors/selection.py`、`web/connectors.html` |

默认仍是本机单进程学习模式。`local-user` 默认可用已配置的本机 MCP，其他用户须由管理员授予。飞书 CLI 需要单独绑定。远程 MCP 需要启用本地 API 密钥和凭据加密，访问地址由部署配置确定。手动同步和授权即时生效。定时同步与外部工具向量模型默认关闭。

### 试用飞书助手

飞书助手有 **2 个模型入口，23 项可选择的只读操作**。DeepAgents 根据 [feishu-cli Skill](skills/feishu-cli/SKILL.md) 的指引，按需用 `feishu_cli_help` 查询本机 CLI 的 `--help`，再用 `feishu_cli_execute` 提交命令路径和结构化参数。每项操作都要单独通过本站授权和飞书权限检查。

1. 在运行 FastAPI 的电脑上配置 `lark-cli` 和飞书应用。用管理员 `local-user` 打开[连接器 → 飞书](http://127.0.0.1:8000/connectors?user_id=local-user#feishu)，当前账号和授权对象都选自己。仅支持该账号自绑。
2. 按需授权有两个入口。可以在[工作台](http://127.0.0.1:8000/)选择「飞书助手」，问“今天的飞书日程有哪些”，等它提出「日程列表」申请。也可以在连接器页勾选常用操作。界面单独显示总数、已勾选数和实际可用数。
3. 缺飞书权限时点「飞书扫码授权」。在居中弹窗用飞书扫一扫，或打开其中的飞书链接。请先核对账号、应用和请求范围。页面每 3 秒检查一次结果。刷新后保持相同勾选再点扫码，可以找回仍有效的二维码。**重新登录可能改变本机 CLI 原有授权**，请勿分享临时链接或二维码。
4. 在聊天中点「允许追加并继续」或「已授权，继续」，原任务会从 checkpoint 恢复。可以拒绝。连接器页修改的勾选则需「确认授权」或「保存授权范围」。同一账号的 Agent 共用连接器授权。若飞书应用缺少权限，个人扫码无法替代企业审核，详见[授权流程与审批人](docs/learning/connectors.md#对话中按需追加飞书权限)。

旧版绑定首次成功核对时只保存当时有权限的操作，新增范围需手动勾选。CLI 子进程有独立临时目录，仍能访问主机资源。请只查询获准交给模型的资料。详见[逐步示例、权限表与隔离范围](docs/learning/connectors.md#绑定本机飞书-cli)和[离线链路测试](tests/test_feishu_agent_flow.py)。

### 本机 MCP 服务

项目当前配置了四项 MCP 能力：[filesystem](https://modelscope.cn/mcp/servers/@modelcontextprotocol/filesystem)、[mind-map-mcp](https://modelscope.cn/mcp/servers/WEIAIb/mind-map-mcp)、[`@dangahagan/weather-mcp`](https://www.npmjs.com/package/%40dangahagan/weather-mcp) 和火山引擎豆包搜索。前三项通过本机 `npx` 启动；豆包搜索使用 PyPI 上的 MCP 包，由 `uvx` 在隔离环境运行。MCP 进程提供标准工具协议，天气和搜索的实际数据仍来自各自的在线服务。

### MCP 服务和 Agent 可用工具

| MCP 服务 | 启动配置 | 登记的工具示例 | 工具用途 |
| --- | --- | --- | --- |
| 文件 `local_filesystem` | `npx --yes @modelcontextprotocol/server-filesystem@2.3.0 <工作目录>` | `local_filesystem_read_text_file` | 读写受限工作目录，具体权限由 Agent 清单和审批规则控制。 |
| 思维导图 `mind_map` | `npx --yes @lucianaib/mind-map-mcp@3.0.0` | `mind_map_generate_mindmap(content)` | 把主题或说明文字交给服务生成思维导图，返回生成状态和导图链接。服务使用 Coze 工作流，因此需要网络。 |
| 天气 `weather` | `npx -y @dangahagan/weather-mcp@1.100.10` | `weather_get_weather_summary`、`weather_get_forecast`、`weather_get_current_conditions`、`weather_get_alerts`、`weather_search_location` | 天气服务提供地点查找、实况、预报和预警。可用 `connector-demo` 练习。 |
| 火山引擎搜索 `volcengine_search` | `uvx --python 3.12 --from 'mcp-server-askecho-search-infinity>=0.2.0' mcp-server-askecho-search-infinity` | `volcengine_search_web_search` | 联网搜索 Agent 通过 `search_web` 查询公开信息并保留来源。 |

豆包搜索 API Key 在火山引擎联网搜索控制台创建，放入本机 `.env` 的 `VOLCENGINE_SEARCH_API_KEY`。服务把密钥通过子进程环境变量传给搜索 MCP，不写进 Agent TOML 或工具目录接口。`.env` 已被 Git 忽略，`.env.example` 只包含空占位。搜索服务由火山引擎按其账号和搜索产品规则计量；请在控制台查看当前额度及计费说明。

### MCP 与 Registry 的关系

`ConnectorRegistry` 读取可用服务的元数据。`ToolRegistry` 按 `服务名_原始工具名` 登记一个代理，例如 `weather_get_forecast`。运行时先按 Agent 定义、用户授权与问题选择工具。代理真正被调用时，连接池才按服务、用户和凭据版本取得单服务 `MCPAdapter`，并用原名 `get_forecast` 访问上游。

天气 MCP 作为本机子进程启动。`npx` 按需下载并运行 npm 包；天气数据请求由该服务访问上游数据源。配置中的 `WEATHER_UNITS=metric` 将默认单位设为公制单位；`ENABLED_TOOLS=all` 要求服务公布全部工具，实际可用范围取决于 Agent 清单和用户权限。「仅查询」禁用保存、列出、查看和删除收藏地点。

### 本地文件访问范围

默认只允许访问项目根目录下的 `mcp_workspace/`。服务启动时会自动创建这个目录；filesystem MCP 只把这个目录作为允许目录传入，因此它不能通过正常工具访问桌面、下载目录或项目中的其他位置。要换成其他目录，在 `.env` 中设置：

```dotenv
MCP_FILESYSTEM_ROOT=/Users/你的用户名/Documents/AgentFiles
```

`connector-demo` 只绑定文件查询工具。本工作区的 `agent-common` 还配置了写入、移动等操作，执行时需要人工审批。请只授予可信用户访问工作目录的权限。

DeepAgents 自带的 `read_file`、`write_file` 等工具操作的是 Agent 图状态里的虚拟文件，不是 Mac 磁盘。filesystem MCP 工具名前缀为 `local_filesystem_`，用于区分本地文件操作。

思维导图 MCP 原始工具名为 `generate_mindmap`，接收 `content` 文本并返回生成状态和思维导图链接；经 Registry 命名后 Agent 使用 `mind_map_generate_mindmap`。它由 `npx --yes @lucianaib/mind-map-mcp@3.0.0` 启动；服务需要访问 Coze 工作流。在 `GET /api/v1/tools` 可查看已登记的名称和参数。

### 火山引擎搜索是怎样接入的

主项目与火山搜索 MCP 都要求 Python 3.12 或更高版本。主项目的 `.python-version` 选择 Python 3.12 系列并运行在 `.venv`；搜索 MCP 由 `uvx --python 3.12` 在独立缓存环境启动，因此它的依赖不会装进主项目环境。`uvx` 从 PyPI 下载官方发布包及依赖；首次启动需要网络，首次解析或下载依赖可能需要一些时间。当前项目使用本机 stdio MCP，不需要额外创建云端网关。

接入链路可以按以下顺序阅读：

1. 在火山引擎豆包搜索控制台创建搜索 API Key，将它填入 `.env` 的 `VOLCENGINE_SEARCH_API_KEY`。
2. `core/config.py` 用 Pydantic Settings 读取密钥，并以 `SecretStr` 避免普通字符串展示密钥。
3. `infra/mcp.py` 生成火山 MCP 的启动配置，搜索 API Key 通过子进程环境变量传入。
4. FastAPI 启动时装配代理。执行搜索时，连接池首次进入 `MCPAdapter` 生命周期，发现原始工具并执行 `web_search`。
5. `tools/registry.py` 为每个工具登记来源和 JSON Schema。联网搜索运行时通过 `web-search-agent.toml` 声明的 `search_web` 和 `read_source` 检索并核对来源。
6. 空闲到期、撤权或 FastAPI 关闭时，连接池释放相应子进程。

搜索能力需要有效的 `VOLCENGINE_SEARCH_API_KEY`。可在 `GET /api/v1/tools` 查看本地登记的工具，在 `GET /api/v1/agents` 检查对应 Agent 的授权清单。工作台选择「联网搜索」可试用公开问答。知识库问答不会使用这些联网工具。

首次调用若提示找不到 `npx`，确认 Node.js 与 npm 已安装，并确保启动 FastAPI 的终端能找到 `npx`。若提示找不到 `uvx`，确认已安装 `uv` 并确保它位于启动服务的 `PATH` 中。火山搜索首次启动需要从 PyPI 下载包和依赖；若下载失败，检查 PyPI 网络访问或配置可用的包镜像。升级服务后，请在连接器管理页同步目录并检查工具名称和参数。

## 核心组件速读

- **`ChatOpenAI`** 使用 `OPENAI_API_KEY` 和可选的 `OPENAI_BASE_URL`。请在工作台的 Agent 声明中核对模型。
- **`AgentDefinition`**：Pydantic 模型校验 TOML 中的 Agent 名称、版本、runtime、提示词、模型、工具名和 Skill 名称。它描述 Agent 配置，不负责执行。
- **Agent 声明查看器** 从 `/api/v1/agents` 读取当前账号可见的声明，显示个人或共享归属、系统提示、模型、运行时、工具、Skill 和审批清单。
- **本地 Agent 定义加载器**：启动时读取 `agent_definitions/*.toml`，校验重复名称和字段；工具或 Skill 引用不存在时阻止应用启动。
- **`ToolRegistry`**：在内存中登记 Python 工具和 MCP、CLI 代理，保存公开名、来源、说明与 JSON Schema；`resolve()` 只返回 Agent 清单中精确指定的对象。
- **`SkillRegistry`**：读取 `skill_definitions/*.toml`，校验 Skill 名唯一、来源目录和 `SKILL.md` frontmatter，再把 Agent 的 Skill 名称解析成 DeepAgents 可发现的虚拟目录。
- **`AgentRuntime`**：应用服务调用的运行时接口，包括异步执行、生命周期流和读取 checkpoint 状态；实现可以是 DeepAgents 或基础 ReAct 图。
- **`RuntimeFactory`**：`infra/runtime.py` 按 `runtime_type` 从注册表选择工厂；工厂负责创建具体引擎，未知类型在启动时明确失败。
- **`AgentService`** 提供 Agent 目录并负责普通 Agent 的图执行。知识库问答由专用服务在限定的库内执行。
- **基础 ReAct Agent**：`langchain.agents.create_agent` 创建模型与工具循环；它共享 LangGraph checkpoint，但不包含 DeepAgents 的 Skills 和虚拟文件后端。
- **LangChain Runnable/LCEL**：`PromptTemplate | model | StrOutputParser()` 表达“提示模板 → 模型 → 文本输出”的单轮数据流。
- **DeepAgents `create_deep_agent`**：创建带 agent harness 的可运行 graph；每个本地 Agent 定义决定使用哪个模型、系统提示词、工具和 Skill。
- **DeepAgents Skills**：`skills/<name>/SKILL.md` 保存具体流程；`skill_definitions/<name>.toml` 说明版本和来源；Agent 的 `skill_names` 经 Registry 校验后变成 `/skills/<name>/`。DeepAgents 先看到名称和简介，任务相关时再读取正文。`CompositeBackend` 把 `/skills/` 映射到本地 Skills 文件夹，其余虚拟文件仍走默认 `StateBackend`；文件工具的权限规则禁止 Agent 写入 `/skills/**`。
- **`@tool`**：将带类型注解和说明的 Python 函数暴露给模型供其选择调用。`count_words` 是确定性工具，便于观察 tool calling。
- **LangGraph checkpointer**：`AsyncSqliteSaver` 将 Agent 的图状态持久化；每轮运行通过 `configurable.thread_id` 选择状态线程，内部 ID 包含用户、Agent、可选上下文版本和会话 ID。
- **HITL 中间件**：`HumanInTheLoopMiddleware` 在定义指定的工具执行前发起 LangGraph interrupt；用户决定通过 `Command(resume=...)` 送回原 thread checkpoint。
- **Token 统计 middleware**：`TokenUsageMiddleware` 继承 LangChain `AgentMiddleware`，在模型调用返回后累计 `AIMessage.usage_metadata`；每个请求通过自己的 runtime context 携带统计器，普通 API 返回统计，流式 API 发 `token_usage` 事件，H5 页面显示输入、输出和总量。
- **FastAPI 应用结构**：`main.py` 负责应用创建和 lifespan；`api/v1` 只处理 HTTP 输入输出；`Depends` 将请求转给应用服务；错误处理器和请求 ID 中间件集中处理通用行为。
- **FastAPI lifespan**：在应用启动时创建模型、agent 和数据库连接，在关闭时释放 checkpoint 资源。健康检查分为存活和就绪两种。

DeepAgents 自带文件工具和 `task` 子 Agent 工具；本项目使用默认 state backend，不配置 shell sandbox，因此 `execute` 不具备实际执行环境。请把本项目当作本地学习示例。SQLite saver 适用于轻量开发和小型项目；高并发或生产环境需要评估 PostgreSQL checkpoint。

## Skill 如何从 Agent 配置进入 DeepAgents

以 `python-coach` 为例，`agent_definitions/python-coach.toml` 引用 `python-concept-tutor`，对应的 Skill 声明位于 `skill_definitions/python-concept-tutor.toml`。Registry 检查 `SKILL.md` 的存在、名称和简介。DeepAgents 工厂把它放到 `/skills/python-concept-tutor/`，由 `CompositeBackend` 映射到项目的 Skills 目录。

DeepAgents 按需读取完整的 Skill 正文。工具权限由 Agent 定义单独控制。ReAct 和知识库问答运行时均不支持挂载 DeepAgents Skill。

完整代码追踪和配置示例见[Skill Registry 教学说明](docs/learning/skill-registry.md)。Skill 正文通过 `/skills/**` 的写权限拒绝规则保护，Agent 可以读取并遵循内容，不能通过 DeepAgents 内置文件工具修改它。

## 检查与测试

```bash
./.venv/bin/pytest -q
./.venv/bin/ruff check .
```

测试通过注入 fake 应用服务验证 API 契约、请求校验和 `thread_id` 的复用，不需要配置有效的模型密钥，也不会调用模型提供方。

真实对话模型的知识库回归单独运行，使用合成资料，可能产生模型费用。详见[知识库评测说明](eval/knowledge/README.md)。
