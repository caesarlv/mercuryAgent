# mercuryAgent

mercuryAgent 将对话、知识库和文档索引放在同一个 FastAPI 进程中。[对话工作台](http://127.0.0.1:8000/)租户默认提供**知识库问答**，其余 Agent 由租户自行创建。原来的 `learning-agent` 和内置 `web-search-agent` 已移除。

本机 `APP_ENV=dev` 使用 **SQLite、Milvus 和 Neo4j**，云端 `APP_ENV=prod` 使用 **MySQL 8.4、Milvus 和 Neo4j**。见[本地与 ECS 启动、验收及更新](deploy/README.md)。

### 登录与管理

选择工作区后用用户名和密码登录。新用户提交注册申请，工作区管理员或超级管理员审核通过后才能登录。超级管理员由部署者直接改库指定，租户管理员由超级管理员任免。详见[注册审核、三级权限与授权 SQL](deploy/accounts.md)。配置文件里的旧密钥仅用于兼容 API 调用。网页不再要求输入密钥。

### 多租户工作区

在项目根目录执行下面命令，参数依次是租户 ID、首位管理员、其他成员。示例中两个部门都可以有名为 `dev` 的成员。以下命令用于初始化兼容的 API 账号，工作区管理员负责共享 Agent 和技能，知识库负责人决定谁能阅读和编辑文档。

```bash
.venv/bin/python -m mercury_agent.tenant_admin create north owner dev --name 北区
.venv/bin/python -m mercury_agent.tenant_admin create south owner dev --name 南区
.venv/bin/fastapi run --host 127.0.0.1 --port 8000 src/mercury_agent/main.py
```

命令生成独立随机密钥，写入已有项目 `.env` 的 `TENANTS`，文件权限设为 600。只将对应成员自己的密钥交给本人。修改后重启单个 FastAPI 进程。网页使用账号密码登录，顶部显示租户与账号。首次登录后，浏览器用 HttpOnly Cookie 恢复登录，有效期 7 天。同一地址下刷新、跳转、新开标签页均可继续使用。在右上角账号菜单可切换账号或退出。客户端发 `Authorization: Bearer <成员密钥>`，含 `user_id` 的接口使用对应成员 ID。可选的 `X-Tenant-ID` 只检查是否匹配，不能用来切换租户。请通过 HTTPS 反向代理对外服务。

| 部署操作 | 命令 |
| --- | --- |
| 增加成员 | `.venv/bin/python -m mercury_agent.tenant_admin add north alice` |
| 增加管理员 | `.venv/bin/python -m mercury_agent.tenant_admin add north ops --admin` |
| 更换密钥 | `.venv/bin/python -m mercury_agent.tenant_admin rotate north alice` |
| 撤销登录 | `.venv/bin/python -m mercury_agent.tenant_admin revoke north alice` |

**撤销登录后仍保留历史资料。不要把旧成员 ID 分配给其他人。** 不能撤销最后一个管理员。也可以通过受信任的部署环境直接设置 `TENANTS`，结构示意见 [.env.example](.env.example)。环境变量有更高优先级，采用这种方式时在部署环境中管理。留空则保持原有本机模式和数据，未配置访问密钥时仅用于可信本机调试。新租户从独立空工作区启动，不复制个人账号、私有 Agent、聊天、图谱或授权。

[分发逻辑](src/mercury_agent/tenancy.py)在进入业务路由前校验成员密钥或网页会话，按租户选择独立的 FastAPI 子应用和服务实例。OAuth 回调通过一次性 state 找到对应的凭据库。租户内继续按创建者隔离 Agent、会话、记忆和文件。只有内置模板面向租户成员共享。默认存储位置如下。

| 资源 | 隔离方式 |
| --- | --- |
| 账号、消息、checkpoint、凭据、知识库 | dev 每租户独立 SQLite 文件，prod 每租户独立 MySQL 库 |
| Agent 定义、技能缓存 | `data/tenants/<租户ID>/` 独立子目录 |
| TOS 图片与托管技能 | 各自桶的 `tenants/<租户ID>/` 前缀 |
| Mem0、Milvus | 每租户独立的历史库和 Milvus 集合后缀 |
| Neo4j | 共享实例，服务端按租户、库、权限和适用范围分组。每条关系回查有效版本与证据 |
| 执行与连接器 | 独立 Agent 实例、运行中断、工具池、凭据、MCP 工作目录 |

当前适合少量租户的单进程部署。所有租户一起启动，模型凭据、宿主机计算资源和运维日志由部署方统一管理。租户之间没有独立的 CPU、内存或费用配额。工作区管理员不能通过接口修改租户清单或在宿主机上注册新命令。

### 从文档到图谱

打开[证据与治理](http://127.0.0.1:8000/graph/manage)，或在[图谱](http://127.0.0.1:8000/graph)选择知识库后点击「证据与治理」。旧版图谱仍可以浏览。要查看新证据，请对目标文档执行一次「重新建图」，会调用配置的抽取和向量模型。系统不批量回填。

1. **原件与换版**。知识库和图谱页上传同一份原件。同一库同名文件会生成新版本。只有新索引成功后才发布，失败继续使用旧版。自动发布和手动切换都调用 [documents.publish](src/mercury_agent/knowledge/documents.py)。切换、删除及权限变更会立即停止提供受影响的旧图组，登记异步清理并重建组内仍有效的文档。过渡期间可查原文。单独追加文件保留已有结果。
2. **来源**。「证据与审核」按实体、关系、文件名或引文搜索。每条显示原文、文件版本、章节和片段，解析结果有页码时显示页码。关系图合并同名三元组的文档来源，证据页分开展示。逐字校验能证明引文存在，业务含义仍需审核。
3. **增量**。[片段抽取](src/mercury_agent/knowledge/graph_facts.py)按逻辑文档、正文与标题、起始日期、模型和本体规则计算摘要。不变片段复用原始抽取，关系仍按当前权限和审核结果投影，可能重新计算图向量。「重新建图」强制重新抽取。「各文档抽取与复用情况」显示片段数。
4. **本体**。在「本体与别名」点击「填入示例」，修改后保存。比如限定“项目 → 负责人 → 员工”，允许员工提供“部门”属性。填写关系白名单后，未声明的类型组合、属性、伪造引文、无效日期会导致校验失败。保存使用版本号防止覆盖他人的配置。
5. **纠正**。给实体配置别名可以合并称呼，移除映射可拆开。单条事实可以纠正同名误合并、确认、驳回、撤销审核。修改后的证据也要匹配原文。审核按文档和原始事实指纹保留，原文事实变化需要重新核对。设置 `exclusive: true` 后，同组同一时期的多个目标会出现在冲突列表，点击后可核对各自来源。
6. **两个时间**。业务日期回答“当日关系是否有效”，开始日包含，结束日不包含。文档自身的到期日按原规则包含当日。图谱时点回答“当时系统展示过什么”，按快照生效时间查询。两者可组合，例如查看上周系统对本月负责人的记录。库负责人可查历史快照，删除文档级联清除其快照。历史只从启用新抽取链路开始。
7. **分析与问答**。「关系分析」输入起点和终点，按无向最短路径查找，展示边的原始方向。影响范围按入边反向追溯，只有依赖语义的边才适合解读为业务影响。中心性采用归一化度数，社区使用标签传播。不同访问范围分开分析。普通 Agent 通过 `graph_search` 按需找关系，指定 `as_of` 和实体名可查当前版本的业务日期。知识库问答把关系命中的原文片段补入检索候选，按原文作答。

**验证成员权限**。用库负责人账号创建通用库，打开「成员权限」给同租户其他成员只读或读写权限。成员可把允许 Agent 检索的库直连到自己的 Agent。撤销后每次检索都重新检查身份。已发送的聊天内容和导出的文件仍由接收者持有。专属库不能共享。历史、审核和权限设置由负责人管理。

接口前缀为 `/api/v1/knowledge/bases/{kb}`，可在 [Swagger](http://127.0.0.1:8000/docs) 直接查看参数。使用 `GET /graph/insights` 查询证据和分析，`PUT /graph/policy` 保存本体，`PUT /graph/reviews` 提交审核，`GET/PUT /members` 管理共享。

### 一份知识库，多个 Agent 使用

1. 打开[知识库](http://127.0.0.1:8000/knowledge)，新建通用库并上传资料。库和文档独立管理。列表显示当前账号可见的绑定，点击「图谱」可继续追加文档。
2. 切换到 [Agent 绑定](http://127.0.0.1:8000/knowledge?view=agents)，选择「配置知识库」。勾选一个或多个通用库，选择混合、全文或向量检索。混合模式可兼容纯关键词库。需要关系查询时开启「图谱检索」，保存后即可使用。
3. 想让另一个 Agent 复用同一批资料，直接勾选同一个库。取消勾选并保存即解除绑定，文件和索引继续保留。改动绑定或检索策略会切换模型上下文，原聊天记录仍可查看。

**绑定和检索如何实现**

- Agent 定义里的 `knowledge_base_ids` 保存直连通用库 ID 数组，最多 12 个。多个定义可重复引用同一个 ID。`retrieval_mode` 支持 `hybrid`、`lexical`、`dense`。创建和编辑接口分别是 `POST /api/v1/agents`、`PUT /api/v1/agents/{name}`。编辑时携带 `original`，省略新字段时保留旧配置。
- 绑定后自动装配 [knowledge_search](src/mercury_agent/knowledge/bound_search.py)，按库检索，保留文件、版本和片段号。每库最多取 4 段，合计最多 12 段，每段最多 800 字。勾选图谱检索会在 `tool_names` 中启用 `graph_search`，逐库查关系和出处，库间不自动连边。
- [Agent 发布接口](src/mercury_agent/api/v1/routes/agents.py)校验绑定者有库管理权限且库已开放问答。运行时按当前账号复核所有绑定的读取权限。任一绑定被撤权时，本轮会被阻止，请解除该绑定或恢复权限。模型只能传查询文本。
- 现有「专属知识库」保留独立权限和问答工具。需要由知识库问答 Agent 独立核对时，可选「高级 · 委派单库问答」。图谱检索覆盖直连库、已启用专属库和委派库，直连原文检索只覆盖勾选的通用库。

要单独体验知识库问答，可以按以下步骤操作。

1. 打开[全部资料库](http://127.0.0.1:8000/knowledge?view=libraries)，选择已有库，或点[新建通用知识库](http://127.0.0.1:8000/knowledge?view=create)创建并上传资料，也可以导入「检索实验」示例库。确认「允许 Agent 读取此库」已开启，用「检索调试」检查原文。
2. 选择「带着这个问题去对话」，或回到工作台选择 `knowledge-agent` 和目标知识库。选择「智能问答」可让它查找关联条款、追问缺失条件、核对引用。选择「原文摘录」可直接阅读命中的原句。
3. 点击回答中的引用编号核对文档、版本和原文位置。详见[知识库的索引、检索与评测](docs/learning/knowledge.md)。

销售政策可按[一份手册、四种商户情况](docs/learning/knowledge.md#用一份销售手册验收后台)试用。在「元数据模型」点「从资料发现字段」，核对引文后保存。整篇共用的条件设在「适用范围」，差异条款可在原文的「章节范围」按章节提取。两类提取都可能向已配置的对话模型发送原文片段。对话里可选「业务条件」，展开回答中的「文档筛选」查看条件来源、章节过滤和缺失必填值的影响。详见[字段配置与提取](docs/learning/knowledge.md#库级字段与原文提取)和[适用日期](docs/learning/knowledge.md#文档适用范围与日期)。

[Agentic RAG 面试讲解](docs/learning/agentic-rag-interview.md)从两份容易混淆的通知讲解知识归属、召回前过滤、跨段取证、时效判断和评测。

工作台还提供 Python 教练和写作教练。它们使用各自的工具和运行时，无法借用知识库问答 Agent 的检索范围。需要无历史的单轮调用时，可使用 LangChain 接口。

点击顶部头像可查看当前用户。对话、知识库、连接器、管理后台和 Agent 编辑页都按这个身份加载。历史会话和消息保存在当前工作区的业务表，普通 Agent 的 LangGraph checkpoint 用于续聊和恢复审批。详见[用户、Agent 和会话归属](docs/learning/user-conversation-message-management.md)。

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
test -f .env || cp .env.example .env
# 编辑 .env，填写 OPENAI_API_KEY、ARK_API_KEY 和 VOLCENGINE_SEARCH_API_KEY；按需设置模型地址
# 本机 uv 管理的 Python 位于 ~/.local/share/uv-python
UV_PYTHON_INSTALL_DIR="$HOME/.local/share/uv-python" python3 -m uv sync --python 3.12 --all-groups
./.venv/bin/python --version
bash deploy/bootstrap.sh
```

在 Mac 上安装 Colima 和 Docker CLI，在项目 `.env` 中设 `APP_ENV=dev` 和 `DATABASE_BACKEND=sqlite`。SQLite 直接读写文件。通过脚本、FastAPI 或 Uvicorn 启动时，应用先按需启动专用的 `colima-mercury`、Milvus 和 Neo4j，再打开各租户工作区。退出应用会保留容器，重启复用原卷。云端设 `APP_ENV=prod` 和 `DATABASE_BACKEND=mysql`，数据库服务由运维独立管理。

项目要求 Python 3.12 或更高版本；`.python-version` 让 uv 选择 Python 3.12 系列，并创建/同步对应的 `.venv`。这里的 `python3 -m uv` 只运行 uv 包管理器；服务由 `./.venv/bin/fastapi` 使用项目虚拟环境的 Python。若 `uv` 命令已在 PATH，也可以用 `uv sync` 和 `uv run fastapi dev src/mercury_agent/main.py`。裸跑 `python3 --version` 可能仍显示系统 Python 3.9.6，这是正常的。

FastAPI 启动只读工具目录。搜索和天气由独立服务提供 Streamable HTTP 接口。在 Mac 上先安装 Node.js 22.7+，准备好 .env 后运行 `bash deploy/install-mcp.sh`。仅文件工具按需使用 `npx`。详见[部署说明](deploy/README.md)。

[Swagger](http://127.0.0.1:8000/docs) 提供在线调试，[OpenAPI JSON](http://127.0.0.1:8000/openapi.json) 和 [ReDoc](http://127.0.0.1:8000/redoc) 提供接口说明。服务使用当前环境的数据库保存用户、会话、消息、LangGraph checkpoint 和知识库记录。知识库问答与其他 Agent 共用会话列表，独立处理取证和历史记录。

[工作台](http://127.0.0.1:8000/)也可通过 `/app` 打开。输入框支持 Enter 发送、Shift+Enter 换行和中文输入法确认。Agent 选择列表由 `GET /api/v1/agents` 提供。打开「查看 Agent 声明」可以核对当前模型、运行时、系统提示词、工具、Skill 和审批配置。

顶部的[管理后台](http://127.0.0.1:8000/admin)可以查看 Agent、调整 DeepAgents 的 Skill 绑定、在具体 Agent 下上传或下载托管技能和进入知识库管理。选择「创建 Agent」，填写模型和系统提示词，打开「知识库」面板。启用「Agent 专属知识库」后，可在同一面板选择文件，点「发布并添加资料」后直接查看上传与索引状态，或先发布再添加。Agent 显示名可以使用中文。要同时查询已有的共享资料，勾选「引用已有知识库」，选库并说明何时查询。停用专属库会保留资料，再次启用会接回原库。已应用的配置在当前标签页暂存，刷新可以继续编辑。点击「发布并进入对话」后，新 Agent 的定义会保存在本机。在父 Agent 的「私有子 Agent」区可以创建、编辑和移除私有子 Agent。名称只需在当前父级内唯一。在「子 Agent 权限」里点「选择工具」，从完整工具目录勾选操作，并为每项设置「调用前确认」。点「应用选择」后再点「应用到父 Agent」，最后发布或保存父 Agent。创建页的列表和配置预览会列出各自的绑定。

**子 Agent 单独管理工具、审批和 Skill。** 例如父级负责拆分任务，工具列表留空。子级「统计员」绑定 `count_words` 并勾选「调用前确认」。父级可以委派给统计员，自己无法直接调用 `count_words`。统计员调用时会暂停等待用户确认。父级即使后来也启用该工具，两边的审批设置仍互不影响。绑定 Skill 不会自动添加工具。本机 MCP 在 Agent 中勾选后即可使用，个人远程服务还需要本人凭据。

配置保存在同一个 TOML 的 `[[private_agents]]` 中，子级的 `tool_names`、`approval_required_tools`、`skill_names` 都是独立清单。审批清单只能包含子级自己启用的工具。新建时三个清单默认均为空。旧 TOML 缺少子级审批字段时，会按旧规则取子级工具与父级审批清单的交集，下一次保存时写入独立配置。显式的 `approval_required_tools = []` 表示该子级无需额外的调用确认。

列表右侧的「编辑」可以修改配置并立即应用。修改工具权限、Skill 或知识库绑定时，该 Agent 从新的模型上下文继续，原对话记录仍可查看。

项目示例通过 [DeepSeek 官方 OpenAI 兼容接口](https://api-docs.deepseek.com/zh-cn/) 调用 `deepseek-flash`。在服务端 `.env` 设置 `OPENAI_BASE_URL=https://api.deepseek.com`、`OPENAI_API_KEY`、`OPENAI_MODEL=deepseek-flash` 和 `OPENAI_VISION_MODEL=deepseek-flash`。记忆提取、图谱抽取和评测默认跟随主模型。向量化和重排使用各自的专用模型。

普通 Agent 在 `agent_definitions/*.toml` 中声明模型。已创建的租户单独读取 `data/tenants/<租户ID>/agents/`，切换供应商时也要检查已有 Agent 和子 Agent 的模型名。单轮 LangChain 接口和知识库问答读取 `.env` 的 `OPENAI_MODEL`。知识库问答的[专用 TOML 声明](agent_definitions/knowledge-agent.toml)指定 `runtime_type = "agentic_rag"`。模型只能在选中的库内请求补查，没有网页搜索、文件操作、Skill、长期记忆或工具审批权限。

### 查看和管理知识图谱

从顶部打开[知识图谱](http://127.0.0.1:8000/graph)。在某个知识库内点击「知识图谱」，会直接查看该库。图谱来自知识库文档，个人聊天和 Mem0 记忆不参与建图。

1. 选择知识库，点击「上传文件」，多选或拖入文件后点击「上传并建图」。每份不超过 10 MiB，文件与知识库共用，原件只上传一次。同名内容相同且索引参数一致时复用，内容改变会生成新版本。追加新文件时同组已有就绪来源仍可查。检查下方「文档建图」。已有资料显示「未建图」时，点「开始建图」并确认。后台将当前版本的切片发送给配置的抽取模型，可能产生费用。无需重新上传或重新计算向量。只读成员可以查看图谱，只有具备写权限的成员能提交任务。
2. 等待任务完成，页面会自动刷新。也可以先离开页面。新上传的文档在图谱启用时会随索引自动建图，旧文档不会批量回填。失败可点「重试」，不影响原文检索。点击「重新建图」会重新抽取该版本，期间该文档暂不参与图谱查询。成功后会替换原结果，空结果也会清掉该版本的旧关系。
3. 按文档筛选，或搜索实体名和关系名。例如，若原文写着「林晓负责订单系统，订单系统依赖支付网关」，搜索「负责」，点击「订单系统」即可查看当前结果中的直接关系。清除筛选可以继续探索其他关系。点击关系右侧的文件名能打开对应版本核对原文。当前来源精确到文档版本，模型抽取的关系可能有误。

页面上方展示当前筛选条件下有来源的关系及其关联实体，实体按名称合并。下方文档行统计各切片累计抽取数量，同一实体或关系可以在多个切片中重复出现。缺少版本标识的旧图数据无法可靠校验来源，按需为相应文档重新建图即可。

**服务配置。** 本机 dev 模式会按需启动 Neo4j。在 `.env` 中设置 `GRAPH_ENABLED=true`，确认 `NEO4J_URI`、`NEO4J_USER`、`NEO4J_PASSWORD` 与数据库一致，重启 Mercury。可单独设置 `GRAPH_EXTRACTION_MODEL`，默认使用 `OPENAI_MODEL`。前端只访问 Mercury API，不接收数据库密码。

| 入口 | 用途 |
| --- | --- |
| `GET /api/v1/knowledge/bases/{kb}/graph` | 读取当前版本的文档状态、实体、关系和来源，可选 `document_id`、`q` |
| `POST /api/v1/knowledge/bases/{kb}/versions/{job}/graph` | 用上一步返回的 `job_id` 提交建图，HTTP 202 表示已排队。重复提交运行中的任务返回 409 |
| `graph_search` | 普通 Agent 需启用这个工具，并直连通用库、启用专属库或委派知识库。每次调用只检索当前用户和 Agent 都获准访问的库，各库独立遍历，最多跳数由 `GRAPH_SEARCH_MAX_HOPS` 控制 |

[知识库路由](src/mercury_agent/knowledge/routes.py)写入知识库的 `graph_jobs`，[索引线程](src/mercury_agent/knowledge/indexer.py)逐段校验抽取结果，交给 Graphiti 批量写入 Neo4j。知识库的 `graph_episodes` 关联版本、片段和图对象，`graph_extracts` 保存可复用的原始抽取，`graph_reviews` 保存人工决策，`graph_snapshots` 保存真正对外生效的事实和时间区间。

#### 模型思考模式与建图超时

[模型策略](src/mercury_agent/core/thinking.py)只对已支持的 DeepSeek 型号关闭抽取思考。主 Agent 和子 Agent 的通用规划保留模型默认设置。每次网关请求受 `GRAPH_MODEL_TIMEOUT_SECONDS` 约束，片段抽取与图投影各有 `GRAPH_EPISODE_TIMEOUT_SECONDS` 上限。结构或引文不合规时补试一次。服务端超时或限流可在任务失败后手动重试。

#### 怎么看建图进度和错误

开启图谱后，[建图日志](src/mercury_agent/knowledge/graph_log.py) 默认写入 `data/logs/graph-jobs.log`，与应用数据库同级的 `logs` 目录。每份约 5 MB，另保留 4 份历史日志。在项目根目录执行以下命令。

```bash
tail -n 60 -F data/logs/graph-jobs.log
# 只查某一次执行，把下方的值替换为 job.start 行里的 run
grep -h 'run=你的运行编号' data/logs/graph-jobs.log*
```

- 从 `job.queued` 的 `request_id` 找到页面提交的请求，按 `job` 找文档版本，按 `run` 区分每次重建。进程启动时会重新排队中断的 processing 任务，failed 任务需要点「重试」。
- `chunk.start` 的 `chunk=1/7` 表示正在处理 7 段中的第 1 段。`extract.start` 给出结构化抽取目标，`model.request` 给出网关、读取超时秒数和重试序号。按 `call` 匹配 `model.response` 或 `model.transport_failed`，按 `extraction` 串起同一次抽取的多次 HTTP 请求。
- HTTP 错误先看状态码、上游请求 ID、错误码和原因摘要。HTTP 200 后仍可能遇到空内容或 JSON 解析失败，继续看 `extract.failed`。出现 `chunk.saved` 才说明这一段已写入并登记来源。最终以 `job.finish` 的状态、进度和耗时为准。
- 日志记录输入长度和异常栈位置，不主动打印密钥、请求正文或整份模型回答。上游错误摘要可能携带部分业务信息，转发前请检查。

### 让 Agent 在新对话里记得你

**普通聊天每轮结束，符合条件的用户发言会立即排队，由 Mem0 自动分析。** 想看完整调用链，从[逐轮写入和召回](docs/learning/memory-with-mem0.md#谁在决定记什么)开始。

1. 右上角确认当前账号，点击顶部 [记忆与偏好](http://127.0.0.1:8000/memories)。「个人指令」决定怎么回答，例如“讲 Python 时对照 Java”。「个人记忆」统一查看你要求记住的事、自动整理出的事实和旧记忆，默认按更新时间倒序。你可以直接添加一句话。新建的普通文本默认按需参考。后台任务就在个人记忆上方。天气地点和范围收在「更多设置与历史」里。
2. 在管理后台编辑普通 Agent，选择「个人记忆」。读取与写入分别控制，默认都开。挂专属知识库、委派共享问答都能同时用个人记忆。专用的 `knowledge-agent` 关闭个人记忆。
3. 同一账号选同一个普通 Agent，先问「北京明天下雨吗」，再开新对话问「未来一星期下不下雨」。未设默认城市时，可参考近 7 天同一 Agent 的天气查询。流式回答展开「查看过程」可看来源。指定其他地点时按当次要求查询。
4. 同一段对话里先说「本项目周报先列风险，最后写进度」，再说「这两点都给我记下来」。助手会结合前文整理成一条记忆。卡片会显示保存范围和正文，核对后点「确认保存」或「取消」。无需重复粘贴，也不用特定开头。
5. 以后说「在周报规则里补上负责人」或「把周报规则删掉」，助手会先查当前版本。更新和删除都需确认。直接要求新增本轮原话时，系统可直接保存。默认天气城市和个人指令属于账号设置，也能在记忆页编辑。
6. 在「更多设置与历史」里的「范围与历史」选择新会话默认的账号、助手或项目范围。已有会话沿用创建时的设置。可以在对话中要求「仅在本项目中保存」，项目须已绑定。同账号下绑定相同项目的助手可共享。
7. 看「查看过程」里的执行回执。「已参考」表示本轮读过记忆。主动要求保存时，以工具提交成功的回执为准。普通聊天的自动整理在回复完成后运行，进度显示在记忆页。
8. 同一会话先说「我喜欢吃苹果」，再说「还有梨」。在[记忆与偏好](http://127.0.0.1:8000/memories)选中同一 Agent，展开「后台整理任务」，能看到两轮各自的处理状态。完成后新建会话问「我喜欢吃什么水果？」。新会话能排除原对话 checkpoint 的影响。
9. 问「月球到地球的平均距离是多少？」也会进入分析。没有值得保存的个人事实时，任务可以成功且新增 0 条。回复失败、取消、仍待审批、明确拒绝记忆、关闭写入等情况不会进入普通整理。

**每轮谁做什么？** [后台 Worker](src/mercury_agent/application/memory_worker.py) 领取已完成的消息对，[memory_native.prepare](src/mercury_agent/application/memory_native.py) 把本轮获准的用户原话交给 `Mem0.add(..., infer=True)`。Mem0 参考同一上下文最近最多 10 条已提交给它的用户消息，提取事实、去重并写入 Milvus。Mercury 在业务库核对权限、来源与删除决定，复用同一条向量 ID 记录可见版本。助手回答、工具输出和知识库片段不会自动写入个人记忆。定期维护默认每 6 小时检查过期、重复与索引缺失。每 5 秒是空队列的兜底检查，正常提交会直接唤醒后台。

**整理失败怎么查？** 在[记忆与偏好](http://127.0.0.1:8000/memories)选中对应 Agent，展开「后台整理任务」。失败时先看阶段和耗时，原消息和授权仍有效时可点「重试这条任务」。在项目目录运行 `tail -f data/logs/memory-jobs.log` 查看实时进度。详见[如何区分模型超时和索引失败](docs/learning/memory-consolidation.md#整理超时怎么查)。

**开关和边界**　默认 `MEMORY_CAPTURE_MODE=mem0`。设置 `MEMORY_CAPTURE_MODE=batch` 可切换到[旧版合并整理](docs/learning/memory-background-plan.md)，仅该模式使用空闲 600 秒或 24 轮阈值。两条路径互斥。设置 `MEMORY_AUTO_CAPTURE_ENABLED=false` 可停用普通聊天自动整理并取消未完成的提取，仍允许主动保存。改完配置需重启。保留历史数据，不扫描旧聊天做回填。

Mem0 当前版本的推断以新增为主。更正和删除请在对话中明确提出或在记忆页操作。记忆页按本地有效版本显示，原始会话、checkpoint 和 SDK 操作历史独立保留。[显式操作、审批与 Java 类比](docs/learning/memory-consolidation.md)和[存储与查询 SQL](docs/learning/memory-with-mem0.md#按时序看写入)可对照源码阅读。执行 `.venv/bin/python eval/memory/check_design.py --check` 可在临时库检查典型的删除、隔离和召回行为。

本地演示默认可以切换用户。多人共用服务前应配置 `CONNECTOR_ACCESS_KEYS`，服务端会校验请求身份。删除长期记忆不会改写原会话、checkpoint 或 SDK 历史记录。请勿把个人密钥发给模型。

长期记忆默认启用。Mem0 调用提取模型并通过火山方舟生成向量，业务库管理生效版本。开发环境将 SDK 历史保存在独立 SQLite 文件，生产环境使用 MySQL 的 `mem0_history` 和 `mem0_messages`。向量存储由 `MEMORY_MILVUS_URI` 控制，使用标准版 Milvus。知识库混合检索使用本机标准版 Milvus 的独立集合，和 Mem0 分开。正常上传默认建立 BM25 和稠密向量索引，调试页可逐路检查召回。默认向量模型为 `doubao-embedding-vision-251215`，输出 2048 维，需配置 `ARK_API_KEY`。详见[Mem0 长期记忆接入说明](docs/learning/memory-with-mem0.md)。

### 聊天图片与多模态对话

打开[对话页](http://127.0.0.1:8000/)，选择普通 Agent，使用普通或流式对话。可以点图片按钮、粘贴截图，或一次选择多张图片。只发图时页面会自动补上描述图片的请求。单轮 LLM 和专用知识库问答暂不接收图片。

在本机 `.env` 中配置下列选项。AK/SK 与下方 Skill 配置共用，只在服务端读取。首次安装按 `.env.example` 运行时默认使用本地存储。启用云存储后，TOS 出错会提示失败，避免悄悄改写本地磁盘。

```dotenv
IMAGE_STORAGE=tos
TOS_UPLOAD_BUCKET=user-file
TOS_ENDPOINT=https://tos-cn-beijing.volces.com
TOS_REGION=cn-beijing
OPENAI_VISION_MODEL=deepseek-flash
```

视觉模型和普通模型共用 `OPENAI_BASE_URL` 与 `OPENAI_API_KEY`，模型名请填网关实际支持的视觉模型。图片存储指向私有桶 `user-file`，Skill 仍使用 `skill-container`。后端需要对图片前缀具备上传、读取、删除权限。打开[Swagger](http://127.0.0.1:8000/docs)可以分三步验证。

1. 调用 `POST /api/v1/files`，用 multipart 的 `file` 和 `user_id` 上传图片，取响应中的 `file_id`。支持静态 PNG、JPEG、WebP，单张至多 10 MiB、2000 万像素。
2. 调用 `GET /api/v1/files/{file_id}?user_id=local-user`，使用同一账号核对原图。页面按需加载，切换会话时释放预览。浏览器只访问 Mercury，拿不到 TOS 凭据。
3. 调用 `POST /api/v1/agent/chat` 或 `POST /api/v1/agent/chat/stream`，把下方的占位 ID 换成上传返回的真实 ID。每轮至多 5 张，去重后合计至多 20 MiB。普通文字消息仍使用 Agent 自己的模型。

```json
{"user_id":"local-user","agent_name":"agent-common","message":"图里有什么？","attachments":["上传返回的 file_id"]}
```

```mermaid
sequenceDiagram
    participant Web as 聊天页
    participant API as FastAPI
    participant DB as SQLite 或 MySQL
    participant TOS as user-file
    participant Model as 视觉模型
    Web->>API: POST /files 上传图片
    API->>API: 有界读取、关闭临时文件、校验解码
    API->>DB: 预留文件 ID 和用户归属
    API->>TOS: 私有写入原图
    API->>DB: 标为可读
    API-->>Web: 文件 ID、名称、类型、大小
    Web->>API: POST /agent/chat 或 /chat/stream，文本 + 文件 ID
    API->>DB: 核对归属、状态及总大小
    API->>TOS: 读取图片，核对长度和摘要
    API->>DB: 保存消息、附件引用和图状态中的文件 ID
    API->>Model: 仅本轮附上图片和问题
    Model-->>API: 识图结果
    API-->>Web: JSON 或 SSE
    Note over API: 本轮结束后释放图片引用
    Web->>API: 历史回显 GET /files/{file_id}
    API->>TOS: 校验归属后取图
    API-->>Web: 原图，private, no-store
```

**图片的生命周期**

- [上传接口](src/mercury_agent/api/v1/routes/files.py)读完上传内容就关闭临时文件。[图片存储](src/mercury_agent/infra/uploads.py)把新图片写到 `user-file/mercury/chat-images/<用户 ID 的 SHA-256>/<file_id>`。云端模式保留旧本地图片读取能力，不迁移或删除已有文件。
- [Agent 服务](src/mercury_agent/application/services.py)在发出流式响应前校验整批附件并预取。[视觉模型中间件](src/mercury_agent/infra/middleware/vision_model.py)只在模型请求中给当前用户消息加图片。多步工具调用能继续看图，审批暂停后可用文件 ID 重新取图。业务消息和 checkpoint 不保存原图或 Base64。下一轮纯文字保留此前对话文字，若要重新检查原图细节，请再次附图。
- [图片目录](src/mercury_agent/application/image_catalog.py)用 `chat_images` 管归属和状态，`chat_image_links` 关联引用。最后一条引用删除后，图片立即停止对外读取。应用启动时和此后每 5 分钟清理一批，最多 100 个对象。无引用的未发送图片和未完成上传保留 24 小时，清理失败会重试。云端不随一次模型请求结束立即删图，否则历史无法回显。
- 默认仅供本机演示。未启用 `CONNECTOR_ACCESS_KEYS` 时，服务依赖请求提供的用户 ID。在共享环境应先启用身份认证和上传请求体限制。令牌只发给 Mercury。图片会随问题提交给所配置的视觉模型服务。

### TOS Skill 管理

托管 Skill 的正文存放在火山引擎 TOS，目录元数据保存在业务库。后台修改的 Skill 绑定随 Agent 配置保存，快捷绑定和完整编辑共用配置版本。首次配置时，在 `.env` 填写有目标 bucket 读写权限的 TOS Access Key/Secret Key：

```dotenv
TOS_ACCESS_KEY=你的子用户AccessKey
TOS_SECRET_KEY=你的子用户SecretKey
TOS_ENDPOINT=https://tos-cn-beijing.volces.com
TOS_REGION=cn-beijing
TOS_SKILL_BUCKET=skill-container
```

请使用最小权限的子用户密钥，按启用的功能分别授予 Skill 和图片前缀的必要权限。不要把密钥提交到 Git。使用本地图片模式且没有配置 TOS 凭据时，服务仍能使用项目自带的本地 Skills，托管 Skill 上传下载接口会返回 `503 tos_credentials_missing`。上传只接受不超过 64 KiB 的 UTF-8 `SKILL.md`，必须有 `name` 和 `description` YAML frontmatter；压缩包和可执行代码不会被解包或执行。

**技能只挂在 Agent 上。** 打开管理后台，展开可编辑的 DeepAgents 声明。管理员可在这里上传并立即挂载，也可以下载已挂载的托管文件。没有个人技能管理入口。内置模板可供多个 Agent 选择。已挂载的托管技能可从可见 Agent 复用，多个 Agent 共用时禁止直接同名覆盖。解除最后一个绑定后，托管技能不再出现在选择器中，存储对象保留。子 Agent 仍单独配置技能。

- `POST /api/v1/skills/agents/{agent_name}/upload` 上传并绑定
- `GET /api/v1/skills/agents/{agent_name}/{name}/download` 下载已挂载的托管文件
- `GET /api/v1/skills` 供选择器读取可用目录
- `GET/PUT /api/v1/skills/agents/{agent_name}` 查询或整体替换绑定

下一轮请求使用新的运行时。详见 [TOS 技能说明](docs/learning/tos-skill-management.md)。

### 用两个账号验证 Agent 归属

1. 在[管理后台](http://127.0.0.1:8000/admin)以 `local-user` 创建一个 Agent 并发布。服务端把创建者的用户 ID 写入 TOML 的 `owner_id`。即使没有专属知识库，创建的 Agent 也只对本人可见。
2. 默认本机演示模式下，点击右上角头像，新建或切换用户。新账号可使用系统共享的 `python-coach` 和 `connector-demo`，看不到上一步创建的 Agent。共享定义由管理员维护，个人凭据仍按账号隔离。
3. 用新账号打开[连接器](http://127.0.0.1:8000/connectors)，选择 `connector-demo`，预览“北京明天天气预报”。无需管理员开通天气即可看到预报工具。

**多租户和 MySQL 部署默认启用账号登录，仅未启用鉴权的旧版离线演示环境允许直接切换用户。** 使用个人资料前建议按 [.env.example](.env.example) 设置 `CONNECTOR_ACCESS_KEYS`，每个用户使用独立 Bearer 密钥。网页通过用户名和密码登录，使用有效期 7 天的服务端会话。访问密钥不会写入本地存储。详见[用户与会话接口](docs/learning/user-conversation-message-management.md)。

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

配置 `VOLCENGINE_SEARCH_API_KEY` 后，在 Agent 编辑页把 `volcengine_search_web_search` 加入工具清单即可让该 Agent 联网。搜索结果按其他业务工具同样的方式发现、分页和引用。请勿提交内部材料或凭据。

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

响应包含工具公开名、Python/MCP 来源、说明和 JSON 参数 schema。查看当前用户、Agent 和问题共同决定的候选工具，请用 [连接器管理](http://127.0.0.1:8000/connectors) 的检索预览。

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
│   ├── connector-demo.toml   # 共享示例，查询天气与工作目录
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
│   ├── connectors/          # 连接池、工具目录、个人凭据和检索中间件
│   ├── knowledge/           # 索引、检索、时效判断、问答与引文校验
│   ├── core/                # 配置、应用错误、请求上下文
│   ├── infra/
│   │   ├── tos.py           # 火山引擎 TOS 对象存储适配器
│   │   ├── memory.py        # 方舟 Embedding 适配器和 Mem0/Milvus 与历史记录装配
│   │   ├── runtime.py       # 按定义组装服务并从注册表选 RuntimeFactory
│   │   ├── runtime_factories.py # DeepAgents、ReAct 工厂和已编译 graph 适配器
│   │   └── mcp.py           # 内置 MCP 子进程的可信配置
│   ├── middleware/
│   │   └── request_id.py
│   ├── tools/
│   │   ├── registry.py      # Python/MCP 工具注册、来源和参数 schema
│   │   └── word_count.py    # 确定性 Python 工具
│   ├── web/
│   │   ├── knowledge.html   # 知识库管理和检索调试
│   │   ├── graph.html       # 知识图谱管理与来源追溯
│   │   ├── graph.js         # 建图任务、搜索与关系图交互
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
    participant S as SQLite 或 MySQL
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
            K->>S: 检索中文 BM25 倒排表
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

`main.py` 的 `create_app()` 创建应用并挂载路由。lifespan 从 `.env` 读取配置，按环境打开 SQLite 或 MySQL 记录库和对应的 checkpointer，从内置 JSON 或数据库加载 MCP 元数据，注册代理并加载 Agent 定义。DeepAgents 和 ReAct 由工厂创建图。知识库问答使用单独的服务实例，索引线程随应用启动和退出。路由通过 `app.state.services` 访问这些资源。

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

普通 Deep Agents 和 ReAct 在每次推理前核算输入预算，优先保留当前问题和最近完整轮次。较早的对话可增量压缩成摘要与任务记录，随原始图消息一起保存。详见[上下文管理时序、配置和失败处理](docs/learning/context-management.md)。运行[离线评测](eval/context/README.md)可以观察 24 轮对话中哪些轮次触发压缩，以及审批恢复时模型能看到哪些内容。

### 6. 错误与响应

成功结果由 Pydantic 响应模型限制字段形状，再转换成 JSON。普通 Agent 的输入超出可用窗口时返回 `422` 和 `context_window_exceeded`。其他上游模型调用失败通常映射为 `502` 和 `UpstreamModelError` 对应的错误结构。未预期异常映射为不暴露内部细节的 `500`。请求 ID 中间件最终把关联 ID 写入响应头，并记录请求耗时和状态码。

## 接入 MCP 服务

**先试一次。** 打开 [连接器管理](http://127.0.0.1:8000/connectors)，选择 `connector-demo`，在检索预览输入“北京明天天气预报”。留意天气预报工具的排名与连接池计数。然后在 [聊天工作台](http://127.0.0.1:8000/) 选择“连接器练习”，发送相同问题，再回管理页刷新。模型真正调用工具后，才会有调用记录。这个示例只绑定天气查询和工作目录的只读工具，不依赖专属知识库。

[按四个阶段读代码，附 Java 对照和时序图](docs/learning/connectors.md) · [OAuth 和个人令牌配置](docs/learning/connector-oauth.md) · [Swagger](http://127.0.0.1:8000/docs)

| 阶段 | 现在做了什么 | 从哪里看 |
| --- | --- | --- |
| 一 | 按需连接、复用、超时、空闲淘汰 | `connectors/pool.py` |
| 二 | 内置目录、数据库缓存、手动与定时同步、更新运行时 | `connectors/registry.py`、`connectors/service.py` |
| 三 | 个人身份、OAuth、加密的个人令牌、解绑 | `api/identity.py`、`connectors/credentials.py` |
| 四 | 在 Agent 工具清单内用 BM25、向量、RRF 选工具，显示调用耗时与状态 | `connectors/selection.py`、`web/connectors.html` |

**本机 MCP 在 Agent 中勾选、保存后即可用。** 所有账号都遵循同一规则，无需管理员再给某个账号开通天气、搜索、文件。所有使用火山搜索的账号共用服务端 Key 和计费额度。只想查天气时，给 Agent 勾选查询工具即可。调用前确认仍按 Agent 的审批设置执行。

联网搜索可在 Agent 编辑页启用。连接器页用于配置工具和模拟按需发现，例如勾选天气预报后输入“查询预报”。首轮只给普通 Agent 提供已授权的联网搜索、知识库、知识图谱和 `search_tools`。其他工具须先搜索再调用。大结果暂存到本地，模型用 `read_result` 按页续读。详见[工具发现时序与上下文预算](docs/learning/connectors.md#工具发现和大结果分页)。可用「最近调用」确认实际执行情况。

**接入远程 MCP**。管理员在[连接器](http://127.0.0.1:8000/connectors)的「服务与凭据」选择「＋ 接入 MCP」，粘贴公网 HTTPS Streamable HTTP 端点，核对自动生成的标识，选择无需认证、应用共享或个人授权。点击「连接并发现工具」，成功后选择工具并保存到目标 Agent。无需改代码或重启。应用 Key 由工作区管理员维护，个人令牌由成员单独绑定。高德地图填写 `https://mcp.amap.com/mcp`，在单独的输入框中填写 [Web 服务 Key](https://lbs.amap.com/api/mcp-server/create-project-and-key)。工具变更后点「同步目录」。OAuth 与本地命令继续通过部署配置管理。

### 本机 MCP 服务

内置服务包括文件、天气和火山搜索。天气与搜索共用一个独立进程，默认监听 `127.0.0.1:8765`，由 launchd 或 systemd 管理。

### MCP 服务和 Agent 可用工具

| MCP 服务 | 启动配置 | 登记的工具示例 | 工具用途 |
| --- | --- | --- | --- |
| 文件 `local_filesystem` | `npx --yes @modelcontextprotocol/server-filesystem@2.3.0 <工作目录>` | `local_filesystem_read_text_file` | 读写受限工作目录，具体权限由 Agent 清单和审批规则控制。 |
| 天气 `weather` | Streamable HTTP `/weather` | `weather_get_weather_summary`、`weather_get_forecast`、`weather_get_current_conditions`、`weather_get_alerts`、`weather_search_location` | 天气服务提供地点查找、实况、预报和预警。可用 `connector-demo` 练习。 |
| 火山引擎搜索 `volcengine_search` | Streamable HTTP `/volcengine_search` | `volcengine_search_web_search` | 供任意 Agent 查询公开信息，结果按统一的分页与引用规则返回。 |

豆包搜索 API Key 在火山引擎联网搜索控制台创建，放入本机 `.env` 的 `VOLCENGINE_SEARCH_API_KEY`。搜索 MCP 从 .env 读取密钥，不写进 Agent TOML 或工具目录接口。`.env` 已被 Git 忽略，`.env.example` 只包含空占位。搜索服务由火山引擎按其账号和搜索产品规则计量；请在控制台查看当前额度及计费说明。

### MCP 与 Registry 的关系

`ConnectorRegistry` 读取可用服务的元数据。`ToolRegistry` 按 `服务名_原始工具名` 登记一个代理，例如 `weather_get_forecast`。运行时按 Agent 定义、个人凭据和问题选择工具。代理真正被调用时，连接池才按服务、用户和凭据版本取得单服务 `MCPAdapter`，并用原名 `get_forecast` 访问上游。

天气使用公制单位。MCP 服务根据 Mercury 提供的租户和账号标识选择收藏目录，天气数据仍需访问上游数据源。

`local-user` 的文件访问沿用 `MCP_FILESYSTEM_ROOT`。其他账号在租户的 `connector-users/<账号 ID 哈希>/local_filesystem` 下操作文件。可调用 `local_filesystem_list_allowed_directories` 确认工作目录。

### 本地文件访问范围

默认账号的文件根目录是项目下的 `mcp_workspace/`，启动时自动创建。每个文件服务只接收自己账号的工作目录。要修改默认账号的目录，在 `.env` 中设置以下变量。

```dotenv
MCP_FILESYSTEM_ROOT=/Users/你的用户名/Documents/AgentFiles
```

`connector-demo` 只绑定文件查询工具。本工作区的 `agent-common` 还配置了写入、移动等操作，执行时需要人工审批。请将工作目录设在独立位置，避免覆盖项目数据或其他账号的目录。

DeepAgents 自带的 `read_file`、`write_file` 等工具操作的是 Agent 图状态里的虚拟文件，不是 Mac 磁盘。filesystem MCP 工具名前缀为 `local_filesystem_`，用于区分本地文件操作。

### 火山引擎搜索是怎样接入的

搜索 MCP 在独立的 Node.js 进程中使用火山引擎联网搜索 API。服务端令牌与上游搜索密钥分开保存。

接入链路可以按以下顺序阅读：

1. 在火山引擎豆包搜索控制台创建搜索 API Key，将它填入 `.env` 的 `VOLCENGINE_SEARCH_API_KEY`。
2. `core/config.py` 用 Pydantic Settings 读取密钥，并以 `SecretStr` 避免普通字符串展示密钥。
3. `infra/mcp.py` 生成 HTTP 配置。连接池使用 `MCP_HTTP_TOKEN` 访问服务，只有服务向火山引擎发送搜索密钥。
4. FastAPI 启动时装配代理。执行搜索时，连接池首次进入 `MCPAdapter` 生命周期，发现原始工具并执行 `web_search`。
5. `tools/registry.py` 为每个工具登记来源和 JSON Schema。Agent 在 TOML 的 `tool_names` 中声明 `volcengine_search_web_search` 即可使用联网搜索。
6. 空闲到期、撤权或 FastAPI 关闭时，连接池释放连接。独立的 MCP 服务继续运行。

搜索能力需要有效的 `VOLCENGINE_SEARCH_API_KEY`。可在 `GET /api/v1/tools` 查看本地登记的工具，在 `GET /api/v1/agents` 检查对应 Agent 的授权清单。知识库问答不会使用这些联网工具。

如果工具不可用，先检查 `curl -fsS http://127.0.0.1:8765/health`，再在连接器页同步目录。修改服务令牌后需重启 MCP 和应用。文件服务还需确保 FastAPI 的 PATH 包含 `npx`。

## 核心组件速读

- **`ChatOpenAI`** 使用 `OPENAI_API_KEY` 和可选的 `OPENAI_BASE_URL`。请在工作台的 Agent 声明中核对模型。
- **`AgentDefinition`**：Pydantic 模型校验 TOML 中的 Agent 名称、版本、runtime、提示词、模型、工具名和 Skill 名称。它描述 Agent 配置，不负责执行。
- **Agent 声明查看器** 从 `/api/v1/agents` 读取当前账号可见的声明，显示个人或共享归属、系统提示、模型、运行时、工具、Skill 和审批清单。
- **本地 Agent 定义加载器**：启动时读取 `agent_definitions/*.toml`，校验重复名称和字段；工具或 Skill 引用不存在时阻止应用启动。
- **`ToolRegistry`**：在内存中登记 Python 工具和 MCP 代理，保存公开名、来源、说明与 JSON Schema；`resolve()` 只返回 Agent 清单中精确指定的对象。
- **`SkillRegistry`**：读取 `skill_definitions/*.toml`，校验 Skill 名唯一、来源目录和 `SKILL.md` frontmatter，再把 Agent 的 Skill 名称解析成 DeepAgents 可发现的虚拟目录。
- **`AgentRuntime`**：应用服务调用的运行时接口，包括异步执行、生命周期流和读取 checkpoint 状态；实现可以是 DeepAgents 或基础 ReAct 图。
- **`RuntimeFactory`**：`infra/runtime.py` 按 `runtime_type` 从注册表选择工厂；工厂负责创建具体引擎，未知类型在启动时明确失败。
- **`AgentService`** 提供 Agent 目录并负责普通 Agent 的图执行。知识库问答由专用服务在限定的库内执行。
- **基础 ReAct Agent**：`langchain.agents.create_agent` 创建模型与工具循环；它共享 LangGraph checkpoint，但不包含 DeepAgents 的 Skills 和虚拟文件后端。
- **LangChain Runnable/LCEL**：`PromptTemplate | model | StrOutputParser()` 表达“提示模板 → 模型 → 文本输出”的单轮数据流。
- **DeepAgents `create_deep_agent`**：创建带 agent harness 的可运行 graph；每个本地 Agent 定义决定使用哪个模型、系统提示词、工具和 Skill。
- **DeepAgents Skills**：`skills/<name>/SKILL.md` 保存具体流程；`skill_definitions/<name>.toml` 说明版本和来源；Agent 的 `skill_names` 经 Registry 校验后变成 `/skills/<name>/`。DeepAgents 先看到名称和简介，任务相关时再读取正文。`CompositeBackend` 把 `/skills/` 映射到本地 Skills 文件夹，其余虚拟文件仍走默认 `StateBackend`；文件工具的权限规则禁止 Agent 写入 `/skills/**`。
- **`@tool`**：将带类型注解和说明的 Python 函数暴露给模型供其选择调用。`count_words` 是确定性工具，便于观察 tool calling。
- **LangGraph checkpointer** 通过 SQLite 或 MySQL 持久化图状态。每轮运行通过 `configurable.thread_id` 选择线程，内部 ID 包含用户、Agent、可选上下文版本和会话 ID。
- **HITL 中间件**：`HumanInTheLoopMiddleware` 在定义指定的工具执行前发起 LangGraph interrupt；用户决定通过 `Command(resume=...)` 送回原 thread checkpoint。
- **Token 统计** 由 `TokenUsageMiddleware` 累计主模型上报的用量，摘要调用单独统计。普通 API 返回统计，流式 API 发 `token_usage` 事件。聊天页分别显示累计上报量和末次输入估算，存在缓存命中或注入摘要时还会显示相关用量。
- **FastAPI 应用结构**：`main.py` 负责应用创建和 lifespan；`api/v1` 只处理 HTTP 输入输出；`Depends` 将请求转给应用服务；错误处理器和请求 ID 中间件集中处理通用行为。
- **FastAPI lifespan**：在应用启动时创建模型、agent 和数据库连接，在关闭时释放 checkpoint 资源。健康检查分为存活和就绪两种。

DeepAgents 自带文件工具和 `task` 子 Agent 工具；本项目使用默认 state backend，不配置 shell sandbox，因此 `execute` 不具备实际执行环境。请把本项目当作本地学习示例。每个工作区使用独立的 SQLite 文件或 MySQL 库保存图状态。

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
