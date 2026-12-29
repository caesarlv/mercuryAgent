# 连接器四阶段演进

以“北京明天要带伞吗”为例。读完这条链路，应该能回答三个问题。FastAPI 启动时会拉起多少个 MCP 进程？这轮模型看到了哪些工具？实际调用用了谁的凭据？

## 先跑一遍

在项目根目录使用原有的启动命令。如果已开启热重载，等它重新就绪即可。只使用学习模式时无需配置新的密钥。

```bash
uv sync --locked
./.venv/bin/fastapi dev src/mercury_agent/main.py
```

1. 运行 [安装脚本](../../deploy/install-mcp.sh) 后打开 [连接器管理](http://127.0.0.1:8000/connectors)。本地文件和天气共 37 个工具。联网搜索在 Agent 编辑页管理，连接器页保留真实调用记录。同步过的目录以实际数量为准。冷启动时连接数为 0。
2. 点击“试配新 Agent”（没有普通 Agent 时直接进入试配），查看首轮工具，再点“查询预报”模拟搜索。展开匹配详情可以查看分数。草稿只在本页生效，保存前不会创建 Agent 或知识库。已有普通 Agent 可通过“配置工具”修改勾选范围和执行前确认。专用联网搜索和知识库问答不参与试配。已绑定的联网搜索仍出现在真实首轮清单中，保存其他工具时保留原来的绑定和审批。
3. 去[工作台](http://127.0.0.1:8000/)选择“连接器练习”，发送同一个问题。等回答结束后回到连接器页刷新。模型如果调用了天气工具，连接池累计建立数和最近调用都会变化。再次提问时，未超时的同一条连接可以复用。
4. 只想验证连接时可以点击“同步目录”。这一步执行工具发现，不会查询天气或写文件。同步也能建立连接，但不会产生业务工具调用记录。
5. 用另一个账号再试同一个共享 Agent。无需管理员给新账号开通天气。新建一个不勾选天气的 Agent，预览同一个问题就不会出现天气工具。

练习 Agent 只声明只读文件和天气查询工具，默认示例模型沿用项目的 `deepseek-flash`。若模型网关没有该名称，可在管理页更改。已有的 `agent-common` 保留自己的工具和专属知识库配置。全新数据库可能还没建立其专属知识库，练习可直接选择 `connector-demo`。

## 从 Java 角度看一次调用

| 代码 | Java 中相近的做法 | 关键职责 |
| --- | --- | --- |
| [main.py](../../src/mercury_agent/main.py) 的 lifespan | Spring 容器初始化与销毁 | 加载配置和目录，退出时关闭后台任务与连接 |
| [ConnectorRegistry](../../src/mercury_agent/connectors/registry.py) | Repository 和内存 Map | 管理工具说明、参数、来源与历史 |
| [ConnectorService.proxy](../../src/mercury_agent/connectors/service.py) | 代理对象，方法调用时再获取 Client | 给模型提供工具说明，调用时解析用户和上游名称 |
| [ToolRegistry](../../src/mercury_agent/tools/registry.py) | 按名称装配 Bean | 用 Agent 的明确清单挑出本地函数和代理 |
| [ToolSelectorMiddleware](../../src/mercury_agent/connectors/selection.py) | 模型调用与工具执行前的拦截器 | 先核对工具清单和个人凭据，再做问题匹配，执行前复查 |
| [context.py](../../src/mercury_agent/connectors/context.py) | 请求身份上下文 | 通过 ContextVar 随异步任务传播用户 ID |
| [ConnectionManager](../../src/mercury_agent/connectors/pool.py) | 带容量和空闲时间限制的客户端连接池 | 单服务发现、并发复用、撤权关闭、超时与回收 |

```mermaid
sequenceDiagram
    participant F as FastAPI
    participant R as 目录与代理
    participant G as Agent 图
    participant M as 对话模型
    participant P as 连接池
    participant W as 天气 MCP
    F->>R: 读内置 JSON 或 SQLite
    R->>G: 按 tool_names 装配代理
    Note over F,W: 此时尚未连接天气服务
    F->>G: 当前用户与问题
    G->>M: 问题、已授权常驻入口和 search_tools
    M-->>G: search_tools("天气预报")
    G->>G: 检查凭据，检索工具目录，校验参数预算
    G->>M: 增加 weather_get_forecast 的参数说明
    M-->>G: weather_get_forecast 与参数
    opt 工具需审批
        G-->>F: 暂停并返回审批卡
        F->>G: 同一用户给出审批决定
    end
    G->>R: 执行前复查并校验参数
    R->>P: weather + 用户 + 配置版本
    opt 首次使用或连接已回收
        P->>W: 通过 HTTP 请求 tools/list
    end
    P->>W: tools/call 传上游原名 get_forecast
    W-->>P: 工具结果
    P-->>R: 内容和结构化结果
    R-->>G: 记录调用摘要，返回结果
    G->>M: 将天气数据交给模型
    M-->>F: 经 Agent 返回回答
```

## 第一阶段，连接按需建立

[infra/mcp.py](../../src/mercury_agent/infra/mcp.py) 只构造连接配置。文件服务按需使用 Stdio。天气和搜索复用独立的 [HTTP 服务](../../deploy/mcp/server.mjs)，服务端验证令牌，每次请求使用独立的 MCP transport。修改 `MCP_HTTP_BASE_URL` 可指向提供相同路径和鉴权协议的 HTTPS 服务。

`ConnectorService.proxy` 用闭包保留工具描述。模型实际调用时，`_invoke` 复查权限和参数，取得当前用户的配置，调用 `pool.invoke`。

连接池用 `(server, user_id, revision)` 查找连接。本地服务的版本取自可信配置，远程个人令牌更换或刷新时会得到新的版本。不同用户、不同服务和不同授权版本不会共用连接。并发首次调用等待同一个建立连接的任务，单个请求取消不会杀掉其他调用。连接满时优先淘汰空闲连接，全忙则快速返回 `busy`。超时丢弃异常连接，不自动重放有副作用的写操作。

| 配置 | 默认值 | 用途 |
| --- | ---: | --- |
| `CONNECTOR_MAX_CONNECTIONS` | 16 | 整个进程同时持有的连接上限 |
| `CONNECTOR_IDLE_SECONDS` | 300 | 最后一个调用结束后开始计算空闲时间 |
| `CONNECTOR_CONNECT_TIMEOUT` | 30 | 首次建连超时秒数 |
| `CONNECTOR_CALL_TIMEOUT` | 60 | 发现或执行工具超时秒数 |

仅文件服务首次下载 npm 包可能超过建连超时。搜索和天气先查独立服务的健康检查、鉴权和上游连通性。某个服务连不上时，其他目录、普通对话和应用健康检查仍可用。

## 第二阶段，目录独立于连接

[内置 JSON](../../src/mercury_agent/connectors/builtins) 来自三个服务的工具发现结果。每项包含原名、说明和输入 JSON Schema。启动时优先使用同一来源上次成功同步的目录。新配的远程服务初始为 `pending`，管理员以自己的账号授权并同步后才出现工具。远程目录由所有绑定相应服务的用户共享，请只接入工具说明适合共享的可信服务。每位用户执行时仍要用自己的凭据，实际上游权限以服务商为准。

`ConnectorService.sync` 只连接指定服务，检查返回的工具名称、重复、参数 schema，再由 [runtime.py](../../src/mercury_agent/infra/runtime.py) 重新装配相关 Agent。新增工具要去 Agent 配置里显式勾选。若已绑定的工具被删除导致构图失败，保留上一次成功的目录并显示错误。旧目录只能保留描述和绑定，上游真的删除了工具时调用仍会失败。先移除失效绑定，重新同步并核对新工具，再显式绑定。不要用改名后的工具自动顶替旧工具。

默认不会自动访问任何 MCP。想定期跟踪天气工具的变化，可以在 `.env` 加入以下两项后重启。

```dotenv
CONNECTOR_SYNC_SECONDS=3600
CONNECTOR_SYNC_SERVERS='["weather"]'
```

第一次同步在一个周期之后。定时任务只处理清单里的内置服务，使用本地默认账号权限。间隔设为 0 或清单留空即关闭。远程目录只允许管理员手动同步。

## 第三阶段，区分 Agent 配置和个人凭据

- 文件、天气和火山搜索由管理员在部署时配置，Agent 只需勾选所需工具。
- 只让 Agent 查天气时，只勾选查询操作。子 Agent 的工具清单和调用审批独立。所有账号的火山搜索共用服务端 Key，实际调用会消耗同一份额度。
- 文件工作目录与天气收藏按租户和用户隔离。天气服务从认证后的服务请求头读取租户与账号哈希，收藏保存在该租户的 `connector-users/<账号 ID 哈希>/weather/.weather-mcp/locations.json`。
- 连接器页的 `actor_id` 是当前用户，管理员可用 `user_id` 查看另一账号的记录。Agent 预览仍需要本人身份。无密钥模式只适用于可信本机，访问个人远程资料前请配置 `CONNECTOR_ACCESS_KEYS`。

### 从页面接入远程 MCP

工作区管理员在「连接器 → 服务与凭据 → ＋ 接入 MCP」粘贴服务商的公网 HTTPS 地址。默认使用 443 端口，仅支持 Streamable HTTP。标识仅用于工具前缀，支持小写字母、数字和下划线，以字母开头。公开服务无需凭据。应用共享使用工作区独立密文，管理员可以验证并更换凭据。个人令牌只绑定当前成员。部署脚本 `deploy/install-mcp.sh` 会在尚未配置时生成 `CONNECTOR_VAULT_KEY`，请保留此密钥以便重启后解密。

```mermaid
sequenceDiagram
    actor A as 工作区管理员
    participant H as Mercury
    participant M as 远程 MCP
    participant D as 工作区数据库
    A->>H: 提交地址、标识、凭据归属和可选凭据
    H->>H: 核对身份、地址和工具命名空间
    H->>M: initialize
    H->>M: tools/list
    M-->>H: 工具名称、说明、参数定义
    alt 目录有效
        H->>D: 保存服务、目录和对应范围的凭据密文
        H-->>A: 显示已发现工具
        A->>H: 勾选并保存到目标 Agent
    else 连接或目录校验失败
        H-->>A: 提示原因，不保留失败的接入
    end
```

工具按需发现，接入本身不会调用业务工具。冷启动只读目录。服务更新后点「同步目录」，同步失败保留原目录。移除前须先从相关 Agent 和子 Agent 解除绑定。移除将删除此工作区内该服务的目录及关联凭据，不影响外部服务本身。

### 以高德地图为例
在[高德开放平台](https://lbs.amap.com/api/mcp-server/create-project-and-key)的应用下创建 Web 服务 Key。填写 `https://mcp.amap.com/mcp` 后，页面会自动选择应用共享。Key 放在单独的密码框中，Mercury 对高德发起请求时按[官方接入方式](https://lbs.amap.com/api/mcp-server/gettingstarted)加入 `key` 查询参数。其他工作区需要独立配置，操作记录仍归实际发起调用的用户。应用共享也支持 Authorization Bearer 和 X-API-Key 请求头。

```mermaid
sequenceDiagram
    actor U as 成员
    participant A as Agent
    participant H as Mercury
    participant M as 高德 MCP
    U->>A: 查询乘车路线
    A->>H: search_tools 查找路线工具
    H->>H: 按 Agent 绑定及当前成员权限筛选
    H-->>A: 候选工具和参数
    A->>H: 选择工具，提交起终点
    H->>H: 检查审批，读取本工作区应用 Key
    H->>M: tools/call
    M-->>H: 路线结果
    H-->>A: 返回预算内的内容，按成员记录调用
    A-->>U: 说明路线和换乘方式
```

### 部署配置中的远程 MCP 授权

OAuth 服务和既有静态配置请阅读 [OAuth 与个人令牌实操](connector-oauth.md)。管理员固定配置 HTTPS Streamable HTTP 地址，工具调用请求不能提供命令或改写地址。需要同时满足以下条件。

1. `CONNECTOR_ACCESS_KEYS` 使用用户表的实际 ID 映射到独立登录密钥。开启后 `/api/v1` 需要登录，OAuth 回调使用独立校验。工作台用工作区账号密码换取有效期 7 天的网页登录会话。刷新或跳转时自动恢复，在账号菜单可切换或退出。Swagger 可通过 Authorize 输入密钥。健康检查仍可探测。
2. 用户自己通过 OAuth 或个人令牌绑定外部身份。凭据与临时 PKCE 校验串使用单独的 Fernet 密钥加密。不要把密钥放入 Agent 配置、聊天、Git 或浏览器存储。
3. 管理员同步服务并在 Agent 编辑页绑定完整工具名，例如 `mail_find`。Agent 暴露哪些工具受清单约束，工具是否能执行还取决于当前用户和上游授权。写入、发送等操作建议在 Agent 配置里开启审批。

[身份依赖](../../src/mercury_agent/api/identity.py) 核对身份，[AgentService](../../src/mercury_agent/application/services.py) 将用户传给普通调用、SSE 生产任务和审批恢复。普通图线程统一按 `@长度:用户:agent[@revision]:thread` 隔离。只有归属可信且无冲突的旧状态才可沿用。

## 第四阶段，先提供固定入口，再按需发现

普通 Agent 每次收到用户新消息，先按绑定关系和当前权限筛选工具。首轮只提供下面的入口，用户问题即使与其他工具完全匹配也不会自动加载。

| 入口 | 工具名 |
| --- | --- |
| 联网搜索 | `volcengine_search_web_search` |
| 知识库 | 按配置提供 `knowledge_search`、`query_agent_library` 或 `ask_knowledge_agent` |
| 知识图谱 | `graph_search` |
| 查找其他工具 | `search_tools` |

天气、文件、记忆、Skill 读取和其他业务工具须先发现再使用，即使只绑定一个工具也一样。模型猜到名称或从历史里抄到名称，执行前仍会检查本轮发现记录。审批恢复时还要复查授权。当前轮收到大结果后自动提供 `read_result`，下一轮想续读历史结果时可通过 `search_tools` 重新加载。

- 实际调用 `search_tools` 在本地检索，按 BM25 和向量余弦的名次用 RRF 融合排序。精确输入工具名时优先返回同名工具。
- 连接器页显示当前 Agent 的首轮入口、可发现工具和搜索后清单。模拟搜索与 `search_tools` 共用本地排序和参数预算，不会调用模型、向量服务或 MCP。预览不包含历史结果触发的分页工具。

例如“明天天气如何 → 背景啊 → 北京啊”，模型可根据历史提问理解“北京啊”，先调用 `search_tools("天气预报")`。[筛选中间件](../../src/mercury_agent/connectors/selection.py) 确认命中后，下一次模型请求才带上预报工具和城市参数说明。部分地名服务无法直接匹配中文，[地名适配](../../src/mercury_agent/connectors/weather.py) 会把完整的“北京市”转为 Beijing，保留“北京市海淀区”等更具体的地点。只读授权不能传主机收藏别名。

排查时依次检查当前账号、Agent 工具声明、个人凭据和最近调用。工具出现在编辑页表示已配置。预览只表示可加载。实际调用可在“运行记录”中按请求展开，核对 MCP 工具名称、耗时和结果状态。

### 工具发现和大结果分页

下面展示普通 Agent 按需查找工具并读取文件的路径。检索目录不需要连接上游服务。

```mermaid
sequenceDiagram
    participant H as Mercury Host
    participant C as 已授权目录
    participant L as 模型
    participant M as MCP Server
    participant D as 本地临时目录
    participant G as LangGraph
    H->>C: 核对绑定关系和当前权限
    H->>L: 已授权的联网搜索、知识库、图谱和 search_tools
    L->>H: search_tools("读取文本文件")
    H->>C: 本地排序并检查权限和参数预算
    H->>L: 加入命中的工具定义
    L->>H: 调用文件读取工具
    H->>M: 校验权限和参数后 tools/call
    M-->>H: 正文和内部数据
    alt 结果过大
        H->>D: 原子写入并生成随机引用
        H->>G: 保存短预览和引用
        H->>L: 预览、下一页偏移量和 read_result
        L->>H: read_result(result_id, offset)
        H->>D: 复核身份和原工具权限后读取一页
        H->>G: 保存有长度限制的分页
    else 结果较小
        H->>G: 保存原始工具消息
    end
    H->>L: 按预算提供消息，保留调用配对
```

每个用户回合最多发现 3 次，每次最多加载 3 个工具。最近一次成功发现的候选优先，下一次成功发现会替换上一组。新提问从固定入口重新开始。发现不会扩大授权，也不会跳过写操作审批。网页内容不能直接修改候选清单。

| 环境变量 | 默认值 | 作用 |
| --- | ---: | --- |
| `CONNECTOR_TOP_K` | 8 | 单次模型调用的业务工具数上限，实际可见数还受首轮和发现规则限制 |
| `TOOL_SCHEMA_CHARS` | 16000 | 业务工具定义的紧凑 JSON 字符总数 |
| `TOOL_INLINE_CHARS` | 6000 | 单次工具正文与内部数据的合计字符阈值，受工具上下文上限约束 |
| `TOOL_CONTEXT_CHARS` | 18000 | 每次送给模型的工具结果字符总数，优先保留最近结果 |
| `HISTORY_CONTEXT_CHARS` | 32000 | 以完整用户轮次保留的历史字符预算，保留系统指令和当前轮次 |
| `TOOL_RESULT_TTL_SECONDS` | 3600 | 临时文件有效期，读取即时判定，后台至多每 5 分钟清理一次 |
| `TOOL_RESULT_QUOTA_MB` | 128 | 每个工作区临时目录的容量上限，单位 MiB |

除了各部分的字符上限，每次推理还要核算整次请求的 token 预算，包含系统提示、工具定义、消息和摘要。达到一定占用后先缩短旧工具正文，再按完整轮次压缩历史。裁剪仅改变模型视图，仍保留已入图的消息。详见[上下文管理时序与预算](context-management.md)。

[工具结果中间件](../../src/mercury_agent/connectors/budget.py)在普通 `ToolMessage` 进入图状态前处理大结果，审批或图更新用的 `Command` 保留原语义。上游 SDK 仍可能先将完整响应载入内存。[临时结果](../../src/mercury_agent/connectors/results.py)保存在工作区数据目录的 `tool-results/`，单文件上限 16 MiB，按用户、图线程、Agent 和原工具隔离。磁盘不足或超额时返回错误，避免把大对象写回图状态或重复执行写操作。

- 正文超过内联阈值时，默认预览最多 900 字符。续读时把 `next_offset` 原样传给 `offset`，它是 UTF-8 字节偏移量。每页默认请求 1,500 字符，实际返回受[运行参数](../../src/mercury_agent/application/run_policy.py)的 `page_chars`（标准配置下为 5,840）和工具正文预算约束。
- 历史预览已移出窗口时，模型可先通过 `search_tools` 重新发现分页工具，再用 `read_result(result_id="latest")` 从头读取当前线程最近的暂存结果。后续翻页使用返回的具体编号和偏移量。
- 服务只认图内保存的引用，读取前后复核权限。最近引用已过期或被撤权时，`latest` 不会自动改读更早的结果。无效偏移也会被拒绝。`artifact` 仅供宿主保存，分页接口不可读。

本地验证使用模拟模型、临时目录和真实 Agent 图，无需模型密钥。

```bash
PYTHON_DOTENV_DISABLED=1 .venv/bin/python -m pytest -q tests/test_progressive_tools.py
```

调用记录只保存时间、用户、服务、工具、状态、耗时和请求 ID，最近 1 万条滚动保留，页面展示所选用户最近 50 条。这里看不到查询参数、返回正文和个人令牌。原有聊天记录、审批卡片与 LangGraph checkpoint 仍可能含业务参数和结果，应分别保护。池状态是进程级计数，重启会归零。调用记录与授权会保留。

## 接口和排查

表中的相对路径基于 `/api/v1/connectors`，实现见 [connectors.py](../../src/mercury_agent/api/v1/routes/connectors.py)。可以先在 [Swagger](http://127.0.0.1:8000/docs) 查看请求结构，再跟进断点。

| 方法与路径 | 用途 |
| --- | --- |
| `GET /api/v1/connectors` | 当前用户的目录、授权、连接状态和调用摘要。管理员可用 `?user_id=...` 查看指定用户 |
| `POST /preview` | 传入 `agent_name`、`query` 和可选的 `user_id` |
| `POST /{server}/sync` | 管理员使用自己的权限更新 MCP 工具目录。 |
| `POST /{server}/oauth/start` 与 `GET /oauth/callback` | 浏览器授权和回调 |
| `PUT /{server}/credential` 与 `DELETE /{server}/credential` | 为本人绑定外部 Bearer 令牌或删除本地凭据 |

```bash
curl http://127.0.0.1:8000/api/v1/connectors
curl -X POST http://127.0.0.1:8000/api/v1/connectors/preview \
  -H 'Content-Type: application/json' \
  -d '{"agent_name":"connector-demo","query":"北京明天天气预报"}'
```

以默认数据库路径为例，可以在 DBX 或 SQLite 命令行中打开 `data/mercury_agent.connectors.sqlite3`。内置目录同步后才写入目录表。

```sql
SELECT server, last_sync, last_error FROM connector_catalog;
SELECT created_at, request_id, user_id, server, tool, status, elapsed_ms
FROM connector_calls ORDER BY id DESC LIMIT 20;
```

普通对话和 SSE 的工具调用都能用 `request_id` 关联这张表。只有检索命中却没有调用记录时，先检查模型是否发起了调用以及是否在等待审批。远程 MCP 的凭据刷新与上游可用性在调用时验证。

## 用测试读实现

```bash
uv run pytest -q tests/test_connector*.py
```

从[连接器测试](../../tests/test_connectors.py)的冷启动、DeepAgents 注入和多用户用例入手，再看[连接池测试](../../tests/test_connector_pool.py)中的并发与失败场景。
