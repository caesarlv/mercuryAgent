# 连接器四阶段演进

以“北京明天要带伞吗”为例。读完这条链路，应该能回答三个问题。FastAPI 启动时会拉起多少个 MCP 进程？这轮模型看到了哪些工具？实际调用用了谁的凭据？

## 先跑一遍

在项目根目录使用原有的启动命令。如果已开启热重载，等它重新就绪即可。只使用学习模式时无需配置新的密钥。

```bash
uv sync --locked
./.venv/bin/fastapi dev src/mercury_agent/main.py
```

1. 打开 [连接器管理](http://127.0.0.1:8000/connectors)。默认本地身份是 `local-user`。在一个刚启动、没有其他人使用的服务上，内置文件、天气、思维导图目录共 38 个工具。配置火山搜索后有 39 个，连接数仍是 0。同步过的目录以实际数量为准。飞书的 [2 个入口和 23 项只读操作](#绑定本机飞书-cli)通过本机 CLI 提供，单独计数。
2. 选择 [connector-demo](../../agent_definitions/connector-demo.toml) 并预览“北京明天天气预报”。留意 `weather_get_forecast` 的 BM25、余弦相似度和融合分。预览不调用对话模型和 MCP，默认也不访问向量服务。
3. 去[工作台](http://127.0.0.1:8000/)选择“连接器练习”，发送同一个问题。等回答结束后回到连接器页刷新。模型如果调用了天气工具，连接池累计建立数和最近调用都会变化。再次提问时，未超时的同一条连接可以复用。
4. 只想验证连接时可以点击“同步目录”。这一步执行工具发现，不会查询天气、写文件或生成思维导图。同步也能建立连接，但不会产生业务工具调用记录。
5. 撤销自己的天气权限，再次预览。天气工具应当消失，文件工具仍可用。重新授权后恢复。不要用真实外部账户练习撤权，撤权会一并清掉本地保存的个人凭据。

练习 Agent 只声明只读文件和天气查询工具，默认示例模型沿用项目的 `deepseek-flash`。若模型网关没有该名称，可在管理页更改。已有的 `agent-common` 保留自己的工具和专属知识库配置。全新数据库可能还没建立其专属知识库，练习可直接选择 `connector-demo`。

## 从 Java 角度看一次调用

| 代码 | Java 中相近的做法 | 关键职责 |
| --- | --- | --- |
| [main.py](../../src/mercury_agent/main.py) 的 lifespan | Spring 容器初始化与销毁 | 加载配置和目录，退出时关闭后台任务与连接 |
| [ConnectorRegistry](../../src/mercury_agent/connectors/registry.py) | Repository 和内存 Map | 管理工具说明、参数、来源、授权与历史 |
| [ConnectorService.proxy](../../src/mercury_agent/connectors/service.py) | 代理对象，方法调用时再获取 Client | 给模型提供工具说明，调用时解析用户和上游名称 |
| [ToolRegistry](../../src/mercury_agent/tools/registry.py) | 按名称装配 Bean | 用 Agent 的明确清单挑出本地函数和代理 |
| [ToolSelectorMiddleware](../../src/mercury_agent/connectors/selection.py) | 模型调用与工具执行前的拦截器 | 先过滤用户权限，再做问题匹配，执行前复查 |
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
    Note over F,W: 到这里还没启动天气服务
    F->>G: 当前用户与问题
    G->>G: 权限过滤和 Top K
    G->>M: 问题和本轮可见工具 schema
    M-->>G: weather_get_forecast 与参数
    opt 工具需审批
        G-->>F: 暂停并返回审批卡
        F->>G: 同一用户给出审批决定
    end
    G->>R: 执行前复查并校验参数
    R->>P: weather + 用户 + 授权版本
    opt 首次使用或连接已回收
        P->>W: 启动并请求 tools/list
    end
    P->>W: tools/call 传上游原名 get_forecast
    W-->>P: 工具结果
    P-->>R: 内容和结构化结果
    R-->>G: 记录调用摘要，返回结果
    G->>M: 将天气数据交给模型
    M-->>F: 经 Agent 返回回答
```

## 第一阶段，连接按需建立

先看 [infra/mcp.py](../../src/mercury_agent/infra/mcp.py)。这里构造的字典相当于连接配置。文件服务的允许目录来自 `MCP_FILESYSTEM_ROOT`。天气包固定在 `1.100.10`，从 PATH 查找 `npx`。火山搜索仅在设置 `VOLCENGINE_SEARCH_API_KEY` 后加入。

再看 `ConnectorService.proxy` 里的内部函数 `call(**arguments)`。Python 闭包保存当前工具的 `ToolSpec`，相当于 Java lambda 捕获一份描述对象。创建这个函数不会执行函数体。真正调用时才进入 `_invoke`。MCP 工具根据当前用户获取配置，随后调用 `pool.invoke`。飞书走 `FeishuBinding.invoke`，查询帮助和执行操作时启动本机 CLI。页面核对身份、检查权限和发起个人授权也会运行 CLI。

连接池用 `(server, user_id, revision)` 查找连接。本地服务的版本取自可信配置，远程个人令牌更换或刷新时会得到新的版本。不同用户、不同服务和不同授权版本不会共用连接。并发首次调用等待同一个建立连接的任务，单个请求取消不会杀掉其他调用。连接满时优先淘汰空闲连接，全忙则快速返回 `busy`。超时丢弃异常连接，不自动重放有副作用的写操作。

| 配置 | 默认值 | 用途 |
| --- | ---: | --- |
| `CONNECTOR_MAX_CONNECTIONS` | 16 | 整个进程同时持有的连接上限 |
| `CONNECTOR_IDLE_SECONDS` | 300 | 最后一个调用结束后开始计算空闲时间 |
| `CONNECTOR_CONNECT_TIMEOUT` | 30 | 首次建连超时秒数 |
| `CONNECTOR_CALL_TIMEOUT` | 60 | 发现或执行工具超时秒数 |

首次下载 npm 或 PyPI 包可能超过建连超时。先检查 PATH、网络和镜像，再选择是否调大超时。某个服务连不上时，其他目录、普通对话和健康检查仍可用。启动耗时还可能来自 Mem0、Milvus、TOS 及其他依赖。

## 第二阶段，目录独立于连接

[内置 JSON](../../src/mercury_agent/connectors/builtins) 来自四个服务的工具发现结果。每项包含原名、说明和输入 JSON Schema。启动时优先使用同一来源上次成功同步的目录。新配的远程服务初始为 `pending`，管理员以自己的账号授权并同步后才出现工具。远程目录由所有获准用户共享，请只接入工具说明适合共享的可信服务。每位用户执行时仍要用自己的凭据，实际上游权限以服务商为准。

`ConnectorService.sync` 只连接指定服务，检查返回的工具名称、重复、参数 schema，再由 [runtime.py](../../src/mercury_agent/infra/runtime.py) 重新装配相关 Agent。新增工具要去 Agent 配置里显式勾选。若已绑定的工具被删除导致构图失败，保留上一次成功的目录并显示错误。旧目录只能保留描述和绑定，上游真的删除了工具时调用仍会失败。先移除失效绑定，重新同步并核对新工具，再显式绑定。不要用改名后的工具自动顶替旧工具。

默认不会自动访问任何 MCP。想定期跟踪天气工具的变化，可以在 `.env` 加入以下两项后重启。

```dotenv
CONNECTOR_SYNC_SECONDS=3600
CONNECTOR_SYNC_SERVERS='["weather"]'
```

第一次同步在一个周期之后。定时任务只处理清单里的内置服务，使用本地默认账号权限。间隔设为 0 或清单留空即关闭。远程目录只允许管理员手动同步。

## 第三阶段，每个用户授权自己的连接器

### 区分操作者和授权对象

工作台、后台、知识库、Agent 编辑和连接器页都显示当前用户。点顶部头像切换账号。新建 Agent 按创建者 `owner_id` 隔离，共享示例的每次调用也按实际使用者过滤权限。[用户与 Agent 归属说明](user-conversation-message-management.md)中有两个账号的练习。

- `actor_id` 表示谁在执行管理操作。未配置密钥的本地模式用它模拟操作者，默认 `local-user`。开启密钥后，服务先用 Bearer 密钥确认身份，再检查传来的 `actor_id` 是否一致。
- `user_id` 表示本次查看或授权的目标账号。管理员可在连接器页选择「授权对象」，给另一个账号开通天气。切换授权对象不会切换登录身份。要查看对方个人 Agent 的工具预览，应切换到对方账号。
- 无密钥模式信任本机调用者，仅供本地演示。绑定个人资料前请配置 `CONNECTOR_ACCESS_KEYS`。一个账号的天气只读设置不会修改另一个账号的授权。底层文件目录、主机收藏地点和火山搜索服务级计费仍可能共享。

### 天气按账号设为只读

在[连接器页](http://127.0.0.1:8000/connectors)选中目标用户，在天气卡片点击「仅查询」。下例由本地管理员为自己开启。给其他账号授权时，把 JSON 中的 `user_id` 换成用户表里的真实 ID，保留管理员的 `actor_id`。

```bash
curl -X PUT 'http://127.0.0.1:8000/api/v1/connectors/weather/grant?actor_id=local-user' \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"local-user","enabled":true,"read_only":true}'
```

预报、实况和地点搜索仍可用。系统同时屏蔽 `weather_save_location`、`weather_list_saved_locations`、`weather_get_saved_location`、`weather_remove_saved_location`。已装配的代理在调用前也会检查权限。设置保存在 SQLite，重启后继续生效。完整授权允许操作主机收藏地点，只有明确需要时才点「改为完整授权」。其他服务传 `read_only=true` 会返回 `422 invalid_scope`。

### 绑定本机飞书 CLI

**先分清两种数量。** 在连接器页可以选 23 项只读操作，在 Agent 编辑页只需绑定 2 个飞书工具。用 Java 类比，`feishu_cli_help` 像查询可用接口和参数的目录，`feishu_cli_execute` 像接收请求的 Controller。服务端根据命令路径和参数找到具体操作，再检查当前账号能否执行。飞书通过本机 CLI 工作，不占用 MCP 连接池。

当 CLI 返回 `needs_refresh` 时，服务用 `auth status --verify --json` 核验原有令牌，再取一次登录状态。只有明确授权时才会发起 `auth login`，自动刷新不会申请新的权限。若重新授权后仍显示账号变更，请确认登录的是原绑定账号。

#### 先跑通一次搜群和读消息

以“找到研发周会群，汇总最近 10 条消息中的安排”为例。下面只选择「搜索群聊」和「最近消息」，无需开通整个业务域。

1. **确认服务运行在哪里。** 在运行 FastAPI 的电脑上配置[飞书 CLI](https://github.com/larksuite/cli) 和飞书应用，用 `lark-cli --version` 检查安装。本项目的参数按 `1.0.101` 核对。服务找不到 CLI 时，将 `command -v lark-cli` 返回的绝对路径填入 `.env` 的 `FEISHU_CLI_PATH` 并重启。若部署到容器，需要在容器里提供 CLI 和相应配置。
2. **选择本站要用的操作。** 以管理员 `local-user` 打开[连接器 → 飞书](http://127.0.0.1:8000/connectors?user_id=local-user#feishu)，当前用户与授权对象都选自己。只有这个账号可以绑定本机飞书，其他管理员不能代绑。展开「群聊与消息」，勾选「搜索群聊」和「最近消息」。首次绑定默认不勾选。展开「已选」行可复制去重后的所需权限，注意「最近消息」也会申请私聊读取权限。
3. **扫码申请。** 点「飞书扫码授权」，用手机飞书扫一扫或打开弹窗中的授权链接。在飞书里核对账号、应用和请求范围。页面每 3 秒自动检查，也可以点「检查授权结果」或「取消本次扫码」。刷新页面后，保持相同范围再点扫码可取回有效期内的二维码。若范围不同，点「按本次范围重新生成二维码」只停止旧扫码等待，之前已生效的授权保留。服务重启或过期后需重新发起。已有权限可以跳过扫码。
4. **核对实际结果。** 生成二维码只表示拿到了授权入口。已经绑定时，点「刷新授权状态」，展开分组即可分别复制「开放平台待开通」和「CLI 待授权」清单。显示「应用待核对」时，应用层缺项仍不确定。缺项不代表正在审批。
5. **保存本站授权。** 首次点「确认授权」，已有绑定点「保存授权范围」。完成个人授权后，尚未保存的勾选项仍需这一步。随后点「刷新授权状态」，确认两项均为「可用」。点「预览示例」只检索模型入口，不会读取群消息。
6. 在[工作台](http://127.0.0.1:8000/)选择「飞书助手」，把示例里的群名换成自己的测试群。只使用获准发送给模型的消息。即使操作显示「可用」，飞书仍会检查登录用户对具体群聊或文件的访问权。

> **重新登录可能改变本机 CLI 原有授权。** 页面只申请当前勾选动作所需权限的并集。若这台机器还在用其他 CLI 功能，先在本机核对 `lark-cli auth status --json` 的授权范围，确认变更影响。请勿分享完整输出或临时授权链接。只想缩小本站使用范围时，取消勾选并保存即可，无需重新登录。

#### 对话中按需追加飞书权限

以“查今天的会议”为例。Agent 的两个入口保持不变。常用范围按 Mercury 用户保存，未授权操作只能提出申请。只有已声明飞书入口的 Agent 才能在本地管理员 `local-user` 的对话中提出这类申请。旧 Agent 若还绑定单项工具并设置逐次审批，先确认这一次调用，再按需要确认追加操作。

1. 模型按需调用 `feishu_cli_help`。空路径列出服务域，`calendar` 列出本地只读命令和可用性。查 `calendar +agenda` 时，[FeishuConsent](../../src/mercury_agent/connectors/feishu_hitl.py) 将路径映射为「日程列表」。如果模型直接调用执行入口，也会先检查参数和权限。
2. 如果权限不足，中间件调用 `interrupt()`。LangGraph 暂停，SQLite checkpoint 保留原任务。JSON 返回 `waiting_approval`，SSE 发送 `approval_required` 和 `turn_waiting_approval`。授权卡类型是 `feishu_authorization`。卡片只描述操作、必要权限与选择状态，扫码链接不进入图。
3. 用户主动点击「飞书扫码授权」时，[扫码窗口](../../src/mercury_agent/web/feishu-auth.js) 请求 `POST /api/v1/connectors/feishu/authorize`。对话传 `incremental=true`，申请当前操作所需的权限，并带上已选操作中 CLI 已拥有的权限，避免把其他尚未批准的项目一并申请。服务端在内存里把飞书验证地址生成二维码，并等待 CLI 登录。已有个人权限时，可直接确认追加。
4. 用户确认后，`POST /api/v1/agent/approval` 提交原线程、Agent、用户、`interrupt_id`、`decision=approve` 和 `feishu_action=feishu_calendar_agenda`。[AgentService.approve](../../src/mercury_agent/application/services.py) 从 checkpoint 核对操作，[confirm_action](../../src/mercury_agent/connectors/feishu.py) 复核账号和权限，只将这一项并入原有清单。已授权的「日程列表」不会顺带勾选「搜索日程」，即使两者共用同一项飞书权限。
5. `Command(resume=...)` 恢复原调用，工具代理继续检查真实权限。拒绝会让模型拿到拒绝结果，不会替用户重新申请。取消扫码只停止等待，原卡片仍可拒绝。刷新页面后可从最近对话恢复卡片。可跟读[中断恢复回归测试](../../tests/test_feishu_consent.py)。

**企业管理员审批和个人扫码分别由谁处理？** 企业设置的免审规则决定应用是否需要人工审核。需审核时，默认先分配给应用管理员，其次为超级管理员，企业也能指定审核人或配置审批流程。自建应用在[开发者后台](https://open.feishu.cn/app)的版本发布页查看审核人。应用开通后，本人再决定是否授予用户身份权限，Mercury 内还要确认使用范围。参见[飞书自建应用发版审核指南](https://www.feishu.cn/hc/zh-CN/articles/374230668270)和[设置应用审核的负责人](https://www.feishu.cn/hc/zh-CN/articles/360045665954)。

#### 账号、绑定和操作权限怎样判断

- **本站范围**由 [FeishuBinding.set_grant](../../src/mercury_agent/connectors/feishu.py) 写入 [connector_grants](../../src/mercury_agent/connectors/registry.py)。`cli_account` 是应用和飞书用户标识的组合摘要，`cli_actions` 是保存的操作集。旧版已绑定、尚无单项配置的账号，在首次核对成功时只保存当时具备权限的操作。以后 CLI 新增权限，本站范围不会随之扩大。
- **飞书授权**由 [FeishuLogin](../../src/mercury_agent/connectors/feishu_login.py) 通过服务端 CLI 发起。后端按操作计算 scope 并启动指定范围的登录，应用权限快照不会拦住扫码申请。页面收到临时验证链接、本机生成的二维码和有效期。登录完成后复查账号和实际取得的权限。
- **实际可用**取决于本站已选范围、绑定身份一致、CLI 已有个人权限，以及已核对的应用权限。遇到 `account_changed`，切回原账号，或撤销后再绑定新账号。变更范围会取消在途查询。「撤销使用权」解除本站绑定，保留本机 CLI 登录态。

可以在浏览器开发者工具中看 `GET /api/v1/connectors` 返回的飞书项。判断“能否读消息”请查 `available_actions` 里是否有 `feishu_message_history`。仅看到 `feishu_cli_execute` 表示有入口，无法据此判断能读消息。

| 字段 | 读法 |
| --- | --- |
| `tools`、`available_tools` | 登记的两个入口、当前可提供的入口。至少有一项实际可用操作时，两个入口才可用 |
| `actions`、`selected_actions`、`available_actions` | 全部操作、本站已保存的选择、当前能用的操作。只在本人查看时提供 |
| `tool_details` | 用 `name` 对应操作，`command` 显示命令路径，`scopes` 列出所需权限 |
| `app_scopes_checked` | 已绑定且 CLI 就绪后，`missing_scopes` 才能用于判断个人缺项。核对应用成功后，结合 `missing_app_scopes` 区分在哪一层补权限 |

#### 23 项操作和权限速查

[页面分组](../../src/mercury_agent/connectors/feishu_catalog.py)分为群聊与消息 5 项、日程 5 项、云文档 7 项、电子表格 6 项。下表省略操作名的 `feishu_` 前缀。**「最近消息」和「消息详情」还要求私聊读取权限**，即使只想汇总一个群的消息也要评估该授权范围。若不能接受，可仅勾选「搜索群聊」。

| 分组 | 操作与用途 | 所需个人权限 |
| --- | --- | --- |
| 群聊与消息 | `chat_list` 列群、`chat_search` 搜群 | `im:chat:read` |
| 群聊与消息 | `message_search` 搜消息 | `search:message`、`im:message.reactions:read` |
| 群聊与消息 | `message_history` 查最近消息、`message_get` 读单条 | `im:message.group_msg:get_as_user`、`im:message.p2p_msg:get_as_user`、`im:message.reactions:read` |
| 日程 | `calendar_agenda` 查主日历、`calendar_search` 搜日程、`calendar_get` 看详情、`calendar_attendees` 看参与人 | `calendar:calendar.event:read` |
| 日程 | `calendar_free` 查本人连续至少 30 分钟的空闲时段 | `calendar:calendar.free_busy:read` |
| 云文档 | `document_meta` 查标题、类型和修改时间 | `drive:drive.metadata:readonly` |
| 云文档 | `document_search` 搜文档 | `search:docs:read` |
| 云文档 | `document_read` 读正文、`document_outline` 看大纲、`document_find` 文内查找 | `docx:document:readonly` |
| 云文档 | `document_comments` 看新版文档尚未解决的评论和回复 | `docs:document.comment:read` |
| 云文档 | `wiki_node` 解析知识库链接，取得实际文件类型和标识 | `wiki:node:read` |
| 电子表格 | `spreadsheet_info` 列子表、`spreadsheet_read` 读范围、`spreadsheet_search` 找内容、`spreadsheet_formulas` 看公式、`spreadsheet_charts` 看图表、`spreadsheet_filters` 看筛选条件 | `sheets:spreadsheet:read` |

#### 一个 CLI 方法就要注册一个 Tool 吗？

[feishu-assistant.toml](../../agent_definitions/feishu-assistant.toml) 里的定义很短。

```toml
runtime_type = "deepagents"
owner_id = "local-user"
tool_names = ["feishu_cli_help", "feishu_cli_execute"]
skill_names = ["feishu-cli"]
```

[feishu-cli.toml](../../skill_definitions/feishu-cli.toml) 将 Skill 名称指向 [SKILL.md](../../skills/feishu-cli/SKILL.md)。它告诉模型何时查帮助、怎样从搜群结果拿到 `chat_id`、遇到重名时先向用户确认。工具入口、操作权限、Skill 各有分工。读到 Skill 不会增加账号权限，后端也不会靠提示词控制权限。

例如 `docs +fetch` 一个命令对应三项操作。模型统一调用 `feishu_cli_execute`，通过 `params.mode` 区分 `full`（正文）、`outline`（大纲）、`keyword`（文内查找）。三项共用一条飞书 scope，仍然可以在本站只允许看大纲。[命令映射表](../../src/mercury_agent/connectors/feishu_gateway.py) 列出这些映射。旧 Agent 已经声明的单项工具名由 [ConnectorService.legacy_feishu](../../src/mercury_agent/connectors/service.py) 兼容，新工具目录使用两个入口。

#### 跟读一次“找到研发周会群，汇总最近 10 条消息”

对照 [test_feishu_agent_flow.py](../../tests/test_feishu_agent_flow.py) 看一次实际的 DeepAgents 循环。测试使用模拟模型和模拟 CLI，走真实 HTTP 路由、Skill 与工具代理。下列 JSON 是模型提交给工具的参数，可在断点里对照查看。

1. **装配工具，读取流程。** [筛选中间件](../../src/mercury_agent/connectors/selection.py) 根据 Agent 清单和当前用户授权提供飞书入口。DeepAgents 另有内置的 `read_file`，模型用它读 `/skills/feishu-cli/SKILL.md`。这就是为什么飞书只登记两个工具，你仍可能在事件流里看到读文件。
2. **查参数。** 模型向 `feishu_cli_help` 传 `{"path":"im +chat-search"}`。[FeishuBinding.invoke](../../src/mercury_agent/connectors/feishu.py) 先检查路径是否对当前用户开放，[FeishuCLI.command_help](../../src/mercury_agent/connectors/feishu_cli.py) 实际调用 `lark-cli im +chat-search --help`。[describe_help](../../src/mercury_agent/connectors/feishu_gateway.py) 核对命令和只读标记，再结合项目定义返回允许的参数。若不知道命令，可从 `{"path":""}` 查服务域，再传 `{"path":"im"}` 查域内命令。已有本轮帮助可以复用，模型无需固定走满三步。
3. **搜群。** 模型向 `feishu_cli_execute` 提交 `{"path":"im +chat-search","params":{"query":"研发周会"}}`。[ConnectorService._invoke](../../src/mercury_agent/connectors/service.py) 校验入口参数，`resolve_command` 将完整路径解析为 `chat_search`，再核对这项操作是否允许。[build_args](../../src/mercury_agent/connectors/feishu_tools.py) 校验操作参数，由 [feishu_workspace.py](../../src/mercury_agent/connectors/feishu_workspace.py) 构造固定参数数组。CLI 查询前后都核对登录账号和个人权限。
4. **用结果继续查。** 过滤后的输出以 `ToolMessage` 回到模型。示例群的 ID 是 `oc_mock123`。模型再调用同一个 `feishu_cli_execute`，提交 `{"path":"im +chat-messages-list","params":{"chat_id":"oc_mock123"}}`。此时检查的是 `message_history`。如果只勾选了搜群，系统会暂停并请求追加「最近消息」，用户同意且权限生效后才能读取。
5. **回答和排查。** CLI 按时间倒序最多查询 10 条消息，[render_result](../../src/mercury_agent/connectors/feishu_tools.py) 筛选字段、限制长度并标记外部内容，模型据此汇总。在连接器页「最近调用」按请求 ID 查看，帮助记录为 `feishu_cli_help`，执行入口成功解析后记录具体操作名，如 `feishu_chat_search` 和 `feishu_message_history`。因此聊天事件里的工具名与调用记录里的操作名可能不同。

按需查看帮助能减少同时提供给模型的工具说明，也会增加模型和 CLI 交互次数。先查帮助是 Skill 的流程指引。即使模型直接请求执行，服务端依然会校验路径、模式、参数和操作授权。

#### 执行环境和数据边界

[cli_workspace](../../src/mercury_agent/connectors/feishu_sandbox.py) 给每个子进程独立的工作目录和临时目录，只继承筛选后的环境变量。查帮助时 `HOME` 指向临时目录，登录和业务查询时保留服务账号的 `HOME` 以使用本机登录态。[FeishuCLI](../../src/mercury_agent/connectors/feishu_cli.py) 通过参数数组启动子进程，类似 Java `ProcessBuilder`，不会执行模型拼接的 shell 命令。

**这层隔离没有限制绝对路径或网络访问。** 完整的系统沙箱仍需操作系统或容器策略。无密钥模式信任本机调用者，`local-user` 只表示本站身份。多人部署前要通过可信登录识别用户，隔离凭据和执行环境。连接器记录只存调用摘要，业务结果仍可能进入模型上下文、聊天记录与 LangGraph checkpoint。进一步设计可参考[飞书自研 Agent 接入指南](https://open.feishu.cn/document/mcp_open_tools/feishu-cli/embed-feishu-cli-in-agent)。

### 远程 MCP 授权

接入个人远程工具请阅读 [OAuth 与个人令牌实操](connector-oauth.md)。管理员固定配置 HTTPS Streamable HTTP 地址，普通请求没有传入命令或任意 URL 的入口。需要同时满足以下条件。

1. `CONNECTOR_ACCESS_KEYS` 使用用户表的实际 ID 映射到独立登录密钥。开启后 `/api/v1` 需要登录，OAuth 回调使用独立校验。工作台密钥只保存在当前页面内存中，Swagger 可通过 Authorize 输入。健康检查仍可探测。
2. 管理员对这个用户授权服务。用户自己通过 OAuth 或个人令牌绑定外部身份。凭据与临时 PKCE 校验串使用单独的 Fernet 密钥加密。不要把密钥放入 Agent 配置、聊天、Git 或浏览器存储。
3. 管理员同步服务并在 Agent 编辑页绑定完整工具名，例如 `mail_find`。Agent 暴露哪些工具受清单约束，工具是否能执行还取决于当前用户和上游授权。写入、发送等操作建议在 Agent 配置里开启审批。

[身份依赖](../../src/mercury_agent/api/identity.py) 核对身份，[AgentService](../../src/mercury_agent/application/services.py) 将用户传给普通调用、SSE 生产任务和审批恢复。普通图线程统一按 `@长度:用户:agent[@revision]:thread` 隔离。只有归属可信且无冲突的旧状态才可沿用。

## 第四阶段，按问题选择工具并记录结果

模型调用前先取三个集合的交集，包括 Agent 配置的工具、当前已登记工具、当前用户有权使用的工具。只对其中的 MCP 和飞书 CLI 候选做下列处理，Python 工具、技能和框架工具继续走原有规则。

- 不超过 `CONNECTOR_TOP_K` 时全部保留，默认上限 8。大目录只取有相关证据的前 K 项，也可能一项都没有。
- BM25 看关键词，向量余弦看表述是否接近。默认使用离线词项和双语同义词构造稀疏向量。RRF 按两个榜单的名次加分，分数越高越靠前。融合分不是概率。
- `CONNECTOR_USE_ARK=true` 可复用方舟向量模型和 `ARK_API_KEY`，无需为工具目录启动 Milvus。启用后查询与工具说明会发送给模型服务，首次构建大量工具向量可能较慢并产生费用。向量在进程中缓存，调用失败时回到本地排序。
- 真实对话里的“那上海呢”若未直接命中，可借用上一条用户问题。天气追问最多向前看 3 条用户消息，允许连续纠正地点，遇到明显换题就停止。单次预览没有聊天历史。工具返回的文字不参与选工具。Top K 用于减少模型看到的 schema 数量，权限检查在实际执行前独立进行，审批恢复也要再查。

例如“明天天气如何 → 背景啊 → 北京啊”，最后一句没有“天气”关键词。[筛选中间件](../../src/mercury_agent/connectors/selection.py) 从同一会话的用户消息找回天气意图，在本轮仍有查询权时向模型提供预报工具。模型使用最后确认的地点。部分地名服务无法直接匹配中文，[地名适配](../../src/mercury_agent/connectors/weather.py) 会把完整的“北京市”转为 Beijing，保留“北京市海淀区”等更具体的地点。只读授权不能传主机收藏别名。

排查时依次检查当前账号、Agent 工具声明、连接器授权和最近调用。工具出现在编辑页表示已配置。预览命中表示会提供给模型。只有最近调用显示完成才表示执行成功。

调用记录只保存时间、用户、服务、工具、状态、耗时和请求 ID，最近 1 万条滚动保留，页面展示所选用户最近 50 条。这里看不到查询参数、返回正文和个人令牌。原有聊天记录、审批卡片与 LangGraph checkpoint 仍可能含业务参数和结果，应分别保护。池状态是进程级计数，重启会归零。调用记录与授权会保留。

## 接口和排查

表中的相对路径基于 `/api/v1/connectors`，实现见 [connectors.py](../../src/mercury_agent/api/v1/routes/connectors.py)。可以先在 [Swagger](http://127.0.0.1:8000/docs) 查看请求结构，再跟进断点。

| 方法与路径 | 用途 |
| --- | --- |
| `GET /api/v1/connectors` | 当前用户的目录、授权、连接状态和调用摘要。管理员可用 `?user_id=...` 查看指定用户 |
| `POST /preview` | 传入 `agent_name`、`query` 和可选的 `user_id` |
| `PUT /{server}/grant` | 管理员授予 MCP 使用权，传 `{"user_id":"local-user","enabled":true}`。天气可另传 `read_only`。撤销时设 `enabled` 为 false |
| `PUT /feishu/grant` | 保存完整选择，如 `{"user_id":"local-user","enabled":true,"actions":["feishu_chat_search","feishu_message_history"]}`。撤销时传 `{"user_id":"local-user","enabled":false}` |
| `POST /feishu/authorize` | 申请个人授权，如 `{"actions":["feishu_chat_search","feishu_message_history"]}`。可在首次绑定前发起，返回临时验证链接、二维码和有效秒数，不保存本站选择 |
| `POST /feishu/authorize/check`、`POST /feishu/authorize/cancel` | 空请求体。新版页面携带发码时返回的 `attempt_id` 作为 `X-Feishu-Attempt` 请求头，避免在旧标签页误操作新申请。检查状态（`pending`、`completed`、`expired`）或停止等待。请从当前站点页面发起个人授权操作 |
| `POST /{server}/sync` | 管理员使用自己的权限更新 MCP 工具目录。飞书仅强制复查账号和权限 |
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
SELECT user_id, server, enabled, read_only, cli_actions FROM connector_grants;
SELECT created_at, request_id, user_id, server, tool, status, elapsed_ms
FROM connector_calls ORDER BY id DESC LIMIT 20;
```

普通对话和 SSE 的工具调用都能用 `request_id` 关联这张表。工具检索命中但没有调用记录时，先看模型是否实际发起了调用、是否在等审批。远程 MCP 的凭据过期刷新与上游实际可用性在调用时验证。飞书的连接器级状态不能说明每一项都能用，请单独核对 `available_actions`。

## 用测试读实现

```bash
uv run pytest -q tests/test_connector*.py tests/test_feishu*.py
```

建议先看 [test_connectors.py](../../tests/test_connectors.py) 的冷启动、DeepAgents 注入、远程 ReAct 与多用户用例，再看 [连接池](../../tests/test_connector_pool.py)、[凭据](../../tests/test_connector_credentials.py) 和 [筛选](../../tests/test_connector_selection.py) 的并发与失败场景。[飞书与天气授权测试](../../tests/test_feishu_connector.py) 可查看跨用户、重启和撤权用例。这些测试使用临时数据库、本地 stdio 或模拟远程传输，无需实际外部账户。

只想跟读飞书时，先看[个人授权与本站范围](../../tests/test_feishu_authorization.py)，再看[普通对话和 SSE 的完整链路](../../tests/test_feishu_agent_flow.py)。登录子进程与环境变量的处理分别见[登录测试](../../tests/test_feishu_login.py)和[工作目录隔离测试](../../tests/test_feishu_sandbox.py)。
