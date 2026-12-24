# 用户、会话和消息管理

本阶段给学习项目补上产品侧最常见的三类业务对象。实现思路参考 `aira-ai-platform`，但保留本项目的本地 SQLite 和简洁 API。

## 三个对象分别表示什么

| 对象 | 关系 | 例子 | 负责回答的问题 |
| --- | --- | --- | --- |
| User 用户 | 一个用户拥有多段会话 | `local-user` | 谁在使用应用？ |
| Conversation 会话 | 一段会话属于一个用户，并选择一个 Agent | `thread_id` | 左侧历史记录里有哪些对话？ |
| Message 消息 | 一段会话包含按时间排序的多条消息 | `user` / `assistant` | 这段对话里具体说了什么？ |

在关系数据库里，这是常见的一对多关系：`users.id → conversations.user_id → conversation_messages.conversation_id`。会话删除时，SQLite 外键会级联删除产品消息。

首次启动会创建 `local-user`。左侧会话列表按用户加载，可以回看、重命名和删除会话。

## 先确认当前用户

[工作台](http://127.0.0.1:8000/)、[知识库](http://127.0.0.1:8000/knowledge)、[连接器](http://127.0.0.1:8000/connectors)、[管理后台](http://127.0.0.1:8000/admin)和 [Agent 编辑器](http://127.0.0.1:8000/agents/new)共用顶部账号入口。点头像可查看用户 ID，接口里的 ID 要用这个值，不能用显示名称代替。

| 身份方式 | 切换方式 | 谁决定当前账号 |
| --- | --- | --- |
| 未配置 `CONNECTOR_ACCESS_KEYS` | 点击头像创建或切换用户，同一浏览器的其他标签页也会重新加载 | 页面保存选中的用户 ID，请求按该 ID 加载数据。仅限可信本机演示 |
| 配置了 `CONNECTOR_ACCESS_KEYS` | 退出后使用另一账号的密钥登录，刷新或跨页面也要重新输入 | 服务端根据 Bearer 密钥确定身份，冒用别人的 ID 返回 403 |

演示模式可通过修改请求参数切换身份，请只监听本机回环地址。使用真实资料前，先在 `.env` 中为已有用户配置独立密钥，重启后在 Swagger 的 Authorize 中输入当前密钥。网页不会把登录密钥保存到浏览器存储。演示用的用户切换和后台管理入口都不能代替身份校验。

### 哪些 Agent 看得见

1. 在后台用账号 A 创建 Agent。发布时服务器把 A 的用户 ID 写入 `owner_id`，并将 `shared` 设为 `false`。账号 B 看不到这个 Agent，也不能直接按名称对话、修改、绑定 Skill 或恢复审批。管理员维护共享定义和授权，个人 Agent 仍按所有者隔离。
2. 内置共享 Agent 可供多个账号使用。例如 [connector-demo.toml](../../agent_definitions/connector-demo.toml) 明确声明 `shared = true`。传统的非托管内置声明可以不填所有者。共享的是定义，每个人的聊天记录、工具可见范围和执行状态仍按账号计算。
3. 所有定义共用一个 TOML 目录。个人 Agent 的名称也要全局唯一，重名时换一个标识。服务端会拒绝客户端直接指定所有者。管理员为共享 Agent 首次启用专属知识库时，定义会转为该账号的个人 Agent。
4. 旧托管定义缺少所有者时，服务优先核对专属知识库的建库记录。缺乏可信归属且没有明确声明共享，或声明与建库记录冲突时，暂不展示该定义。维护者应核对原创建者，再修正 TOML。不要仅为让某个人能找到它就改为共享。

连接器页还有一个「授权对象」。例如管理员 A 给 B 开放天气查询，`actor_id` 为 A，`user_id` 为 B。页面顶部仍显示 A，B 的个人 Agent 不会出现在 A 的预览列表。详见[连接器授权示例](connectors.md#区分操作者和授权对象)。

## 业务记录和运行状态

这三个业务表和 LangGraph checkpoint 共用 `SQLITE_DB_PATH` 指向的 SQLite 文件，但表的职责不同：

- `users`、`conversations`、`conversation_messages` 是 MercuryAgent 的业务数据，适合列表、搜索和聊天界面读取。
- LangGraph checkpoint 保存 Agent graph 的状态，供多轮上下文和 HITL 中断恢复。
- Agent 事件是执行过程记录，例如工具调用和工具结果。
- Mem0 长期记忆是另外的记忆存储。

普通会话的业务消息、图状态和长期记忆各有独立用途。删除业务消息不会让模型自动忘记已经写入 checkpoint 或 Mem0 的内容。

聊天接口在运行时会把普通对话与流式对话都写入业务表。流式模型的 token 只用于即时显示；助手完整回答后才写入一条 assistant 消息，不会每个 token 插一条数据库记录。等待 HITL 审批时会先保存一条 `waiting_approval` 的助手占位消息，审批完成后更新为最终回答。

## 普通 Agent 怎样续聊

假设你以 `local-user` 身份询问 `python-coach`，接口返回 `thread_id = t1`。下一轮只需传回 `t1`，不用把内部前缀拼给服务器。普通图运行时调用 `AgentService._checkpoint()` 构造 `@长度:用户:agent[@revision]:thread`，长度取用户 ID 的字符数，方括号表示可选段。

| 场景 | LangGraph 内部 `configurable.thread_id` |
| --- | --- |
| 本地默认用户的第一个上下文 | `@10:local-user:python-coach:t1` |
| 用户 ID 为 `alice` 时的映射示例 | `@5:alice:python-coach:t1` |
| 原用户的上下文版本升为 3 | `@10:local-user:python-coach@3:t1` |

上表演示内部 ID 的算法。实际请求仍须使用本人拥有的会话。编辑工具、审批范围、Skill、私有子 Agent 或知识库绑定等能力后，`context_revision` 会变化，下一轮使用新的图上下文。业务历史仍可查看。知识库问答有独立的取证与历史处理逻辑。

升级时，[本地数据初始化](../../src/mercury_agent/application/local_data.py) 执行一次归属迁移。只有旧线程能与现有用户、会话及 Agent 对应，消息归属一致且没有冲突时，才将旧的 `checkpoints` 和 `writes` 复制到新线程。缺少依据的旧记录不会在后续请求中被认领。如果能看到旧消息却无法续聊，请先核对账号、Agent 和上下文版本，再按需开启新会话。

## API

所有路径都在 `/api/v1` 下，可打开 [Swagger](http://127.0.0.1:8000/docs) 查看。启用密钥后，创建或修改用户需要管理员身份。

### 用户

- `POST /users`：创建 `{ "username": "alice", "display_name": "Alice" }`
- `GET /users`：列出本地用户
- `GET /users/{user_id}`：查看用户
- `PATCH /users/{user_id}`：修改显示名称
- `DELETE /users/{user_id}`：删除用户以及其业务会话和消息

### 会话

- `POST /conversations`：手动创建会话，需要 `user_id`、`title`、`agent_name`
- `GET /conversations?user_id=local-user`：列出用户的会话，支持 `limit` 和 `offset`
- `GET /conversations/{conversation_id}?user_id=local-user`：查看会话
- `PATCH /conversations/{conversation_id}`：改标题，请求体带 `user_id` 和 `title`
- `DELETE /conversations/{conversation_id}?user_id=local-user`：删除会话及业务消息

每次调用 `/agent/chat` 或 `/agent/chat/stream` 会自动创建或续用会话，并保存用户消息。首条消息会用作默认会话标题。

### 消息

- `GET /conversations/{conversation_id}/messages?user_id=local-user`：按时间读取会话消息
- `DELETE /messages/{message_id}?user_id=local-user`：删除指定业务消息

消息包含 `id`、`conversation_id`、`user_id`、`role`、`content`、`status`、`metadata` 和 `created_at`。目前 `role` 为 `user` 或 `assistant`；`status` 用于表达正常完成、等待审批、失败或用户停止。

## 最小调用示例

先创建用户：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/users \
  -H 'Content-Type: application/json' \
  -d '{"username":"alice","display_name":"Alice"}'
```

把返回的用户 `id` 作为 `user_id` 传给聊天接口：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/agent/chat \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"替换成用户ID","agent_name":"python-coach","message":"什么是生成器？"}'
```

用响应中的 `thread_id` 查询产品消息。示例为未启用密钥的本地模式。启用密钥时，改用该用户自己的 `Authorization: Bearer ...` 请求头。

```bash
curl 'http://127.0.0.1:8000/api/v1/conversations/替换成thread_id/messages?user_id=替换成用户ID'
```

## 删除前确认范围

删除用户或会话会级联清理相应的业务消息。用户删除还会清理连接器授权。普通图 checkpoint、Mem0、Agent 的 TOML 文件和知识库有各自的生命周期。需要完整清除个人资料时，请逐项确认这些存储的处理结果。

## 阅读代码顺序

1. `api/v1/routes/records.py`：HTTP 路由和参数校验后的调用边界。
2. `api/v1/schemas.py`：请求/响应模型。
3. `application/local_data.py`：业务用例、SQL schema 和用户归属校验。
4. `main.py`：应用启动时把业务表初始化到 SQLite 文件。
5. `api/v1/routes/agent.py`：把同步聊天、流式聊天和审批完成接入业务消息持久化。
6. [身份解析](../../src/mercury_agent/api/identity.py)与 [AgentService](../../src/mercury_agent/application/services.py) 负责确定操作账号、过滤定义、计算内部线程。
7. [工作区账号脚本](../../src/mercury_agent/web/workspace.js)与 [聊天页](../../src/mercury_agent/web/index.html) 负责页面身份、会话列表和历史消息读取。

可在项目根目录运行以下离线测试，分别检查 Agent 可见范围、历史图状态迁移及跨账号授权。

```bash
./.venv/bin/python -m pytest -q tests/test_agent_ownership.py tests/test_checkpoint_ownership.py tests/test_feishu_connector.py
```
