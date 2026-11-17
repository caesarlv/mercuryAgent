# 用户、会话和消息管理

本阶段给学习项目补上产品侧最常见的三类业务对象。实现思路参考 `aira-ai-platform`，但保留本项目的本地 SQLite 和简洁 API。

## 三个对象分别表示什么

| 对象 | 关系 | 例子 | 负责回答的问题 |
| --- | --- | --- | --- |
| User 用户 | 一个用户拥有多段会话 | `local-user` | 谁在使用应用？ |
| Conversation 会话 | 一段会话属于一个用户，并选择一个 Agent | `thread_id` | 左侧历史记录里有哪些对话？ |
| Message 消息 | 一段会话包含按时间排序的多条消息 | `user` / `assistant` | 这段对话里具体说了什么？ |

在关系数据库里，这是常见的一对多关系：`users.id → conversations.user_id → conversation_messages.conversation_id`。会话删除时，SQLite 外键会级联删除产品消息。

默认会自动创建 `local-user`，所以原来的聊天页面不需要先注册。H5 左侧可以创建和切换本地用户、打开历史会话、重命名和删除会话。API 中的 `user_id` 用于学习数据归属和隔离。

## 业务记录和 Agent 状态不是同一份数据

这三个业务表和 LangGraph checkpoint 共用 `SQLITE_DB_PATH` 指向的 SQLite 文件，但表的职责不同：

- `users`、`conversations`、`conversation_messages` 是 MercuryAgent 的业务数据，适合列表、搜索和聊天界面读取。
- LangGraph checkpoint 保存 Agent graph 的状态，供多轮上下文和 HITL 中断恢复。
- Agent 事件是执行过程记录，例如工具调用和工具结果。
- Mem0 长期记忆是另外的记忆存储。

同一轮对话可以在多个存储里有相关数据，但它们不是同一条记录。删除业务会话会删除本地会话和消息；它不会自动清理 LangGraph checkpoint 或 Mem0 记忆。这和产品记录、运行状态、长期记忆各自管理的架构边界一致。

聊天接口在运行时会把普通对话与流式对话都写入业务表。流式模型的 token 只用于即时显示；助手完整回答后才写入一条 assistant 消息，不会每个 token 插一条数据库记录。等待 HITL 审批时会先保存一条 `waiting_approval` 的助手占位消息，审批完成后更新为最终回答。

## API

所有路径都在 `/api/v1` 下，Swagger 可在 `/docs` 查看。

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
  -d '{"user_id":"替换成用户ID","message":"你好"}'
```

响应里的 `thread_id` 同时是产品会话 ID 和客户端对话 ID；Agent 内部 checkpoint ID 仍会加上 Agent 名称前缀。查询产品消息：

```bash
curl 'http://127.0.0.1:8000/api/v1/conversations/替换成thread_id/messages?user_id=替换成用户ID'
```

## 重要边界

当前项目没有登录、密码、角色或访问令牌。`user_id` 是学习用的数据归属参数，不是身份认证凭据；知道或伪造 ID 的调用者仍可冒充用户。不要把这套本地用户 API 直接暴露到公网。企业部署要接入可信身份提供方，并从认证后的请求上下文读取 user ID，而不能信任请求体自行声明的 ID。

当前用户/会话删除会级联清理本 SQLite 文件里的业务消息，但 checkpoint 和 Mem0 有各自的存储与生命周期。若需要完整的“删除用户所有数据”，应另外实现对 checkpoint 与记忆的按用户清理，并确认事件日志保留策略。

## 阅读代码顺序

1. `api/v1/routes/records.py`：HTTP 路由和参数校验后的调用边界。
2. `api/v1/schemas.py`：请求/响应模型。
3. `application/local_data.py`：业务用例、SQL schema 和用户归属校验。
4. `main.py`：应用启动时把业务表初始化到 SQLite 文件。
5. `api/v1/routes/agent.py`：把同步聊天、流式聊天和审批完成接入业务消息持久化。
6. `web/index.html`：用户切换、会话列表和历史消息读取。
