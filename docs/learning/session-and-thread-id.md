# 学习说明：一次 Agent 对话如何跨请求续上

本章介绍第 1 阶段的会话链路，并说明第 2 阶段支持多个 Agent 后的变化。仍然使用现有 DeepAgents 和 SQLite checkpointer，不增加会话数据库表。

## 先用一句话理解

客户端保存 API 返回的 `thread_id`，每轮请求都把它传回来；应用服务为它加上 Agent 名称，得到内部 checkpoint ID；LangGraph 再用这个内部 ID 找回并保存图状态。

```mermaid
sequenceDiagram
    participant C as 客户端
    participant R as FastAPI 路由
    participant A as AgentService
    participant S as AgentRuntimeService
    participant G as DeepAgents / LangGraph
    participant DB as SQLite Checkpointer

    C->>R: 首轮 message（不传 thread_id）
    R->>A: chat(message, thread_id=None, agent_name)
    A->>A: 查找 Agent、生成 UUID 并加上 Agent 名称
    A->>S: chat(message, checkpoint_thread_id)
    S->>G: ainvoke(message, configurable.thread_id=Agent名:UUID)
    G->>DB: 按 Agent名:UUID 读取旧状态（首轮没有）并保存新状态
    G-->>S: 返回本轮 Agent 结果
    S-->>A: AgentResult(answer=...)
    A-->>R: AgentTurn(thread_id=UUID, answer=...)
    R-->>C: JSON 返回 UUID 和 answer
    C->>R: 下一轮 message + 同一个 thread_id
    R->>A: chat(message, thread_id=UUID, agent_name)
    A->>S: chat(message, checkpoint_thread_id)
    S->>G: ainvoke(message, configurable.thread_id=Agent名:UUID)
    G->>DB: 读取该 Agent 的历史状态并保存更新后的状态
    G-->>S: 返回接续上下文后的答案
    S-->>A: AgentResult(answer=...)
    A-->>R: AgentTurn(thread_id=UUID, answer=...)
    R-->>C: 返回 JSON
```

## 代码阅读顺序

沿着第一轮请求读下面几个文件，先看入口，再看谁负责什么：

1. `src/mercury_agent/api/v1/schemas.py`：`AgentChatRequest.thread_id` 是可选字段；响应 schema 说明客户端要保存它。
2. `src/mercury_agent/api/v1/routes/agent.py`：HTTP 路由把 `message` 和 `thread_id` 交给应用服务，再把 `AgentTurn` 转成响应。路由不生成 ID，也不构造 LangGraph config。
3. `src/mercury_agent/application/services.py`：`AgentService` 按名称分派，并生成内部 checkpoint ID；`AgentRuntimeService.chat()` 将内部 ID 传给统一 runtime。
4. `src/mercury_agent/infra/runtime.py` 和 `runtime_factories.py`：创建 DeepAgents 或 ReAct graph 时注入 checkpointer。graph 只在服务启动时构造一次，请求期间由服务复用。
5. `src/mercury_agent/main.py`：FastAPI lifespan 创建 `AsyncSqliteSaver`，并在关闭时释放资源。

## 两轮请求分别发生什么

### 第一轮：创建一个会话

请求体不带 `thread_id`：

```json
{
  "message": "记住我正在学习 Python agent。"
}
```

路由收到 Pydantic 校验后的请求，调用：

```python
await services.agent.chat(
    message=body.message,
    thread_id=body.thread_id,
    agent_name=body.agent_name,
)
```

此时 `body.thread_id` 是 `None`。`AgentService` 生成客户端对话 ID，例如 `7cc...`，并加上 Agent 名称形成内部 checkpoint ID `learning-agent:7cc...`。它把内部 ID 交给 `AgentRuntimeService`，后者调用所选 Runtime：

```python
config = {"configurable": {"thread_id": active_thread_id}}
result = await self._agent.ainvoke(input, config=config)
```

LangGraph 用内部 `thread_id` 选择 checkpoint 线程。首轮没有旧状态，完成本轮后把新状态保存到 SQLite。`AgentRuntimeService` 返回 `AgentResult(answer=...)`；`AgentService` 将内部 ID 映射回客户端对话 ID，返回 `AgentTurn(thread_id="7cc...", answer=...)`，路由再将它序列化成 JSON：

```json
{
  "thread_id": "7cc...",
  "answer": "好的，我会记住你正在学习 Python agent。"
}
```

客户端应该保存响应中的 `thread_id`。服务端不会因为返回了 ID 就自动知道客户端后续要继续哪段对话。

### 第二轮：继续这个会话

客户端把原 ID 放回请求：

```json
{
  "message": "我正在学习什么？",
  "thread_id": "7cc..."
}
```

`AgentService` 沿用 `7cc...`，并根据 `agent_name` 生成相同的内部 ID `learning-agent:7cc...`。checkpointer 找到该线程之前保存的图状态，Agent 才能看到上一轮内容并据此回答。

如果传入另一个 ID，LangGraph 会访问另一条 checkpoint 线程；它不会自动共享上一条线程的消息。

## 这些名字有什么区别

| 名称 | 谁使用它 | 本项目里的作用 |
| --- | --- | --- |
| `thread_id` | 客户端和 API | 客户端续聊时持有的对话 ID |
| checkpoint thread ID | `AgentService`、DeepAgents / LangGraph | 应用服务内部生成，格式为 `{agent_name}:{thread_id}`，选择图状态 |
| 会话 / conversation ID | 产品或应用层通常使用的概念 | 当前与 API 的 `thread_id` 是同一个值，没有独立数据库记录 |
| `request_id` | 请求日志与排障 | 标识某一次 HTTP 请求；每一轮请求通常不同，不能拿来续聊 |

所以，同一段对话第 1、2、3 轮的 API `thread_id` 相同；同一 Agent 下的内部 checkpoint ID 也相同；但每个 HTTP 请求的 `X-Request-ID` 通常不同。把两者混为一谈，会导致无法续聊或日志关联混乱。

## 为什么暂时不增加 Conversation 表

当前项目用客户端 `thread_id` 表达一段对话，用带 Agent 前缀的 checkpoint ID 区分不同 Agent 的图状态。这种映射可直接计算，不需要额外的 `Conversation` 类或数据库表。

未来如果需要记录标题、所属用户、创建时间、Agent 版本、归档状态，或者允许一次产品会话切换多条图线程，再引入独立的 `conversation_id` 会更有价值。届时可以建立关系：

```text
conversation_id（产品会话） → thread_id（某个 Agent graph 的 checkpoint 线程）
```

这里的两个 ID 可能不同，生命周期也可能不同。例如一次产品会话可以重置 Agent 状态而保留会话记录。当前项目使用简单映射：

```text
conversation_id = API thread_id
checkpoint_thread_id = agent_name + ":" + API thread_id
```

该映射是本项目为隔离不同 Agent 采用的约定，不是 LangGraph 或所有 Agent 平台的强制规则。第 1 阶段只有一个 Agent 时两个 ID 相同；第 2 阶段支持多个 Agent 后加上了前缀。

## 和 Aira Agent Platform 的对照

Aira 的 Agent Loop 除了运行图，还要管理 session 忙碌状态、事件日志、流式输出和中断。因此它需要更丰富的 session/runtime 边界；本练习项目只完成同步 JSON 对话与 checkpoint 恢复。

可以对照阅读：

- `aira-agent-platform/api/loop.py`：平台 API 如何接收 session 相关参数并调用 runtime。
- `aira-agent-platform/agent_runtime.py`：runtime 如何协调会话执行和 Agent 图。
- `aira-agent-platform/session_registry.py`：运行中的 session 如何跟踪和防止并发冲突。

本阶段只借鉴“HTTP 层不直接操纵 runtime 状态”的边界，不复制事件存储、Redis 广播锁或独立 Runtime 进程。

## 用 Swagger 自己观察

1. 启动项目并打开 <http://127.0.0.1:8000/docs>。
2. 第一次调用 `POST /api/v1/agent/chat`，只填 `message`，观察响应里的 `thread_id`。
3. 再次调用同一接口，把该 `thread_id` 和新问题一起提交。
4. 换一个问题后传入另一个 ID。它对应另一条独立状态线程。
5. 在 Swagger 的 schema 说明中查看 `thread_id` 的用途。

真实 Agent 回答需要配置模型 API。若只想理解 API 层传递行为，可以读 `tests/test_api.py` 中的 fake Agent：它记录每次收到的 `thread_id`，测试不启动真实模型。

## 本阶段的边界总结

- ID 缺省时由应用服务生成；HTTP 路由不创建业务 ID。
- 客户端负责保存并在下一轮传回 `thread_id`。
- `AgentService` 负责按 Agent 名称分派，并将 API ID 映射成内部 checkpoint ID；`AgentRuntimeService` 通过统一 Runtime 接口传入 `configurable.thread_id`。
- LangGraph checkpointer 负责按 thread ID 读取和保存 Agent 图状态。
- API `thread_id` 与 checkpoint thread ID 有明确映射，避免不同 Agent 误用同一状态线程。
