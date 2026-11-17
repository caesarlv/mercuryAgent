# 事件日志与 Checkpoint：Aira 对标和第 8 阶段方案

本文把 Aira 的 Elasticsearch `EventStore` 与 mercuryAgent 的 LangGraph SQLite checkpointer 对照起来，并确定第 8 阶段先落地的存储方案。

## 先说结论

它们保存的是两种不同事实：

- **事件日志**记录一段执行过程中发生过的业务事实，适合按会话查询、审计、观察和从事件投影出对话上下文。
- **Checkpoint**记录 Agent 图在某个执行节点上的状态快照和恢复信息，适合让 LangGraph 从已有状态继续执行，特别是中断后恢复。

两者可以引用相同的 `session_id`、`run_id`、`thread_id`，但不能互相冒充。事件日志回放通常是在重建“对话上下文或业务状态”；它不等于恢复 LangGraph 的任务队列、节点位置和 interrupt 状态。

## Aira 中的实际分工

### EventStore / Elasticsearch

Aira 的框架定义了 `EventStore` 抽象，主要操作是 `append`、`read_stream`、`query` 和 `last_seq`。日志按 session 保存单调递增的 `seq`。ES 实现使用 `session_id:seq` 作为文档 ID，并在 payload 上关闭动态 mapping，避免工具返回结构变化把索引字段类型锁死。

`AgentSession._persist()` 在把可持久化事件交给调用方之前先写入 EventStore。`event_start`、`event_delta` 这类逐 token 传输事件只用于实时展示，不写入事件日志。

事件日志不只是排查记录：

- `ContextBuilder` 按顺序把用户消息、Agent 消息和工具调用/结果投影成下一轮模型上下文。
- `ResumeReducer` 读取事件，判断 session 是否被中断，以及哪些工具调用有开始但没有对应结果。
- HITL 确认状态也由确认相关事件归约出来。

所以 Aira 的事件流可以支持上下文重建和部分中断恢复；它做的是**按业务事件重建/归约**，不是从 ES 反序列化出 LangGraph 的完整运行快照。

### Checkpointer

Aira 的 LangGraph runtime 把 checkpointer 用于图中断和 HITL 状态。`DeepAgentsRuntimeFactory` 可以接收 checkpointer；未配置时 HITL runtime 使用进程内 `InMemorySaver`，需要跨重启保留中断状态时可以配置 MySQL checkpointer。

这解决的是“图暂停在何处、带着什么运行状态继续”的问题。EventStore 里的工具调用事件有助于识别未完成副作用，但无法证明工具实际执行到了哪一条 LangGraph 节点，也不能安全地重放有副作用的工具。

### 降级要明确

Aira 在 ES 没配置或连接失败时会降级到 `MemoryEventStore`。这可以维持服务可用，但进程退出后事件历史不再持久。因此“使用了 EventStore 接口”和“事件已可靠持久化”是两件事，健康状态和日志需要暴露当前后端及降级状态。

## mercuryAgent 当前状态

当前链路是：

```text
AgentRuntime / LangGraph
  ├─ SQLite AsyncSqliteSaver：保存图 checkpoint
  └─ astream_events：产生运行时事件
       → AgentRuntimeService：映射成项目事件
       → AgentService：加 request/run/agent/thread ID，放入内存 Queue
       → FastAPI SSE：发送给浏览器
```

目前：

- `AsyncSqliteSaver` 负责 checkpoint，随 SQLite 数据库持久化。
- `AgentEvent` 是 SSE 使用的应用事件格式。
- `AgentService` 使用 `asyncio.Queue` 暂存当前进程的流式事件。
- 结构化应用日志记录部分生命周期/工具事件，但项目还没有可查询的持久化 EventStore。
- SSE 断开、进程退出后，内存队列中的事件不会保留；SQLite checkpoint 仍是另一条独立存储路径。

## 推荐目标结构

```text
                       ┌─ Checkpointer ─ SQLite (当前) / PostgreSQL (将来)
Agent 执行 ────────────┤  保存 LangGraph 可恢复状态
                       │
                       └─ EventStore ─ SQLite (第一步) / Elasticsearch (以后可选)
                            保存有序业务事件
                            ├─ SSE 实时发送
                            ├─ 按 run/session 查询
                            └─ 可选：重建对话上下文
```

这不是把两个后端包成一个“万能存储”。它们应有独立接口、表/索引、错误策略和保留策略。第一步可以使用同一个 SQLite 文件，但必须使用不同表并保持不同职责。

## 分步实施建议

### 第 8.1 步：定义两个独立的存储边界

保留 LangGraph 的 checkpointer 接口，由 lifespan 创建并注入；把创建逻辑收进 `infra/checkpoint.py`，配置选择由基础设施层负责。当前先继续使用 `AsyncSqliteSaver`，不改 Runtime 或 API。

另建应用层 `AgentEventStore` 协议，初版只需要：

- `append(event) -> event`：追加一条事件并分配每个 session 或 run 内稳定递增的序号。
- `read_run(run_id, after_seq=None)`：按顺序读取执行事件。
- `query(...)`：先只支持按 `run_id`、`thread_id`、事件类型过滤。

第一轮实现 SQLite EventStore，使用独立的 `agent_events` 表。不要让它调用或解析 LangGraph checkpoint 表。

### 第 8.2 步：持久化少量、稳定的业务事件

先记录 `turn_started`、`tool_started`、`tool_finished`、`turn_finished`、`turn_failed`、`turn_cancelled`。记录 `request_id`、`run_id`、`agent_name`、`thread_id`、时间、序号和状态。

先不把每个模型 token delta 写入数据库：它们数量多、属于传输进度、重复写入会迅速放大数据。是否记录完整用户消息、模型回答、工具输入/输出，要单独做数据脱敏、访问控制和保留期决策；默认先保存必要元信息，工具结果继续限长。

事件要先写入 EventStore 再交给 SSE 消费者，才能满足“已发给客户端的持久事件可查询”。写入失败时必须明确选择：严格模式让本轮失败；可用性优先模式允许 SSE 继续，但暴露 `event_store_degraded`，不能假称事件已持久化。

### 第 8.3 步：为重建上下文另立策略，不自动重放副作用

如果后续要像 Aira 一样从事件日志重建对话，要定义明确的事件 reducer：只从用户消息、最终模型消息、工具调用和工具结果构造模型上下文；只根据“有调用无结果”标记待处理状态，不自动再次执行工具。

工具可能已经产生外部副作用但结果未写入日志。恢复时应记录为 `interrupted/unknown`，让 Agent 或用户决定下一步，不能把 checkpoint 恢复、事件重建和工具重试混成一个动作。

### 第 8.4 步：分别演进后端

- 单机学习：SQLite checkpoint + SQLite EventStore。
- 多实例共享图状态：评估 PostgreSQL checkpointer。
- 高量日志检索/分析：再评估 Elasticsearch EventStore。
- 任一后端降级到内存时，健康检查/运维状态必须说明持久化能力已丢失。

不需要因为 Aira 使用 ES，就让 mercuryAgent 现在安装并连接 ES。先完成接口和 SQLite 语义，再通过独立 adapter 选择 ES；也不需要把 checkpoint 迁到 ES。

## 建议的学习验收

1. 向同一 `thread_id` 连续发两轮：checkpoint 能恢复图状态；事件表能查到两轮事件。
2. SSE 中途断开：已经追加的业务事件仍可查询；队列本身不会被误当成持久日志。
3. stop 或工具异常：事件日志留下明确终态；checkpoint 是否保留由 LangGraph 的实际执行点决定。
4. 重启服务：SQLite 两类数据都可读，但它们分别由 checkpointer API 和 EventStore API 读取。
5. 模拟事件存储不可用：服务按配置的严格/降级策略工作，并明确报告持久性状态。

本方案先完成第 8 阶段的**架构边界和最小迭代设计**。下一次代码迭代应只实现 8.1 与 8.2 的 SQLite 事件存储，不接 ES、不替换 checkpointer，也不做多进程或租户改造。
