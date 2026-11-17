# Aira 里的 Elasticsearch 到底做什么

这份说明根据本机 `aira-agent-platform` 与它的 `aira-agent-framework` 源码梳理。重点不是泛讲 Elasticsearch，而是沿着 Aira 的真实写入和读取路径说明：**谁把什么写进 ES，之后哪些功能再把这些事件读出来，以及它和 checkpoint、长期记忆分别是什么关系。**

## 先记住结论

Aira 的 Elasticsearch（ES）主要承担 **Agent 运行事件日志** 的职责。每次会话执行时，框架把有意义的运行事件按顺序追加到事件流，例如用户消息、Agent 消息、工具调用和结果、会话状态、中断，以及部分模型调用输入输出。之后框架可根据这些记录重建对话上下文、判断一次运行中断在什么位置；平台管理接口和自进化流程也会查询这些记录。

它不是模型，不负责执行 Agent；也不是 Mem0 或向量数据库，不负责把事实抽取成语义记忆。它保存的是**发生过的事件和事件顺序**。

```mermaid
flowchart LR
    RT[DeepAgents / ReAct Runtime] -->|产生 canonical Event| S[AgentSession]
    S -->|写入前分配运行元数据| ES[Elasticsearch EventStore]
    S -->|同一事件流| SSE[HTTP / SSE 客户端]
    ES -->|read_context| CB[ContextBuilder 重建多轮上下文]
    ES -->|read_stream + reduce| RR[ResumeReducer 判断中断状态]
    ES -->|query / 聚合| ADMIN[管理查询与事件审计]
    ES -->|事件轨迹| EVO[评估、自进化与回归分析]
```

## ES 里的一条记录长什么样

框架先把不同运行行为统一成 `Event`。每条事件都有一组公共字段，再用 `payload` 保存事件专属内容：

```json
{
  "id": "evt-...",
  "type": "user.message",
  "session_id": "sess-...",
  "user_id": "user-...",
  "agent_name": "research-agent",
  "agent_version": 3,
  "seq": 0,
  "turn": 0,
  "ts": "...",
  "actor": "user",
  "execution_id": "execution-...",
  "correlation_id": null,
  "payload": {"text": "帮我总结这份材料"}
}
```

`type` 是事件类别，采用 `领域.动作` 的形式，例如 `user.message`、`agent.message`、`agent.tool_use`、`agent.tool_result`、`session.status_running`、`session.status_idle`。`seq` 是一个 session 内递增的序号；`turn` 是用户轮次编号。`execution_id`、`agent_run_id`、`model_call_id` 和 `correlation_id` 用于把一次执行中的根 Agent、子 Agent、模型调用和工具因果链关联起来。

常见持久化内容包括：

| 事件类型/字段 | 用途 |
|---|---|
| `user.message`、`agent.message` | 记录用户输入和 Agent 回复，供会话回放和上下文重建 |
| `agent.tool_use`、`agent.tool_result`、MCP / custom-tool 对应事件 | 记录工具调用参数、调用结果及调用关联 ID |
| `session.status_*`、`session.error`、`user.interrupt` | 还原会话是否运行中、正常结束、中断或报错 |
| `agent.request_header`、`agent.model_output` | 部分 Runtime 记录模型调用的结构化输入和输出，便于诊断或评估；它们不进入普通对话上下文 |
| `agent.thread_context_compacted` | 保存上下文压缩投影及其覆盖到的事件序号，帮助后续高效重建上下文 |
| `evolution.*` | 记录 Skill / Memory 的演化提交、整理和回滚等审计动作 |

不是每个实时 SSE 片段都会落库。`event_start` 和 `event_delta` 是 token/展示用的临时流事件，EventStore 会拒绝写入；它们可以实时发给客户端，但不作为已完成事实放进持久化日志。持久化事件由框架的 `EventType` 目录和 `is_persistable()` 规则定义。

## 一轮请求怎样写到 ES

### 1. 启动时选择 EventStore

平台的 `AgentPlatform._build_event_store()` 从配置管理器读取 ES 的 URL、用户名和密码。当前平台代码要求这三项都存在，之后创建客户端、探活并调用 `ensure_index()`。缺少配置或 ES 不可达时，会记录日志并降级到 `MemoryEventStore`。

默认索引叫 `aira_agent_event_log`。这意味着“服务能启动”不代表“一定在写 ES”：如果启动日志显示使用 in-memory store，事件只在当前进程内存里，进程重启就消失。平台的管理事件查询接口直接要求 ES client；降级为内存时，这些 ES 查询接口不会自动从 `MemoryEventStore` 读取，通常会返回服务不可用。

配置样例位于 Aira 的 `.env.example`，变量为 `ES__URL`、`ES__USERNAME`、`ES__PASSWORD`。平台初始化还会把这些嵌套配置桥接到框架部分旧式 `ES_URL` 环境变量读取路径。

### 2. AgentSession 在发给客户端前先持久化

Runtime 产出 canonical `Event` 后，`AgentSession._drive()` 会走 `_persist()`。`_persist()` 先让 `EventEmitter` 补齐本轮的 `session_id`、`user_id`、Agent 版本、执行 ID、用户轮次等上下文，再调用 `EventStore.append()`。写成功后，同一个事件才继续投影并交给上层流式消费者。

ES 客户端调用是同步网络 I/O，因此框架用 `asyncio.to_thread()` 把 append 放到线程池执行，避免 ES 响应慢时卡住整个 asyncio 事件循环。

这就是文档所说的 **write-through（写穿）**：持久化是会话事件处理链路的一部分，session 返回给调用方的事件与落库的 canonical 事件相对应。SSE 是传输视图，EventStore 是可恢复、可查询的事件记录。

### 3. EventStore 为每个 session 分配顺序

`ElasticsearchEventStore` 使用 `{session_id}:{seq}` 作为 ES 文档 ID。append 时先读该 session 的最大 `seq`，再尝试分配下一号，并用 `op_type="create"` 写文档。

`create` 的意义是同一 ID 已经存在时不覆盖旧事件，而是返回冲突。并发写入时实现会重新读取最后序号、换下一个序号重试。因此不同进程同时写同一 session 时，不会因为“读到相同 max seq”就静默覆盖事件。实现最多重试 50 次；过高的同 session 并发仍可能失败，需要由调用层和部署策略控制。

## 后续读 ES 的主要用途

### A. 重建下一轮对话上下文

每次开始新的一轮，`AgentSession._build_context()` 会调用 `event_store.read_context(session_id)`，再交给 `ContextBuilder` 投影成模型需要的 user / assistant / tool 消息。

`ContextBuilder` 只挑选 `CONTEXT_TYPES` 中的事件。模型请求头、模型原始输出、状态事件、显示型内容块等不会因为存进 ES 就自动进入下一轮 prompt。工具结果里的应用侧 `artifact` 也会在投影给模型前剔除，避免把私有或大型结构数据直接塞回模型上下文。

如果日志里存在有效的 `agent.thread_context_compacted` 检查点事件，ES 的 `read_context()` 会取最近一份有效快照，再读取其 `covered_through_seq` 之后的上下文事件；否则从完整上下文事件流开始读取。这是**对话上下文的压缩投影**，不是 LangGraph 的通用状态快照。

### B. 中断后判断从哪里继续

`AgentSession.resume()` 读取 `read_stream(session_id)` 的有序事件，交给 `ResumeReducer`。Reducer 根据状态事件、已匹配的工具调用和结果，得到：最后轮次、会话是否中断、是否已经终止，以及有没有“已发出但还没有结果”的工具调用。

随后框架把这个 `ResumeState` 交给 Runtime 的 `resume()`。它让运行时根据未完成的工作继续，而不是从头重放已经成功完成的工具副作用。例如，日志里已有一组匹配的 tool-use / tool-result 时，不应该为了恢复而再次执行同一个外部工具。

要把边界说准确：EventStore 能重建**事件层的会话历史和最小恢复信息**，并不等于保存了任意运行时内部的完整 Python / LangGraph 状态。需要 HITL 暂停后恢复的 LangGraph 图状态由单独的 checkpointer 保存；当前 Aira 的 DeepAgents HITL 路径使用 MySQL checkpointer。两者解决的问题不同，实际运行时可能同时用到。

### C. 管理员搜索会话事件

平台的 `admin/api/events.py` 暴露了直接基于 ES 的查询接口：

| 接口 | 作用 |
|---|---|
| `POST /v1/admin-server/events/session` | 批量按 session ID 取事件，按 session 和 turn 分组 |
| `POST /v1/admin-server/events/session/single` | 查看一个 session 的完整事件流 |
| `POST /v1/admin-server/events/search` | 按时间、Agent 名称/版本、轮数、序号、工具数等过滤 session，再读取事件 |
| `POST /v1/admin-server/events/search/user-message` | 先按条件筛 session，再返回各 session 第一条用户消息 |
| `POST /v1/admin-server/events/count` | 按时间和 Agent 维度统计 session 数量 |

这些接口把 ES 当作可筛选、可聚合的运行事件目录，不只是某个 session 的历史存档。`api/evolution.py` 的 `/evolution/audit` 也从 EventStore 查 `evolution.*` 事件，构成 Agent 自进化行为的审计列表。

### D. 自进化、评估和回归流程读取执行轨迹

框架中的 `Observer`、EpisodeReplayer、评估/挖掘与 no-regression 流程会读取事件流，观察工具和模型实际发生了什么，再计算经验、Skill 变更或评估结果。ES 的 `eval_call` 字段用来区分实验/评估请求和生产流量，分析时可以排除评估轨迹。

这类流程读取的是可重放的运行事实，而不是凭最终回答反推 Agent 怎么得出答案。比如用户问了什么、Agent 调用了哪个工具、工具返回什么、运行是否中断，均可以从事件链追踪。

## ES 索引设计里几个重要细节

- **顶层字段负责过滤和排序**：`session_id`、`user_id`、`seq`、`type`、时间、Agent、turn、执行 ID、模型调用 ID 等使用明确 mapping，方便精确查询。
- **`payload` 保留但不做动态索引**：mapping 将 `payload` 设为 `enabled: false`。原始 payload 仍保存在 Elasticsearch 文档的 `_source` 中，可用于回放和详情查询；但其内部字段不会由 ES 自动建索引。这样避免不同事件 payload 的自由结构互相冲突、mapping 膨胀或字段数过多。
- **同一份 payload 仍可能包含敏感信息**：例如用户输入、工具参数、工具输出，部分模型请求/响应记录。`enabled: false` 只表示不索引 payload 内层字段，不是加密、脱敏或访问控制。管理查询默认可能返回 payload；接口提供 `include_payload` 控制的查询路径。
- **按 session 全序读取**：`read_stream()` 以 `(session_id, seq)` 顺序分页读取，`after_seq` 可读取增量尾部。恢复和上下文投影都依赖稳定顺序。
- **索引字段不等于租户隔离**：当前 mapping 明确有 `user_id` 等字段，但没有通用 `tenant_id` 字段。查询层需要明确加用户/租户授权约束；不要把“ES 有 user_id”误解成 ES 已经自动实现了完整租户访问控制。

## 它和 checkpoint、长期记忆的区别

| 存储 | 保存什么 | 用来回答什么 | Aira 中的典型用途 |
|---|---|---|---|
| Elasticsearch EventStore | 一条条发生过的运行事件及顺序 | “刚才发生了什么？这个 session 怎么重建/排查？” | 事件审计、对话上下文投影、最小中断恢复、跨 session 统计 |
| LangGraph checkpointer（如 MySQL） | 图在暂停/中断时的完整运行状态和 checkpoint | “图执行到哪个节点、状态如何接着跑？” | DeepAgents HITL 暂停与恢复 |
| 长期记忆系统 | 从历史交互整理出的偏好、事实、经验等 | “以后应该记得这个人/Agent 的什么？” | 按语义检索后注入上下文；单独的 MemoryManager / vector store 路径 |

简短说：**ES 记录“发生过什么”；checkpoint 保存“程序当前状态”；长期记忆保存“以后值得记住什么”。** 它们可以在一次对话中互相配合，但不是彼此的替代品。

## 用 Java 的概念类比

可以把 Aira 的 `EventStore` 看成一个按 `session_id` 分区的 append-only event log：

- `Event` 类似统一的事件 envelope / DTO。
- `EventStore.append()` 类似向事件表追加一条记录，同时由存储层分配分区内序号。
- `read_stream()` 类似按 session 和序号读取完整事件流。
- `ResumeReducer` / `ContextBuilder` 类似把事件流折叠成当前业务投影（projection）的 reducer。
- Elasticsearch 是这个接口的持久化 adapter；`MemoryEventStore` 是本地/测试用的内存 adapter。
- FastAPI SSE 是对外的传输协议，不是事件数据库本身。

它更接近“可查询的事件日志 + reducer”，不等于所有业务都必须使用的 CQRS 平台，更不等于 LangGraph checkpointer。Aira 复用同一条事件流来支撑恢复、上下文、排障和演化分析。

## 阅读源码的顺序

建议按一次事件“生成 → 持久化 → 读取”追：

1. `aira-agent-framework/aira_agent_fw/events/event.py`、`events/types.py`：事件 envelope、事件种类、哪些类型允许落库。
2. `aira-agent-framework/aira_agent_fw/session/session.py`：`AgentSession._drive()`、`_persist()`、`_build_context()`、`resume()`。
3. `aira-agent-framework/aira_agent_fw/events/store.py`：内存和 ES 后端共同遵守的接口。
4. `aira-agent-framework/aira_agent_fw/events/es_store.py`：索引 mapping、seq 分配、append、read/query、压缩快照读取。
5. `aira-agent-framework/aira_agent_fw/events/replay.py`：`ResumeReducer` 和 `ContextBuilder` 的事件投影逻辑。
6. `agent_runtime.py`：`AgentPlatform._build_event_store()` 决定 ES 启用、建索引或降级。
7. `admin/api/events.py`、`admin/service/event_query_service.py`、`api/evolution.py`：查看平台侧怎样检索和展示事件。

