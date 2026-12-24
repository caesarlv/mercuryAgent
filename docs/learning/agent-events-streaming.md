# 学习说明：从 Agent 到浏览器的流式事件

本章沿着一次请求从浏览器走到 DeepAgents，再一路返回浏览器，逐层拆解项目里的流式代码。示例项目用 Python async iterator 和 SSE；如果你熟悉 Java，可以把核心结构对应到 Spring WebFlux 的 `Flux<ServerSentEvent<T>>`，或者 Spring MVC 的 `SseEmitter` 加后台任务。

先记住一句话：**模型产生运行时事件，应用层把它们翻译成自己的事件协议，FastAPI 把事件编码成 SSE，浏览器逐条解析并更新页面。**

## 先看完整路径

```mermaid
sequenceDiagram
    participant UI as H5 页面
    participant API as FastAPI 路由
    participant APP as AgentService
    participant RUN as AgentRuntimeService
    participant GRAPH as DeepAgents / LangGraph

    UI->>API: POST /api/v1/agent/chat/stream
    API->>APP: stream_chat(message, thread_id, run_id)
    APP->>APP: 创建 asyncio.Task 和 asyncio.Queue
    APP-->>API: turn_started
    API-->>UI: SSE event + JSON data
    APP->>APP: 结合账号设置、SQLite 和 Mem0 检索有效记忆
    APP-->>API: memory_retrieved(count)
    API-->>UI: SSE 帧
    APP->>RUN: stream_events(...)
    RUN->>GRAPH: astream_events(version="v2")
    GRAPH-->>RUN: 模型片段、工具开始/结束
    RUN-->>APP: assistant_message / tool_started / tool_finished
    APP-->>API: AgentEvent
    API-->>UI: SSE 帧
    UI->>UI: 拼接 delta、显示工具状态
    GRAPH-->>RUN: 执行完成
    APP->>APP: 根据用户原话决定是否登记后台任务
    APP-->>API: memory_queued 或 memory_unchanged
    API-->>UI: SSE 帧
    APP-->>API: turn_finished(answer)
    API-->>UI: 结束事件后关闭响应
```

普通对话和记忆操作都会进入 Agent。模型可调用 `memory_search`、`memory_add`、`memory_update`、`memory_delete`。需要用户核对时，SSE 发送 `approval_required` 和 `turn_waiting_approval` 并结束本次流。客户端提交决定后，从审批响应的 `memory_event` 读取真实结果。直接提交的变更在原流中返回 `memory_saved`、`memory_unchanged` 或 `memory_save_failed`。`memory_queued` 只代表后台任务已排队。详见[记忆事件和复盘规则](memory-consolidation.md)。

可以按数据流依次阅读以下源码。

1. [H5 页面](../../src/mercury_agent/web/index.html)：发请求、读取字节流、解析 SSE、刷新界面。
2. [FastAPI Agent 路由](../../src/mercury_agent/api/v1/routes/agent.py)：校验 Agent，设置 SSE HTTP 响应，编码事件帧。
3. [应用服务](../../src/mercury_agent/application/services.py)：连接 Runtime 事件、统一事件模型、管理后台任务和取消。
4. [事件模型](../../src/mercury_agent/application/events.py)：定义应用对客户端承诺的稳定字段。
5. [Runtime 接口](../../src/mercury_agent/runtime/contracts.py) 和 [Runtime 适配器](../../src/mercury_agent/infra/runtime_factories.py)：把 DeepAgents/LangGraph 的执行事件暴露出来。

## JSON 一次返回与 SSE 持续返回

普通接口 `POST /api/v1/agent/chat` 等 Agent 完成后返回一个 JSON：

```json
{
  "thread_id": "会话 ID",
  "answer": "最终回答"
}
```

它类似 Java Controller 返回一个 DTO：

```java
@PostMapping("/agent/chat")
public AgentChatResponse chat(@RequestBody AgentChatRequest request) {
    return agentService.chat(request);
}
```

流式接口 `POST /api/v1/agent/chat/stream` 则在一个 HTTP 响应里连续发送多条独立事件。它不是“返回一个很大的 JSON”，也不是浏览器定时轮询。每条事件到达时，客户端就能立即更新页面。

Java 里可以用 Spring WebFlux 表达成下面的形状：

```java
@PostMapping(value = "/agent/chat/stream", produces = MediaType.TEXT_EVENT_STREAM_VALUE)
public Flux<ServerSentEvent<AgentEvent>> stream(@RequestBody AgentChatRequest request) {
    AtomicLong sequence = new AtomicLong();
    return agentService.stream(request)
        .map(event -> ServerSentEvent.builder(event)
            .event(event.type())
            .id(event.runId() + ":" + sequence.incrementAndGet())
            .build());
}
```

这里的 `Flux` 表示零到多个异步元素；Python 的 `AsyncIterator[AgentEvent]` 作用相近。Spring MVC 的 `SseEmitter` 也能实现 SSE，常见做法是创建 emitter、交给后台线程逐项 `send()`，完成或异常时再关闭 emitter。

## 第一层：Runtime 把框架事件交出来

LangGraph 负责运行图；这里的图来自 DeepAgents 或 ReAct runtime。它们都实现项目定义的 `AgentRuntime` 接口：

```python
class AgentRuntime(Protocol):
    async def ainvoke(self, input, *, config) -> Mapping[str, Any]:
        """等整个 Agent 执行完，返回最终状态。"""

    def astream_events(self, input, *, config, version="v2") -> AsyncIterator[dict[str, Any]]:
        """逐项交出执行过程中的框架事件。"""
```

Java 对照可以想成接口里同时定义同步结果方法和异步事件方法：

```java
interface AgentRuntime {
    CompletionStage<AgentState> invoke(AgentInput input, RunConfig config);
    Flow.Publisher<RuntimeEvent> streamEvents(AgentInput input, RunConfig config);
}
```

`CompiledGraphRuntime` 是适配器：它不重新实现图执行，只把调用转发给 LangGraph 的 `ainvoke()` 或 `astream_events()`。这样应用服务依赖项目自己的 `AgentRuntime`，不需要知道运行时是 DeepAgents 还是 ReAct。

### `async for` 和 Java `Publisher`

```python
async for event in self._runtime.astream_events(...):
    ...
```

`async for` 每次异步拿到一个事件；事件还没准备好时，当前协程让出执行权，事件循环可以运行别的请求。不要把它理解成一个线程在忙等。

Java Reactive Streams 中常写作：

```java
runtime.streamEvents(input, config)
    .subscribe(event -> handle(event));
```

在本项目里，LangGraph 事件是底层框架协议，所以 `AgentRuntimeService.stream_events()` 负责翻译，不让上层 API 依赖 `on_chat_model_stream` 这类具体名字。

## 第二层：把框架事件翻译成业务事件

框架的事件名面向框架使用者；浏览器需要的是简单、稳定、和框架无关的协议。`AgentRuntimeService.stream_events()` 做映射：

| LangGraph 事件 | mercuryAgent 事件 | 页面用途 |
| --- | --- | --- |
| `on_chat_model_stream` | `assistant_message`，数据中带 `delta` | 把新文本接到回答末尾 |
| `on_tool_start` | `tool_started` | 显示正在调用哪个工具 |
| `on_tool_end` | `tool_finished`，状态为 `completed` | 显示工具已完成 |
| `on_tool_error` | `tool_finished`，状态为 `failed` | 显示工具失败 |

代码的关键部分：

```python
if event_name == "on_chat_model_stream":
    chunk = event_data.get("chunk")
    delta = self._message_text(getattr(chunk, "content", ""))
    if delta:
        yield "assistant_message", {"delta": delta}
```

`delta` 是本次新产生的文本片段，不是完整回答。假设模型依次产生 `"你好"`、`"，世界"`，页面需要按顺序拼成 `"你好，世界"`。

Python 生成器中的 `yield` 表示“把这一项交给调用者，然后暂停在这里”；调用者继续读取后，函数从 `yield` 后面继续执行。它和 Java `Iterator` 的 `return` 不完全一样，因为生成器可以暂停并多次产出值。异步版本会配合 `async for` 等待下一项。

## 第三层：应用服务管理一轮执行

`AgentService` 负责应用用例：选 Agent、生成或复用会话 ID、启动执行、给事件补上 ID，并处理停止。

### 为什么有 `asyncio.Queue` 和后台 Task

服务把 Agent 生产事件与 API 消费事件分开：

```text
后台 producer task：调用 Runtime → 产出事件 → 放入 Queue
API consumer：从 Queue 取事件 → 编码为 SSE → 写给浏览器
```

代码轮廓如下：

```python
queue = asyncio.Queue()
producer = asyncio.create_task(self._produce_events(queue=queue, ...))

while True:
    item = await queue.get()
    if item is _STREAM_END:
        break
    yield item
```

Java 可以把它类比为生产线程向 `BlockingQueue<Event>` 放事件，SSE 写出逻辑从队列读取；如果使用 WebFlux，则通常直接组合 `Flux`，也可以用 `Sinks.Many<Event>` 在生产者和订阅者之间桥接。

拆成 producer 和 consumer 有两个学习目的：

- `/stop` 可以通过 `run_id` 找到 producer 对应的 `asyncio.Task` 并取消它。
- HTTP 客户端断开时，路由会关闭事件迭代器；应用服务在 `finally` 中取消 producer，避免模型还在后台继续生成。

`asyncio.Queue` 是当前进程内的内存队列，不是 Redis、消息代理或数据库。它不支持进程间共享；项目当前只承诺单进程取消。

### `publish()` 做什么

`_produce_events()` 内部的 `publish()` 给每个事件加上统一外壳：

```python
AgentEvent(
    type=event_type,
    request_id=request_id,
    run_id=run_id,
    agent_name=agent_name,
    thread_id=thread_id,
    data=data,
)
```

几个 ID 分工不同：

| ID | Java 类比 / 用途 | 生命周期 |
| --- | --- | --- |
| `request_id` | 类似请求追踪 ID / MDC 字段 | 一次 HTTP 请求 |
| `run_id` | 类似一个后台任务 ID，可用于 cancel | 一次 Agent 执行 |
| `thread_id` | 类似会话键，喂给 checkpoint 还原图状态 | 多轮对话 |

一个 thread 可以包含多次 run；一次 run 又属于一次 request。日志用这些字段串联执行过程；checkpoint 只保存图的可恢复状态。**事件流不是 checkpoint，日志也不是 checkpoint。**

### 为什么要保留 `answer_parts`

模型文本到来时，应用服务一边把每个 `delta` 发布给页面，一边把相同片段收集到 `answer_parts`：

```python
if event_type == "assistant_message":
    answer_parts.append(str(data.get("delta", "")))
publish(event_type, data)
```

生成正常结束时，服务把片段合成完整答案，并放在 `turn_finished.data.answer` 中。浏览器主要用 delta 做即时显示；最终答案用于明确终止、校正拼接结果，也方便其他客户端一次性取得完整回答。

## 第四层：FastAPI 把事件编码成 SSE

路由返回 `StreamingResponse`，媒体类型是 `text/event-stream`。`StreamingResponse` 会不断从异步生成器取字符串，并逐段写进 HTTP 响应体。

SSE 的一帧是纯文本，字段行后用空行结束：

```text
id: 7b2...:2
event: assistant_message
data: {"type":"assistant_message","request_id":"...","run_id":"7b2...","agent_name":"learning-agent","thread_id":"...","data":{"delta":"你好"}}

```

`event` 是事件名，`data` 是 JSON，`id` 是同一次 run 中的递增序号。SSE 帧以两个换行符（也就是一个空行）结束；浏览器只有读到完整帧后才解析它。服务器每 15 秒若没有业务事件会发送 `: keep-alive` 注释，避免中间代理误判连接空闲；注释不会触发业务事件。

代码把这些规则放在 `_format_sse()`：

```python
return (
    f"id: {event.run_id}:{sequence}\n"
    f"event: {event.type}\n"
    f"data: {json.dumps(event.model_dump(), ensure_ascii=False, default=str)}\n\n"
)
```

Java `SseEmitter.send(SseEmitter.event().id(...).name(...).data(...))` 或 WebFlux `ServerSentEvent.builder(data).id(...).event(...).build()` 做的是同一层工作：把应用事件转换成 SSE 传输格式。

路由在返回流之前先检查 Agent 是否存在。这样不存在的 Agent 仍然可以返回普通 404 JSON；若等流已经开始后才发现配置错误，就很难再改变 HTTP 状态码。

## 第五层：浏览器读取字节流并解析帧

一次 `reader.read()` 得到的是字节块，不保证刚好等于一个 token 或一个 SSE 帧。一个帧可能拆成几块；一块也可能包含多个帧。前端因此要分三步处理：

```javascript
const reader = response.body.getReader();
const decoder = new TextDecoder();
let buffer = "";

while (true) {
  const { value, done } = await reader.read();
  if (done) break;
  buffer += decoder.decode(value, { stream: true });

  let boundary;
  while ((boundary = buffer.indexOf("\n\n")) >= 0) {
    const frame = buffer.slice(0, boundary);
    buffer = buffer.slice(boundary + 2);
    handle(parseSseFrame(frame));
  }
}
```

对应的 Java 概念是：网络读取给的是任意大小的 `ByteBuffer`，不能假设一次 `onNext()` 就是一个完整 SSE 消息；WebFlux 的 SSE 解码器可以替开发者做 framing。这个项目用浏览器原生 `fetch()`，所以自己维护 `buffer`。

`TextDecoder.decode(..., { stream: true })` 允许一个 UTF-8 汉字的字节跨读取块到达时先暂存，不会把它解码成乱码。`\n\n` 是帧边界；`parseSseFrame()` 再拆 `event:` 和 `data:` 字段，并 JSON 解析 data。

解析后页面按事件类型更新：

```javascript
if (event.type === "assistant_message") {
  assistant.bubble.textContent += result.data?.delta || "";
}
if (event.type === "tool_started") {
  addEventLine(assistant.content, `正在调用工具：${result.data?.tool_name || "工具"}`);
}
if (event.type === "turn_finished") {
  assistant.bubble.textContent = result.data?.answer || assistant.bubble.textContent;
  terminal = true;
}
```

页面使用 `textContent` 显示模型文本，按纯文本处理，不把模型输出当成 HTML 执行。

## 事件顺序和终止状态

一次成功执行的主要顺序如下。工具事件可能出现零次、一次或多次，模型也可能先思考/调用工具，之后才输出答案。

```text
turn_started
assistant_message(delta=...)
tool_started(...)              # 可选
tool_finished(...)             # 可选
assistant_message(delta=...)
turn_finished(answer=完整回答)
```

最后必须有明确终止事件：

| 结果 | 最终事件 | 含义 |
| --- | --- | --- |
| 正常完成 | `turn_finished` | 已有完整答案 |
| 等待人工审批 | `turn_waiting_approval` | 当前 SSE 结束；图状态保存在 checkpoint，用户决定后由审批接口恢复 |
| 模型或运行时失败 | `turn_failed` | 有稳定错误码和面向客户端的错误说明 |
| 用户停止 | `turn_cancelled` | 运行任务收到了取消信号 |

这里没有定义一个可无限等待的“成功流”。终止事件让 UI、命令行客户端都能判断本轮已结束，并正确恢复输入框。

如果工具被 HITL 中间件拦截，执行不会进入 `tool_started`；运行时先发出 `approval_required`，应用层随后以 `turn_waiting_approval` 结束当前 SSE。用户批准后通过独立 HTTP 请求从 checkpoint 继续图执行。详细链路见[HITL 人工审批说明](hitl.md)。

## 停止和断开连接

页面从响应头读取 `X-Agent-Run-ID`，之后向 `POST /api/v1/agent/stop` 发送 `{ "run_id": "..." }`。应用服务查 `_active_runs`：

```python
task = self._active_runs.get(run_id)
if task is None or task.done():
    return False
task.cancel()
return True
```

Java 对照：MVC 下可以在 `ConcurrentHashMap<String, Future<?>>` 中保存任务并调用 `cancel(true)`；WebFlux 下可以保存 `Disposable` 并调用 `dispose()`。取消是协作式的：任务、网络客户端或外部工具需要能够响应取消，已经发到上游的操作不一定能立刻撤回。

停止成功时，producer 捕获 `asyncio.CancelledError`，发布 `turn_cancelled`，然后发布内部结束标记 `_STREAM_END`。内部结束标记只用于让队列消费者停止读取，它不会发送给浏览器。

客户端关闭页面或网络断开时，FastAPI 的流生成器进入 `finally`，关闭应用层事件迭代器；应用层再取消 producer 并从 `_active_runs` 删除 run。浏览器已经断开，当然收不到 `turn_cancelled`；服务端的目标是停止并清理工作。

## 这几个 `finally` 各自清理什么

流式代码里出现多个 `finally`，因为每层拥有不同资源：

| 位置 | 清理内容 | 类比 |
| --- | --- | --- |
| `api/v1/routes/agent.py` 的 `sse_stream()` | 取消正在等待的 `anext()`，关闭 `events` 迭代器 | 关闭 HTTP 流订阅 |
| `AgentService.stream_chat()` | producer 未结束时取消它，等待取消完成，从活动表移除 run | `Future.cancel()` 后清理任务注册表 |
| `_produce_events()` | 无论成功、失败还是取消，都向队列放 `_STREAM_END` | 向消费者发结束信号 |

取消时这些清理会一层一层触发。不要因为看到 `finally` 就以为同一段逻辑重复了；每一层清理自己创建或持有的资源。

## 为什么不是直接把 LangGraph 事件发给浏览器

直接转发框架事件看似少写几行，但会让前端依赖 LangGraph 的内部事件名、字段结构和升级节奏。现在应用层提供 `AgentEvent` 作为自己的 API 协议：

- 将来 DeepAgents 改事件字段，可只改 Runtime 适配层。
- 将来增加新的 Runtime，只要映射到 `AgentEvent`，前端不用改。
- 普通 JSON、SSE 和日志可以共享 request/run/thread 标识，但仍各自负责不同事情。

这相当于 Java 应用不把 ORM、消息中间件的内部对象直接作为 REST 响应 DTO，而是先转换成自己的领域/接口模型。

## 如何自己观察

启动服务后，在一个终端运行：

```bash
curl -i -N -X POST http://127.0.0.1:8000/api/v1/agent/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"agent_name":"learning-agent","message":"解释一下 Python 生成器。"}'
```

`-N` 关闭 curl 缓冲，否则 curl 可能收到了数据却等到结束才显示。观察 `event:` 和 `data:` 行：你会看到 SSE 事件如何对应界面变化。留意响应头的 `X-Agent-Run-ID`，可以在另一终端用它调用 stop。

建议按这个顺序读源码：

1. 从 H5 的 `streamAgent()` 开始，理解浏览器为什么需要 buffer 和帧解析。
2. 看 FastAPI `chat_stream()` 和 `_format_sse()`，理解 HTTP 如何发出 SSE。
3. 看 `AgentService.stream_chat()` 与 `_produce_events()`，理解队列、任务、事件 ID 和取消。
4. 看 `AgentRuntimeService.stream_events()`，理解框架事件如何变成稳定的应用事件。
5. 最后回到 `AgentRuntime` 协议，理解 `ainvoke()` 与 `astream_events()` 两种调用方式。

## 和非流式接口、checkpoint 的边界

`POST /api/v1/agent/chat` 仍是等待完整结果的 JSON API。它与 SSE 使用相同的 Agent、工具、Runtime 和 SQLite checkpoint，但不经过事件队列，也不让客户端看到中间过程。

checkpoint 让后续轮次恢复 Agent 图状态；SSE 让当前轮次的进度尽早到达客户端；结构化日志让开发者按 ID 检索发生过的事情。三个问题分别是“怎样恢复”“现在进展到哪”“之前发生了什么”，不能互相替代。

## 当前项目刻意保留的限制

- `asyncio.Task`、`asyncio.Queue` 和 `_active_runs` 都只在单个 Python 进程里有效。多 worker 部署需要 Redis 等共享协调方案。
- 取消信号不能保证外部 MCP 服务已经执行的操作被撤销；效果取决于客户端和 MCP 工具是否响应取消。
- 事件只作为实时流发送，并写少量结构化日志；当前没有事件数据库、重放接口或跨实例订阅。
- 本项目以学习为主，队列没有做容量限制和慢客户端的生产级背压管理。

这些边界让当前例子能聚焦异步生成、事件映射、SSE 编码和取消链路。它们也是将来从单机练习走向企业部署时，需要单独设计的内容。
