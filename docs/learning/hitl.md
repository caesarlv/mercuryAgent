# 给 Mercury Agent 加入人工审批（HITL）

本项目的 HITL（Human-in-the-Loop，人类参与执行）先实现一个直观场景：Agent 要修改本地练习目录时，先把工具名和参数展示给用户；用户批准后才真正执行，拒绝则把拒绝结果交回 Agent，让它继续回复。

普通多轮会话的消息和 Agent 图状态本来就保存在 LangGraph checkpoint 里。HITL 不再另建一份聊天历史；它利用同一个 checkpoint 保存“图执行暂停在审批点”的状态，审批时再继续运行。

## 先看一次完整时序

```mermaid
sequenceDiagram
    participant U as 用户 / H5
    participant API as FastAPI
    participant S as AgentService
    participant G as DeepAgents / LangGraph
    participant CP as SQLite Checkpointer
    participant T as 文件 MCP 工具

    U->>API: 发送“把 notes.txt 写入……”
    API->>S: stream_chat(message, thread_id)
    S->>G: astream_events(消息, thread_id)
    G->>CP: 持久化模型消息和待执行工具调用
    G->>G: HumanInTheLoopMiddleware 检查工具策略
    G-->>S: interrupt：工具调用等待人工决定
    S->>CP: aget_state(thread_id)，读取 interrupt 请求
    S-->>U: SSE approval_required + turn_waiting_approval
    Note over U,CP: 本次执行结束，但图状态保存在 checkpoint 中
    U->>API: POST /api/v1/agent/approval（approve / reject）
    API->>S: 校验 interrupt_id，并调用 resume_approval
    S->>G: ainvoke(Command(resume=...), 同一个 thread_id)
    G->>CP: 读取暂停时保存的图状态
    alt 用户批准
        G->>T: 执行原来的文件工具调用
        T-->>G: 返回工具结果
    else 用户拒绝
        G->>G: 不执行文件工具，把拒绝信息作为工具结果
    end
    G-->>API: 继续运行并生成最终回答
    API-->>U: 返回完成结果，或下一项审批
```

关键点：**暂停不是把 Python 任务一直挂在那里等用户。**LangGraph 把可恢复的执行状态写入 checkpointer，本次 HTTP 流结束；用户稍后审批时，服务用同一 checkpoint thread ID 发送 `Command(resume=...)`，图从中断点继续。

## 哪些工具要审批，由 AgentDefinition 声明

看 `agent_definitions/learning-agent.toml`：

```toml
tool_names = [
    "local_filesystem_write_file",
    "local_filesystem_create_directory",
    # 其他工具……
]
approval_required_tools = [
    "local_filesystem_write_file",
    "local_filesystem_create_directory",
]
```

`tool_names` 是 Agent 可以使用的工具清单；`approval_required_tools` 是其中需要人工确认的子集。启动时会检查审批工具必须同时在 `tool_names` 中，缺工具或重复名称会明确失败。只读工具（例如列目录、读文件、天气查询）不会因为这个设置而被拦下来。

这里审批的是**将要执行的工具调用及其参数**，例如文件路径和写入内容。审批发生在工具执行前；批准后模型原先请求的工具才会运行。拒绝不会执行该工具，拒绝理由会反馈给 Agent。

## 代码分别负责什么

### 1. RuntimeFactory 装配审批中间件

`infra/runtime_factories.py` 中 `_approval_middleware()` 把配置转换成 LangChain 的 `HumanInTheLoopMiddleware`：

```python
HumanInTheLoopMiddleware(
    interrupt_on={
        name: {"allowed_decisions": ["approve", "reject"]}
        for name in tool_names
    },
    interrupt_mode="per_call",
)
```

`per_call` 表示每个被拦截的工具调用独立产生审批请求。DeepAgents 和本项目的 ReAct Runtime 都能使用同一中间件；但当前练习只在 `learning-agent` 上开启文件写入审批。

### 2. Runtime 结束当前流后读取中断

`AgentRuntimeService.stream_events()` 先照常转发模型文本和工具事件。LangGraph 因 `interrupt()` 暂停后，事件流结束；服务调用 Runtime 的 `aget_state(config)`，从 checkpoint 快照的 `snapshot.interrupts` 读取仍待处理的审批请求，再映射成应用事件：

- `approval_required`：携带 `interrupt_id`、工具名和工具参数，H5 用它渲染审批卡片。
- `turn_waiting_approval`：表示本次 SSE 已结束，当前对话等待人工决定。

这两个事件描述执行状态；它们本身不是 checkpoint。真正的图状态仍由 SQLite checkpointer 保存。

### 3. 审批接口用 Command 恢复图

用户点击批准或拒绝后，H5 调用 `POST /api/v1/agent/approval`：

```json
{
  "thread_id": "原对话 ID",
  "agent_name": "learning-agent",
  "interrupt_id": "checkpoint 中该审批的 ID",
  "decision": "approve"
}
```

应用服务先用 Agent 名称和对话 ID 计算内部 checkpoint ID，并确认该 ID 仍是这个线程当前存在的审批。然后把决定传给 LangGraph：

```python
await runtime.ainvoke(
    Command(resume={interrupt_id: {"type": "approve"}}),
    config={"configurable": {"thread_id": checkpoint_thread_id}},
)
```

批准后继续执行工具；拒绝时传入 `{"type": "reject", "message": "……"}`。如果继续运行时又遇到需审批工具，接口返回 `waiting_approval` 和下一项审批；否则返回最终回答。

## 普通 JSON 和 H5 两种入口

- `POST /api/v1/agent/chat` 也可能返回 `status: "waiting_approval"`，并提供 `thread_id` 与 `approval`。客户端随后调用审批接口。
- H5 的流式模式会先展示模型进度，出现审批中断时显示“批准并继续 / 拒绝”卡片；审批期间会锁住输入框，避免在同一线程里并行发起下一轮。
- H5 将当前 `thread_id` 和 Agent 名称保存在当前浏览器标签页的 `sessionStorage`；刷新页面时调用 `GET /api/v1/agent/pending-approval`，从 checkpoint 重新找回待审批卡片。
- H5 的普通 Agent 模式使用相同审批卡片，但初始执行以 JSON 等待完整状态。
- `/api/v1/agent/approval` 返回 `completed` 或 `waiting_approval`。再次待审批时，页面更新卡片；完成时展示 Agent 最终回答。

可以用 Swagger 在 `/docs` 手动试：先调用 `/api/v1/agent/chat`，要求 Agent 创建或写入 `mcp_workspace/` 中的文件。得到 `waiting_approval` 后，把响应中的审批 ID 和 thread ID 提交给 `/api/v1/agent/approval`。

## 和 Java 的概念对照

| Python / LangGraph | Java 里可以类比成 | 职责 |
|---|---|---|
| `HumanInTheLoopMiddleware` | 方法拦截器 / 审批策略拦截器 | 在受控工具真正执行前暂停 |
| `interrupt()` 产生的审批请求 | 持久化工作流中的人工任务 | 告诉应用“现在需要人做决定” |
| SQLite checkpointer | 工作流引擎的流程实例状态表 | 保存节点状态、消息和待恢复位置 |
| `Command(resume=...)` | 完成人工任务后触发流程引擎继续 | 把批准/拒绝结果送回原流程实例 |
| `approval_required` SSE | 发给前端的 WebSocket/SSE 通知 DTO | 告诉页面展示审批卡片 |

`thread_id` 像流程实例 ID；`interrupt_id` 像这个流程实例里某一个待处理人工任务的 ID。仅有流程实例 ID 只能找到流程，仍要有审批决定才能继续。

## 当前实现范围

- 仅本地学习环境；接口没有用户认证和审批人授权，不能直接暴露到公网或作为生产审批系统。
- 只有 `approval_required_tools` 列出的工具会暂停；新增工具需先决定它是否需要审批，并将精确工具名放进 Agent 定义。
- 当前支持批准和拒绝，不做参数编辑、审批记录数据库、超时、多人会签或通知系统。
- 服务使用本地 SQLite checkpointer；它能持久化图的暂停状态。审批接口按 thread ID 恢复，所以调用方必须保留 API 返回的 `thread_id`。
- 工具的外部副作用仍需要考虑幂等性。例如批准后工具已经成功，但进程在保存后续状态前崩溃，不能仅凭审批卡片推断外部操作一定没发生。

## 建议的源码阅读顺序

1. `agent_definitions/learning-agent.toml`：审批工具清单。
2. `src/mercury_agent/infra/runtime.py`：启动时检查审批工具配置。
3. `src/mercury_agent/infra/runtime_factories.py`：把定义装配成 `HumanInTheLoopMiddleware`。
4. `src/mercury_agent/application/services.py`：读取 checkpoint interrupt、处理 SSE、批准后发送 `Command(resume=...)`。
5. `src/mercury_agent/api/v1/routes/agent.py` 与 `schemas.py`：HTTP 请求/响应边界。
6. `src/mercury_agent/web/index.html`：审批卡片和批准/拒绝交互。
