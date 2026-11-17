# 学习说明：RuntimeFactory 如何选择 Agent 引擎

本章对应迭代计划第 3 阶段。目标是让应用服务只依赖 `AgentRuntime`，再由 Agent 定义中的 `runtime_type` 选择具体执行引擎。HTTP 路由不需要知道请求最后交给 DeepAgents 还是 ReAct。

## 一句话理解

`AgentDefinition` 说明“这个 Agent 是什么”；`RuntimeFactory` 决定“用哪个引擎把它造出来”；`AgentRuntime` 则是造好后供应用服务调用的统一接口。

```mermaid
flowchart LR
    T[Agent TOML] --> D[AgentDefinition]
    D --> R{runtime_type 注册表}
    R -->|deepagents| F1[DeepAgentsRuntimeFactory]
    R -->|react| F2[ReActRuntimeFactory]
    F1 --> G1[DeepAgents graph]
    F2 --> G2[LangChain ReAct graph]
    G1 --> A[CompiledGraphRuntime 适配器]
    G2 --> A
    A --> I[AgentRuntime.ainvoke]
    S[AgentRuntimeService] --> I
    H[同一个 /agent/chat 路由] --> AS[AgentService]
    AS --> S
```

## 从配置到一轮请求

以 `learning-agent` 为例，TOML 里的 `runtime_type = "deepagents"` 由 `AgentDefinition` 校验。应用启动时 `infra/runtime.py` 根据 `tool_names` 找到工具，根据 `skill_names` 通过 `SkillRegistry` 解析来源、创建模型，再把定义和运行所需对象交给 `RuntimeFactoryRegistry`。注册表用类型名称查找工厂，工厂返回一个 `AgentRuntime`。此对象在进程启动时创建一次，随后由 `AgentRuntimeService` 复用。

收到 `/api/v1/agent/chat` 请求时，`AgentService` 仍然只按 `agent_name` 找到对应的应用服务，并生成带 Agent 前缀的 checkpoint 线程 ID。`AgentRuntimeService` 把用户消息和 `configurable.thread_id` 交给 `AgentRuntime.ainvoke()`。它不需要检查 runtime 类型，也不需要知道具体图的构造方法。

## 两种 Runtime 的区别

### `deepagents`

`DeepAgentsRuntimeFactory` 调用 `create_deep_agent()`，并配置：

- Agent 的系统提示词和工具。
- `SkillRegistry` 为该 Agent 解析出的 Skills、`skills/` 只读映射以及 DeepAgents 文件后端。
- LangGraph checkpointer 和 Agent 名称。

因此 `learning-agent` 可以使用 MCP 工具、DeepAgents Skill 和它的虚拟文件空间。

### `react`

`ReActRuntimeFactory` 调用 `langchain.agents.create_agent()`，建立基本的模型与工具循环：模型提出工具调用，工具执行后把结果还给模型，模型继续处理直到给出最终回答。它共用同一套模型、工具和 SQLite checkpoint 接口，但没有 DeepAgents 的 Skill 装载和虚拟文件后端。

项目用 `writing-coach` 演示 `react`。若 ReAct 定义填写非空 `skill_names`，工厂会在启动时报告明确的配置错误；不会悄悄丢弃 Skill 后继续启动。`learning-agent` 和 `python-coach` 都用 DeepAgents，但通过不同的 `skill_names` 选择 K-12 辅导和 Python 概念辅导 Skill。

## 为什么需要适配器

两种工厂都返回 LangGraph 编译图，但应用层不应该依赖某个图类的具体类型。`CompiledGraphRuntime` 将图的 `ainvoke` 包装成项目约定的 `AgentRuntime`。未来换成另一种对象时，只要适配这一个方法，应用服务不需要跟着修改。

当前接口刻意很小：只有 `ainvoke(input, config)`。后续若要做流式输出，再基于实际需要增加 `astream`，不用现在预先复制整套平台接口。

## 未知 Runtime 如何失败

工厂注册表只有 `deepagents` 和 `react` 两项。`runtime_type` 若写成别的值，启动加载定义后查找不到工厂，会报出 Agent 名称、未知类型和当前支持列表。服务不会默认退回 DeepAgents，因为错误回退会让配置看起来生效、实际运行另一种引擎。

```toml
runtime_type = "unknown-engine" # 启动时明确失败
```

## 如何增加一种 Runtime

1. 在 `infra/runtime_factories.py` 实现一个 `RuntimeFactory`，将 Agent 定义和依赖装配成图。
2. 确保返回对象符合 `AgentRuntime` 的 `ainvoke` 接口；必要时用一个小适配器包住框架对象。
3. 在 `infra/runtime.py` 创建注册表时，把新 runtime 名称映射到新工厂。
4. 在某个 Agent TOML 里设置对应的 `runtime_type`。

FastAPI 路由、`AgentService` 和 `AgentRuntimeService` 不需要增加新的分支。这就是“选择实现”和“使用实现”分开的实际效果。

## 代码阅读顺序

1. `agent_definitions/learning-agent.toml` 与 `agent_definitions/writing-coach.toml`：比较两种 `runtime_type`。
2. `src/mercury_agent/runtime/contracts.py`：看运行时和工厂的最小协议。
3. `src/mercury_agent/infra/runtime.py`：看注册表如何根据定义选工厂。
4. `src/mercury_agent/infra/runtime_factories.py`：看 DeepAgents 与 ReAct 分别如何构建图，以及适配器如何统一调用。
5. `src/mercury_agent/application/services.py`：看应用服务如何只调用 `AgentRuntime.ainvoke()`。
6. `src/mercury_agent/api/v1/routes/agent.py`：确认 HTTP 路由没有因 Runtime 增加分支。

## 这一阶段的边界

这是本地、进程内的教学版 factory 注册表。它不支持热加载、插件发现、任意用户安装引擎或每个 Runtime 使用不同的会话协议；所有图仍通过同一个 LangGraph checkpoint 接口保持多轮状态。
