# Agent Middleware 与本轮 Token 统计

本文用项目里的 `TokenUsageMiddleware` 说明第三种 Middleware 写法：继承 `AgentMiddleware`，实现生命周期钩子，再在 Agent 创建时注册。

## 先看需求

一次 Agent 对话可能会调用模型多次：模型先决定调用工具，工具返回后模型再生成回答。只读取最终答案的 Token 用量会漏掉前面的模型调用。因此统计逻辑要放在每次模型调用都会经过的位置。

项目使用 `awrap_model_call`。它包住异步模型调用，可以在 `await handler(request)` 前后执行逻辑：

```text
Agent 准备调用模型
  → TokenUsageMiddleware.awrap_model_call
  → await handler(request) 调用真实模型
  ← 得到 ModelResponse
  → 读取 AIMessage.usage_metadata 并累加
  → 把 ModelResponse 原样交还 Agent
```

## Middleware 类怎么写

实现位于 `src/mercury_agent/infra/middleware/token_usage.py`：

```python
class TokenUsageMiddleware(AgentMiddleware):
    async def awrap_model_call(self, request, handler):
        response = await handler(request)
        self._record_usage(request, response)
        return response
```

- `AgentMiddleware` 是 LangChain 提供的基类。
- `awrap_model_call` 是异步模型调用钩子。项目使用 `ainvoke()` 和 `astream_events()`，所以实现异步版本；类里也实现了同步 `wrap_model_call`，以便同步调用时也能统计。
- `request` 包含当前模型请求和运行时上下文。
- `handler(request)` 代表“继续执行真实模型调用”。如果不调用它，就相当于拦截并短路这次模型调用。
- `response.result` 中的 `AIMessage.usage_metadata` 携带标准化的输入、输出和总 Token 数。
- 统计完必须把原响应返回，middleware 不改变模型回答。

## 为什么计数器放在 runtime context

`TokenUsageMiddleware` 是在 Agent 创建时构造的，之后会被很多请求复用。不能把 `self.input_tokens` 这种可变计数放在 middleware 实例上，否则并发请求可能把数字加到同一个计数器里。

本项目每次执行都新建一个字典：

```python
token_usage = {
    "input_tokens": 0,
    "output_tokens": 0,
    "total_tokens": 0,
    "model_calls": 0,
    "reported_model_calls": 0,
}
```

然后和记忆上下文一起传给 graph：

```python
context={
    "memory_context": memory_context,
    "token_usage": token_usage,
}
```

middleware 从 `request.runtime.context` 取到这次调用专属的同一个字典，并在每次模型调用后修改它。LangGraph runtime context 是本次运行的数据，不作为对话消息写入 checkpoint，所以用量统计不会污染对话历史。

## 怎么注册

DeepAgents 和 ReAct 两个 RuntimeFactory 都会组装 middleware 列表：

```python
middleware = [
    memory_prompt_middleware(definition.system_prompt),
    TokenUsageMiddleware(),
]
```

再把列表传给 Agent 构造函数：

```python
create_deep_agent(..., middleware=middleware)
# ReAct 则传给 create_agent(..., middleware=middleware)
```

注册后，应用服务不用手工调用 `TokenUsageMiddleware`。每次 Agent 经过模型调用点时，LangChain 会自动执行钩子。

## 统计结果如何到达页面

```text
TokenUsageMiddleware
  → 修改本次调用的 token_usage 字典
  → AgentRuntimeService 读取字典
  → 普通接口放进 AgentChatResponse.token_usage
  → 流式接口发送 token_usage SSE 事件
  → H5 把输入、输出和总 Token 数写到回答下方
```

业务消息的 metadata 也会保存统计结果，因此重新打开本地历史会话时仍能看到该轮用量。

普通接口响应示例：

```json
{
  "thread_id": "conversation-id",
  "status": "completed",
  "answer": "你好！",
  "token_usage": {
    "input_tokens": 128,
    "output_tokens": 9,
    "total_tokens": 137,
    "model_calls": 1,
    "reported_model_calls": 1
  }
}
```

`model_calls` 表示 middleware 观察到的模型调用次数；`reported_model_calls` 表示模型实际返回了用量元数据的次数。如果服务端没有报告 usage，两者可能不同，页面会提示“部分模型调用未返回用量”。

## 流式统计为什么要额外配置

普通模型响应通常带 usage；流式响应的 Token 统计可能默认关闭。项目创建 `ChatOpenAI` 时设置了 `stream_usage=True`，让 OpenAI 兼容服务在流结束时返回 usage，再由 LangChain 合并到响应消息上。火山方舟 Chat Completions 文档也要求通过 `stream_options.include_usage` 请求流式 Token 统计。[火山方舟流式 Token 用量说明](https://docs.volcengine.com/docs/ark/sdk-v1-v2?lang=zh)

如果换成不支持 `stream_options.include_usage` 的兼容服务，流式调用可能报参数错误；此时应关闭 `stream_usage`，但流式页面将无法获得该服务端的准确 Token 用量。

## Java 对照

可以把 `AgentMiddleware` 看成 Agent 执行链里的拦截器：

```text
Java Interceptor                    LangChain Agent Middleware
拦截器对象                           Middleware 实例
preHandle(...)                     before_agent / before_model
调用 chain.doFilter(...)           调用 handler(request)
postHandle(...)                    after_model / after_agent
包装一次模型调用                    awrap_model_call
注册到框架配置                      放入 middleware=[...] 并创建 Agent
```

和普通 Java Web `Filter` 不同的是，这里的拦截点是 Agent 图内部的模型与工具调用，不是 HTTP 请求。项目的 FastAPI `RequestIdMiddleware` 才是 HTTP 层的 Filter 类比。

## 当前统计边界

- 统计 Agent graph 内部经过 LangChain middleware 的模型调用，并把各次调用的 usage 相加。
- 数字来自模型服务返回的 usage metadata，不是本地 tokenizer 的估算值。
- Mem0 自己的记忆提取模型调用，以及 Embedding 请求不经过这个 Agent middleware，因此不计入这里的 Token 数。
- 不同模型服务返回 usage 的能力不同；没有返回 usage 的调用会计入 `model_calls`，但不会虚构 Token 数。
- HITL 等待审批时，接口会返回暂停前已发生的模型调用用量；审批恢复是单独一次请求，返回该次恢复执行的用量。
