# Mem0 长期记忆：从请求到检索、注入与写回

本项目把 Mem0 OSS 接到 Agent 对话路径中，并用本地 Milvus Lite 保存向量。它参考 Aira 的上下文构建思路：**先读取已有信息，再执行 Agent，最后从成功对话中整理可复用的信息**。实现刻意把职责放在可读的几层里，方便对照代码。

## 先回答最重要的问题：记忆和 checkpoint 分别是什么

| 存储                   | 保存什么                   | 主要用途                              | 本项目文件                        |
| -------------------- | ---------------------- | --------------------------------- | ---------------------------- |
| LangGraph checkpoint | 对话消息与图执行状态             | 用同一个 `thread_id` 接续多轮对话、恢复图运行     | `data/mercury_agent.sqlite3` |
| Mem0 + Milvus Lite   | 从对话提取出的偏好、背景、长期事实等语义记忆 | 不同对话轮次、不同 thread 之间检索可复用信息        | `data/mem0_milvus.db`        |
| Mem0 history SQLite  | Mem0 创建、更新、合并记忆时的变化记录  | 查看某条长期记忆怎样变化                      | `data/mem0_history.db`       |
| 应用事件                 | 本次请求里发生了什么             | 观察运行过程、关联 `request_id` / `run_id` | 当前使用 Python 日志和 SSE 事件       |

checkpoint 会留住“这条对话线程聊过什么”；Mem0 会把值得长期复用的事实抽取出来。Mem0 不能恢复 Agent 图状态，checkpoint 也不会自动做语义检索。Aira 的 Elasticsearch `EventStore` 主要记录事件并帮助重建会话上下文；它也不是 Mem0 向量记忆的同一个对象。

## 整条执行链

```mermaid
sequenceDiagram
    participant C as 客户端
    participant A as AgentService
    participant M as Mem0 MemoryService
    participant E as 方舟 Embedding
    participant V as Milvus Lite
    participant R as LangGraph Agent Runtime
    participant P as Chat 模型
    participant CP as LangGraph Checkpointer

    C->>A: 发送 message、thread_id、agent_name
    A->>M: 用 message 检索当前用户的记忆
    M->>E: 将查询文本向量化
    E-->>M: 查询向量
    M->>V: 相似度搜索
    V-->>M: 相关记忆列表
    M-->>A: 记忆文本和条数
    A->>R: 新的 HumanMessage + run context
    R->>CP: 读取当前 thread checkpoint
    Note over R: dynamic_prompt 将记忆加到本次模型的 system prompt
    Note over R,CP: run context 不写入 checkpoint，也不作为对话消息追加
    R->>P: 结合历史、当前问题、相关记忆推理
    P-->>R: 最终回答
    R->>CP: 保存本轮图状态和对话消息
    R-->>A: 返回回答
    A->>M: 将本轮 user/assistant 消息交给 Mem0.add
    M->>P: 从对话里提取、合并记忆事实
    M->>E: 为新记忆生成向量
    E-->>M: 记忆向量
    M->>V: 新增、更新或合并长期记忆
    A-->>C: 返回 answer 和 thread_id
```

### 普通 JSON 请求代码路径

- `main.py` 的 lifespan 初始化 Mem0、SQLite checkpoint、MCP 和 Agent Runtime。
- `api/v1/routes/agent.py` 校验 HTTP 请求，将 `message` 等字段交给应用服务。

`application/services.py` 的 `AgentService.chat()` 在调用 Runtime 前先执行 `MemoryService.retrieve_for_turn()`。

- Runtime 调用参数中的 `context={"memory_context": ...}` 是本轮只读上下文。`infra/runtime_factories.py` 的 `@dynamic_prompt` 中间件在模型调用时，把这段文本追加到系统提示词中。
- Agent 正常结束后，`AgentService` 调 `MemoryService.remember_turn()`，把这一问和回答交给 Mem0。Mem0 用 LLM 判断哪些信息值得记住，并通过 embedding 与 Milvus 更新记忆。

SSE 走同样的读写路径。事件里还能看到 `memory_retrieved`、`memory_saved` 和 `memory_save_failed`，分别表示检索完成、记忆写入调用成功、记忆写入调用失败；它们不会把记忆正文放进事件负载。`memory_saved` 的 `count` 是 Mem0 本次返回的新建/更新条数；成功返回 `0` 表示本轮没有提取出新事实，不代表写入 API 报错。

### 为什么用运行上下文注入，而不是伪造一条历史消息

把检索结果作为 `HumanMessage` 或 `SystemMessage` 塞进 graph state，容易让它随 checkpoint 一起保存，下一轮又和真实聊天历史混在一起。本项目用 LangGraph 的 `context` 参数加 LangChain 的 `dynamic_prompt` 中间件：每次请求构造临时上下文，模型调用时再加到 system prompt 中。checkpoint 只负责原本的对话状态。

检索出的记忆被明确标成“参考信息”，并提示模型它可能过时、不可覆盖用户当前明确指示。这是降低旧记忆误用的提示措施，不是严格的事实校验系统。

## 对照 Aira

| Aira 思路                                           | mercuryAgent 对应                                             | 作用                    |
| ------------------------------------------------- | ----------------------------------------------------------- | --------------------- |
| `AgentSession._build_context()` 读取事件并构建模型历史       | `AgentService.chat()` → `MemoryService.retrieve_for_turn()` | 执行前准备可用上下文            |
| `ContextBuilder` 整理将发送给模型的上下文                     | `dynamic_prompt` 中间件                                        | 将本轮记忆加入 system prompt |
| `AgentSession._persist()` / turn finalize 追加可持久事件 | Agent 成功回答后调用 `MemoryService.remember_turn()`               | 执行后把对话交给记忆抽取器         |
| Elasticsearch / EventStore 保存业务事件                 | 本项目现阶段不以 Mem0 替代 EventStore                                 | 事件审计、运行回放和语义记忆是不同问题   |

Aira 从历史事件重建一轮执行上下文；本项目现在从 Mem0 按语义检索事实。前者偏向“发生过什么”，后者偏向“哪些内容以后还值得用”。

## 为什么需要 embedding；三个模型/存储各做什么

- **聊天模型**（例如 DeepSeek）：生成对话回答。Mem0 也会调用它，把一轮对话整理成事实并决定更新还是新增。
- **Embedding 模型**（本项目接入豆包 `doubao-embedding-vision-251215`）：把文字转成 2048 维向量。搜索问题和保存的记忆必须用兼容的 embedding 模型、维度与语义空间。
- **Milvus Lite**：保存向量并按相似度找相近记忆。它本身不理解文字，也不负责提取事实。
- **Mem0**：编排“从消息提取/合并 → 生成向量 → 存储”和“查询向量 → 搜索 → 返回记忆”的流程。

DeepSeek 的对话 API 不是 embedding API；不能把它的聊天响应拿来代替向量。火山方舟提供文本/多模态 embedding 能力。本项目调用的多模态 API 同时支持文本和图像，但当前聊天 HTTP 请求仍是文本 `message`，所以适配器先把待保存的记忆文本按 `type=text` 送给向量模型。

## 火山方舟 API：curl 与 Python SDK

下面的 curl 是方舟 HTTP API 的直接调用。密钥只从环境变量读，不要把真实密钥粘进文档或代码：

```bash
curl https://ark.cn-beijing.volces.com/api/v3/embeddings/multimodal \
  -H 'Content-Type: application/json' \
  -H "Authorization: Bearer $ARK_API_KEY" \
  -d '{
    "model": "doubao-embedding-vision-251215",
    "input": [{"type":"text", "text":"天很蓝，海很深"}]
  }'
```

Python SDK 调用的是相同能力：

```python
from volcenginesdkarkruntime import Ark

client = Ark(api_key=ark_api_key)
response = client.multimodal_embeddings.create(
    model="doubao-embedding-vision-251215",
    input=[{"type": "text", "text": "天很蓝，海很深"}],
)
vector = response.data.embedding
```

HTTP 方式由调用方自己拼 URL、Bearer 头、JSON 并读取响应；SDK 把这些封装成方法调用和 Python 响应对象。本项目用火山官方 Ark Runtime SDK（PyPI 包 `volcengine-ark-runtime`），调用的就是 `/api/v3/embeddings/multimodal` 接口，并在 `infra/memory.py` 中实现 LangChain `Embeddings` 接口，再用 Mem0 的 `langchain` embedder 接口接上它。方舟这个接口的 `input` 列表用于组成一次多模态输入，通常返回一个向量；因此适配器对多条独立记忆逐条调用，确保每条记忆有自己的向量。项目显式传入 `dimensions=2048`，并分别给记忆语料和用户查询设置 `instructions`，让向量表达更贴合长期记忆检索。

## 配置与启动

`.env.example` 提供全部变量。真实密钥放在本机 `.env`，该文件已加入 `.gitignore`：

```dotenv
ARK_API_KEY=你的方舟APIKey
MEMORY_ENABLED=true
MEMORY_EMBEDDER_MODEL=doubao-embedding-vision-251215
MEMORY_EMBEDDING_DIMENSIONS=2048
MEMORY_MILVUS_URI=./data/mem0_milvus.db
MEMORY_HISTORY_DB_PATH=./data/mem0_history.db
MEMORY_RUNTIME_DIR=./data/mem0_runtime
MEMORY_USER_ID=local-user
```

`OPENAI_API_KEY` 和 `OPENAI_BASE_URL` 配给聊天模型和 Mem0 的记忆提取 LLM；`ARK_API_KEY` 独立给方舟 Embedding。即使聊天模型使用 DeepSeek，这两个供应商的 Key 也不能互换。第一次运行 `uv sync --python 3.12 --all-groups` 会安装 Mem0、Milvus Lite、PyMilvus 和方舟 SDK；启动时创建本地数据库。

Mem0 默认会在用户目录创建运行配置并开启匿名遥测。本项目在导入 Mem0 前将 `MEM0_DIR` 指向 `MEMORY_RUNTIME_DIR`，并默认设置 `MEM0_TELEMETRY=false`，所以 Mem0 的运行文件也留在项目 `data/` 下。Milvus 向量库、Mem0 历史 SQLite 和 Mem0 运行目录分别保存不同内容。

换 Embedding 模型时，务必同时检查模型名称和向量维度，并使用新的 Milvus collection 或清空旧数据库。不同 embedding 空间的向量不能放在同一 collection 里混合搜索。

## 记忆管理 API

所有接口都固定使用 `.env` 的 `MEMORY_USER_ID`，调用者不能在请求体里换用户 ID。Swagger 地址为 `/docs`。

| 方法       | 路径                                     | 用途                                 |
| -------- | -------------------------------------- | ---------------------------------- |
| `POST`   | `/api/v1/memories`                     | 显式添加记忆，由 Mem0 提取结构化事实              |
| `POST`   | `/api/v1/memories/search`              | 语义搜索                               |
| `GET`    | `/api/v1/memories?page=1&page_size=50` | 分页查看记忆                             |
| `GET`    | `/api/v1/memories/summary`             | 根据记忆生成概括                           |
| `GET`    | `/api/v1/memories/{memory_id}`         | 查看一条记忆                             |
| `PATCH`  | `/api/v1/memories/{memory_id}`         | 修改记忆文本或 metadata                   |
| `GET`    | `/api/v1/memories/{memory_id}/history` | 查看变更历史                             |
| `DELETE` | `/api/v1/memories/{memory_id}`         | 删除一条记忆                             |
| `DELETE` | `/api/v1/memories/all`                 | 清空当前配置用户的记忆，必须传 `{"confirm":true}` |

例如，明确写入一条记忆：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/memories \
  -H 'Content-Type: application/json' \
  -d '{"text":"我正在学习 Python Agent，希望代码讲解能对照 Java。"}'
```

再用 Agent 对话验证检索：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/agent/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"以后讲代码时怎么帮助我理解？"}'
```

首次写入和首次检索都会调用 Embedding API；Mem0 的自动事实提取还会调用配置的聊天模型，因此这条链路需要两个模型服务都可用。语义检索质量取决于模型、相似度和提取结果，不能保证任意一句话都会被保存。

## 代码阅读顺序

1. `core/config.py`：环境变量和记忆存储/模型参数。
2. `main.py`：lifespan 初始化 Mem0；退出时关闭资源。
3. `infra/memory.py`：方舟 SDK 适配器、Mem0 配置、Milvus Lite 地址。
4. `application/memory.py`：隐藏同步 SDK、固定 `user_id`、封装搜索与 CRUD。
5. `application/services.py`：普通请求与流式请求在回答前检索、回答后写回。
6. `infra/runtime_factories.py`：从 `context` 读 `memory_context`，通过动态 system prompt 注入。
7. `api/v1/routes/memories.py` 和 `schemas.py`：管理 API 和请求校验。

从 Java 角度看，`MemoryService` 类似应用层 `@Service`，Mem0 SDK 与方舟适配器类似基础设施 `@Repository` / 外部 Client；`AgentService` 编排 use case；FastAPI route 类似 Controller。模型生成、向量化和向量查询都是外部 I/O，因此 SDK 操作在 `asyncio.to_thread()` 中执行，避免同步网络调用阻塞 FastAPI 事件循环。

## 当前边界

- 当前是本地学习用的单用户服务。生产环境必须把固定的 `MEMORY_USER_ID` 替换成经过认证得到的用户身份，并做授权检查；不能直接信任 HTTP 请求体传入的 user ID。
- Agent 成功回答后才调用 Mem0 写入；模型失败不会把失败请求当成完整一轮存储。记忆存储失败会记录服务端日志，不会抹掉已经生成的回答。
- 用户消息和回答会发给配置的 Mem0 提取模型；提取后的记忆文本会发给方舟 Embedding。请避免把密码、API Key、支付数据等秘密交给长期记忆。
- Milvus Lite 是单机本地开发存储。多实例部署需要换成服务端 Milvus/Zilliz，并另外评估身份隔离、并发、备份和保留策略。
- 本次实现不把 SSE token delta 作为长期记忆，也不把 Mem0 当事件审计系统。

