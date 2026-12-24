# Mercury 怎样用 SQLite 和 Mem0 记住偏好

在「个人记忆」里能看到一条偏好，换个问法却没找到，可能只是语义索引尚未同步。**新事实先写进 SQLite，再由 Mem0 把它变成向量交给 Milvus。** 下一次提问时，助手把本地关键词和语义相似度结合起来，挑出当前可见、相关的记录。

这篇文章讲存在哪里、怎样找回、如何查库。提取模型看了什么、为什么有的内容会被跳过，可以接着读[从一句补充到一条长期记忆](memory-consolidation.md)。

## 从聊天页面开始

打开[记忆与偏好](http://127.0.0.1:8000/memories)。**个人指令**告诉助手怎么回答，**个人记忆**保存以后可能用到的事情。选中助手就能查看它能参考的条目和「后台整理任务」。展开「更多设置与历史」可以设置默认天气城市、项目、写入范围，也可以检查历史版本和工具经验。

管理后台编辑 Agent 时可以调整记忆权限，也能在 TOML 顶层配置 `memory_mode = "read_write"`。改变读写权限会切换 checkpoint 版本，原会话列表仍然保留。

| memory_mode | 允许读取 | 允许写入 | 适合的场景 |
| --- | --- | --- | --- |
| `read_write` | 是 | 是 | 默认的个人助理 |
| `read` | 是 | 否 | 参考偏好，不为本轮新增记忆 |
| `write` | 否 | 是 | 按用户自述整理偏好，回答时不引用旧记忆 |
| `off` | 否 | 否 | 隔离的任务。专用知识库和联网搜索 Agent 固定关闭 |

总开关 `MEMORY_ENABLED=false` 优先。普通 Agent 挂知识库不会关闭个人记忆。子任务不单独检索个人记忆，父 Agent 组织工具参数时仍有可能引用已知信息。模式管的是跨会话读写，当前会话中的前文仍可能被模型使用。

### 哪些内容会保存

| 场景 | 请求结束时 | 后续处理 |
| --- | --- | --- |
| 你明确要求「记住」「改掉」「忘掉」 | 主 Agent 调用记忆工具，需要时先让你确认。变更提交后有回执 | 跳过已处理的内容。能逐字定位操作对象时，同一条消息里的其他独立自述仍有机会整理 |
| 一般聊天，`read_write` | 保存完整回答，同时登记允许整理的用户消息 ID 和回复 ID | 默认等会话空闲 10 分钟或积累 24 轮。同一批通常只调一次提取模型，只有一轮也可处理 |
| `write` 或空闲时间设为 0 | 登记合格消息，按单轮处理 | 提取只看当条用户输入，不给模型其他轮次或旧事实，遇到同主题冲突会跳过 |
| `read` 或 `off` | 正常保存聊天记录 | 不为这些发言登记自动整理 |

`MEMORY_AUTO_CAPTURE_ENABLED=false` 可单独停用普通聊天的自动整理。已有记忆仍能按权限读取，也可以主动操作。这个开关和 `MEMORY_ENABLED=false` 的区别见下方配置。

新会话只按账号、助手和项目权限取可见条目。修改项目绑定时，已有会话沿用创建时的范围。要验证新绑定，请新建会话。用户消息的 `memory_binding` 记录发言时的助手、范围和项目。收到完整回复和后台处理时都会复核权限与范围。等待审批期间开启自动整理，先前关闭时发的话仍然不会被补录。

`POST /api/v1/memories/personal` 把不同来源的条目合并，按用户和范围过滤后统一排序、分页。新自动事实的时间取自决定结论的那条用户发言。同步向量时写入 `timestamp_ms`（Unix 毫秒）和 `datekey`（北京时间的 YYYYMMDD 整数）。隔天完成任务、重试索引都不会改变该日期。后台队列的 `due` 采用 Unix 秒，记录下一次可尝试的时间。

| 用户原话 | 保存和使用方式 |
| --- | --- |
| 个人指令设为先给结论，再举例 | 保存一段可编辑的回答习惯，优先加入上下文 |
| 记一下，我的项目搭档是小林 | 保存完整的一句话，不需要设计「搭档」字段 |
| 记住，周报格式先风险后进度 | 以完整内容保存。后续变更时先检索版本，再展示更新确认卡 |
| 请删除之前的周报格式 | 助手先查到目标版本，显示确认卡。你批准后删除，聊天历史仍保留 |
| 以后默认查杭州 | 确认后更新天气设置，查询地点按明确指定、默认城市和历史提示依次判断 |

[主 Agent 的中间件](../../src/mercury_agent/infra/runtime_factories.py) 依照 `memory_mode` 注册 [四个记忆工具](../../src/mercury_agent/tools/memory.py)。仅读时可以查询，仅写时可以新增，读写同时开启才能更新和删除。提交前由 [MemoryTurn](../../src/mercury_agent/application/memory_actions.py) 核对当前账号、会话、范围和版本。普通请求与流式请求共用这条路径。

下次提问，`profile_items` 将个人指令、常用偏好和匹配的按需偏好依次放入 1400 字符预算。相同类型的条目优先选与问题重合词多的，再按更新时间。按需匹配用连续两个汉字或英文词，不能保证匹配同义词。再补充天气提示或 Mem0 检索，最终动态上下文上限为 1800 字符。个人指令不能改变工具授权、审批和系统限制。

管理页直接新增或修改自定义条目。`PATCH /api/v1/memories/preferences/profile` 示例为 `{"name":"周报格式","value":"先列风险","always_on":false}`。省略名称即保存无标题条目，更新时使用 GET 返回的 field 标识，传空字符串删除。个人指令使用 `instructions`。同一账号可以在多个开启记忆读取的 Agent 之间复用。

新自动提取的事实要求简体中文。后台任务在向量化前检查结构和中文内容。手动添加保留原文，对话中整理后的文本以确认卡为准。有中文对照的旧条目按账号、ID 和原文摘要显示翻译，可展开原文。排序在用户过滤之后、分页之前完成，先按更新时间，其次按创建时间和 ID 降序。语义搜索仍按相关度排序。

设计阅读可参照 [ChatGPT 记忆与自定义指令](https://help.openai.com/en/articles/8590148-memory-in-chatgpt)、[Claude 个性化设置](https://support.claude.com/en/articles/10185728-use-claude-s-personalization-features) 和 [LangChain 画像与记忆集合](https://docs.langchain.com/oss/python/concepts/memory)。

### 例子一，新对话怎么知道上次查的城市

| 发生的事 | 系统处理 |
| --- | --- |
| 先问「明天天气如何」，追问后回复「北京啊」 | 完成的用户消息保存在 SQLite，不推断常住地 |
| 换个对话问「未来一星期下不下雨」 | 先检查本次有无明确地点，再看账号默认天气城市，最后按当前账号与 Agent 从近期天气对话找提示 |
| 说「以后默认查上海」 | 通过记忆工具确认保存后，更新 `memory_preferences.weather_city` |
| 临时问「深圳呢」 | 提示词要求按当次地点查询。不会自动把默认城市改成深圳 |
| 想取消 | 在个人记忆中清空默认城市并保存，或点「忘记近期地点」。该账号过去的地点提示不再使用。原会话和单独保存的语义记忆仍需分别管理 |

`weather_hint` 只取最近 7 天最多 80 条、长度不超过 80 的用户消息，并要求紧随的助手消息已完成。单独城市答复只和同一线程前两条、30 分钟内的天气问题配对。关闭写入的消息带 `memory_excluded` 标志。关闭再开启近期参考也会更新截断时间。旧对话可按需查询，没有批量导入向量库。城市识别复用天气连接器的地名表，冷门城市建议在页面明确设置。预览只查 SQLite，不会调用天气服务。

### 例子二，偏好如何跨 Agent 生效

在写入范围为「账号」的会话里说「我习惯用 Java 的例子理解 Python」，等到「后台整理任务」显示完成，先看看「个人记忆」里是否有这条内容。另一位开启读取的普通 Agent 就有机会在讲解 Python 时找回它。如果只希望团队里的两个助手共用，给同一账号下的两个助手绑定同名项目，在新会话中使用「项目」范围。这里的项目共享仍限同一账号。

`MemoryService.for_user` 类似 Java 中持有用户身份的请求级服务。不同请求共用 SDK，用户 ID 保存在各自的副本里。管理接口读取和修改前会核对所属人。`memory_policy.py` 负责准入、检索结果筛选和提示文本。`memory_prompt_middleware` 接近在模型调用前运行的拦截器。

### 排查为什么没记住

- 看当前账号和 Agent 模式。新建会话可排除旧 checkpoint 的影响。模型对自身记忆能力的描述不代表配置状态。
- 打开流式回答的「查看过程」。`memory_retrieved` 中 `origins` 包括 `explicit`、`profile`、`recent_weather` 或 `semantic`。来源 explicit 指用户主动设置，状态 status 为 explicit 才表示本次已指定地点，`skipped` 代表跳过，`unavailable` 表示异常或超时，`ok` 且条数为 0 表示未找到合适结果。事件只携带计数、状态和来源类别。
- 普通查询按用户搜索，默认向 Mem0 请求 25 条候选，过滤不可见记录和低于 0.45 分的项后，至多 10 条参与融合。默认取 5 条排序结果，另含显式偏好，总预算 1800 字符。分数是排序依据，不能当成事实可信度。检索超过 3 秒时继续对话。可调 `MEMORY_SEARCH_TOP_K`、`MEMORY_MIN_SCORE`、`MEMORY_RECALL_TIMEOUT`。
- 普通聊天结束时不再逐轮提示「已排队」或「未新增记忆」。先看「个人记忆」中的等待会话数，再展开「后台整理任务」。`done` 说明任务已处理。没有可靠依据、重复或用户已撤回时，变更数可以为零。
- 等待审批期间不整理这轮话。多次审批仍使用原消息对。请求失败、被取消或没有完整回复时，不会把流式片段登记成事实。
- 任务有新增，但语义搜索暂时找不到时，看 `index_sync` 的 `pending` 和 `failed`。它们反映索引的进度。页面和本地关键词检索可以先用，索引重试不会让提取模型重读你的聊天。
- 页面与聊天工具新增的普通偏好保存在 SQLite。直接调用 `POST /api/v1/memories` 会把原文交给 Mem0。旧版仅存在于 Mem0 的条目仍可单独管理。后台不会扫描上线前的历史对话做批量回填。

## 记忆和 checkpoint 各自存什么

| 存储 | 保存什么 | 什么时候用 |
| --- | --- | --- |
| 业务 SQLite | 会话原文、用户设置、记忆版本、来源位置、任务进度 | 在页面查看和修改，判断哪条记忆有效，按关键词检索 |
| LangGraph checkpoint | 对话消息与图运行状态，和业务表放在同一个 SQLite 文件 | 接续当前线程，审批后从暂停点继续 |
| Mem0 与 Milvus | 新事实的语义索引、直接向量化的条目和旧记录 | 跨会话按相似含义检索 |
| Mem0 history SQLite | SDK 对向量记忆的操作历史 | 查看指定向量 ID 的变更 |
| 应用日志和 SSE | 运行状态、工具事件、请求与运行 ID | 排查一次调用，观察流式进度 |

同一会话里能接着聊，通常是 checkpoint 保留了前文。要验证长期记忆有没有生效，可以在新会话里问相关的问题，再看召回来源。清除个人记忆后，原聊天与 checkpoint 仍可能留有之前说过的话。

### 查到的知识库内容会变成我的长期记忆吗？

假设你问「出差住宿上限是多少？」。知识库返回「每晚 500 元」，助手引用制度作答。下一次制度改成 600 元后，新会话应重新查当前制度。把 500 元记成你的个人偏好，会让旧制度影响以后的回答。

| 这轮发生的事 | 数据去向 |
| --- | --- |
| 你提出问题，助手引用制度回答 | 聊天记录可以保留问题、回答和来源。普通 Agent 的 checkpoint 还可能包含工具返回，所以原会话可以继续讨论 |
| 你问了一个问题，没有陈述个人事实 | 自动提取规则跳过这条提问。知识库片段、工具结果和助手回答都不会被拼入 Mem0 的写入请求 |
| 你另说「我习惯住地铁附近的酒店」 | 开启写入时，后台模型可以从这句自述中提取个人偏好 |
| 你明确说「记住，出差优先选地铁附近的酒店」 | Agent 可调用记忆工具，保存到本会话选定范围的 SQLite 记录 |

正常 HTTP 路径把工具名称、成功与否和用户原话分开处理。整理模型只接收获准读取的用户原话，跨轮整理时还可以参考同范围已有自动事实。同轮查过外部资料时，即使原话匹配，新增记忆也要经用户确认。请核对来源，避免把临时查到的制度写成个人偏好。

可以看 `tests/test_agent_library_runtime.py` 中的 `sdk.add.assert_not_called()`。这条测试验证普通 Agent 能同时读到用户偏好和知识库答案，而查资料本身没有触发 Mem0 写入。

## 一次请求会读写哪些数据

### 按时序看写入

```mermaid
sequenceDiagram
    participant C as 客户端
    participant S as HTTP 与 AgentService
    participant D as 业务 SQLite
    participant R as LangGraph
    participant W as 后台任务
    participant V as Mem0 与 Milvus
    C->>S: 用户发消息，选择 Agent
    S->>D: 校验会话，保存原话、消息 ID 和操作序号
    opt 允许读取
        S->>D: 查找可见的偏好和有效卡片
        S->>V: 按用户查询语义候选
        S->>S: 用可见卡片过滤索引，再排序和裁剪
    end
    S->>R: 用户消息和本轮参考信息
    R->>D: 记录 checkpoint 和 writes
    alt 用户主动要求更改记忆
        opt 需要确认
            R-->>C: 暂停，展示确认卡
            C->>S: 批准或取消
            S->>R: 恢复原工具节点
        end
        R->>D: 核对范围、版本和用户决定
        R-->>S: 返回工具结果和回答
        S-->>C: 回执和回答
    else 普通对话成功完成
        R-->>S: 完整回答
        S->>D: 同一事务保存回答和合格消息对
        S-->>C: 返回完成结果
        W->>D: 到期后领取新消息，核对来源和权限
        opt 允许跨轮且同范围内有旧事实
            W->>V: 用筛过的新陈述查询相关事实
            W->>D: 核对版本，结合关键词选择可参考的正文
        end
        W->>W: 请求模型提出候选，逐字检验原话
        W->>D: 提交有效事实、依据和索引任务
        W->>V: 独立同步索引，附上 ledger_id
        W->>D: 记录同步结果，失败时单独重试
    end
```

在 [`MemoryWorker.enqueue`](../../src/mercury_agent/application/memory_worker.py) 里会看到两条路径。普通 HTTP 请求有 `memory_decisions.origin`，先暂存工具名称和状态，等 [`LocalDataService`](../../src/mercury_agent/application/local_data.py) 保存完整回复时再登记。直接调用服务、没有 HTTP 消息对的兼容示例才走原来的 `prior` 和 `plan` 单轮入口。单独构造且未装配 Worker 的 `MemoryService` 还保留 SDK 示例路径。

提取完成后，SQLite 的卡片已经可以使用。同步索引时按账号、应用和 `ledger_id` 查重，写入 `source=ledger`、`run_id=ledger-v3`，并指定 `infer=False`，让 Mem0 直接索引已核验的正文。提取和索引分别重试。重启恢复执行中的任务，定期维护清理失效向量并检查已登记的索引是否缺漏。

### 打开哪个库

| 文件或集合 | 表或字段 | 查看什么 |
| --- | --- | --- |
| `data/mercury_agent.sqlite3` | `conversations`、`conversation_messages` | 会话、原文、状态，以及 JSON 中的引用或活动摘要 |
| 同上 | `checkpoints`、`writes` | 图快照、节点写入、待恢复状态。BLOB 应通过 LangGraph 读取 |
| 同上 | `user_profile`、`profile_on_demand`、`preference_changes` | 账号指令、显式偏好、按需标记和操作记录。操作记录没有旧值全文 |
| 同上 | `memory_preferences`、`memory_translations` | 默认天气城市、近期地点开关、旧记忆中文对照。近期地点从对话推导 |
| 同上 | `memory_bindings`、`memory_threads` | 用户给 Agent 指定的项目名和默认写入范围，以及建会话时的快照 |
| 同上 | `memory_clock`、`memory_inputs` | 账号内的操作序号、发言的消息 ID 和会话。拿到序号不等于已经获准整理 |
| 同上 | `memory_session_turns` | 允许整理的消息 ID 和回复 ID、完成毫秒、对应任务 ID。等待分批时任务 ID 为空 |
| 同上 | `memory_jobs`、`memory_job_stats`、`memory_runs` | 提取进度、逐批变更统计和最近的维护报告。提取任务完成或最终失败时清空 `payload` |
| 同上 | `memory_sources`、`memory_exclusions` | 自动事实依据的消息与字符位置，审批时要跳过的原话片段 |
| 同上 | `memory_guards` | 手动修改、删除对应的范围、指纹和序号，用于拦截旧任务 |
| 同上 | `memory_suggestion_signals`、`memory_suggestion_reviews` | 同一范围内多个会话提出的偏好指纹、原话位置与对应建议。建议经用户确认后才可用 |
| 同上 | `memory_index_jobs` | 按卡片版本记录索引是否同步、已尝试次数、错误类型和下次尝试时间 |
| 同上 | `memory_cards` | 新事实 fact、带范围偏好 preference、工具经历 episode、工具经验 procedure |
| Milvus | `mercury_agent_memories` | 旧记忆、手动添加的语义记忆、新事实的向量与文本。新索引按 metadata.ledger_id 对应 memory_cards.id |
| `data/mem0_history.db` | `history`、`messages` | SDK 的变更历史和自身消息上下文。当前自动写入走 infer=False，不能假定 messages 每轮都有一条 |
| `data/knowledge.sqlite3` 与独立 Milvus 集合 | `documents`、`chunks`、`mercury_agent_knowledge_v2` | 知识库原始资料信息、分片与索引，检索仍遵循知识库授权 |

Milvus 地址读 `MEMORY_MILVUS_URI`。使用本地服务器时可连接 `http://127.0.0.1:19530`。用文件模式时默认是 `data/mem0_milvus.db`。不要将 Milvus Lite 文件当作普通 SQLite 打开。

### 在数据库客户端跟一次对话

在业务 SQLite 里执行以下查询。把 `:uid` 绑定为当前用户 ID，`:thread` 绑定为页面会话 ID。管理页的来源也会显示会话 ID。个人数据只在可信本机查看。

```sql
-- 1. 同一会话里，每条输入有没有配到回复并获准整理？
SELECT i.seq, i.message_id, t.reply_id, t.finished_ms, t.job_id
FROM memory_inputs i
LEFT JOIN memory_session_turns t ON t.message_id = i.message_id
WHERE i.user_id = :uid AND i.thread = :thread ORDER BY i.seq;

-- 2. 已经排队的批次处理了几轮，有没有实际变更？
SELECT j.id, j.status, j.attempts, j.count, j.error, s.stats
FROM memory_jobs j LEFT JOIN memory_job_stats s ON s.job_id = j.id
WHERE j.user_id = :uid AND j.thread = :thread ORDER BY j.rowid DESC;

-- 3. 事实已生效时，语义索引是否同步完成？
SELECT c.id, c.kind, c.scope, c.target, c.state, c.expires, c.previous,
       c.created, x.status AS index_status, x.attempts, x.error
FROM memory_cards c LEFT JOIN memory_index_jobs x ON x.card_id = c.id
WHERE c.user_id = :uid AND c.thread = :thread ORDER BY c.rowid DESC LIMIT 50;

-- 4. 最近一次维护结果是什么？
SELECT finished, report FROM memory_runs WHERE user_id = :uid;
```

第一条查询里，`reply_id` 有值而 `job_id` 为空表示正在等分批。`reply_id` 为空有多种原因，比如这轮未结束、权限不允许、内容被跳过，或已结束的旧任务及其登记已被定期清理。第三条查询里，`state=active` 且未到期的自动事实可以本地检索，`index_status=queued` 表示索引仍在等同步。工具经历和手动偏好本来就不走这条自动事实索引队列。

在 `mem0_history.db` 中，先拿到 Milvus 中的向量 ID，再用 `SELECT event, created_at, updated_at, is_deleted FROM history WHERE memory_id = :vector_id ORDER BY rowid DESC;`。向量 ID、账本 ID、会话 ID 和 checkpoint ID 用途各不相同。

### 七个阶段如何验证

| 阶段 | 代码入口 | 动手验证 |
| --- | --- | --- |
| 1 上下文 | `memory_session.snapshot`、`memory_worker.extract_session` | 依次说「我正在学法语」「这门语言我计划每天练半小时」，手动整理，核对这两处依据。另一种情况只说「我喝咖啡从不加糖」，一条也可成批 |
| 2 冲突 | `MemoryTurn.prepare`、`MemoryTurn.commit` | 在聊天中请求修改记忆，先到记忆页手动改动原文，回到对话批准。旧提案将失效，手动修改的版本会保留 |
| 3 范围 | `memory_store.binding`、`local_data._pin_memory`、`memory_session.scope_intact` | 在记忆页为两个 Agent 绑定同一项目，新建会话，说「仅本项目：记住，代码规范：中文注释」。同账号同项目可见。也能用「仅本助手：」「全局：」。旧会话仍用原范围。缺少范围快照的消息会跳过自动整理 |
| 4 召回 | `memory_ranking.rank`、`MemoryService.recall` | 先过滤无权、过期和未审核的内容。新卡片使用中文 BM25，合并 Mem0 相似度、时效、重要度、置信度、命中次数，再按完整条目控制字符预算。没有独立外部排序模型 |
| 5 异步 | `memory_session.schedule`、`memory_worker.finish`、`memory_index.process_one` | 说「我出差时喜欢住地铁附近的酒店」。先看等待会话数，再点「立即整理新对话」。核对任务统计和索引进度。模型可以判断没有新事实 |
| 6 Dreaming | `MemoryStore.dream` | 服务启动及每六小时整理，或在页面点「清理与归纳」。处理过期、同范围规范化文本去重、经验候选和任务清理。不回填旧数据 |
| 7 经验 | `services._trace`、`MemoryStore.review` | 30 天内同一用户同一 Agent 有两轮相同工具顺序均成功，整理会生成 90 天有效的待确认经验。只有确认后才可用于相关问题，仍须原工具权限和审批。失败经历可以查看，不会生成成功经验 |

工具经历只保留最多六步的完整工具名序列、状态摘要、来源和时间。成功指工具调用完成，不能推断任务质量。程序性记忆是经过确认的参考文本，不会生成或执行新的 Skill。显式和语义记忆各有生命周期，删除一条不会级联删除历史对话、图快照或 Mem0 的历史审计。失效卡片立即退出候选，向量清理在后续整理执行。

### 管理接口与代码入口

以下路径均相对于 `/api/v1/memories`，依赖当前账号身份。页面的管理逻辑在 `web/memories.html`。

| 请求 | 用途 |
| --- | --- |
| `GET /ledger?agent_name=agent-common` | 等待整理的会话数、索引进度、最近 120 条范围记录、15 条任务及统计、20 条账号偏好变更和最近整理报告 |
| `PUT /binding` | 传 `agent_name`、`project`、`default_scope`，可选 user、project、agent |
| `POST /cards` | 传 `agent_name`、`scope`、`topic`、`text` 和可选天数 `days` |
| `POST /cards/{uid}/review` | 确认或拒绝偏好建议、工具经验，也可以停用或删除条目。`action` 支持 approve、reject、invalidate、delete |
| `POST /sessions/review` | 传 `agent_name` 和可选 `thread_id`。开启自动整理和跨轮模式的读写助手可跳过空闲等待。202 仅表示已受理，`queued` 是新排队的任务数 |
| `POST /dream` | 清理当前账号的账本，归纳工具经验，不调用对话模型 |

可以把 `MemoryStore` 理解成 Java 项目里访问数据库和控制事务的一组方法。`main.py` 创建并启动 `MemoryWorker`。它在同一进程里运行发现新批次、提取事实、同步索引、维护旧记录四项后台工作。可以看[消息配对测试](../../tests/test_memory_pairing.py)、[提取与整理测试](../../tests/test_memory_evolution.py)和[索引测试](../../tests/test_memory_index.py)。

### 自动召回怎样进入本轮上下文

自动召回通过运行时 `context` 传入 `dynamic_prompt`，不额外生成历史消息。模型主动调用 `memory_search` 等工具时，调用参数和 `ToolMessage` 属于对话状态，会进入 checkpoint。

检索出的记忆被标成「参考信息」，并提示模型它可能过时，当前明确指示优先。实际的读取范围、写入权限和版本核对仍由服务端执行。

## 对照 Aira 的上下文构建思路

| Aira 中的步骤 | Mercury 里可以对照的地方 |
| --- | --- |
| `AgentSession._build_context()` 准备本轮历史 | `AgentService.chat()` 按账号调用 `MemoryService.recall()`，结合图的历史状态组织本轮输入 |
| `ContextBuilder` 组织模型上下文 | `dynamic_prompt` 中间件加入本轮参考信息 |
| `AgentSession._persist()` 保存本轮事件 | `LocalDataService._save_assistant_message` 保存回答，`track_turn` 登记可整理的消息对 |

回看某次执行经过要找聊天记录、checkpoint 和事件。查「以后还值得参考什么」才会用到长期记忆。

## 聊天模型、向量模型和存储各做什么

| 组件 | 在这个项目中负责什么 |
| --- | --- |
| 聊天模型 | 回答问题。后台整理也使用聊天模型，从用户原话提出候选。`MEMORY_LLM_MODEL` 留空时沿用 `OPENAI_MODEL` |
| 向量模型 | 把检索问题和记忆正文转成向量。默认用 `doubao-embedding-vision-251215`，维度为 2048 |
| Milvus | 保存向量和元数据，按相似度找候选。可使用独立服务或本地 Lite 文件 |
| Mem0 | 连接向量模型与 Milvus，提供写入、查询和历史记录接口 |
| SQLite | 判断新事实是否有效、能否使用，记录来源、用户决定与重试进度 |

### 对照火山方舟的 HTTP 和 Python 调用

下面用一句测试文本展示向量接口。真实密钥只从环境变量读取。

```bash
curl https://ark.cn-beijing.volces.com/api/v3/embeddings/multimodal \
  -H 'Content-Type: application/json' \
  -H "Authorization: Bearer $ARK_API_KEY" \
  -d '{
    "model": "doubao-embedding-vision-251215",
    "dimensions": 2048,
    "input": [{"type":"text", "text":"天很蓝，海很深"}]
  }'
```

用项目的 Python 适配器可以观察同一条文本怎样编码。

```python
import os
from volcenginesdkarkruntime import Ark
from mercury_agent.infra.memory import VolcengineArkEmbeddings

embeddings = VolcengineArkEmbeddings(
    client=Ark(api_key=os.environ["ARK_API_KEY"]),
    model="doubao-embedding-vision-251215",
    dimensions=2048,
)
vector = embeddings.embed_documents(["天很蓝，海很深"])[0]
print(len(vector))
```

[向量适配器](../../src/mercury_agent/infra/memory.py) 实现 LangChain 的 `Embeddings` 接口，通过 Mem0 的 `langchain` 配置接入。`embed_documents` 逐条调用 `client.multimodal_embeddings.create`，保证每条记忆各有一个向量。`embed_query` 处理检索问题。两种调用各自传入相应的 `instructions`。问题和正文需要用相互兼容的模型与向量维度。

## 配置与启动

配置项见 [`.env.example`](../../.env.example)。真实密钥保存在本机 `.env`，不要写入文档或提交到仓库。

```dotenv
MEMORY_ENABLED=true
MEMORY_AUTO_CAPTURE_ENABLED=true
MEMORY_SESSION_IDLE_SECONDS=600
MEMORY_SESSION_MAX_TURNS=24
MEMORY_DREAM_INTERVAL_SECONDS=21600
MEMORY_EMBEDDER_MODEL=doubao-embedding-vision-251215
MEMORY_EMBEDDING_DIMENSIONS=2048
MEMORY_MILVUS_URI=./data/mem0_milvus.db
MEMORY_HISTORY_DB_PATH=./data/mem0_history.db
MEMORY_RUNTIME_DIR=./data/mem0_runtime
MEMORY_USER_ID=local-user
```

- `MEMORY_ENABLED=false` 关闭记忆服务。只想保留主动操作、停用自动整理，可保持总开关开启并设置 `MEMORY_AUTO_CAPTURE_ENABLED=false`。以此配置启动会取消未完成的提取任务，再开启也不补录这段期间的聊天。
- `MEMORY_SESSION_IDLE_SECONDS=0` 保留单轮后台提取，停用跨轮分批和手动触发会话整理。默认等待 600 秒或累计 24 轮。`MEMORY_DREAM_INTERVAL_SECONDS` 控制维护周期，默认 21600 秒，即 6 小时。
- `OPENAI_API_KEY` 和 `OPENAI_BASE_URL` 供聊天与后台提取使用。`ARK_API_KEY` 供方舟向量模型使用。`uv sync --python 3.12 --all-groups` 会安装 Mem0、Milvus Lite、PyMilvus 和方舟 SDK。
- 项目在导入 Mem0 前将 `MEM0_DIR` 指向 `MEMORY_RUNTIME_DIR`，并默认设置 `MEM0_TELEMETRY=false`。切换向量模型时先检查维度和模型兼容性。不同向量空间请使用隔离的存储，保留现有数据。

## 记忆管理 API

管理接口取登录账号，显式查询参数 `user_id` 必须与登录账号一致。未配置访问密钥时本地演示可切换账号，缺省使用 `local-user`。`MEMORY_USER_ID` 仅是 SDK 包装层的默认值。见 `/docs`。

| 方法       | 路径                                     | 用途                                 |
| -------- | -------------------------------------- | ---------------------------------- |
| `GET`、`PATCH` | `/api/v1/memories/preferences` | 查看显式偏好、更新天气设置。GET 可传 `agent_name` 预览 |
| `POST` | `/api/v1/memories/personal` | 页面个人记忆列表，合并账号条目、可见卡片和向量记忆，排除重复的内部索引 |
| `POST`   | `/api/v1/memories` | 手动按原文添加记忆 |
| `POST`   | `/api/v1/memories/search`              | 语义搜索                               |
| `GET`    | `/api/v1/memories?page=1&page_size=50` | 分页查看记忆                             |
| `GET`    | `/api/v1/memories/summary`             | SDK 不支持摘要时返回本地清单                           |
| `GET`    | `/api/v1/memories/{memory_id}`         | 查看一条记忆                             |
| `PATCH`  | `/api/v1/memories/{memory_id}`         | 修改记忆文本或 metadata.label                   |
| `GET`    | `/api/v1/memories/{memory_id}/history` | 查看变更历史                             |
| `DELETE` | `/api/v1/memories/{memory_id}`         | 删除一条记忆                             |
| `DELETE` | `/api/v1/memories/all`                 | 清空当前用户的记忆，必须传 `{"confirm":true}` |

下面直接调用 Mem0 管理入口，按原文向量化一条记忆。开启访问密钥的环境需要在请求中带上相应的身份验证头。

```bash
curl -X POST http://127.0.0.1:8000/api/v1/memories \
  -H 'Content-Type: application/json' \
  -d '{"text":"我正在学习 Python Agent，希望代码讲解能对照 Java。"}'
```

再用开启记忆读取的 Agent 验证检索。示例使用 `agent-common`，可替换为当前账号可用的助手。

```bash
curl -X POST http://127.0.0.1:8000/api/v1/agent/chat \
  -H 'Content-Type: application/json' \
  -d '{"agent_name":"agent-common","message":"以后讲代码时怎么帮助我理解？"}'
```

直接向量化和按语义搜索都要调用向量模型。普通聊天的自动整理另用聊天模型判断哪些事实值得保存。如果向量服务暂时不可用，已提交的本地记忆仍可查看和按关键词搜索。

## 代码阅读顺序

1. `core/config.py` 和 `main.py` 负责配置、启动、停止 Mem0 及后台任务。
2. `infra/runtime_factories.py` 根据 Agent 的记忆模式为主图装配工具。
3. `application/services.py` 给普通对话、SSE 和审批恢复装配本轮权限与记忆上下文。
4. `infra/middleware/memory_prompt.py` 向模型说明可用能力，并注入召回结果。
5. `tools/memory.py` 与 `application/memory_actions.py` 负责主动操作、确认和版本检查。
6. `application/memory.py` 负责召回，`memory_session.py` 负责消息登记和分批，`memory_worker.py` 负责提取并提交，`memory_decisions.py` 核对来源和用户操作，`memory_index.py` 单独同步索引。向量适配在 `infra/memory.py`。
7. `api/v1/routes/agent.py` 提供聊天和审批接口。`api/v1/routes/memories.py` 提供管理接口。

对照 Java，FastAPI 路由对应 Controller，`AgentService` 负责编排，`MemoryTurn` 保存单次请求的操作上下文，`MemoryStore` 在事务中访问业务数据。同步 SDK 调用通过 `asyncio.to_thread()` 执行，避免阻塞事件循环。

## 当前边界

- 本地多用户演示未启用身份密钥时，切换用户只提供逻辑隔离。启用 `CONNECTOR_ACCESS_KEYS` 后才会强制校验登录身份。
- 普通自述在对话完成后才交给后台处理。主动操作可能在模型最后一次回答前就已提交。模型后续调用失败时，服务返回已知的记忆结果，已提交的改动仍然有效。
- 符合条件的自述、会话整理所需的多轮用户原话与同范围自动事实会发给配置的提取模型。方舟 Embedding 会处理检索问题和待索引的记忆正文。允许跨轮且有可参考的旧事实时，后台还会用筛过的新陈述查询相近的记忆，最多发送前 1000 字。请避免把密码、API Key、支付数据等秘密交给长期记忆。
- Milvus Lite 是单机本地开发存储。多实例部署需要换成服务端 Milvus/Zilliz，并另外评估身份隔离、并发、备份和保留策略。
- 本次实现不把 SSE token delta 作为长期记忆，也不把 Mem0 当事件审计系统。

