# 每轮对话怎样变成长期记忆

**一句话理解**　聊天服务保存原始消息。每轮完成后，后台把这轮符合要求的用户原话交给 Mem0。它可以提取零条、一条或多条记忆。Mercury 负责决定谁能看、什么时候失效、用户删除后还能不能用。

## 谁在决定记什么

假设同一账号使用同一普通 Agent，记忆权限是默认的 `read_write`。

| 轮次 | Mercury 这次交给 Mem0 的内容 | Mem0 可以参考的上文 | 本次真实联调观察到的新增内容 |
| --- | --- | --- | --- |
| 1 | 我喜欢吃苹果 | 无 | 用户喜欢吃苹果 |
| 2 | 还有梨 | 我喜欢吃苹果 | 用户还喜欢吃梨 |
| 3 | 月球到地球的平均距离是多少？ | 我喜欢吃苹果、还有梨 | 0 条 |

上表是切换回 SDK 默认提示词之前的联调记录，使用项目配置的 DeepSeek、方舟向量模型和本机临时 Milvus 集合。换会话问「我平时爱吃什么水果？」能找到两条。删除梨后不再召回梨。真实模型有不确定性，这个结果只代表本次测试。普通问题也可能包含可记的自述。

### 先读这四处代码

1. [保存回复](../../src/mercury_agent/application/local_data.py)调用 [track_turn](../../src/mercury_agent/application/memory_session.py)。完整回复与任务写在同一个事务里，提交后唤醒后台。流式输出的一百个片段也只对应一条任务。中途停止、失败、等待审批均不提交普通整理。审批恢复并完成才提交一次。
2. [MemoryWorker.process_one](../../src/mercury_agent/application/memory_worker.py) 领取任务，同一账号按排队顺序执行。[prepare](../../src/mercury_agent/application/memory_native.py) 读取原始消息、核对授权，遮蔽已处理或拒绝的内容，只提交当前用户的一条合法消息。隐私、来源和 1200 字上限仍会拦截不符合条件的输入。
3. [Mem0 客户端](../../src/mercury_agent/infra/memory.py) 执行 `add`。项目锁定的 `mem0ai 2.2.1` 会读取同一 `user_id + agent_id + run_id` 下最近最多 10 条消息，查询相同范围的旧事实，调用提取模型。模型决定哪些值得新增。SDK 对相同文本查重，调用方舟生成向量并写 Milvus。即使没有新事实，SDK 也会把本次输入放进它的短期消息窗口。这里每次只交用户发言，所以这 10 条不含助手回答。参阅 [Mem0 推断流程](https://docs.mem0.ai/core-concepts/how-it-works)。
4. 同一文件里的业务提交逻辑见 [publish](../../src/mercury_agent/application/memory_native.py)。它复核用户决定、范围和来源，复用 Mem0 的记录 ID 生成 SQLite 有效版本。正常情况到这里就完成了。原生结果没有逐字引文，业务库只记录这条发言实际送出的区间。主动删除或撤销来源时，相应会话的上下文标识失效，下一次从新窗口开始。旧 SDK 历史文件仍保留，失效内容无法凭旧向量直接返回。

示意调用如下。实际代码通过异步封装调用同步 SDK，避免阻塞 FastAPI 的事件循环。

```python
result = client.add(
    [{"role": "user", "content": text}],
    user_id=user_id,
    agent_id=agent_name,
    run_id=run_id,
    infer=True,
    metadata={"source": "inferred", "job_id": job_id, "app_id": app_id},
)
```

**哪些信息值得记，由谁判断？** 默认的 `MEMORY_CAPTURE_MODE=mem0` 使用 Mem0 2.2.1 自带的提取提示词。SDK 会将 `add(prompt=...)` 作为高优先级的附加指令。Mercury 省略这个参数，也不在请求末尾追加指令。比如「我下周去成都出差，能推荐几家清淡的餐馆吗？」中的出行计划和口味线索都交给模型判断。结果可能是零条或多条，临时计划也可能被保留，原生路径不会为它自动计算到期日。

Mercury 仍然控制哪些原话可以提交和哪些结果可以生效。明确拒绝记忆、敏感内容、权限不足等情况仍会拦截。每轮提交的原话最多 1200 字，后台发布的每条事实最多 300 字。显式记忆工具、旧版 `batch` 整理和对话上下文压缩各有独立的提示词。

**为什么新会话还能找到苹果？** 写入时的 `run_id` 隔离短期上文，避免「还有梨」接到另一个会话。读取时按账号和应用查相关候选，再按 SQLite 中的账号、助手、项目和有效状态过滤。所以换会话能查到已生效的长期事实。只写模式每条发言单独使用一个上下文，避免读取先前内容。

**为什么还看到 `infer=False`？** 直接调用 `POST /api/v1/memories` 是原文保存。旧版批次抽取和丢失索引的修复处理的也是已确定的事实。这些场景可以直接向量化。普通对话默认走 `infer=True`，无需再请求旧的 LangChain 批次模型或重复写入向量。

**改口了怎么办？** 这一版 Mem0 的原生提取以新增和去重为主。先说北京，后说搬到上海，可能留下两个不同时间的事实。需要明确替换或撤回时，请使用记忆工具或页面指定旧条目。原生路径没有沿用旧批次模型的自动更正、相对日期到期计算和多会话偏好建议。旧流程仍可通过 `MEMORY_CAPTURE_MODE=batch` 单独启用。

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
| 一般聊天，`read_write` | 保存回复，同时登记允许整理的用户消息 ID 和回复 ID | 提交后立即排队，每轮由 Mem0 结合本会话上文推断 |
| `write` | 登记合格消息，按单轮处理 | 每轮独立，不把先前用户发言和旧事实传给提取模型 |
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

默认自动提取保留模型返回的语言，中文提问也可能产生英文记忆。向量化前会检查结果结构，过滤标为助手等非用户来源的条目和敏感内容。格式错误交给后台任务重试，有效的空数组表示本轮无需新增。手动添加保留原文，对话中整理后的文本以确认卡为准。有中文对照的旧条目按账号、ID 和原文摘要显示翻译，可展开原文。排序在用户过滤之后、分页之前完成，先按更新时间，其次按创建时间和 ID 降序。语义搜索仍按相关度排序。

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

### 例子三，为什么查到记忆后还要读一次 SQLite

假设你说过「摩卡不加糖」，今天问「我的甜度偏好是什么」。两句话可能没有共同词，靠关键词很难找到。自动召回、对话里的 `memory_search`、个人记忆页搜索和后台查询旧事实都调用 [MemoryService.matches](../../src/mercury_agent/application/memory.py)。

1. 让 Mem0 按账号和应用查找相近的记忆。打开 `explain=True` 后，`score_details.semantic_score` 用于检查语义阈值，`score` 用于排序。比如语义分 0.80、融合分 0.31，语义分已经超过默认阈值 0.45，这条仍然参与排序。
2. 提取卡片版本号。Mem0 抽取的 `source=inferred` 使用结果的 `id`，`source=ledger` 使用 `metadata.ledger_id`。这两类结果只提供版本号和分数。
3. 等 Mem0 返回后，再查当前账号在本次范围内有效的 SQLite 卡片。假如你在等待时删掉了那条偏好，即使 Mem0 仍然返回高分，旧正文也不会交给模型。尚未提交的候选、被替换的旧版本和其他账号的记忆同样不能通过。
4. [match_scores](../../src/mercury_agent/application/memory_ranking.py) 直接使用通过检查的 Mem0 融合分，没命中的本地条目再用中文 BM25 补充。向量服务超时时，仍可查本地关键词。同一主题下不同人的事实可以同时返回。

各入口显示的范围有区别。聊天工具返回可管理条目，自动召回还会考虑个人指令和本轮预算。`POST /api/v1/memories/search` 不指定 Agent，只查账号级卡片和独立保存到 Mem0 的记忆。`origin=card` 的结果通过卡片接口编辑和删除，`origin=semantic` 的独立记忆仍通过 Mem0 接口管理。

### 排查为什么没记住

- 看当前账号和 Agent 模式。新建会话可排除旧 checkpoint 的影响。模型对自身记忆能力的描述不代表配置状态。
- 打开流式回答的「查看过程」。`memory_retrieved` 中 `origins` 包括 `explicit`、`profile`、`recent_weather` 或 `semantic`。来源 explicit 指用户主动设置，状态 status 为 explicit 才表示本次已指定地点，`skipped` 代表跳过，`unavailable` 表示异常或超时，`ok` 且条数为 0 表示未找到合适结果。事件只携带计数、状态和来源类别。
- 普通对话自动召回默认向 Mem0 请求 25 条候选，语义阈值为 0.45。结合本地可见结果后默认取前 5 条，另含显式偏好，总预算 1800 字符。排序分数不能当成事实可信度。检索超过 3 秒时用本地结果继续对话。可调 `MEMORY_SEARCH_TOP_K`、`MEMORY_MIN_SCORE`、`MEMORY_RECALL_TIMEOUT`。
- 普通聊天结束时不再逐轮提示「已排队」或「未新增记忆」。在「个人记忆」里直接展开「后台整理任务」。`done` 说明任务已处理。没有可靠依据、重复或用户已撤回时，变更数可以为零。
- 等待审批期间不整理这轮话。多次审批仍使用原消息对。请求失败、被取消或没有完整回复时，不会把流式片段登记成事实。
- 任务有新增，但语义搜索暂时找不到时，看 `index_sync` 的 `pending` 和 `failed`。它们反映索引的进度。页面和本地关键词检索可以先用，索引重试不会让提取模型重读你的聊天。
- 页面与聊天工具新增的普通偏好保存在 SQLite。直接调用 `POST /api/v1/memories` 会把原文交给 Mem0。旧版仅存在于 Mem0 的条目仍可单独管理。后台不会扫描上线前的历史对话做批量回填。

## 记忆和 checkpoint 各自存什么

| 存储 | 保存什么 | 什么时候用 |
| --- | --- | --- |
| 业务 SQLite | 会话原文、用户设置、记忆版本、来源位置、任务进度 | 在页面查看和修改，判断哪条记忆有效，按关键词检索 |
| LangGraph checkpoint | 对话消息与图运行状态，和业务表放在同一个 SQLite 文件 | 接续当前线程，审批后从暂停点继续 |
| Mem0 与 Milvus | 新事实的语义索引、直接向量化的条目和旧记录 | 跨会话按相似含义检索 |
| Mem0 history SQLite | SDK 对向量记忆的操作历史以及每个上下文最近最多 10 条输入 | 查看变更和理解同一会话的后续补充 |
| 应用日志和 SSE | 运行状态、工具事件、请求与运行 ID | 排查一次调用，观察流式进度 |

同一会话里能接着聊，通常是 checkpoint 保留了前文。要验证长期记忆有没有生效，可以在新会话里问相关的问题，再看召回来源。清除个人记忆后，原聊天与 checkpoint 仍可能留有之前说过的话。

### 查到的知识库内容会变成我的长期记忆吗？

假设你问「出差住宿上限是多少？」。知识库返回「每晚 500 元」，助手引用制度作答。下一次制度改成 600 元后，新会话应重新查当前制度。把 500 元记成你的个人偏好，会让旧制度影响以后的回答。

| 这轮发生的事 | 数据去向 |
| --- | --- |
| 你提出问题，助手引用制度回答 | 聊天记录可以保留问题、回答和来源。普通 Agent 的 checkpoint 还可能包含工具返回，所以原会话可以继续讨论 |
| 你问了一个问题，没有陈述个人事实 | 符合条件的提问也会送给 Mem0，模型可判断无需保存。知识库片段、工具结果和助手回答都不会被拼入 Mem0 的写入请求 |
| 你另说「我习惯住地铁附近的酒店」 | 开启写入时，后台模型可以从这句自述中提取个人偏好 |
| 你明确说「记住，出差优先选地铁附近的酒店」 | Agent 可调用记忆工具，保存到本会话选定范围的 SQLite 记录 |

正常 HTTP 路径把工具名称、成功与否和用户原话分开处理。整理模型只接收获准读取的用户原话，跨轮整理时还可以参考同范围已有自动事实。同轮查过外部资料时，主动记忆工具的新增操作需要用户确认。请核对来源，避免把临时查到的制度写成个人偏好。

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
        S->>V: 按账号和应用查语义候选
        S->>D: 重新读取可见的偏好和有效卡片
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
        S-->>W: 提交后唤醒
        W->>D: 领取一轮，核对来源和权限
        W->>V: add(本轮用户发言, infer=True)
        V->>V: 查同一上下文，模型提取，去重，写向量和历史
        V-->>W: 结果可以为空，也可能有多个 ADD
        W->>D: 复核权限，登记有效版本和任务统计
    end
```

[MemoryWorker.enqueue](../../src/mercury_agent/application/memory_worker.py) 在普通 HTTP 请求期间只暂存工具名和成功状态，真正入队发生在保存完整回复的事务中。没有 HTTP 消息对的独立 Worker 调用只处理单条输入。已知有 HTTP 请求但缺少 Worker 时跳过自动写入。

进程中断或请求超时后，重试会用原任务和会话标识查找已写入的回执。有效回执可以直接提交，避免重复抽取。定期维护检查受管向量，清理失效版本。未完成或仍可重试的记录不对用户可见。失败任务日志保留 7 天，过期后孤立向量才可回收。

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
| 同上 | `memory_native_runs` | 同一账号、助手、会话对应的上下文标识，不存聊天正文 |
| Milvus | `mercury_agent_memories` | 事实原文、元数据和索引。新原生记录的 id 对应 memory_cards.id，批次和补建索引用 metadata.ledger_id |
| `data/mem0_history.db` | `history`、`messages` | SDK 的操作历史和按 session_scope 独立保留的最近输入。没有新增事实也可能有消息 |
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

在 `mem0_history.db` 中可用以下 SQL 观察。测试时只用虚构对话，避免分享包含个人信息的查询输出。

```sql
SELECT session_scope, role, content, created_at FROM messages ORDER BY rowid DESC LIMIT 10;
SELECT event, created_at, is_deleted FROM history WHERE memory_id = :vector_id ORDER BY rowid DESC;
```

第一条查询显示整个库最近十条。想对应 SDK 的十条窗口，需要在 ORDER BY 前加 `WHERE session_scope = :scope`。

### 七个阶段如何验证

| 阶段 | 代码入口 | 动手验证 |
| --- | --- | --- |
| 1 上下文 | `memory_native.prepare` | 依次说「我正在学法语」「这门语言我计划每天练半小时」，检查同一会话的两次提取和 messages |
| 2 冲突 | `MemoryTurn.prepare`、`MemoryTurn.commit` | 在聊天中请求修改记忆，先到记忆页手动改动原文，回到对话批准。旧提案将失效，手动修改的版本会保留 |
| 3 范围 | `memory_store.binding`、`local_data._pin_memory`、`memory_session.scope_intact` | 在记忆页为两个 Agent 绑定同一项目，新建会话，说「仅本项目：记住，代码规范：中文注释」。同账号同项目可见。也能用「仅本助手：」「全局：」。旧会话仍用原范围。缺少范围快照的消息会跳过自动整理 |
| 4 召回 | `memory_ranking.rank`、`MemoryService.recall` | 使用 Mem0 融合分，未命中的本地条目用中文 BM25 补充。过滤无权、过期和未审核的内容，优先保留显式偏好，按完整条目控制字符预算 |
| 5 异步 | `memory_session.track_turn`、`memory_worker.finish` | 聊天回复完成后查看后台任务，确认每轮一条。任务成功允许零新增 |
| 6 Dreaming | `MemoryStore.dream` | 启动及每六小时检查过期、同范围重复与任务历史，不扫描旧聊天 |
| 7 经验 | `memory_worker.record_tools` | 成功和失败均只登记工具调用经历，不能仅凭调用成功次数推断任务质量 |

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
| `POST /jobs/{job_id}/retry` | 传 `agent_name`。仅重试当前用户和 Agent 名下仍可校验的失败批次，保留原任务 ID。收到 202 后通过 `GET /ledger` 查看最终状态 |
| `POST /dream` | 清理当前账号的账本，归纳工具经验，不调用对话模型 |

对照 Java，`MemoryStore` 管理业务事务。存完回复再唤醒后台类似 `@TransactionalEventListener(AFTER_COMMIT)`。任务行与回复同事务，进程重启可继续处理。可看[每轮任务测试](../../tests/test_memory_per_turn.py)和[原生写入测试](../../tests/test_memory_native.py)。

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
| Mem0 | 为每轮选择近期上下文，调用提取模型，去重并存储事实，提供混合检索和历史记录 |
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
MEMORY_CAPTURE_MODE=mem0
# 仅 batch 模式使用以下两项
MEMORY_SESSION_IDLE_SECONDS=600
MEMORY_SESSION_MAX_TURNS=24
MEMORY_EXTRACTION_TIMEOUT_SECONDS=90
MEMORY_DREAM_INTERVAL_SECONDS=21600
MEMORY_EMBEDDER_MODEL=doubao-embedding-vision-251215
MEMORY_EMBEDDING_DIMENSIONS=2048
MEMORY_MILVUS_URI=./data/mem0_milvus.db
MEMORY_HISTORY_DB_PATH=./data/mem0_history.db
MEMORY_RUNTIME_DIR=./data/mem0_runtime
MEMORY_USER_ID=local-user
```

- `MEMORY_ENABLED=false` 关闭记忆服务。只想保留主动操作、停用自动整理，可保持总开关开启并设置 `MEMORY_AUTO_CAPTURE_ENABLED=false`。以此配置启动会取消未完成的提取任务，再开启也不补录这段期间的聊天。
- 默认 `MEMORY_CAPTURE_MODE=mem0` 每轮自动排队。只有切换到 `batch` 模式时才按 600 秒或 24 轮触发批次，空闲秒数设 0 时仅整理当轮。`MEMORY_DREAM_INTERVAL_SECONDS` 单独控制维护周期，默认 21600 秒。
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
6. `application/memory.py` 负责召回，`memory_session.py` 登记消息，`memory_worker.py` 消费任务，`memory_native.py` 调用 Mem0 并发布事实，`memory_decisions.py` 核对用户决定，`memory_index.py` 修复与清理索引。向量适配在 `infra/memory.py` 和 `infra/memory_milvus.py`。
7. `api/v1/routes/agent.py` 提供聊天和审批接口。`api/v1/routes/memories.py` 提供管理接口。

对照 Java，FastAPI 路由对应 Controller，`AgentService` 负责编排，`MemoryTurn` 保存单次请求的操作上下文，`MemoryStore` 在事务中访问业务数据。同步 SDK 调用通过 `asyncio.to_thread()` 执行，避免阻塞事件循环。

## 当前边界

- 本地多用户演示未启用身份密钥时，切换用户只提供逻辑隔离。启用 `CONNECTOR_ACCESS_KEYS` 后才会强制校验登录身份。
- 普通自述在对话完成后才交给后台处理。主动操作可能在模型最后一次回答前就已提交。模型后续调用失败时，服务返回已知的记忆结果，已提交的改动仍然有效。
- 允许整理的用户输入会发送到配置的向量模型和提取模型。提取模型还可能读取该上下文的最近输入、同一范围的相近事实。请避免在对话中提供秘密。删除记忆会撤下有效版本并隔离对应的旧窗口，原始聊天、checkpoint 和 SDK 历史文件独立保留。
- Milvus Lite 是单机本地开发存储。多实例部署需要换成服务端 Milvus/Zilliz，并另外评估身份隔离、并发、备份和保留策略。
- 本次实现不把 SSE token delta 作为长期记忆，也不把 Mem0 当事件审计系统。

