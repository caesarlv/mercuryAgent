# Mercury 的记忆该在什么时候读、什么时候写？

这份评审保留了改造前的实现、复现数据和开源项目对照。文中的「当前」指当时的基线。新版本已经统一后台整理，并加入原话保护、偏好建议和独立索引队列。运行复现脚本得到的是新结果，详见[当前流程](memory-background-plan.md)。

**结论**　保留普通对话的自动整理。用户明确指定的常用指令随请求生效，其他个人事实按任务取用。先让用户的删除、更正和拒绝对后台任务也生效，再统一检索，最后减少无效预查。直接关掉当前的自动召回，会让一部分换了说法的问题查不到答案。

## 1. 用一个例子分清四件事

假设昨天说过「我喝咖啡一律不加糖」，今天开新会话。

| 今天问什么 | 应该走哪条路径 | 为什么 |
| --- | --- | --- |
| 「继续说刚才那个方案」 | 同一线程由 checkpoint 恢复。新线程缺上下文时先澄清或按授权查历史 | 它依赖刚才具体说了什么 |
| 「把这段 Java 改成 Python」 | 如果设置了「讲 Python 时对照 Java」，直接使用个人指令 | 用户专门要求的回答方式，不需要向量匹配 |
| 「按我平时的口味点杯拿铁」 | 查长期记忆，找到不加糖，再结合这次的要求 | 这是需要跨会话使用的事实 |
| 「上次提到咖啡时我的原话是什么」 | 需要按权限检索原始聊天，返回时间和出处 | 自动整理可能压缩措辞，不能拿摘要冒充原话 |

最后一项是能力边界。Mercury 已有聊天记录，当前 **memory_search 不查原始聊天**。产品上保留「个人指令」和「个人记忆」就够了，聊天历史仍从会话进入。用户无需理解向量、抽取任务或后端表名。

## 2. 这次怎么验证

在项目根目录执行，使用已有开发依赖。

```bash
.venv/bin/python eval/memory/inspect_policy.py
.venv/bin/python -m pytest -q tests/test_memory_tools.py tests/test_memory_evolution.py tests/test_personal_memory.py tests/test_memory_milvus_uri.py
```

[离线脚本](../../eval/memory/inspect_policy.py)复用[图与 HTTP 测试夹具](../../tests/test_memory_tools.py)和[临时数据库夹具](../../tests/test_memory_evolution.py)。FastAPI、DeepAgents、工具、审批、SQLite 和任务调度走项目代码。用内存 checkpoint、脚本化聊天模型、固定抽取结果和模拟向量返回。每个场景用独立临时库，不连接个人数据库。脚本输出观察值，便于改造前后对比。已有 112 个记忆相关测试通过，以下边界仍可复现。

### 2.1 读和写相互独立

每句都从空会话开始。默认开启读写。「向量查询」统计调用 Mem0 搜索的次数。「单轮排队」统计抽取任务数。将临时库内登记的轮次时间提前 601 秒，再调用空闲调度看有没有第二次机会。

| 输入 | 向量查询 | 单轮排队 | 空闲后复盘排队 |
| --- | ---: | ---: | ---: |
| 你好，分别请求 JSON 和 SSE | 各 1 | 各 0 | 各 0 |
| 我喝咖啡一律不加糖 | 1 | 1 | 0 |
| 咖啡一律不加糖 | 1 | 0 | 0 |
| 我这次喝咖啡不加糖 | 1 | 1 | 0 |
| 不要记录，我喝咖啡不加糖 | 0 | 0 | 0 |
| 北京明天下雨吗 | 0 | 0 | 0 |

「我」能让临时需求进队列，省略主语又可能让长期偏好进不了队列。省略主语也可能是在说店里的规则，应该结合上下文判断。**进了队列只代表交给模型判断，不能推断已经保存。** 单独一轮没有进入会话复盘，所以漏掉时等十分钟也没用。

同一句「我喝咖啡一律不加糖」在只读模式下查 1 次、排队 0 次，仅写模式下查 0 次、排队 1 次，关闭时两项都为 0。写入由回答后的逻辑触发，工具读取的开关并不决定能否自动整理。聊天消息的留存另有生命周期。

### 2.2 跨轮整理能处理省略，也有成本

第一轮说「我在学法语」，第二轮说「这门语言每天练半小时」。让两次单轮抽取都返回空数组，复盘模型提交带有两处原文的候选。真实校验和写入流程产生一条「用户计划每天练法语半小时」。这组样例共调用抽取模型 **3 次**，其中单轮 2 次，复盘 1 次。这验证了跨轮证据能够生效，不能据此推算线上成功率。

### 2.3 为什么现在不能直接关掉自动读取

先通过普通聊天和后台任务存入「用户喝咖啡不加糖」。再为每个查询新建一张图，清空线程历史，指定模型调用同名查询的 `memory_search`。让模拟向量库固定返回这个真实卡片 ID，分数为 0.95。

| 问法 | 首次模型调用前的提示里已有事实 | 工具结果含事实 | 向量查询总次数 |
| --- | --- | --- | ---: |
| 咖啡口味 | 有 | 有 | 1 |
| 拿铁甜度 | 有 | 无 | 1 |

第一次是两条路径给出了重复内容。第二次表明工具没有消费向量候选。这里验证的是**同一条候选能否被两条路径使用**，真实嵌入模型会给「拿铁甜度」打多少分还要另测。若不强制脚本模型调工具，真实模型还可能根本没意识到要查。这是另一个问题。

### 2.4 最先处理的两个问题

**手动删除与旧任务竞争。** 用记忆页的 `PATCH /api/v1/memories/preferences/profile` 设置「咖啡口味」，值为「用户喝咖啡不加糖」。接着发一句同义自述，保持单轮任务排队。分别做下面三种操作，再执行任务，用 `POST /api/v1/memories/personal` 查最终可见结果。

| 排队后用户操作 | 实际结果 |
| --- | --- |
| 保留原值 | 只有原手动条目 |
| 改成「用户喝咖啡加一块糖」 | 只有新手动条目 |
| 删除该字段 | 原字段被删，旧任务又生成一张同内容的自动事实卡 |

这是同一信息被重新写入，原记录并未还原。`eligible()` 会保护仍存在的同名字段，也检查部分复盘任务的已知版本。手动字段删掉后，单轮任务看不到删除这一操作。不能把这次结果外推到所有删除路径。

**拒绝本次保存与前一轮排队。** 第一轮说「出行时选靠窗座位，尽量避开夜航」，第二轮说「上面这几条都留着吧」。批准得到 1 条，拒绝得到 0 条。把第一轮换成「我喝咖啡一律不加糖」，第一轮已经排了一个任务。这时拒绝第二轮的保存卡，回执确实是 `rejected`，手动条目为 0，之前的任务仍能生成同一条自动事实。当前拒绝只针对这次操作。产品应明确拒绝对同一来源、同一内容的待处理操作也有效，不能误删其他主题或此前独立确认的记忆。

## 3. 对照本地代码阅读

```text
普通对话进入 AgentService
  ├─ 登录账号、Agent、会话和上下文版本决定 checkpoint
  ├─ 开启读取 → recall → 拼入本轮动态提示 → 模型
  │                                   ├─ 需要时另调 memory_search
  │                                   └─ 明确修改 → 版本校验、必要时审批 → 写入回执
  └─ 正常完成且允许写入
       ├─ 已有显式操作回执 → 跳过本轮自动提取
       ├─ 普通自述 → 单轮筛选 → 后台任务 → 校验 → 索引和事实
       └─ 符合条件的消息对 → 会话登记 → 空闲或达到批量阈值 → 跨轮复盘
```

| 从哪里看 | 重点 |
| --- | --- |
| [services.py](../../src/mercury_agent/application/services.py) 的 `chat`、`_produce_events`、`approve` | JSON、SSE、审批恢复各自有读取入口。`_remember_turn_with` 在一轮结束时执行，不随每个输出片段触发 |
| [memory.py](../../src/mercury_agent/application/memory.py) 的 `recall`、[排序](../../src/mercury_agent/application/memory_ranking.py)和[动态提示](../../src/mercury_agent/infra/middleware/memory_prompt.py) | 查本地条目、天气线索、Mem0。按可见范围过滤并融合，拼接有长度预算。动态提示由项目装配 |
| [工具](../../src/mercury_agent/tools/memory.py) → [memory_actions.py](../../src/mercury_agent/application/memory_actions.py) 的 `entries` 和 `search` | 搜索可见的个人字段、默认天气城市、有效事实与偏好，按 BM25 排序。空查询返回近期条目，最多 10 条。不会搜历史原文或调用 Mem0 |
| [memory_worker.py](../../src/mercury_agent/application/memory_worker.py) 的 `enqueue → plan → extract → eligible → finish` | 有限前文和正则控制入队。模型返回结构化候选，校验证据、中文、安全和置信度。普通自动事实先写向量索引，再提交可见卡片。检索时检查索引对应卡片仍可见 |
| [memory_session.py](../../src/mercury_agent/application/memory_session.py) 的 `track_turn → schedule → snapshot` | 按消息 ID 冻结范围。通常需至少两轮，空闲 600 秒或积满 24 轮。仍有个人线索筛选。复盘要求两处用户证据 |
| [memory_store.py](../../src/mercury_agent/application/memory_store.py) 与[现有整理说明](memory-consolidation.md) | 过期清理、重复合并、工具经验归纳是维护任务。清理不会替漏掉的普通自述重新抽取 |

Java 类比可以记成三条调用。`AgentService` 像应用服务，`memory_search` 像模型能调用的查询接口，`MemoryWorker` 像消费数据库任务的后台执行器。自动预查和查询接口应该复用同一套权限与检索代码。后台写入跟它们独立调度，但必须服从同一套用户授权和版本规则。

## 4. 公开资料与开源代码各能证明什么

产品帮助中心可以确认用户能看到的行为。源码只说明所链接的提交里存在这条路径，具体运行还受配置影响。下表不推断 ChatGPT、豆包或 Claude 的内部实现。

### 4.1 产品和框架的公开约定

| 来源 | 观察 | 对 Mercury 的意义 |
| --- | --- | --- |
| [ChatGPT 记忆说明](https://help.openai.com/en/articles/8590148-memory-in-chatgpt) | 个性化可参考过去聊天、已保存信息、个人指令等来源，可用控制项随版本而异 | 允许日常对话改善后续体验，能解释这次参考了哪里 |
| [Claude 历史搜索与记忆](https://support.claude.com/en/articles/11817273-use-claude-s-chat-search-and-memory-to-build-on-previous-context) | 支持汇总历史对话、项目隔离，搜索过去聊天时会显示工具调用 | 「记得偏好」和「查当时原话」应给用户不同的依据 |
| [火山引擎 VikingDB 记忆库](https://docs.volcengine.com/docs/vector-database-vikingdb/quick-start-2?lang=zh) | 支持批量提交会话或按实时触发条件抽取。示例建议画像按会话取，事件随查询取 | 有些任务适合逐问检索。普通聊天里事件依赖低，不能据此要求每个问候都查库 |
| [Letta 上下文层次](https://docs.letta.com/v1-sdk/memory/context-hierarchy) | 常驻记忆块和工具查询的归档内容可以并存 | 可以常驻回答方式，把长尾事实留给查询 |
| [LangGraph 记忆](https://docs.langchain.com/oss/python/concepts/memory)、[持久化](https://docs.langchain.com/oss/python/langgraph/persistence) | 区分线程内状态与跨线程记忆。可在本轮执行时更新，也能后台处理 | 立即修改、异步整理和线程恢复可以独立设计 |

### 4.2 六个开源仓库，按实际调用看

**OpenAI Codex**　启用相关功能时，[线程上下文入口](https://github.com/openai/codex/blob/c38deaad741577294d6fc4769532ec6c3d07dc79/codex-rs/ext/memories/src/extension.rs#L45-L87)读取[有长度上限的摘要](https://github.com/openai/codex/blob/c38deaad741577294d6fc4769532ec6c3d07dc79/codex-rs/ext/memories/src/prompts.rs#L33-L63)，这份实现的[上限为 2500 tokens](https://github.com/openai/codex/blob/c38deaad741577294d6fc4769532ec6c3d07dc79/codex-rs/ext/memories/src/lib.rs#L13-L22)。还可以按配置[注册专用工具](https://github.com/openai/codex/blob/c38deaad741577294d6fc4769532ec6c3d07dc79/codex-rs/ext/memories/src/extension.rs#L132-L160)，使用与摘要一致的记忆目录版本。符合条件时，[后台启动流程](https://github.com/openai/codex/blob/c38deaad741577294d6fc4769532ec6c3d07dc79/codex-rs/memories/write/src/start.rs#L32-L100)依次运行两阶段处理。[第一阶段按符合条件的线程抽取，第二阶段合并](https://github.com/openai/codex/blob/c38deaad741577294d6fc4769532ec6c3d07dc79/codex-rs/memories/README.md#L38-L108)。值得学的是把摘要、细查和后台合并分开，尤其是摘要与检索范围一致。Mercury 无需照搬文件目录和这套 token 上限。

**LangChain DeepAgents**　[MemoryMiddleware](https://github.com/langchain-ai/deepagents/blob/585440d110443e3cb0a2d4757a9ada14776049f1/libs/deepagents/deepagents/middleware/memory.py#L297-L420)检查图状态里的 `memory_contents`，缺失才从配置的来源取文件，再用于构造系统上下文。适合预先整理好的规则。Mercury 每轮调 Mem0 是应用层的选择，DeepAgents 本身没有强制这个动作。[官方记忆说明](https://docs.langchain.com/oss/python/deepagents/memory)

**LangMem**　[检索工具](https://github.com/langchain-ai/langmem/blob/fe6d15e70d8bb0747683be4ac251f7841d8fafad/src/langmem/knowledge/tools.py#L362-L474)解析命名空间后调用 `store.asearch`，[管理工具](https://github.com/langchain-ai/langmem/blob/fe6d15e70d8bb0747683be4ac251f7841d8fafad/src/langmem/knowledge/tools.py#L283-L342)负责增改删。[本地反思执行器](https://github.com/langchain-ai/langmem/blob/fe6d15e70d8bb0747683be4ac251f7841d8fafad/src/langmem/reflection.py#L273-L329)能按线程延后处理，并对旧的待执行任务发取消信号。可借鉴合并连续请求的方法。Mercury 需要重启后还能继续处理，所以保留 SQLite 队列。取消定时任务也不能替代提交前的版本校验。

**Mem0 及其 OpenClaw 集成**　[SDK 的 add](https://github.com/mem0ai/mem0/blob/01e71093f862b7a76d83384433f7be3a955da06e/mem0/memory/main.py#L760-L805)有推断选项。[关闭推断的分支](https://github.com/mem0ai/mem0/blob/01e71093f862b7a76d83384433f7be3a955da06e/mem0/memory/main.py#L881-L928)可接收已经整理好的内容。Mercury 自己先用模型提取、验证，随后才用 `infer=False` 存储，避免重复抽取。集成里有两个容易误读的地方。

- [传统分支](https://github.com/mem0ai/mem0/blob/01e71093f862b7a76d83384433f7be3a955da06e/integrations/openclaw/index.ts#L544-L557)分别控制预查和[结束后采集](https://github.com/mem0ai/mem0/blob/01e71093f862b7a76d83384433f7be3a955da06e/integrations/openclaw/index.ts#L709-L735)。但[采集前还会检查过滤后的用户文本总长度](https://github.com/mem0ai/mem0/blob/01e71093f862b7a76d83384433f7be3a955da06e/integrations/openclaw/index.ts#L878-L897)，小于 50 就跳过。不能照抄这条规则处理中文短句。
- [Skills 分支](https://github.com/mem0ai/mem0/blob/01e71093f862b7a76d83384433f7be3a955da06e/integrations/openclaw/index.ts#L475-L541)里，`smart` 仍会尝试长期记忆搜索，`manual` 才跳过这次预查。这里的 `agent_end` 没有执行自动采集，并且提前返回，不再注册下面的传统钩子。不能仅凭配置项叫 `autoCapture` 就断定普通对话会自动存，也不能据此断定其他工具无法写。

**Hermes Agent**　[记忆工具](https://github.com/NousResearch/hermes-agent/blob/062877be89ea5c029e2e4eda592b28aa876ded00/tools/memory_tool.py#L1-L12)把用户资料和 Agent 笔记作为会话开始时的快照，以稳定提示前缀。[历史搜索工具](https://github.com/NousResearch/hermes-agent/blob/062877be89ea5c029e2e4eda592b28aa876ded00/tools/session_search_tool.py#L626-L664)单独查询对话，可按角色、时间等条件过滤。可以借鉴「找原话」的独立入口。Mercury 如果缓存常用指令，需要在用户更正、删除或关闭读取时及时失效。

**火山引擎 OpenViking**　[会话提交](https://github.com/volcengine/OpenViking/blob/3953c7d0a075265cf7102db228a2c4c9fd2de3b2/openviking/session/session.py#L1426-L1464)先归档、持久化待处理工作，[后台提取](https://github.com/volcengine/OpenViking/blob/3953c7d0a075265cf7102db228a2c4c9fd2de3b2/openviking/session/session.py#L2576-L2615)跟踪任务，[分批处理](https://github.com/volcengine/OpenViking/blob/3953c7d0a075265cf7102db228a2c4c9fd2de3b2/openviking/session/session.py#L2488-L2544)有自己的进度与差异信息。适合学习消息保存和记忆抽取怎样分开，尤其是重试时怎样确定处理过哪些输入。它和上面的 VikingDB 是两个证据来源，不能用来推断豆包客户端的内部架构。

## 5. 三种取舍

| 策略 | 适合 | 主要成本或缺口 |
| --- | --- | --- |
| 所有普通请求先检索 | 几乎每个问题都依赖历史的垂直助手 | 无关请求也产生延迟和候选，容易把旧事实带进新话题 |
| 全靠模型主动调工具 | 低频、用户明确说要查的档案 | 不知道有相关信息时可能漏调，查一次还可能增加一次模型往返。个人指令也容易失效 |
| **常用指令直接生效，事实按需查，普通聊天后台整理** | Mercury 这类混合日常聊天、工具、知识库的助手 | 需要检验模型能否识别隐含个性化需求，并处理后台任务和用户更改之间的竞争 |

选择第三种。默认回答风格和用户勾选「始终使用」的少量内容保留。通用请求不预查向量。显式要求参考个人情况、需要填入缺省参数时，使用统一查询。天气默认城市是用户设定的值，可以在天气工具缺城市时直接解析。本次指定城市优先，查过一次天气也不能推出常住地址。

这里有个必须验证的反例。用户只说「推荐一个午餐」，没说「按我的口味」。单靠模型猜测可能漏查。先将这类问题作为独立样本，测量工具调用率和最终采纳的准确性。若漏查较多，再对确实依赖个人资料的任务做限定预取或给模型少量非敏感的主题提示。避免再给每条消息加一次意图分类模型。

## 6. 建议的改造顺序与验收

以下为下一步设计，**尚未改变服务行为**。不新增面向用户的记忆分类，不迁移旧数据，不要求新数据库或重排模型。

### 第一步　先保证用户最后一次决定有效

- 显式操作、后台候选和复盘都携带来源消息 ID、账号、作用域、主题与所依据的版本。对多条内容的审批，保留各自来源，允许只撤销其中一项。
- 删除时记录失效范围与操作序号，拒绝时只屏蔽这次候选所依据的同一信息。无需复制一份已删除的正文。不能只根据处理完成时间或内容相等判断新旧。话题未确定的在途任务可以先按来源失效，对无关的证据重新评估。
- 在提交事务里重新检查权限、作用域、来源是否有效、是否晚于用户修改。已经写出的孤立向量不可召回，另行清理。若同一来源的自动条目先于审批完成，也要能按来源找到冲突，避免误删用户以前独立保存的内容。
- 验收覆盖任务等待中、抽取中、已写索引未提交、任务重试及重启。删除后旧证据不能复活，明确重新授权的新证据允许写入。拒绝第二轮后同来源自动事实为 0，不相关的主题仍保留。

### 第二步　统一查询，再逐步关掉无关预查

把 `MemoryService.recall` 与 `MemoryTurn.search` 共用的逻辑整理为一个查询服务。用 Java 的说法，它相当于一个 `MemoryQueryService`，工具与应用服务都调用它。调用方只提供查询，服务端从可信上下文取账号、Agent、项目和权限。

1. 先限定有效范围，排除失效版本。按事实、设置、历史来源区分哪些可读、可修改。
2. 同一次查询结合 BM25 与语义候选，在本轮去重。向量库不可用时可以降级为本地查找，显式区分「没查到」和「部分来源不可用」。
3. 返回有限条目、来源和可修改记录的版本。旧的仅向量记录可先只读。修改时按最新版本校验，不能凭相似度决定覆盖哪一条。
4. 自动预取有必要时也复用这个服务。记录请求数、工具往返数、首字延迟和上下文消耗。工具返回可能进入 checkpoint，控制正文长度、输出权限和可见性。删除长期事实与清除聊天历史各有独立语义。

验收要求「你好」和无关编程题不请求向量，个人指令仍生效。「拿铁甜度」在相同模拟候选下通过工具能找到事实。禁止跨账号、越项目和已撤销的结果，同轮相同查询不重复请求。JSON、SSE 和审批恢复应用相同规则。

### 第三步　普通聊天自动整理保留，减少漏记和双重处理

- 明确要求保存、改正、忘记走现有工具。因指代而需要汇总时展示可确认的内容，提交成功后才提示已保存。
- 普通对话先记录允许处理的消息 ID。排除关闭写入、明确不要记、敏感内容、工具输出、外部文档和没有完成的对话。只把必要的用户原话发给抽取模型，问题类型仅辅助理解。不要把助手补出来的事实当用户证据。
- 用现有持久化队列按会话合并连续消息，按空闲或批量上限触发。允许有信息量的单轮进入判断，去掉必须出现「我」「喜欢」等词的硬门槛。单轮明确自述可以用一处直接证据，跨轮省略需要两处证据。无法确认归属时先不写。以来源和处理版本去重，避免单轮和复盘无条件重复处理。
- 保持条目简短、中文、可改可删。长期偏好与「这次」「本周」分开，临时要求仅本轮使用，有明确期限的目标可设到期时间。普通整理可能晚于下一次提问，不能承诺立即跨会话可见。界面只在有结果、需确认或用户关心失败时提示，任务详情留在管理页。

验收用成对样例。「我喝咖啡一律不加糖」和有本人语境的「咖啡一律不加糖」都能被评估。「我这次喝咖啡不加糖」、同事习惯、引用文档、知识库答案和助手猜测不写成长期偏好。「我在学法语」加「这门语言每天练半小时」能合成一条。审批拒绝和明确不要记录优先于自动整理。

### 第四步　用真实模型做同题比较，再决定默认开关

借鉴 [LongMemEval](https://arxiv.org/abs/2410.10813) 的信息提取、跨会话推理、时间推理、知识更新和证据不足时拒答五类能力。补充本项目的授权与删除、中文省略、隐式个性化、成本和延迟。项目当前没有跑完整 LongMemEval。

| 要回答的问题 | 怎样测 |
| --- | --- |
| 该记的记住了吗 | 把允许提取、已入队、抽取成功、可跨线程检索分别计数，定位在哪一步丢失 |
| 不该记的有没有写 | 单独统计临时需求、第三方事实、拒绝、删除后重现和越权。拒绝、删除复活、越权作为阻断项 |
| 为什么查不到 | 拆分模型是否发起合适查询、候选是否包含答案、最终回答是否正确引用或在证据不足时澄清 |
| 是否真的更省 | 固定问题、模型、权限、数据及工具集，比较三种策略的无关向量请求数、抽取次数、额外模型往返、输入 token 和首字延迟中位数与 P95 |

离线脚本可以隔离路由、来源、任务调度和写入行为。真实模型对中文语义的判断、实际调用率、向量召回率和线上延迟仍需另测。没有这些结果前，不能声称某个策略更快或召回更好。
