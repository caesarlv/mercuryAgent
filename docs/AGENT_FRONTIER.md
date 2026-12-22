# Agent 前沿手记 · mercuryAgent 技术方案

[打开离线图文版](AGENT_FRONTIER.html) · [主图 PNG](agent-frontier-sequence.png) · [卡片页](../src/mercury_agent/web/frontier.html)

用户想知道哪些 Agent 新能力值得花时间，最好看完就能试。产品用同一张卡片回答四个问题。**发生了什么？谁值得用？什么情况下别用？我现在怎么用？** 来源放在变化说明下方，评价和操作建议单列。用户可替换自己的任务、复制提示词、收藏或写点评。

## 1. 从一个问题到一张卡片

打开首页的「Agent 前沿」，输入“最近 7 天有什么工具能减少 Agent 误选工具？给我一个适合 Python 项目的用法”。服务沿用原有对话入口。由大模型选择查询词、检索范围、后续动作和停止时机。服务约束费用与权限，校验出处，生成可复用的结果。

```mermaid
sequenceDiagram
    autonumber
    participant U as 前沿手记
    participant A as FastAPI
    participant G as DeepAgents
    participant M as 模型
    participant T as 受限工具
    participant S as 当轮证据
    U->>A: POST /api/v1/agent/chat/stream
    A-->>U: turn_started 和 run_id
    A->>G: web-search-agent 与新 SearchRun
    G->>M: 问题、北京时间、可用工具与预算
    M-->>G: 读取 agent-frontier Skill
    G->>T: 只读已授权的 SKILL.md
    T-->>G: 选题与评价标准
    loop 根据上次观察选择下一步
        G->>M: 工具结果与剩余决策次数
        M-->>G: 选择一个或多个动作
        alt 发现动态或核实版本
            G->>T: search_frontier
            T-->>G: S1、S2 和候选摘要
        else 需要一手依据
            G->>T: read_source
            T-->>G: 原文片段及发布日期
        else 形成有依据的建议
            G->>T: save_insight
            T->>S: 验证引文与卡片字段
            T-->>G: 保存成功或退回修正
        end
        G-->>U: 经 SSE 报告工具进度
    end
    M-->>G: 结束并给出来源顺序
    G->>S: 根据日期和证据生成报告
    S-->>A: 卡片与 Markdown
    A-->>U: frontier_cards、assistant_message、turn_finished
```

图中给出一条可能路径。查一个产品可以只读一篇发布说明。查团队选型时，可并行查多家资料，遇到缺证或不同版本再补搜。具体的工具调用由模型产生，流程没有规定必须搜索几轮。应用只接受本轮已存证的卡片，忽略模型最终草稿中的任意链接或结论。

## 2. 把来源和判断分开

```mermaid
sequenceDiagram
    autonumber
    participant G as 研究 Agent
    participant W as 研究工具
    participant C as 火山搜索 MCP
    participant P as 发布页
    participant S as SearchRun
    G->>W: 公开关键词、来源组、查找天数
    W->>W: 检查敏感模式，按查询及范围去重
    W->>C: 带 ID 的 ToolCall
    C-->>W: ToolMessage 和可选 artifact
    W->>S: 过滤域名、规范 URL、分配来源号
    W-->>G: 候选标题和摘要
    G->>W: read_source，指定来源号和偏移
    W->>P: 从来源表取 HTTPS 地址，检查公网目标
    P-->>W: HTML
    W->>S: 正文和可确认的发布日期
    W-->>G: 本段正文与下一段位置
    G->>W: 保存摘要、短引、取舍和实操模板
    alt 原句匹配且字段合格
        W->>S: 绑定采集到的 URL
        W-->>G: 已收录
    else 无依据或模板缺字段
        W-->>G: 返回原因，可继续读或修改
    end
```

| 字段 | 谁负责 | 检查范围 |
| --- | --- | --- |
| 来源、日期与原文 | 读取器和当轮来源表 | 模型只能指定本轮 ID，不能自填网址或发布日期。优先读取发布时间元数据，特定 GitHub 版本页补读时间标签 |
| 变化说明 | 模型用中文解释，程序核对短引 | 引文必须在规范化正文中连续出现。短引匹配不能证明整段解释正确，建议点开原文检查 |
| 推荐程度、优势和局限 | 编辑或模型 | 分为值得试、按需用、先观望，须写明收益场景和失效条件。厂商自测只代表其测试条件 |
| 上手指引 | 模型生成，页面本地替换 | 两至四步，提示词必须包含 `{{任务}}`。可复制或带入对话草稿，用户确认后发送 |
| 个人反馈 | 用户本人 | 可撤销的有用或不适合、收藏和个人点评，和技术结论独立存储 |

日期按北京时间计算。未指定时显示近 30 天，支持“近 N 天”“近一周”“今天”“本周”“本月”。模型可用 `days=0` 查历史材料，展示时仍按用户窗口分开近期发布、背景资料与日期待核。未来日期会被拒绝。没有可信发布时间的条目不可作为“刚刚发布”的依据。

## 3. 阅读、上手和点评

```mermaid
sequenceDiagram
    autonumber
    participant U as 读者
    participant V as 对话与前沿手记
    participant A as 查新 Agent
    participant D as SQLite
    participant L as 浏览器
    U->>V: 从对话或手记发起查新
    V->>A: agent/chat/stream
    loop 每次工具调用
        A-->>V: 开始事件与调用标识
        A-->>V: 结果、原文、耗时或失败原因
        V-->>U: 原位更新，按需展开
    end
    A-->>V: 卡片预览
    A->>D: 完成后在同一事务保存会话、过程与本期卡片
    A-->>V: 完成
    U->>V: 选择某次查新
    V->>D: 分用户按页查询历史与本次过程
    D-->>V: 卡片版本与可用的活动记录
    V-->>U: 展示建议、取舍与原文
    U->>V: 填写任务，带入对话
    V-->>U: 追加到已有草稿，等待用户发送
    U->>V: 收藏或点评
    V->>L: 按用户和网址保存
```

**页面入口**　8000 端口的首页与 `/frontier` 共用一个页面。在对话和前沿手记之间切换时，保留草稿和当前阅读位置。[离线精选](../src/mercury_agent/web/frontier.html) 支持筛选、替换任务、复制和点评。查新提问会发到模型服务。替换框内容和个人点评不会自动随查新发送。

**过程回看**　两页共用 [活动面板](../src/mercury_agent/web/activity.js)。按调用标识合并开始和结束，允许并行乱序完成。折叠时统计检索次数、已读和采纳的不同来源。展开后能看关键词、原文链接、耗时与返回情况。没有读取的候选无法推断未采用的原因。新流式消息最多保留 150 条活动事件，旧记录无法补录。通用工具只保存经筛除和截断的输入输出，仍可能含有业务信息。

**保存规则**　流式查新成功且有卡片才会按用户和运行标识新增一期，列表每次加载 25 期。相同网址在总列表只出现一次，详情可切换版本。删除对话后相应过程消失，手记仍独立保存。反馈和收藏保存在当前浏览器，端口之间互不共享。清空浏览器数据不会删除服务端手记。

**开发范式**　宽泛的 AI 开发工作流问题优先收录时间窗内、能验证日期与引文的方法。最多 7 次模型决策。实时案例不足时，按网址排重后使用带原始日期的[编辑选读](../src/mercury_agent/application/development.py)补至最多三条，窗口外标作背景资料。限定只看新品时不启用这项补充。卡片中给出的工程步骤是应用建议。

**跨公司开发实践**　问“各个大厂有啥好的开发方式”时，不限发布日期。首次查询并行读取[工程案例原文](../src/mercury_agent/application/practices.py)，再由模型选取有证据的做法。按团队去重，厂商客户案例按客户区分。最多 7 次决策、2 次检索。若只返回编号或草稿且有已读原文，剩余预算允许时给一次补交机会，仍须校验引文。编辑选读标注原始日期，独立于本轮核对结果。限定时间、地区或技术栈时不补充这组通用案例。

**模型查新**　提问“最近有啥新模型”时，默认回看 30 天，最多整理 4 条发布或更新。同一公告中的多款模型合并介绍。首次搜索并行查询网页与[厂商目录](../src/mercury_agent/infra/model_releases.py)，从 Anthropic、Google、DeepSeek、OpenAI 的目录抽取站内候选，最多预读 6 篇，消耗本轮读取预算。目录请求单独限为 4 次，每次 5 秒。服务合并语言版本，按原文日期排除旧闻和日期不明的内容。引文只验证原文匹配，无法自动核实摘要中每句话的语义。标题写模型名与具体变化，摘要说明厂商、更新、用途和限制。标题、摘要和正文里的百分比必须出现在摘录中。默认盘点时，若已完成两次检索并读到至少三篇窗口内原文，后续仅开放保存工具，为撰写和修正留出时间。SSE 的 frontier_cards 事件在 preview 为 true 时只做预览，结束后按日期显示本轮结果并保存。覆盖不全时仍可阅读已核对的卡片。

**内容来源**　首批手记由人工整理，示例包括 [DeepAgents 0.7.54 的文件检索修复](https://github.com/langchain-ai/deepagents/releases/tag/deepagents%3D%3D0.7.54)、[GPT‑6.3 Astra 的持续工作模式](https://openai.com/index/introducing-gpt-6-3-astra/)和 [Anthropic 对独立评审的实践](https://www.anthropic.com/research/harness-design-long-running-apps)。卡片的取舍和提示词是应用建议，未做性能排名。实时结果由模型提炼，原句可展开查看。优先用自己手头的一项低风险任务判断是否值得继续。

## 4. 失败和停止

```mermaid
sequenceDiagram
    autonumber
    participant U as 用户
    participant V as 页面
    participant G as AgentService
    participant B as ResearchGuard
    participant T as 研究工具
    alt 搜索成功但没有结果
        T-->>G: 空列表，可继续换词
        G-->>V: 结束时说明未找到匹配内容
    else 网页不可读
        T-->>G: 标记来源不可用
        G->>B: 模型可选择其他一手来源
        B-->>G: 有限预算内继续
        G-->>V: 有证据则返回卡片，提示覆盖不完整
    else 超出预算或尝试越权
        B-->>G: 拒绝动作或使用已有卡片结束
        G-->>V: 报告限制和有效证据
    else 用户停止
        U->>V: 点击停止
        V->>G: 断开 SSE，并按 run_id 请求停止
        G->>G: 取消本进程任务
        V-->>U: 保留原有手记
    end
```

每轮最多 16 次模型决策，8 次搜索、10 次分段读取、10 次保存、3 次 Skill 读取。搜索并发 3、原文并发 4。单次搜索和读页各 8 秒，共享 90 秒模型与工具预算。重复查询也消耗尝试次数。调高图递归上限到 128 是为了容纳中间件节点，模型决策预算仍独立生效。

**安全边界**　只允许读取特定技术站点的 HTTPS 页面，检查解析结果并固定公网连接地址，禁用自动跳转。拒绝附件、过大页面和非 HTML。GitHub 只接受仓库及发布路径，arXiv 只看摘要。页面内容仍可能不可信。禁止原始 MCP、文件写入与委派，内置 read_file 限绑定的 Skill。研究 Agent 不读写 Mem0；SQLite 会话和检查点仍可能保留问题与原文片段。当前本地版没有企业身份认证，不应接收机密材料。上线前应补齐租户隔离、网络出口与留存治理。参考 [OWASP SSRF 防护](https://cheatsheetseries.owasp.org/cheatsheets/Server_Side_Request_Forgery_Prevention_Cheat_Sheet.html)及[间接提示注入防护](https://cheatsheetseries.owasp.org/cheatsheets/LLM_Prompt_Injection_Prevention_Cheat_Sheet.html)。

## 5. 源码和落地经验

| 关注点 | 入口与实现 |
| --- | --- |
| Agent 定义、Skill | [web-search-agent.toml](../agent_definitions/web-search-agent.toml) 绑定 [agent-frontier](../skills/agent-frontier/SKILL.md)。模型组织检索与追问，Skill 约定如何核实版本、比较和给出操作步骤 |
| 工具发现 | [runtime.py](../src/mercury_agent/infra/runtime.py) 复用 MCP 连接，[ToolRegistry](../src/mercury_agent/tools/registry.py) 读取模型可见的参数 Schema。通用输入 Schema 可能丢失 Query，运行时注入的 context 也不应出现在工具目录 |
| 搜索与读取 | [研究工具](../src/mercury_agent/tools/research.py) 调用[火山适配器](../src/mercury_agent/infra/volcengine_search.py)和[原文读取器](../src/mercury_agent/infra/source_reader.py)。保留带链接但无索引正文的候选，进一步请求原文 |
| 执行和证据 | [ResearchGuard](../src/mercury_agent/infra/research_runtime.py) 在工具发现和执行时分别检查权限。[SearchRun](../src/mercury_agent/application/research.py) 按轮隔离证据、去重、判断日期并生成报告 |
| 输出与反馈 | [服务层](../src/mercury_agent/application/services.py) 传递结构化卡片和进度。[前沿页面](../src/mercury_agent/web/frontier.html) 仅在收到终态后合入本轮卡片，普通聊天仍得到 Markdown 报告 |

**三个复用经验**

- [火山 MCP](https://github.com/volcengine/mcp-server/tree/main/server/mcp_server_askecho_search_infinity) 联调时出现过额外的 `result` 外层。完整 ToolCall 保留 `artifact.structured_content`。适配器兼容两种包裹结构及 JSON 内容块，并区分错误体和空列表，避免将解析失败误判为没有新闻。
- [Open Deep Research 的 supervisor_tools](https://github.com/langchain-ai/open_deep_research/blob/main/src/open_deep_research/deep_researcher.py#L216-L316) 将并发和迭代上限落在调度层。本项目也用代码限制预算，模型不依靠提示词自行记账。
- [LangExtract 的原文定位](https://github.com/google/langextract#quick-start) 展示了如何把抽取结果映射回来源。本项目先做短句精确核对。后续可补上版本快照与字符位置，并增加判断引文能否支持摘要的独立评审。

## 6. 运行、复测与已知限制

使用现有单进程服务。模型网关、火山搜索和其他启动依赖见 [README](../README.md)。本次预览在 8123 端口使用独立的 SQLite 文件和工作目录，关闭长期记忆，避免与原服务共享嵌入式数据文件。服务已在运行时无需重复启动。

```bash
MEMORY_ENABLED=false SQLITE_DB_PATH=./data/frontier/agent.sqlite3 MCP_FILESYSTEM_ROOT=./mcp_workspace/frontier \
  .venv/bin/fastapi run --host 127.0.0.1 --port 8123 src/mercury_agent/main.py
```

```bash
curl -N http://127.0.0.1:8123/api/v1/agent/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"agent_name":"web-search-agent","message":"近 7 天有哪些 Agent 工具值得 Python 团队试用？给我具体步骤和限制。"}'
```

在仓库根目录执行 `.venv/bin/python -m pytest -q`。重点看[集成测试](../tests/test_web_search.py)中的聊天和 SSE 一致性、MCP 返回结构、被拒绝的链接、日期边界、预算和伪造摘录。实际联调曾在首个原文不可读后找到[上下文工程原文](https://www.anthropic.com/research/effective-context-engineering-for-ai-agents)，产出结构化笔记的交接建议，并将它标记为背景资料。

搜索只覆盖配置的来源，不保证全网查全。动态页面、反爬限制、无法识别的日期都会影响结果。卡片中的好处和局限是编辑判断，不能替代项目内验证。试点时建议按同一批真实问题统计有用率、原文支持率、从读到复制的耗时和每条被采纳建议的成本。没有使用者反馈时不展示虚构评分。
