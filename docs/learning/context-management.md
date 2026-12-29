# 普通 Agent 如何管理长对话

用户先说“预算 500 元，只存草稿”，后来改成“预算 800 元”，再问“还有什么待办？”。最后一次模型请求需要带上新预算和原来的限制，聊天记录仍要能查到两次原话。[SQLite 重启用例](../../tests/test_context_runtime.py)检查的就是这个场景。

Mercury 的普通 Deep Agents 和 ReAct 图共用 [ModelContext](../../src/mercury_agent/connectors/context_window.py)。它将 [LangGraph 的线程持久化](https://docs.langchain.com/oss/python/langgraph/persistence)与 [LangChain 的临时模型上下文](https://docs.langchain.com/oss/python/langchain/context-engineering)分开处理。专用知识库问答有独立的检索和历史管理流程。

## 一次提问如何往返

```mermaid
sequenceDiagram
    participant A as 应用服务
    participant G as LangGraph State
    participant D as Checkpointer
    participant V as 模型视图
    participant S as 摘要模型
    participant M as 主模型
    participant T as 工具
    A->>G: 提交新问题或审批决定
    G->>D: 按内部 thread_id 读取
    D-->>G: 消息、摘要进度、任务记录与中断
    loop 每次主模型推理前
        G->>V: 原始消息、当前提示和已授权工具
        V->>V: 校验摘要前缀，计算输入预算，缩短工具正文
        opt 有需要压缩的旧轮次
            V->>S: 上次有效摘要、任务记录和新增历史文本
            alt 通过校验
                S-->>V: 新摘要和任务记录
                V->>V: 推进覆盖进度
            else 超时、空回复或结构校验失败
                V->>V: 保留最后成功进度，尽量放回未覆盖的原文
            end
        end
        V->>V: 保护近期原话，注入能放下的摘要，复核总量
        V->>M: 系统提示、可用摘要、近期完整轮次、当前轮和工具定义
        M-->>V: 回答或工具调用
        V-->>G: AIMessage 和变更的私有字段
        G->>D: 保存模型步骤
        alt 需要工具
            opt 需要审批
                G-->>A: 暂停并返回审批请求
                A->>G: 从原线程恢复
            end
            G->>T: 复核权限后执行获准的调用
            T-->>G: ToolMessage 或大结果预览和引用
            G->>D: 保存工具步骤
        else 已完成
            G-->>A: 最终回答与本次运行统计
        end
    end
```

图中省略了流式分片。每次工具返回后都会重建视图。如果缩短工具正文后仍放不下当前问题、系统约束和必要的调用信息，服务在请求主模型前返回 `context_window_exceeded`。模型服务明确报告窗口溢出也映射到这一错误。此时应缩短问题、减少附件或缩小查询范围。

## 哪些数据会留下

| 位置 | 内容与生命周期 |
| --- | --- |
| 线程的 `messages` | 原始问答、工具调用及已入图的结果。裁剪只改变发给模型的副本。大结果在入图前就已转成预览和引用，详见[分页规则](connectors.md#工具发现和大结果分页)。 |
| 私有字段 `context_summary` | 摘要正文、完整覆盖的消息数 `count`、下一条消息的字符偏移 `offset` 和前缀指纹。消息被改写或分支不匹配时，过期摘要失效。 |
| 私有字段 `task_state` | 目标 `goal`，以及约束、决定、事实、进展、产物、待确认事项和下一步，对应 `constraints`、`decisions`、`facts`、`progress`、`artifacts`、`pending`、`next_steps`。 |
| 单次运行 | 当前身份、检索到的个人记忆、当轮图像和用量计数。运行时按需拼装提示，历史摘要只作背景参考，不能授予工具权限。 |

[应用服务](../../src/mercury_agent/application/services.py)按工作区内的用户、Agent、上下文版本和会话区分线程。主模型返回后，中间件用 `ExtendedModelResponse` 携带 `Command(update=...)`，让图在保存消息时一并保存更新的私有字段。重启后可从 SQLite 或 MySQL 恢复。旧版 `context-summaries/*.json` 保留原样，不读取、不回填。首次需要压缩时从现有图消息生成摘要。保留历史意味着 checkpoint 存储仍会随会话增长。

[运行时工厂](../../src/mercury_agent/infra/runtime_factories.py)替换了 Deep Agents 主图的默认摘要层，避免一段历史被两套策略重复压缩。内建 `task` 工具的 `general-purpose` 子代理仍使用 [Deep Agents 原生上下文管理](https://docs.langchain.com/oss/python/deepagents/context-engineering)，独立处理子任务。通过 Mercury 创建的私有子 Agent 则由项目工厂单独构建，使用自己的任务输入。

## 预算和触发顺序

[窗口计算](../../src/mercury_agent/connectors/context_tokens.py)取当前模型 `profile.max_input_tokens` 和 `CONTEXT_WINDOW_TOKENS` 中较小的有效值。两者都缺失时按 32,768 计算。输入预算为窗口的 95% 向下取整后减去输出预留，最低为零。`CONTEXT_OUTPUT_RESERVE_TOKENS` 默认取窗口四分之一和 4,096 中的较小值。模型显式指定的更大输出上限也会预留。

每次推理按以下顺序分配空间。阈值是 Mercury 的[配置默认值](../../src/mercury_agent/connectors/config.py)。

1. **先留当前轮。** 计入系统提示、记忆、技能目录、当前消息、调用参数、可用工具定义和触发收尾时的指令。工具正文默认共 18,000 字符，优先最近的结果。输入估算使用 LangChain 的近似计数，对中文等非 ASCII 文本做修正，每张图片按 1,024 token 估算。
2. **先缩短历史工具结果。** 预计占用达到输入预算的 50%，或可见历史正文超过 `HISTORY_CONTEXT_CHARS`（默认 32,000）时，超过 256 字符的成功历史工具结果改用引用或占位提示。保留调用和结果的配对。
3. **选择需要摘要的旧轮次。** 缩短后仍达到 `CONTEXT_SUMMARY_TRIGGER=0.85` 时，按 `CONTEXT_SUMMARY_TARGET=0.55` 选取近期原文，为后续工具循环留出空间。历史字符上限也能触发压缩。
4. **保护近期更正。** 先为 55% 目标范围内尚未被摘要覆盖的近期完整轮次留出空间，再尝试放入摘要和完整任务记录。放不下时依次尝试仅摘要、摘要前缀、无摘要。剩余空间从近到远补入完整轮次，最后按输入预算复核总量。

阶段压缩默认开启（`CONTEXT_PHASE_ENABLED=true`）。只有在第 2 步出现预算压力时，才检查上一轮是否已交付知识库、私有 Agent 或内建 `task` 的委派结果，或已成功调用工具至少三次（不计 `search_tools`）。满足任一条件且上一轮已经作答，新一轮就可把剩余历史一起压缩。审批恢复和轮内工具循环不会触发阶段切换。

## 摘要失败后怎样继续

[ContextCompactor](../../src/mercury_agent/connectors/context_summary.py)只发送历史消息中的文本和工具名，不附带系统提示原文、图片、工具调用参数或 `artifact`。服务默认用 `OPENAI_MODEL` 生成摘要，可用 `CONTEXT_SUMMARY_MODEL` 单独指定。每次压缩最多处理三批，每批新增历史最多 12,000 字符，还要满足摘要模型自己的输入预算。各批共享 `CONTEXT_SUMMARY_TIMEOUT_SECONDS`（默认 20 秒）。

摘要模型应返回 `summary` 和完整的 `task_state`，新更正替换旧值。`CONTEXT_SUMMARY_CHARS` 默认为 1,600，分别限制摘要正文和序列化后的任务记录。兼容网关只返回普通文本时，保留正文并清空旧任务字段。空回复、无效结构或超时都不推进失败批次的游标。本次运行后续工具步骤跳过再次压缩，下次运行可从最后成功位置继续。关闭 `CONTEXT_SUMMARY_ENABLED` 后仍执行预算裁剪。

## 怎样核对效果

普通接口返回 `token_usage`，流式接口发送同名 SSE 事件。摘要请求标记为 `nostream` 和 `lc_source=summarization`，[事件映射](../../src/mercury_agent/application/services.py)过滤内部摘要的分片和终态。聊天页把末次输入估算与本次累计上报的用量分开展示。

| 字段 | 如何解读 |
| --- | --- |
| `context_estimated_tokens` / `context_budget_tokens` | 末次主模型请求的输入估算和可用预算。实际分词及计费以供应商为准。 |
| `context_dropped_messages` / `context_summary_covered_messages` | 末次视图移出的消息数和摘要完整覆盖的消息数。压缩失败或只完成部分批次时，两者可能不同。 |
| `context_masked_tool_results` | 末次模型视图中仍保留但正文被缩短或替换的工具结果数。 |
| `context_summary_chars` | 末次实际注入的摘要及任务记录字符数。复用旧摘要时也可能大于零。 |
| `context_summary_calls`、`context_summary_failures`、`context_phase_compactions` | 本次运行的摘要调用、失败及成功阶段压缩次数。 |
| `context_summary_input_tokens`、`context_summary_output_tokens` | 摘要模型上报的用量，单独累计。 |
| `total_tokens`、`reported_model_calls`、`model_calls` | 主模型累计上报用量、上报次数和调用次数。可选的 `cache_read_tokens` 与 `cache_creation_tokens` 属于输入明细，不能再加一次。 |

按[离线评测说明](../../eval/context/README.md)复现 24 轮对话、预算更正、并行工具、审批恢复和跨线程隔离。脚本模型可验证实际请求与保存的图状态，真实摘要质量仍需结合业务样本评估。
