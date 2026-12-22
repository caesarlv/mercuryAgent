# mercuryAgent 内部知识库 — 业务点全量梳理

| 项 | 内容 |
|---|---|
| 配套文档 | mercuryAgent-内部IT知识库问答-PRD-v1.0.md（概览），本文为实现级拆解 |
| 范围修正 | 按评审意见：**PDF/Word 解析升入 P0**，不再推 P1 |
| 用途 | 每个业务点（BP-xx）= 一个可独立开发、独立验收的最小单元；按编号顺序实现即可 |
| 读者 | 实现该功能的开发（你本人） |

> 阅读方法：每个业务点都给出【做什么 / 处理规则 / 边界与异常 / 验收 / 落地位置】五段。
> 边界与异常是重点，漏掉任何一条，验收用例就会打回来。

---

## 0. 业务域总览

```
┌─ A 入库域 ──────── BP-01 ~ BP-08
├─ B 文档管理域 ──── BP-09 ~ BP-12
├─ C 检索域 ──────── BP-13 ~ BP-15
├─ D Agent 问答域 ── BP-16 ~ BP-19
├─ E 配置域 ──────── BP-20 ~ BP-21
└─ F 横切约束 ─────── BP-22 ~ BP-24
```

落地分层（对齐项目现有结构，不新起炉灶）：

| 层 | 新增内容 |
|---|---|
| api/v1/routes/ | kb.py：入库、文件上传、列表、详情、删除 |
| application/ | KnowledgeService（业务用例，风格对齐 LocalDataService） |
| infra/ | kb_vector.py（Milvus collection 装配）+ kb_parser.py（PDF/Word 解析） |
| tools/ | kb_search.py（@tool，注册进 ToolRegistry） |
| agent_definitions/ | it-helpdesk.toml |
| core/config.py | kb_* 配置项 |

---

## A. 入库域

### BP-01 文本直传入库

- **做什么**：`POST /api/v1/kb/documents`，body 含 title、content、category（默认 general）、source_url（可空）。
- **处理规则**：
  1. title 唯一校验（见 BP-05）。
  2. content 非空且去空白后 ≥ 10 字，否则 422。
  3. 入库流水线：切分（BP-06）→ 向量化（BP-07）→ 落元数据（BP-08）。
  4. 返回 doc_id、chunk 数。
- **边界与异常**：content 全是空白字符；title 超 200 字符（截断或 422，选 422）；category 未做枚举限制（本期任意字符串，前端传什么存什么）。
- **验收**：上传《VPN 远程接入指南》→ 200，返回 doc_id 与 chunk_count ≥ 3。
- **落地位置**：api/v1/routes/kb.py + application/KnowledgeService。

### BP-02 PDF 文件上传解析（P0，评审新增）

- **做什么**：`POST /api/v1/kb/documents/file`，multipart，file 字段接收 `.pdf`。
- **处理规则**：
  1. 大小限制 10MB，超限 413。
  2. `pypdf` 逐页提取 `page.extract_text()`，按页拼接，页与页之间加 `\n\n`。
  3. title 缺省 = 文件名去扩展名。
  4. 解析产物走 BP-06 起的统一流水线（与文本直传同一条，禁止分支逻辑）。
- **边界与异常**：
  - 扫描件（无文字层）→ extract_text 全空 → 422，提示"该文件无文本内容，请换文字版或手动录入"。
  - 加密 PDF → pypdf 抛异常 → 422 "无法解析加密 PDF"。
  - 扩展名是 .pdf 但内容不是 PDF → 解析异常兜底 422 "文件损坏或格式不符"。
  - 部分页有文字部分没有 → 只要有整体文本就入库，不因个别空页失败。
- **验收**：传一个真实文字版 PDF → 200 + chunk 正常；传一张转成 PDF 的图片 → 422。
- **落地位置**：infra/kb_parser.py。

### BP-03 Word(.docx) 文件解析（P0，评审新增）

- **做什么**：同 BP-02 接口，file 为 `.docx`。
- **处理规则**：
  1. `python-docx` 遍历 `document.paragraphs` 取 `paragraph.text`。
  2. 遍历 `document.tables`，逐行逐单元格取文本（表格信息是报销标准、审批矩阵的核心载体，漏表=检索质量事故）。
  3. 段落顺序按文档流：python-docx 的 paragraphs 与 tables 交错顺序需用 body 元素遍历（`document.element.body`），否则表格文本会整体漂移到段落后面，顺序错乱。
- **边界与异常**：
  - `.doc`（老格式）python-docx 不支持 → 422 提示"请另存为 .docx 后上传"。
  - 空 docx → 422 同 BP-02 规则。
  - 图片型 docx（正文全是图）→ 文本为空 → 422。
- **验收**：上传含段落+表格的报销制度 docx → 表格中"交通报销标准"内容能被后续检索命中。
- **落地位置**：infra/kb_parser.py。

### BP-04 md/txt 文件上传

- **做什么**：同接口接收 `.md`/`.txt`，按 UTF-8 读入即得 content，等价文本直传。
- **边界与异常**：GBK 编码 txt → `UnicodeDecodeError` → 兜底尝试 GBK 再失败则 422 "无法识别文本编码"（真实企业老文档大量 GBK，此点不做会直接翻车）。
- **验收**：传 GBK 编码 txt 正常入库。
- **落地位置**：infra/kb_parser.py。

### BP-05 标题唯一性

- **规则**：title 在未删除文档中唯一；重名返回 409（复用 ResourceConflictError）。
- **边界**：与已软删文档同名 → 允许（软删不算占用）。
- **验收**：重复上传同名 → 409；删除后同名再传 → 201。

### BP-06 切分策略

- **规则**：
  1. 优先按 Markdown 标题层级切（`#`/`##`/`###`）；PDF/docx 无标题概念，按段落（连续非空行）聚合。
  2. 单块目标 300~800 字：不足 300 并入相邻块；超 800 在段落边界二次切。
  3. **每个 chunk 前置上下文头**：`【文档：{title}｜章节：{最近标题}】`——不带标题的裸段落是检索命中率的第一杀手。
  4. chunk 至少 1 条：整篇无结构文本兜底切成单块或按 800 均分。
- **边界**：全文不足 300 字 → 单块入库；表格类内容（BP-03）整表为一块不拆散（拆散行列关系就没了）。
- **验收**：抽查向量库 payload，每块含上下文头；块长分布落在 [200, 900]。

### BP-07 向量化

- **规则**：
  1. embedding 复用 ARK key 与 `memory_embedder_model` 同款模型/维度（2048），不新增密钥。
  2. 文档块向量化接口用法参考现有 VolcengineArkEmbeddings 的 embed_documents 通道（知识入库用非 query 指令）。
  3. Milvus Lite 独立 collection `kb_chunks`（不动 Mem0 的 `mercury_agent_memories`），fields：doc_id、chunk_index、title、category、text。
- **边界与异常**：ARK 调用失败 → 文档状态置 `embedding_failed`，返回 502，错误带堆栈打日志；不做自动重试（人工重传即可，本期不做重试队列）。
- **验收**：入库后 Milvus collection 中可查到对应 doc_id 的向量记录，维度 2048。

### BP-08 入库一致性（状态机）

- **规则**：文档状态机 `pending_embedding → active / embedding_failed`；顺序：
  1. 先写元数据（pending_embedding）。
  2. 向量化+写 Milvus 成功 → 状态置 active，回填 chunk_count。
  3. 失败 → 置 embedding_failed，**并清理已写入的部分向量**（按 doc_id 表达式删除，防止半入库的脏块被检索到——半截文档比没有文档更害人）。
- **边界**：进程在第 2 步中途被杀 → 残留 pending_embedding 孤儿数据；本期不做自动清扫，管理列表里可见该状态即可（P1 再做重试按钮）。
- **验收**：人为配错 ARK key 入库 → 返回 502、库里状态 embedding_failed、Milvus 无该 doc_id 向量。

### BP-25 文件大小与类型统一校验（横切入库）

- **规则**：允许扩展名白名单 `.pdf/.docx/.md/.txt`；大小 ≤ 10MB；白名单外 422。白名单集中在常量，方便后续加 `.pptx`（P1）。

---

## B. 文档管理域

### BP-09 列表

- **做什么**：`GET /api/v1/kb/documents`，分页（limit/offset，风格对齐现有会话列表），返回 id、title、category、status、chunk_count、created_at。
- **规则**：支持 status 过滤（active/deleted/embedding_failed 全量可见——embedding_failed 必须可见，否则失败文档凭空消失）；按 created_at 倒序。
- **边界**：空库返回空列表不报错。

### BP-10 详情

- **做什么**：`GET /api/v1/kb/documents/{doc_id}`，含原文 content。
- **边界**：不存在 → 404（复用 ResourceNotFoundError）；软删文档查详情 → 可查（管理员要看下线内容），但响应带 status=deleted。

### BP-11 软删 + 向量同步清理

- **做什么**：`DELETE /api/v1/kb/documents/{doc_id}`。
- **规则**：
  1. 元数据状态置 deleted（保留原文，审计需要）。
  2. **同步物理删除该 doc_id 全部向量**。
  3. 顺序：**先删向量，成功后再置状态**——反过来会出现"状态已删但向量还能被检索命中"的窗口。
  4. 删向量失败 → 整体回滚，返回 502，文档保持 active。
- **验收**：删除《打印机排障》→ 再问打印机问题 → kb_search 无命中 → Agent 走拒答（BP-18）。

### BP-12 文档更新（P1，本期明确不做）

- 列出目的：防止实现时"顺手"做版本管理。同 title 重新上传 = 409，本期没有更新语义，只有删了重传。

---

## C. 检索域

### BP-13 kb_search 工具契约（核心交付物）

- **做什么**：`tools/kb_search.py`，`@tool` 写法对齐 word_count.py，`register_python` 注册进 ToolRegistry。
- **入参**：query: str（必填）；category: str（可选，限定分类）。
- **出参**（结构化文本，供 LLM 阅读）：

```
命中 3 条：
[1] 来源：《VPN 远程接入指南》 相似度：0.83
--- 片段原文 ---
...
[2] ...
```

- **规则**：
  1. top_k 默认 5（配置 KB_SEARCH_TOP_K）。
  2. 相似度阈值 KB_SCORE_THRESHOLD，默认 0.5；全部低于阈值 → 返回固定标记 `KB_NO_RESULT`。
  3. 命中块去重：同一文档多块命中时最多保留 3 块，防单文档刷屏。
  4. **工具描述必须写清触发时机**：涉及公司制度、操作流程、配置步骤、报销标准 → 先调本工具；这是模型行为质量的根。
- **验收**：`GET /api/v1/tools` 可见 kb_search；含入参 schema。

### BP-14 检索质量兜底

- **规则**：query 向量化用 query 指令通道（同款 embedder 的 embed_query）；检索前 query 规整化：去首尾空白、超长截断 2000 字。
- **边界**：KB_ENABLED=false 或 ARK 异常时工具行为 → 返回 `KB_NO_RESULT` 并在文本尾部附 `（知识库暂不可用）`，**工具不许抛异常打断对话**（Agent 问答可用性优先于知识库可用性）。

### BP-15 检索可观测

- **规则**：每次 kb_search 打日志：query、命中条数、top1 分数、命中文档 id 列表、耗时；失败打堆栈。userID 不脱敏（遵守团队日志规范）。

---

## D. Agent 问答域

### BP-16 it-helpdesk Agent 定义

- **做什么**：`agent_definitions/it-helpdesk.toml`，结构对齐 learning-agent.toml。
- **规则**：
  - runtime_type = "deepagents"，model 沿用现有配置模型。
  - tool_names = ["kb_search"]（P1 再合并 filesystem 等工具，本期最小集，行为可控）。
  - loader 会强制校验：至少存在默认 Agent；新 TOML 结构错误启动即报 AgentDefinitionLoadError。
- **system prompt 必须包含的四条规则**（BP-17~19 的模型侧约束）：
  1. 内部知识问题先调 kb_search。
  2. 命中 → 回答并标注来源文档标题。
  3. 返回 KB_NO_RESULT → 固定拒答话术，禁止编造任何流程、数值、链接。
  4. 通用技术常识（不依赖公司内部信息）可直接回答。
- **验收**：Agent 列表接口出现 it-helpdesk；对话接口（SSE）能正常出事件流。

### BP-17 引用来源规范

- **规则**：命中回答末尾必须列 `参考来源：《xxx》`；多文档命中全列。
- **验收**：问"出差在家怎么连公司内网" → 回答含 VPN 步骤 + 《VPN 远程接入指南》字样。

### BP-18 拒答规范

- **规则**：固定话术："知识库暂无相关内容，建议提交 IT 工单或咨询 IT 服务台"；回答中不得出现具体步骤、数字、人名、链接。
- **验收**：问知识库里不存在的问题 → 命中拒答话术；抽 30 条无答案问题编造率 ≤ 10%。

### BP-19 KB_ENABLED=false 降级

- **规则**：
  1. 配置关闭 → kb_search 不注册进 ToolRegistry。
  2. **联动约束**：此时 it-helpdesk.toml 里 tool_names 引用了 kb_search → loader 的 resolve 会抛"引用未注册工具"导致**整个服务启动失败**。必须二选一处理：
     - 方案 1（推荐）：KB_ENABLED=false 时跳过加载 it-helpdesk agent 定义本身。
     - 方案 2：定义两个 agent 变体。
  - 这个联动是实现时最容易踩的坑，提前写死决策：**方案 1**。
- **验收**：KB_ENABLED=false 启动 → 服务正常、/health/ready 通过、agents 列表无 it-helpdesk、其他 Agent 不受影响。

---

## E. 配置域

### BP-20 kb_* 配置项

| 变量 | 默认 | 说明 |
|---|---|---|
| KB_ENABLED | true | 关闭后不装配 KB 服务与 agent |
| KB_COLLECTION_NAME | kb_chunks | |
| KB_SEARCH_TOP_K | 5 | |
| KB_SCORE_THRESHOLD | 0.5 | |
| KB_CHUNK_MAX_CHARS | 800 | 切块上限 |
| KB_FILE_MAX_MB | 10 | 上传大小限制 |

- **规则**：走 pydantic-settings + .env，风格对齐 memory_* 字段；改后重启生效。

### BP-21 密钥依赖

- **规则**：KB embedding 复用 ARK_API_KEY；KB_ENABLED=true 且 ARK key 缺失时启动行为：**fail fast 报配置错误**（对齐 Mem0 现状，不做静默降级——静默降级的知识库会让拒答验收永远通不过）。

---

## F. 横切约束（全点适用）

### BP-22 数据访问约束

- SQLite 全部单表查询，禁止联表；删除时按 doc_id 分别操作两表（SQLite 元数据 + Milvus 表达式删除），不引入事务外键。

### BP-23 错误与日志

- 业务异常翻译为项目 ApplicationError 体系（新增 KbParseError 422 / 复用 ResourceConflictError 409 / ResourceNotFoundError 404），API 层统一响应，风格对齐 error_handlers 现有注册方式。
- 入库、删除、kb_search 入口与结果必须打日志；重要失败带堆栈；userID 不脱敏。

### BP-24 依赖引入

- `uv add pypdf python-docx`（装依赖走清华镜像 UV_DEFAULT_INDEX）。
- 禁止为 PDF/Word 引入 markitdown 这类重依赖（两个纯 Python 轻库够用，控制依赖面）。

---

## 实现顺序建议（依赖关系）

```
BP-20/21 配置 → BP-24 依赖
      ↓
BP-06/07/08 切分+向量+状态机（核心流水线）
      ↓
BP-01 文本直传 → BP-05/09/10/11 管理接口
      ↓
BP-02/03/04/25 文件解析（依赖统一流水线就绪）
      ↓
BP-13/14/15 kb_search 工具
      ↓
BP-16~19 Agent 接入 → 端到端验收
```

## 端到端验收用例（终验，全过才算完）

1. 文本直传 VPN 指南 → 问 VPN → 带来源回答（BP-01/13/17）
2. 上传含表格的报销 docx → 问报销标准 → 命中表格内容（BP-03/06）
3. 传扫描版 PDF → 422（BP-02）
4. 传 GBK txt → 入库成功（BP-04）
5. 删除文档后同问题 → 拒答（BP-11/18）
6. 问无答案问题 → 拒答话术、无编造（BP-18）
7. KB_ENABLED=false → 服务起、无 it-helpdesk（BP-19）
8. 同名重复上传 → 409（BP-05）
9. ARK key 配错入库 → 502、状态 embedding_failed、无脏向量（BP-07/08）
10. `/docs` 可见 5 个新接口、`/tools` 可见 kb_search（BP-13）
