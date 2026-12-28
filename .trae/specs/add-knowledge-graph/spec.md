# 知识图谱（Neo4j + GraphRAG）接入 Spec

## Why

项目已有向量 RAG（Milvus）与长期记忆，但缺少结构化的实体关系检索能力。引入企业级知识图谱（Neo4j 图存储 + LLM 实体关系抽取 + 图谱多跳检索），补齐 GraphRAG 生态的"图"半边，让 Agent 能回答跨实体、多跳关系类问题。

## 分工约定（本次特例）

- **代码实现：用户本人完成**，遵循项目既有 PM/开发分工。
- **规格与文档：AI（PM）完成**，含本 spec、使用手册、原理讲解。
- AI 不代写业务代码；tasks.md 中代码任务的执行方标注为"用户"。

## What Changes

- 新增 Neo4j 社区版容器部署（colima Docker，参照 [milvus.sh](file:///Users/duxiao/myWorkSpace/mercuryAgent/deploy/milvus.sh) 模式），端口 127.0.0.1:7474/7687，数据卷 `mercury-neo4j-data`，`unless-stopped` 自启。
- 新增配置开关 `GRAPH_ENABLED`（默认 false）及 Neo4j 连接、抽取、检索参数（[config.py](file:///Users/duxiao/myWorkSpace/mercuryAgent/src/mercury_agent/core/config.py) + .env.example）。
- 新增 Neo4j 驱动客户端 [graph_neo4j.py](file:///Users/duxiao/myWorkSpace/mercuryAgent/src/mercury_agent/infra)（连接、健康检查、驱动生命周期，写法对齐现有 infra client）。
- 新增 LLM 实体/关系抽取模块（knowledge/ 下）：复用现有知识库文档解析切块，结构化输出实体与关系，MERGE 写入 Neo4j，实体节点与来源文档节点建立溯源边。
- 知识库入库管线挂钩子：文档入库成功后触发图谱抽取（失败不阻断向量入库，仅告警日志）。
- 新增独立 `graph_search` 工具注册进 tools registry：实体定位 → 2 跳邻居扩展 → 子图格式化为上下文文本。
- FastAPI lifespan 集成：startup 初始化驱动，finally 逆序关闭；`GRAPH_ENABLED=false` 时跳过加载（对齐知识库开关门禁模式，避免引用未注册工具导致服务起不来）。
- 日志遵循项目规范：重要方法入口/中断点打日志，Neo4j 查询语句与参数详情落日志（非大流量接口），userID 不脱敏。

## Impact

- Affected code: deploy/（新增 neo4j.sh）、core/config.py、.env.example、pyproject.toml（新增 `neo4j` 依赖）、infra/（新增 graph_neo4j.py）、knowledge/（新增 graph 抽取与写入）、tools/registry.py、main.py lifespan
- Affected specs: 无既有 spec 受影响；`add-multimodal-chat-input` 不受影响
- 约束不变：单 worker 启动、SQLite/Milvus 并发约束照旧；`.env` 密钥不进 git；不做存量知识库文档的图谱回填（仅新入库文档自动建图，如需覆盖存量可手动重新入库）

## ADDED Requirements

### Requirement: Neo4j 部署与生命周期

系统 SHALL 通过 `deploy/neo4j.sh` 脚本在 colima（profile mercury）上部署 Neo4j 5 社区版单容器，绑定回环地址，数据持久化到独立卷，容器重启策略为 unless-stopped。

#### Scenario: 脚本幂等启动
- **WHEN** 用户重复执行 `bash deploy/neo4j.sh`
- **THEN** 已存在容器不重建，未运行则启动；脚本输出容器健康状态

#### Scenario: 内存约束
- **WHEN** 容器启动
- **THEN** heap 上限 512M、page cache 256M、容器内存上限 2G，空闲内存占用约 1GB

### Requirement: 配置与开关门禁

系统 SHALL 通过 pydantic-settings 读取 `GRAPH_ENABLED`、`NEO4J_URI`、`NEO4J_USER`、`NEO4J_PASSWORD` 等字段；`GRAPH_ENABLED=false`（默认）时服务行为与现状完全一致，不加载 graph 相关代码路径与工具。

#### Scenario: 开关关闭时启动
- **WHEN** .env 设置 `GRAPH_ENABLED=false` 且无 Neo4j 容器
- **THEN** 服务正常启动，`/health/ready` 返回 ready，Agent 工具列表不含 graph_search

#### Scenario: 开关开启但 Neo4j 不可达
- **WHEN** `GRAPH_ENABLED=true` 且 Neo4j 连接失败
- **THEN** 启动阶段给出明确错误日志与业务异常（对齐记忆/知识库初始化失败的既有处理模式）

### Requirement: 文档入库自动构图

系统 SHALL 在知识库文档入库成功后，复用已切分的 chunk 调用 LLM 抽取实体（名称、类型、属性）与关系（头实体、关系类型、尾实体），以 `MERGE` 幂等写入 Neo4j，并建立实体到来源文档节点的 `MENTIONED_IN` 溯源边。

#### Scenario: 抽取幂等
- **WHEN** 同一文档重复入库或抽取重试
- **THEN** Neo4j 中不产生重复节点/边（MERGE 语义）

#### Scenario: 抽取失败不阻断
- **WHEN** LLM 抽取调用失败或结构化输出解析失败
- **THEN** 向量入库流程不受影响，记录告警日志（含 user_id、文档 id、失败原因），该文档图谱状态标记为失败可重试

#### Scenario: 文档删除联动
- **WHEN** 用户删除知识库文档
- **THEN** 先清理该文档相关的图谱边与孤儿节点，再更新文档状态（对齐"先删向量再改状态"的既有顺序约定）

### Requirement: graph_search 工具

系统 SHALL 注册独立只读工具 `graph_search` 供 Agent 调用：输入自然语言查询，内部完成实体定位（实体名索引 + 模糊匹配）→ 最多 2 跳邻居扩展 → 子图线性化为文本（实体、类型、关系、溯源文档名），返回给 Agent 拼装上下文。

#### Scenario: 多跳关系查询
- **WHEN** Agent 调用 graph_search 询问"A 与 B 通过什么关联"类问题
- **THEN** 工具返回包含路径上实体与关系的结构化文本，非空结果

#### Scenario: 查询无命中
- **WHEN** 图谱中无匹配实体
- **THEN** 返回明确的"无图谱命中"文本，不抛异常，不中断对话

### Requirement: 交付文档

AI（PM）SHALL 交付两份文档到 `/Users/duxiao/workSpace/doc/proc_doc`，命名沿用 `mercuryAgent-主题-文档类型.md`：

1. **mercuryAgent-知识图谱-使用手册.md**：面向"用明白"——环境配置、部署脚本、开关语义、入库即建图的流程、graph_search 用法、Neo4j Browser 验证方法、常见故障排查。
2. **mercuryAgent-知识图谱-原理讲解.md**：面向"理解原理"——属性图模型 vs 向量检索（Java 类比）、LLM 实体关系抽取原理、MERGE 幂等、多跳遍历、GraphRAG 混合检索架构、与本项目 Milvus/记忆流水线的关系。

并更新《mercuryAgent-项目知识树.md》第 6 节状态与下一步。

## MODIFIED Requirements

无。全部为新增能力，默认关闭，不改变既有行为。

## REMOVED Requirements

无。
