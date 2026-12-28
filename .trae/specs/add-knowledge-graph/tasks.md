# Tasks

> 分工更新（2026-12-25）：用户随后指示"按照需求文档实现"，Task 1~9 改由 AI 完成实现与验证；文档 Task 10 同为 AI。
> 顺序执行，前序任务是后序的依赖。

- [x] Task 1: Neo4j 容器部署脚本（AI 实现）
  - [x] 1.1 新增 `deploy/neo4j.sh`，复刻 milvus.sh 的 colima profile mercury / 幂等创建 / unless-stopped 模式：镜像 `neo4j:5-community`，容器名 `mercury-neo4j`，卷 `mercury-neo4j-data`，端口 `127.0.0.1:7474,7687`，env `NEO4J_server_memory_heap_max__size=512M`、`NEO4J_server_memory_pagecache_size=256M`，`--memory 2g`
  - [x] 1.2 验证：脚本重复执行幂等；`curl http://127.0.0.1:7474` 可达；Neo4j Browser 能登录
- [x] Task 2: 依赖与配置（AI 实现）
  - [x] 2.1 `pyproject.toml` 增加 `neo4j` 官方 Python 驱动依赖，`uv sync` 安装（neo4j 5.28.8）
  - [x] 2.2 core/config.py Settings 增加 `graph_enabled: bool = False`、`neo4j_uri`、`neo4j_user`、`neo4j_password`、`graph_extraction_model`、`graph_search_max_hops: int = 2`、`graph_extraction_chunk_batch` 字段
  - [x] 2.3 `.env.example` 增加图谱段落（默认关闭 + 注释说明），与 config 字段一一对应
- [x] Task 3: Neo4j 客户端（AI 实现）
  - [x] 3.1 新增 `src/mercury_agent/infra/graph_neo4j.py`：驱动连接、verify 健康检查、close() 释放；Cypher 与参数详情、方法入口/中断点打日志
- [x] Task 4: LLM 实体关系抽取模块（AI 实现）
  - [x] 4.1 新增 `src/mercury_agent/knowledge/graph_extraction.py`：chunk 批次结构化输出抽取（实体/关系），失败重试一次后标记失败
  - [x] 4.2 抽取结果经 Neo4j `MERGE` 幂等写入；建立 `(实体)-[:MENTIONED_IN]->(文档节点)` 溯源边
  - [x] 4.3 单测（tests/test_knowledge_graph.py）：结构化输出解析校验、重复建图 upsert 参数一致（MERGE 幂等语义）
- [x] Task 5: 入库管线挂钩子（AI 实现）
  - [x] 5.1 indexer 版本 ready 后触发抽取；失败仅告警不阻断向量入库；graph_jobs 状态落库（graph_jobs/graph_cleanup 新表，CREATE IF NOT EXISTS 增量无迁移）
  - [x] 5.2 文档删除：SQLite 删除后图谱直删，Neo4j 失败转 graph_cleanup 队列由索引线程补删；孤儿实体（无任何溯源边）连同关系边回收
- [x] Task 6: graph_search 工具（AI 实现）
  - [x] 6.1 只读工具注册进 ToolRegistry：实体定位 → max_hops 邻居扩展 → 子图线性化文本（含实体、关系、方向、溯源文档）
  - [x] 6.2 无命中返回明确文案不抛异常；查询与结果打日志
- [x] Task 7: lifespan 集成与开关门禁（AI 实现）
  - [x] 7.1 main.py lifespan：startup 初始化驱动并 verify（失败转 GraphUnavailableError 业务异常），finally 逆序 close（knowledge → graph → memory）
  - [x] 7.2 `GRAPH_ENABLED=false` 时跳过加载 graph 工具与客户端初始化；agent-common 声明的 graph_search 在未启用时被过滤（对齐 volcengine_search 可选工具模式）
- [x] Task 8: 端到端验证（AI 执行）
  - [x] 8.1 关闭开关冷启动 → `/health/ready` ready、工具列表 44 个无 graph_search
  - [x] 8.2 开启开关 → 上传文档 → Neo4j 7 实体/4 关系/7 溯源边；重新入库节点/边数不变（8 节点 11 边）；删除文档后 0 节点 0 边
  - [x] 8.3 graph_search 多跳查询返回路径文本与来源文档，方向正确；无命中返回明确文案
- [x] Task 9: 代码走查（AI 执行）
  - [x] 9.1 spec 场景逐条核对通过；无多 worker 引入、密钥只在 .env、ruff 全项目通过、全量 1219 测试通过
- [x] Task 10: 文档交付（AI/PM，apply 阶段执行）
  - [x] 10.1 写 `/Users/duxiao/workSpace/doc/proc_doc/mercuryAgent-知识图谱-使用手册.md`（用明白：配置、部署、开关、建图流程、工具用法、Browser 验证、故障排查）
  - [x] 10.2 写 `/Users/duxiao/workSpace/doc/proc_doc/mercuryAgent-知识图谱-原理讲解.md`（理解原理：属性图 vs 向量、LLM 抽取、MERGE、多跳遍历、GraphRAG 架构、与现有 Milvus 流水线关系）
  - [x] 10.3 更新《mercuryAgent-项目知识树.md》第 6 节状态与下一步

# Task Dependencies

- Task 2 依赖 Task 1（配置指向已部署容器）
- Task 3 依赖 Task 2（驱动依赖与配置字段）
- Task 4、Task 6 依赖 Task 3（都经由客户端执行 Cypher）
- Task 5 依赖 Task 4
- Task 7 依赖 Task 3、Task 6（生命周期聚合两者资源）
- Task 8、Task 9 依赖 Task 1–7 全部完成
- Task 10 依赖 Task 1–9 完成后编写（文档需与最终实现对齐）
