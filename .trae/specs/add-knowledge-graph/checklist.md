# Checklist

> 2026-12-25 验证完毕：代码由 AI 实现并逐项验证通过（证据见 tasks.md Task 8/9 与下述验证方式）。

- [x] `deploy/neo4j.sh` 幂等可重复执行，容器 unless-stopped，内存约束（heap 512M / pagecache 256M / 容器 2G）生效（docker inspect: 2147483648 / unless-stopped；启动日志确认 heap/pagecache 配置被读取）
- [x] `GRAPH_ENABLED=false`（默认）时服务启动行为与现状完全一致：`/health/ready` ready、工具列表 44 个不含 graph_search
- [x] `GRAPH_ENABLED=true` 且容器就绪时，lifespan 初始化驱动，finally 逆序关闭（knowledge → graph → memory）
- [x] `GRAPH_ENABLED=true` 但 Neo4j 不可达时，启动转 GraphUnavailableError 业务异常（verify + 明确错误日志），不静默降级
- [x] 知识库文档入库成功后自动触发图谱抽取；抽取失败不阻断向量入库（单测：版本仍 ready、graph_jobs=failed），告警日志含 actor/doc/原因
- [x] 同一文档重复入库/抽取重试后，Neo4j 无重复节点与边（E2E：重建前后 8 节点 11 边不变）
- [x] 实体节点带 `MENTIONED_IN` 溯源边指向文档节点（E2E 查询 7 条溯源边）
- [x] 删除文档时清图谱边与孤儿节点（无任何溯源边的实体连同关系边回收，E2E 删除后 0 节点 0 边）；Neo4j 失败转 graph_cleanup 队列由索引线程补删（单测覆盖）
- [x] `graph_search` 多跳查询返回含实体与关系的结构化文本（含方向与来源文档）；无命中时返回明确文案，不抛异常不中断对话（E2E + 单测）
- [x] Neo4j 查询语句与参数详情、重要方法入口/中断点日志齐全（graph_neo4j/graph_extraction/graph_search/indexer 均按规范打点）；userID/actor 不脱敏
- [x] 单 worker 启动约束未被破坏（未引入任何多 worker 配置）；Neo4j 密码只存在于 .env 与部署默认值，未进任何 git 追踪文件（全项目 grep 验证）
- [x] 单测通过（tests/test_knowledge_graph.py 14 条：结构化输出解析、重复建图参数一致、失败重试、线性化方向、索引挂钩、清理队列）；ruff 全项目通过；全量套件 1219 passed
- [x] 使用手册、原理讲解两份文档落 `/Users/duxiao/workSpace/doc/proc_doc`，命名符合 `mercuryAgent-知识图谱-*.md` 规范
- [x] 《mercuryAgent-项目知识树.md》第 6 节已更新状态与下一步
