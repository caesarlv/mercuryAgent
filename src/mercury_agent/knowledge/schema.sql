PRAGMA journal_mode = WAL;
CREATE TABLE IF NOT EXISTS bases (
    id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, owner TEXT NOT NULL,
    name TEXT NOT NULL, description TEXT NOT NULL, created_at TEXT NOT NULL,
    UNIQUE(tenant_id, name)
);
CREATE TABLE IF NOT EXISTS members (
    kb_id TEXT REFERENCES bases ON DELETE CASCADE,
    user_id TEXT NOT NULL, access TEXT NOT NULL CHECK(access IN ('read','write')),
    PRIMARY KEY(kb_id, user_id)
);
CREATE TABLE IF NOT EXISTS agent_libraries (
    agent_name TEXT PRIMARY KEY NOT NULL,
    kb_id TEXT UNIQUE NOT NULL REFERENCES bases(id) ON DELETE CASCADE,
    enabled INTEGER NOT NULL CHECK(enabled IN (0,1))
);
-- 仅约束用户在指定库中授权的问答。人对库的权限仍由 owner、members 和租户共同限定。
CREATE TABLE IF NOT EXISTS agent_access (
    kb_id TEXT NOT NULL REFERENCES bases(id) ON DELETE CASCADE,
    agent_name TEXT NOT NULL,
    enabled INTEGER NOT NULL CHECK(enabled IN (0,1)),
    PRIMARY KEY(kb_id, agent_name)
);
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY, kb_id TEXT NOT NULL REFERENCES bases ON DELETE CASCADE,
    filename TEXT NOT NULL, active_version INTEGER, updated_at TEXT NOT NULL,
    UNIQUE(kb_id, filename)
);
-- 字段定义属于库。退回自由维度时保留 revision，防止旧配置覆盖新设置。
CREATE TABLE IF NOT EXISTS field_schemas (
    kb_id TEXT PRIMARY KEY NOT NULL REFERENCES bases(id) ON DELETE CASCADE,
    fields TEXT NOT NULL CHECK(json_valid(fields) AND json_type(fields)='array'),
    revision INTEGER NOT NULL CHECK(revision>0)
);
-- 适用范围属于逻辑文档。清空后保留 revision，避免旧标签页覆盖较新的修改。
CREATE TABLE IF NOT EXISTS document_metadata (
    doc_id TEXT PRIMARY KEY NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    dimensions TEXT NOT NULL CHECK(json_valid(dimensions) AND json_type(dimensions)='object'),
    valid_from TEXT, valid_to TEXT,
    revision INTEGER NOT NULL CHECK(revision>0),
    CHECK(valid_from IS NULL OR valid_to IS NULL OR valid_from<=valid_to)
);
-- 版本本身就是持久化索引任务。只有 active_version 指向的完整切片集合参与搜索。
CREATE TABLE IF NOT EXISTS versions (
    job_id TEXT PRIMARY KEY, document_id TEXT NOT NULL REFERENCES documents ON DELETE CASCADE,
    version INTEGER NOT NULL, status TEXT NOT NULL, error TEXT,
    payload BLOB NOT NULL, sha256 TEXT NOT NULL, tags TEXT NOT NULL,
    chunk_size INTEGER NOT NULL, overlap INTEGER NOT NULL, chunk_count INTEGER NOT NULL DEFAULT 0,
    embedding_model TEXT NOT NULL, actor TEXT NOT NULL, created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL, UNIQUE(document_id, version)
);
CREATE INDEX IF NOT EXISTS job_queue ON versions(status, created_at);
-- 章节与版本绑定。全量清空后仍保留乐观锁版本号，重新索引产生的新 job 不继承旧标注。
CREATE TABLE IF NOT EXISTS section_scope_revisions (
    job_id TEXT PRIMARY KEY NOT NULL REFERENCES versions(job_id) ON DELETE CASCADE,
    revision INTEGER NOT NULL CHECK(revision>0)
);
CREATE TABLE IF NOT EXISTS section_scopes (
    job_id TEXT NOT NULL REFERENCES section_scope_revisions(job_id) ON DELETE CASCADE,
    section TEXT NOT NULL CHECK(length(section)>0),
    dimensions TEXT NOT NULL CHECK(json_valid(dimensions) AND json_type(dimensions)='object'),
    PRIMARY KEY(job_id, section)
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY, job_id TEXT NOT NULL REFERENCES versions ON DELETE CASCADE,
    position INTEGER NOT NULL, section TEXT NOT NULL, page INTEGER,
    text TEXT NOT NULL, vector BLOB NOT NULL, UNIQUE(job_id, position)
);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY, tenant_id TEXT NOT NULL, actor TEXT NOT NULL, kb_id TEXT NOT NULL,
    action TEXT NOT NULL, target TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS audit_scope ON audit(tenant_id,kb_id,id);
CREATE TABLE IF NOT EXISTS answers (
    id TEXT PRIMARY KEY, kb_id TEXT NOT NULL REFERENCES bases ON DELETE CASCADE, actor TEXT NOT NULL,
    query_hash TEXT NOT NULL, model TEXT NOT NULL, grounded INTEGER NOT NULL, evidence TEXT NOT NULL,
    elapsed_ms INTEGER NOT NULL, helpful INTEGER, comment TEXT, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS evaluations (
    id TEXT PRIMARY KEY, kb_id TEXT NOT NULL REFERENCES bases ON DELETE CASCADE, actor TEXT NOT NULL,
    settings TEXT NOT NULL, result TEXT NOT NULL, created_at TEXT NOT NULL
);

-- SQLite 是可见版本的唯一权威，Milvus 仅持有可重建的向量投影。
CREATE TABLE IF NOT EXISTS vector_cleanup (
    job_id TEXT PRIMARY KEY, kb_id TEXT NOT NULL, queued_at TEXT NOT NULL
);
-- 知识图谱构建状态：每个版本一条。group_id 记录本版写入的图组，失败可重试。
CREATE TABLE IF NOT EXISTS graph_jobs (
    job_id TEXT PRIMARY KEY REFERENCES versions(job_id) ON DELETE CASCADE,
    status TEXT NOT NULL, entity_count INTEGER NOT NULL DEFAULT 0,
    relation_count INTEGER NOT NULL DEFAULT 0, error TEXT, updated_at TEXT NOT NULL,
    group_id TEXT
);
-- 图组：按租户、知识库、相同访问权限与适用范围划分成员，组 ID 由服务端生成。
CREATE TABLE IF NOT EXISTS graph_groups (
    group_id TEXT PRIMARY KEY,
    kb_id TEXT NOT NULL REFERENCES bases(id) ON DELETE CASCADE,
    group_key TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('building','active','retired')),
    created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS graph_group_latest ON graph_groups(kb_id,group_key,status);
-- episode 溯源映射：Graphiti 的 episode 回指具体版本与切片，是检索核验与清理的唯一桥梁。
CREATE TABLE IF NOT EXISTS graph_episodes (
    episode_uuid TEXT PRIMARY KEY,
    group_id TEXT NOT NULL,
    job_id TEXT NOT NULL REFERENCES versions(job_id) ON DELETE CASCADE,
    chunk_id TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS graph_episode_job ON graph_episodes(job_id);
CREATE INDEX IF NOT EXISTS graph_episode_group ON graph_episodes(group_id);
-- Neo4j episode 删除的兜底队列；换组或删文档时先登记，索引线程串行补删。
CREATE TABLE IF NOT EXISTS graph_cleanup (
    episode_uuid TEXT PRIMARY KEY, group_id TEXT NOT NULL,
    kb_id TEXT NOT NULL, queued_at TEXT NOT NULL
);
-- 单条事实审核只改变一个切片的投影：登记后由索引线程原地重投影该段。
CREATE TABLE IF NOT EXISTS graph_repairs (
    job TEXT NOT NULL REFERENCES versions(job_id) ON DELETE CASCADE,
    chunk TEXT NOT NULL, queued_at TEXT NOT NULL, PRIMARY KEY(job,chunk)
);

-- 文档版本是事实和证据的归属，物理删文档时级联清除历史及复用缓存。
CREATE TABLE IF NOT EXISTS graph_policy(
 kb TEXT PRIMARY KEY REFERENCES bases(id) ON DELETE CASCADE,
 revision INTEGER NOT NULL, body TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS graph_extracts(
 job TEXT NOT NULL REFERENCES versions(job_id) ON DELETE CASCADE,
 chunk TEXT NOT NULL, digest TEXT NOT NULL, payload TEXT NOT NULL,
 reused INTEGER NOT NULL, PRIMARY KEY(job,chunk)
);
CREATE INDEX IF NOT EXISTS extracted_by_digest ON graph_extracts(digest);
-- 生效时冻结已经过本体、别名与审核的事实。新规则和缓存更新不改写历史。
CREATE TABLE IF NOT EXISTS graph_snapshots(
 job TEXT NOT NULL REFERENCES versions(job_id) ON DELETE CASCADE,
 group_id TEXT NOT NULL, started TEXT NOT NULL, ended TEXT, facts TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS current_snapshot ON graph_snapshots(job) WHERE ended IS NULL;
CREATE INDEX IF NOT EXISTS snapshots_by_group ON graph_snapshots(group_id,ended);
CREATE TRIGGER IF NOT EXISTS stop_projection AFTER UPDATE OF status ON graph_jobs
WHEN OLD.status='ready' AND NEW.status!='ready'
BEGIN
 UPDATE graph_snapshots SET ended=NEW.updated_at WHERE job=NEW.job_id AND ended IS NULL;
END;
CREATE TRIGGER IF NOT EXISTS expire_projection AFTER UPDATE OF status ON graph_groups
WHEN NEW.status='retired'
BEGIN
 UPDATE graph_snapshots SET ended=NEW.updated_at WHERE group_id=NEW.group_id AND ended IS NULL;
END;
CREATE TABLE IF NOT EXISTS graph_reviews(
 doc TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
 fact_key TEXT NOT NULL, editor TEXT NOT NULL, updated TEXT NOT NULL,
 body TEXT NOT NULL, PRIMARY KEY(doc,fact_key)
);
