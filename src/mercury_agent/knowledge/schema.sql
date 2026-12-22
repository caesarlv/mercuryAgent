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
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY, kb_id TEXT NOT NULL REFERENCES bases ON DELETE CASCADE,
    filename TEXT NOT NULL, active_version INTEGER, updated_at TEXT NOT NULL,
    UNIQUE(kb_id, filename)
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
