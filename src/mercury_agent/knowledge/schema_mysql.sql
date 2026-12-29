-- MySQL 8.4. All text identifiers use case-sensitive, no-pad comparisons.
-- Metadata, publication, keyword postings and cleanup tasks share one transaction.
CREATE TABLE IF NOT EXISTS bases (
    id CHAR(32) PRIMARY KEY, tenant_id VARCHAR(256) NOT NULL, owner VARCHAR(192) NOT NULL,
    name VARCHAR(255) NOT NULL, description TEXT NOT NULL, created_at VARCHAR(40) NOT NULL,
    semantic TINYINT NOT NULL DEFAULT 0, generation BIGINT NOT NULL DEFAULT 0,
    index_policy VARCHAR(16) NOT NULL DEFAULT 'legacy'
        CHECK (index_policy IN ('legacy','local','hybrid')),
    UNIQUE (tenant_id, name)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;

CREATE TABLE IF NOT EXISTS members (
    kb_id CHAR(32) NOT NULL, user_id VARCHAR(192) NOT NULL,
    access VARCHAR(8) NOT NULL CHECK (access IN ('read','write')),
    PRIMARY KEY (kb_id,user_id),
    FOREIGN KEY (kb_id) REFERENCES bases(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;

CREATE TABLE IF NOT EXISTS agent_libraries (
    agent_name VARCHAR(128) PRIMARY KEY, kb_id CHAR(32) UNIQUE NOT NULL,
    enabled TINYINT NOT NULL CHECK (enabled IN (0,1)),
    FOREIGN KEY (kb_id) REFERENCES bases(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;

CREATE TABLE IF NOT EXISTS agent_access (
    kb_id CHAR(32) NOT NULL, agent_name VARCHAR(128) NOT NULL,
    enabled TINYINT NOT NULL CHECK (enabled IN (0,1)),
    PRIMARY KEY (kb_id,agent_name),
    FOREIGN KEY (kb_id) REFERENCES bases(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;

CREATE TABLE IF NOT EXISTS documents (
    id CHAR(32) PRIMARY KEY, kb_id CHAR(32) NOT NULL, filename VARCHAR(200) NOT NULL,
    active_version INT, updated_at VARCHAR(40) NOT NULL,
    UNIQUE (kb_id,filename),
    FOREIGN KEY (kb_id) REFERENCES bases(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;

CREATE TABLE IF NOT EXISTS field_schemas (
    kb_id CHAR(32) PRIMARY KEY,
    fields TEXT NOT NULL CHECK (JSON_VALID(fields) AND JSON_TYPE(fields)='ARRAY'),
    revision BIGINT NOT NULL CHECK (revision>0),
    FOREIGN KEY (kb_id) REFERENCES bases(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;

CREATE TABLE IF NOT EXISTS document_metadata (
    doc_id CHAR(32) PRIMARY KEY,
    dimensions TEXT NOT NULL CHECK (JSON_VALID(dimensions) AND JSON_TYPE(dimensions)='OBJECT'),
    valid_from VARCHAR(40), valid_to VARCHAR(40),
    revision BIGINT NOT NULL CHECK (revision>0),
    CHECK (valid_from IS NULL OR valid_to IS NULL OR valid_from<=valid_to),
    FOREIGN KEY (doc_id) REFERENCES documents(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;

CREATE TABLE IF NOT EXISTS versions (
    rowid BIGINT AUTO_INCREMENT UNIQUE INVISIBLE,
    job_id CHAR(32) PRIMARY KEY, document_id CHAR(32) NOT NULL, version INT NOT NULL,
    status VARCHAR(24) NOT NULL, error TEXT, payload LONGBLOB NOT NULL,
    sha256 CHAR(64) NOT NULL, tags TEXT NOT NULL, chunk_size INT NOT NULL, overlap INT NOT NULL,
    chunk_count INT NOT NULL DEFAULT 0, embedding_model VARCHAR(512) NOT NULL,
    actor VARCHAR(192) NOT NULL, created_at VARCHAR(40) NOT NULL, updated_at VARCHAR(40) NOT NULL,
    vector_state VARCHAR(16) NOT NULL DEFAULT 'off', reused_count INT NOT NULL DEFAULT 0,
    native_ready TINYINT NOT NULL DEFAULT 0,
    UNIQUE (document_id,version), KEY job_queue (status,created_at),
    KEY native_backfill (status,vector_state,native_ready,embedding_model),
    FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;

CREATE TABLE IF NOT EXISTS section_scope_revisions (
    job_id CHAR(32) PRIMARY KEY, revision BIGINT NOT NULL CHECK (revision>0),
    FOREIGN KEY (job_id) REFERENCES versions(job_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;

-- A nested heading can exceed InnoDB's key length. Keep the complete text for display.
CREATE TABLE IF NOT EXISTS section_scopes (
    job_id CHAR(32) NOT NULL, section TEXT NOT NULL CHECK (CHAR_LENGTH(section)>0),
    dimensions TEXT NOT NULL CHECK (JSON_VALID(dimensions) AND JSON_TYPE(dimensions)='OBJECT'),
    section_hash BINARY(32) GENERATED ALWAYS AS (UNHEX(SHA2(section,256))) STORED,
    UNIQUE (job_id,section_hash),
    FOREIGN KEY (job_id) REFERENCES section_scope_revisions(job_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;

CREATE TABLE IF NOT EXISTS chunks (
    fts_id BIGINT PRIMARY KEY AUTO_INCREMENT, chunk_id CHAR(64) UNIQUE NOT NULL,
    job_id CHAR(32) NOT NULL, position INT NOT NULL, section TEXT NOT NULL,
    page INT, text MEDIUMTEXT NOT NULL, vector MEDIUMBLOB NOT NULL, content_key CHAR(64),
    UNIQUE (job_id,position), KEY chunk_cache (content_key),
    FOREIGN KEY (job_id) REFERENCES versions(job_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;

-- Only active versions have postings. No per-library DDL or server tokenizer settings.
CREATE TABLE IF NOT EXISTS published_chunks (
    fts_id BIGINT PRIMARY KEY, kb_id CHAR(32) NOT NULL, doc_id CHAR(32) NOT NULL,
    token_count INT NOT NULL, KEY published_scope (kb_id,doc_id),
    FOREIGN KEY (fts_id) REFERENCES chunks(fts_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;

CREATE TABLE IF NOT EXISTS keyword_postings (
    fts_id BIGINT NOT NULL, token VARBINARY(260) NOT NULL, tf DOUBLE NOT NULL,
    PRIMARY KEY (fts_id,token), KEY keyword_lookup (token),
    FOREIGN KEY (fts_id) REFERENCES published_chunks(fts_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;

CREATE TABLE IF NOT EXISTS audit (
    id BIGINT PRIMARY KEY AUTO_INCREMENT, tenant_id VARCHAR(256) NOT NULL,
    actor VARCHAR(192) NOT NULL, kb_id CHAR(32) NOT NULL,
    action VARCHAR(128) NOT NULL, target TEXT NOT NULL, created_at VARCHAR(40) NOT NULL,
    KEY audit_scope (tenant_id,kb_id,id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;

CREATE TABLE IF NOT EXISTS answers (
    id CHAR(32) PRIMARY KEY, kb_id CHAR(32) NOT NULL, actor VARCHAR(192) NOT NULL,
    query_hash CHAR(64) NOT NULL, model VARCHAR(256) NOT NULL, grounded TINYINT NOT NULL,
    evidence MEDIUMTEXT NOT NULL, elapsed_ms INT NOT NULL, helpful TINYINT,
    comment TEXT, created_at VARCHAR(40) NOT NULL,
    FOREIGN KEY (kb_id) REFERENCES bases(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;

CREATE TABLE IF NOT EXISTS evaluations (
    rowid BIGINT AUTO_INCREMENT UNIQUE INVISIBLE,
    id CHAR(32) PRIMARY KEY, kb_id CHAR(32) NOT NULL, actor VARCHAR(192) NOT NULL,
    settings MEDIUMTEXT NOT NULL, result LONGTEXT NOT NULL, created_at VARCHAR(40) NOT NULL,
    FOREIGN KEY (kb_id) REFERENCES bases(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;

CREATE TABLE IF NOT EXISTS vector_cleanup (
    job_id CHAR(32) PRIMARY KEY, kb_id CHAR(32) NOT NULL, queued_at VARCHAR(40) NOT NULL
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;

CREATE TABLE IF NOT EXISTS graph_jobs (
    rowid BIGINT AUTO_INCREMENT UNIQUE INVISIBLE,
    job_id CHAR(32) PRIMARY KEY, status VARCHAR(24) NOT NULL,
    entity_count INT NOT NULL DEFAULT 0, relation_count INT NOT NULL DEFAULT 0,
    error TEXT, updated_at VARCHAR(40) NOT NULL, group_id CHAR(32),
    KEY graph_queue (status,updated_at), KEY graph_job_group (group_id,status),
    FOREIGN KEY (job_id) REFERENCES versions(job_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;

CREATE TABLE IF NOT EXISTS graph_groups (
    group_id CHAR(32) PRIMARY KEY, kb_id CHAR(32) NOT NULL, group_key CHAR(64) NOT NULL,
    status VARCHAR(16) NOT NULL CHECK (status IN ('building','active','retired')),
    created_at VARCHAR(40) NOT NULL, updated_at VARCHAR(40) NOT NULL,
    KEY graph_group_latest (kb_id,group_key,status),
    FOREIGN KEY (kb_id) REFERENCES bases(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;

CREATE TABLE IF NOT EXISTS graph_episodes (
    episode_uuid VARCHAR(128) PRIMARY KEY, group_id CHAR(32) NOT NULL, job_id CHAR(32) NOT NULL,
    chunk_id CHAR(64) NOT NULL, created_at VARCHAR(40) NOT NULL, KEY graph_episode_group (group_id),
    FOREIGN KEY (job_id) REFERENCES versions(job_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;

CREATE TABLE IF NOT EXISTS graph_cleanup (
    episode_uuid VARCHAR(128) PRIMARY KEY, group_id CHAR(32) NOT NULL,
    kb_id CHAR(32) NOT NULL, queued_at VARCHAR(40) NOT NULL, KEY graph_cleanup_group (group_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;

CREATE TABLE IF NOT EXISTS graph_repairs (
    rowid BIGINT AUTO_INCREMENT UNIQUE INVISIBLE,
    job CHAR(32) NOT NULL, chunk CHAR(64) NOT NULL, queued_at VARCHAR(40) NOT NULL,
    PRIMARY KEY (job,chunk),
    FOREIGN KEY (job) REFERENCES versions(job_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;

CREATE TABLE IF NOT EXISTS graph_policy (
    kb CHAR(32) PRIMARY KEY, revision BIGINT NOT NULL, body MEDIUMTEXT NOT NULL,
    FOREIGN KEY (kb) REFERENCES bases(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;

CREATE TABLE IF NOT EXISTS graph_extracts (
    job CHAR(32) NOT NULL, chunk CHAR(64) NOT NULL, digest CHAR(64) NOT NULL,
    payload LONGTEXT NOT NULL, reused TINYINT NOT NULL,
    PRIMARY KEY (job,chunk), KEY extracted_by_digest (digest),
    FOREIGN KEY (job) REFERENCES versions(job_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;

-- Allow any number of historical rows but at most one open snapshot per job.
CREATE TABLE IF NOT EXISTS graph_snapshots (
    job CHAR(32) NOT NULL, group_id CHAR(32) NOT NULL, started VARCHAR(40) NOT NULL,
    ended VARCHAR(40), facts LONGTEXT NOT NULL,
    active_marker TINYINT GENERATED ALWAYS AS (IF(ended IS NULL,1,NULL)) STORED,
    UNIQUE current_snapshot (job,active_marker), KEY snapshots_by_group (group_id,ended),
    FOREIGN KEY (job) REFERENCES versions(job_id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;

CREATE TABLE IF NOT EXISTS graph_reviews (
    doc CHAR(32) NOT NULL, fact_key CHAR(64) NOT NULL, editor VARCHAR(192) NOT NULL,
    updated VARCHAR(40) NOT NULL, body MEDIUMTEXT NOT NULL, PRIMARY KEY (doc,fact_key),
    FOREIGN KEY (doc) REFERENCES documents(id) ON DELETE CASCADE
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin;
