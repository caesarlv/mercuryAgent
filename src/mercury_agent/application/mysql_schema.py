"""MySQL 8.4 业务表。仅创建不存在的对象，不读取或回填历史文件。

rowid 使用不可见自增索引，在写入同一毫秒的消息、作业间提供稳定次序。
业务主键按 Unicode 码位精确区分，用户名保持原先的不区分大小写规则。
"""

_TABLES = """
CREATE TABLE IF NOT EXISTS users (
    id VARCHAR(128) PRIMARY KEY,
    username VARCHAR(128) COLLATE utf8mb4_0900_as_ci NOT NULL UNIQUE,
    display_name TEXT NOT NULL, created_at VARCHAR(40) NOT NULL, updated_at VARCHAR(40) NOT NULL
);
CREATE TABLE IF NOT EXISTS user_profile (
    user_id VARCHAR(128) NOT NULL, field VARCHAR(128) NOT NULL, value LONGTEXT NOT NULL,
    source VARCHAR(128) NOT NULL, updated_at VARCHAR(40) NOT NULL,
    PRIMARY KEY(user_id,field),
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS profile_on_demand (
    user_id VARCHAR(128) NOT NULL, field VARCHAR(128) NOT NULL,
    PRIMARY KEY(user_id,field),
    FOREIGN KEY(user_id,field) REFERENCES user_profile(user_id,field) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS memory_translations (
    user_id VARCHAR(128) NOT NULL, memory_id VARCHAR(191) NOT NULL,
    original_digest VARCHAR(128) NOT NULL, translated LONGTEXT NOT NULL,
    PRIMARY KEY(user_id,memory_id),
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS memory_preferences (
    user_id VARCHAR(128) PRIMARY KEY, weather_city VARCHAR(255) NOT NULL DEFAULT '',
    recent_enabled TINYINT NOT NULL DEFAULT 1, recent_since VARCHAR(40) NOT NULL DEFAULT '',
    source VARCHAR(128) NOT NULL DEFAULT 'manual', updated_at VARCHAR(40) NOT NULL,
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS conversations (
    id VARCHAR(128) PRIMARY KEY, user_id VARCHAR(128) NOT NULL, title TEXT NOT NULL,
    agent_name VARCHAR(128) NOT NULL, created_at VARCHAR(40) NOT NULL,
    updated_at VARCHAR(40) NOT NULL,
    INDEX ix_conversations_user_updated(user_id,updated_at DESC),
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS conversation_messages (
    id VARCHAR(128) PRIMARY KEY, conversation_id VARCHAR(128) NOT NULL,
    user_id VARCHAR(128) NOT NULL,
    role VARCHAR(32) NOT NULL CHECK(role IN ('user','assistant')), content LONGTEXT NOT NULL,
    status VARCHAR(64) NOT NULL DEFAULT 'completed', metadata_json LONGTEXT NOT NULL DEFAULT ('{}'),
    created_at VARCHAR(40) NOT NULL, rowid BIGINT NOT NULL AUTO_INCREMENT INVISIBLE,
    UNIQUE(rowid), INDEX ix_messages_conversation_created(conversation_id,created_at,rowid),
    INDEX ix_messages_conversation_order(conversation_id,rowid),
    FOREIGN KEY(conversation_id) REFERENCES conversations(id) ON DELETE CASCADE,
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS managed_skills (
    name VARCHAR(191) PRIMARY KEY, version VARCHAR(128) NOT NULL, description LONGTEXT NOT NULL,
    object_key VARCHAR(768) NOT NULL UNIQUE, created_at VARCHAR(40) NOT NULL,
    updated_at VARCHAR(40) NOT NULL
);
CREATE TABLE IF NOT EXISTS agent_skill_bindings (
    agent_name VARCHAR(128) NOT NULL, skill_name VARCHAR(191) NOT NULL,
    created_at VARCHAR(40) NOT NULL, PRIMARY KEY(agent_name,skill_name)
);
CREATE TABLE IF NOT EXISTS agent_skill_binding_sets (
    agent_name VARCHAR(128) PRIMARY KEY, updated_at VARCHAR(40) NOT NULL
);
CREATE TABLE IF NOT EXISTS eval_runs (
    run_id VARCHAR(191) PRIMARY KEY, started_at VARCHAR(40) NOT NULL, finished_at VARCHAR(40),
    total_cases INT NOT NULL DEFAULT 0, config_json LONGTEXT NOT NULL DEFAULT ('{}')
);
CREATE TABLE IF NOT EXISTS eval_results (
    id VARCHAR(191) PRIMARY KEY, run_id VARCHAR(191) NOT NULL, case_id TEXT NOT NULL,
    question LONGTEXT NOT NULL, answer LONGTEXT NOT NULL, trap TINYINT NOT NULL DEFAULT 0,
    tool_calls_json LONGTEXT NOT NULL DEFAULT ('[]'),
    token_usage_json LONGTEXT NOT NULL DEFAULT ('{}'),
    scores_json LONGTEXT NOT NULL DEFAULT ('{}'), latency_ms BIGINT NOT NULL DEFAULT 0,
    status VARCHAR(64) NOT NULL, created_at VARCHAR(40) NOT NULL,
    rowid BIGINT NOT NULL AUTO_INCREMENT INVISIBLE, UNIQUE(rowid),
    INDEX ix_eval_results_run(run_id,created_at,rowid)
);
CREATE TABLE IF NOT EXISTS chat_images (
    file_id VARCHAR(191) PRIMARY KEY, user_id VARCHAR(128) NOT NULL, filename TEXT NOT NULL,
    content_type VARCHAR(255) NOT NULL, size BIGINT NOT NULL, uploaded_at VARCHAR(40) NOT NULL,
    bucket VARCHAR(191) NOT NULL, digest VARCHAR(128) NOT NULL,
    state VARCHAR(16) NOT NULL CHECK(state IN ('pending','ready','deleting')),
    INDEX ix_chat_images_cleanup(bucket,state,uploaded_at), INDEX ix_chat_images_owner(user_id)
);
CREATE TABLE IF NOT EXISTS chat_image_links (
    message_id VARCHAR(128) NOT NULL, file_id VARCHAR(191) NOT NULL,
    PRIMARY KEY(message_id,file_id),
    FOREIGN KEY(message_id) REFERENCES conversation_messages(id) ON DELETE CASCADE,
    FOREIGN KEY(file_id) REFERENCES chat_images(file_id)
);
CREATE TABLE IF NOT EXISTS memory_bindings (
    user_id VARCHAR(128) NOT NULL, agent VARCHAR(128) NOT NULL, project VARCHAR(128),
    default_scope VARCHAR(32), PRIMARY KEY(user_id,agent),
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS memory_threads (
    thread_id VARCHAR(128) PRIMARY KEY, project VARCHAR(128), default_scope VARCHAR(32),
    FOREIGN KEY(thread_id) REFERENCES conversations(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS memory_cards (
    id VARCHAR(191) PRIMARY KEY, user_id VARCHAR(128) NOT NULL, scope VARCHAR(32),
    target VARCHAR(128), kind VARCHAR(32), topic TEXT, content LONGTEXT, state VARCHAR(32),
    source VARCHAR(128), agent VARCHAR(128), thread VARCHAR(128), created VARCHAR(40),
    expires VARCHAR(40), previous VARCHAR(191), hits BIGINT DEFAULT 0, importance DOUBLE,
    confidence DOUBLE, evidence LONGTEXT, rowid BIGINT NOT NULL AUTO_INCREMENT INVISIBLE,
    UNIQUE(rowid), INDEX ix_cards_owner(user_id,state,scope,target,topic(128)),
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS memory_jobs (
    id VARCHAR(128) PRIMARY KEY, user_id VARCHAR(128) NOT NULL, agent VARCHAR(128),
    thread VARCHAR(128), payload LONGTEXT, status VARCHAR(32), attempts INT, due DOUBLE,
    created VARCHAR(40), error TEXT, count INT DEFAULT 0,
    rowid BIGINT NOT NULL AUTO_INCREMENT INVISIBLE, UNIQUE(rowid),
    INDEX ix_memory_queue(status,due), INDEX ix_memory_owner(user_id,rowid),
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS memory_session_turns (
    message_id VARCHAR(128) PRIMARY KEY, reply_id VARCHAR(128) NOT NULL UNIQUE,
    user_id VARCHAR(128) NOT NULL, thread VARCHAR(128) NOT NULL, finished_ms BIGINT NOT NULL,
    job_id VARCHAR(128), INDEX ix_session_pending(job_id,thread,finished_ms),
    FOREIGN KEY(message_id) REFERENCES conversation_messages(id) ON DELETE CASCADE,
    FOREIGN KEY(reply_id) REFERENCES conversation_messages(id) ON DELETE CASCADE,
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
    FOREIGN KEY(thread) REFERENCES conversations(id) ON DELETE CASCADE,
    FOREIGN KEY(job_id) REFERENCES memory_jobs(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS memory_runs (
    user_id VARCHAR(128) PRIMARY KEY, finished VARCHAR(40), report LONGTEXT,
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS preference_changes (
    user_id VARCHAR(128) NOT NULL, field VARCHAR(128), action VARCHAR(64), source VARCHAR(128),
    created VARCHAR(40), thread VARCHAR(128), rowid BIGINT NOT NULL AUTO_INCREMENT INVISIBLE,
    PRIMARY KEY(rowid), INDEX ix_preference_owner(user_id,rowid),
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS memory_clock (
    user_id VARCHAR(128) PRIMARY KEY, seq BIGINT NOT NULL,
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS memory_inputs (
    message_id VARCHAR(128) PRIMARY KEY, user_id VARCHAR(128) NOT NULL, thread VARCHAR(128),
    seq BIGINT NOT NULL, UNIQUE(user_id,seq), INDEX ix_memory_inputs_thread(user_id,thread,seq),
    FOREIGN KEY(message_id) REFERENCES conversation_messages(id) ON DELETE CASCADE,
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS memory_context_turns (
    message_id VARCHAR(128) PRIMARY KEY, reply_id VARCHAR(128) NOT NULL UNIQUE,
    thread VARCHAR(128) NOT NULL,
    FOREIGN KEY(message_id) REFERENCES memory_inputs(message_id) ON DELETE CASCADE,
    FOREIGN KEY(reply_id) REFERENCES conversation_messages(id) ON DELETE CASCADE,
    FOREIGN KEY(thread) REFERENCES conversations(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS memory_guards (
    user_id VARCHAR(128) NOT NULL, scope VARCHAR(32) NOT NULL, target VARCHAR(128) NOT NULL,
    signature VARCHAR(64) NOT NULL, seq BIGINT, blocked TINYINT NOT NULL,
    PRIMARY KEY(user_id,scope,target,signature),
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS memory_exclusions (
    message_id VARCHAR(128) NOT NULL, start INT NOT NULL, stop INT NOT NULL, decision VARCHAR(128),
    PRIMARY KEY(message_id,start,stop),
    FOREIGN KEY(message_id) REFERENCES memory_inputs(message_id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS memory_sources (
    card_id VARCHAR(191) NOT NULL, message_id VARCHAR(128) NOT NULL, start INT NOT NULL,
    stop INT NOT NULL, evidence_group VARCHAR(191) NOT NULL, seq BIGINT,
    PRIMARY KEY(card_id,message_id,start,stop,evidence_group), INDEX ix_memory_sources(message_id),
    FOREIGN KEY(card_id) REFERENCES memory_cards(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS memory_job_stats (
    job_id VARCHAR(128) PRIMARY KEY, stats LONGTEXT NOT NULL,
    FOREIGN KEY(job_id) REFERENCES memory_jobs(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS memory_native_runs (
    user_id VARCHAR(128) NOT NULL, agent VARCHAR(128) NOT NULL, thread VARCHAR(128) NOT NULL,
    token TEXT NOT NULL, PRIMARY KEY(user_id,agent,thread),
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
    FOREIGN KEY(thread) REFERENCES conversations(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS memory_index_jobs (
    card_id VARCHAR(191) PRIMARY KEY, user_id VARCHAR(128) NOT NULL, agent VARCHAR(128) NOT NULL,
    scope VARCHAR(32) NOT NULL, target VARCHAR(128) NOT NULL,
    status VARCHAR(32) NOT NULL DEFAULT 'queued', attempts INT NOT NULL DEFAULT 0,
    due DOUBLE NOT NULL DEFAULT 0, error TEXT, rowid BIGINT NOT NULL AUTO_INCREMENT INVISIBLE,
    UNIQUE(rowid), INDEX ix_index_queue(status,due), INDEX ix_index_owner(user_id,agent),
    FOREIGN KEY(card_id) REFERENCES memory_cards(id) ON DELETE CASCADE,
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS memory_suggestion_signals (
    user_id VARCHAR(128) NOT NULL, scope VARCHAR(32) NOT NULL, target VARCHAR(128) NOT NULL,
    topic_key VARCHAR(64) NOT NULL, thread VARCHAR(128) NOT NULL, value_key VARCHAR(64),
    spoken VARCHAR(40), seq BIGINT, refs LONGTEXT,
    PRIMARY KEY(user_id,scope,target,topic_key,thread),
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
    FOREIGN KEY(thread) REFERENCES conversations(id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS memory_suggestion_reviews (
    user_id VARCHAR(128) NOT NULL, scope VARCHAR(32) NOT NULL, target VARCHAR(128) NOT NULL,
    topic_key VARCHAR(64) NOT NULL, card_id VARCHAR(191),
    PRIMARY KEY(user_id,scope,target,topic_key),
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
    FOREIGN KEY(card_id) REFERENCES memory_cards(id) ON DELETE SET NULL
);
"""

# InnoDB 级联删除不会调用子表触发器。删除会话或单条消息时显式解除图片引用，
# 同时使该条发言对应的 Mem0 上下文失效。删除整个账号时统一标记全部对象。
_TRIGGERS = (
    """CREATE TRIGGER IF NOT EXISTS chat_image_user_deleted AFTER DELETE ON users
        FOR EACH ROW UPDATE chat_images SET state='deleting' WHERE user_id=OLD.id""",
    """CREATE TRIGGER IF NOT EXISTS remove_thread_links BEFORE DELETE ON conversations
        FOR EACH ROW DELETE FROM chat_image_links WHERE message_id IN
            (SELECT id FROM conversation_messages WHERE conversation_id=OLD.id)""",
    """CREATE TRIGGER IF NOT EXISTS remove_message_links BEFORE DELETE ON conversation_messages
        FOR EACH ROW DELETE FROM chat_image_links WHERE message_id=OLD.id""",
    """CREATE TRIGGER IF NOT EXISTS last_chat_image_link_removed AFTER DELETE ON chat_image_links
        FOR EACH ROW UPDATE chat_images SET state='deleting' WHERE file_id=OLD.file_id
            AND NOT EXISTS (SELECT 1 FROM chat_image_links WHERE file_id=OLD.file_id)""",
    """CREATE TRIGGER IF NOT EXISTS memory_forget_message BEFORE DELETE ON conversation_messages
        FOR EACH ROW DELETE FROM memory_native_runs WHERE user_id=OLD.user_id
            AND thread=OLD.conversation_id
            AND EXISTS(SELECT 1 FROM memory_inputs WHERE message_id=OLD.id)""",
    """CREATE TRIGGER IF NOT EXISTS memory_forget_input AFTER DELETE ON memory_inputs
        FOR EACH ROW DELETE FROM memory_native_runs
            WHERE user_id=OLD.user_id AND thread=OLD.thread""",
    """CREATE TRIGGER IF NOT EXISTS memory_forget_exclusion AFTER INSERT ON memory_exclusions
        FOR EACH ROW DELETE FROM memory_native_runs WHERE (user_id,thread) IN
            (SELECT user_id,thread FROM memory_inputs WHERE message_id=NEW.message_id)""",
    """CREATE TRIGGER IF NOT EXISTS memory_forget_version AFTER UPDATE ON memory_cards
        FOR EACH ROW DELETE FROM memory_native_runs WHERE user_id=OLD.user_id AND thread=OLD.thread
            AND OLD.kind='fact' AND OLD.state='active' AND NEW.state<>'active'""",
    """CREATE TRIGGER IF NOT EXISTS memory_forget_card AFTER DELETE ON memory_cards
        FOR EACH ROW DELETE FROM memory_native_runs WHERE user_id=OLD.user_id AND thread=OLD.thread
            AND OLD.kind='fact' AND OLD.state='active'""",
)

_ENGINE = " ENGINE=InnoDB DEFAULT CHARSET=utf8mb4 COLLATE=utf8mb4_0900_bin"


def initialize(db, graph_enabled: bool) -> None:
    for statement in _TABLES.split(";"):
        if statement.strip():
            db.execute(statement + _ENGINE)
    for trigger in _TRIGGERS:
        db.execute(trigger)
    if graph_enabled:
        _initialize_graph(db)


def _initialize_graph(db) -> None:
    from mercury_agent.application.memory_graph_queue import _RETIRE

    db.execute(
        """CREATE TABLE IF NOT EXISTS memory_graph_config (
            id INT PRIMARY KEY CHECK(id=1), enabled TINYINT NOT NULL CHECK(enabled IN (0,1))
        )"""
        + _ENGINE
    )
    db.execute("INSERT IGNORE INTO memory_graph_config VALUES (1,1)")
    db.execute("UPDATE memory_graph_config SET enabled=1 WHERE id=1")
    db.execute(
        """CREATE TABLE IF NOT EXISTS memory_graph_jobs (
            memory_id VARCHAR(64) PRIMARY KEY, user_id VARCHAR(128) NOT NULL,
            source VARCHAR(16), source_id VARCHAR(191),
            op VARCHAR(16) NOT NULL CHECK(op IN ('upsert','delete')),
            status VARCHAR(16) NOT NULL DEFAULT 'queued', attempts INT NOT NULL DEFAULT 0,
            due DOUBLE NOT NULL DEFAULT 0, token VARCHAR(64), error TEXT,
            entity_count INT NOT NULL DEFAULT 0, relation_count INT NOT NULL DEFAULT 0,
            rowid BIGINT NOT NULL AUTO_INCREMENT INVISIBLE, UNIQUE(rowid),
            UNIQUE(user_id,source,source_id), INDEX ix_graph_queue(status,op,due),
            INDEX ix_graph_card(source_id)
        )"""
        + _ENGINE
    )
    # 视图与触发器共用准入条件，触发器只读取 NEW 中的当前行，避免重读被修改的表。
    card = """NEW.state='active' AND trim(NEW.content)<>''
        AND (NEW.kind='fact' OR (NEW.kind='preference' AND NEW.topic LIKE 'note:%'))
        AND (NEW.scope='user' OR (NEW.scope IN ('agent','project') AND NEW.target<>''))
        AND (NEW.expires IS NULL OR NEW.expires >
            CONCAT(REPLACE(CAST(UTC_TIMESTAMP(3) AS CHAR),' ','T'),'+00:00'))"""
    profile = "NEW.field LIKE 'note:%' AND trim(NEW.value)<>''"
    db.execute(f"""CREATE OR REPLACE VIEW memory_graph_sources AS
        SELECT 'card' source,id source_id,user_id,coalesce(agent,'') agent,scope,target,
               kind,content,created FROM memory_cards WHERE {card.replace("NEW.", "")}
        UNION ALL
        SELECT 'profile',field,user_id,'','user','','preference',value,updated_at
        FROM user_profile WHERE {profile.replace("NEW.", "")}""")
    db.execute(f"""CREATE TRIGGER IF NOT EXISTS graph_user_delete AFTER DELETE ON users
        FOR EACH ROW {_RETIRE} AND user_id=OLD.id""")
    for source, table, key, eligible, watched in (
        (
            "card",
            "memory_cards",
            "id",
            card,
            "id user_id agent scope target kind topic content state expires",
        ),
        ("profile", "user_profile", "field", profile, "user_id field value"),
    ):
        changed = " OR ".join(f"NOT (OLD.{col} <=> NEW.{col})" for col in watched.split())
        retire = f"{_RETIRE} AND source='{source}' AND source_id=OLD.{key} AND user_id=OLD.user_id"
        enqueue = f"""
            INSERT INTO memory_graph_jobs(memory_id,user_id,source,source_id,op)
            SELECT LOWER(HEX(RANDOM_BYTES(16))),NEW.user_id,'{source}',NEW.{key},'upsert'
            FROM memory_graph_config WHERE enabled=1 AND {eligible}"""
        db.execute(f"""CREATE TRIGGER IF NOT EXISTS graph_{source}_insert AFTER INSERT ON {table}
            FOR EACH ROW {enqueue}""")
        db.execute(f"""CREATE TRIGGER IF NOT EXISTS graph_{source}_update AFTER UPDATE ON {table}
            FOR EACH ROW BEGIN IF {changed} THEN {retire}; {enqueue}; END IF; END""")
        db.execute(f"""CREATE TRIGGER IF NOT EXISTS graph_{source}_delete AFTER DELETE ON {table}
            FOR EACH ROW {retire}""")
