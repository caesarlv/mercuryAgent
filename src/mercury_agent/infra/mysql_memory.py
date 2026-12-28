"""Mem0 2.2.1 history and short-term message window, isolated per workspace."""

from datetime import UTC, datetime
from uuid import uuid4

from mercury_agent.infra.sql_store import MySQLDatabase


class MySQLHistory:
    def __init__(self, database: MySQLDatabase):
        self.database = database
        with database.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS mem0_history (
                    id CHAR(36) PRIMARY KEY, memory_id VARCHAR(191) NOT NULL,
                    old_memory LONGTEXT, new_memory LONGTEXT, event VARCHAR(32) NOT NULL,
                    created_at VARCHAR(48), updated_at VARCHAR(48), is_deleted BOOLEAN,
                    actor_id TEXT, role VARCHAR(96), INDEX by_memory(memory_id,created_at)
                ) ENGINE=InnoDB;
                CREATE TABLE IF NOT EXISTS mem0_messages (
                    seq BIGINT AUTO_INCREMENT PRIMARY KEY, session_scope VARCHAR(700) NOT NULL,
                    role VARCHAR(96), content LONGTEXT, name TEXT, created_at VARCHAR(48),
                    INDEX by_session(session_scope,seq)
                ) ENGINE=InnoDB;
            """)

    def add_history(self, memory_id, old_memory, new_memory, event, **metadata):
        self.batch_add_history(
            [
                dict(
                    metadata,
                    memory_id=memory_id,
                    old_memory=old_memory,
                    new_memory=new_memory,
                    event=event,
                )
            ]
        )

    def batch_add_history(self, records):
        with self.database.connect() as db:
            db.executemany(
                """INSERT INTO mem0_history
                   (id,memory_id,old_memory,new_memory,event,created_at,updated_at,
                    is_deleted,actor_id,role) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                [
                    (
                        str(uuid4()),
                        r["memory_id"],
                        r.get("old_memory"),
                        r.get("new_memory"),
                        r["event"],
                        r.get("created_at"),
                        r.get("updated_at"),
                        r.get("is_deleted", 0),
                        r.get("actor_id"),
                        r.get("role"),
                    )
                    for r in records
                ],
            )

    def get_history(self, memory_id):
        with self.database.connect() as db:
            rows = db.execute(
                "SELECT * FROM mem0_history WHERE memory_id=? ORDER BY created_at,updated_at",
                (memory_id,),
            )
            return [dict(row, is_deleted=bool(row["is_deleted"])) for row in rows]

    def save_messages(self, messages, session_scope):
        if not messages:
            return
        now = datetime.now(UTC).isoformat()
        with self.database.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.executemany(
                """INSERT INTO mem0_messages(session_scope,role,content,name,created_at)
                   VALUES (?,?,?,?,?)""",
                [
                    (session_scope, m.get("role"), m.get("content"), m.get("name"), now)
                    for m in messages
                ],
            )
            cutoff = db.execute(
                "SELECT seq FROM mem0_messages WHERE session_scope=? "
                "ORDER BY seq DESC LIMIT 1 OFFSET 9",
                (session_scope,),
            ).fetchone()
            if cutoff:
                db.execute(
                    "DELETE FROM mem0_messages WHERE session_scope=? AND seq<?",
                    (session_scope, cutoff[0]),
                )

    def get_last_messages(self, session_scope, limit=10):
        with self.database.connect() as db:
            rows = db.execute(
                """SELECT role,content,name,created_at FROM mem0_messages
                   WHERE session_scope=? ORDER BY seq DESC LIMIT ?""",
                (session_scope, limit),
            ).fetchall()
            return [dict(row) for row in reversed(rows)]

    def close(self):
        # Each operation owns its connection.
        pass


def mysql_memory(config, database):
    # SDK 2.2.1 hardcodes SQLiteManager in __init__ and reset. Use its factories without
    # global monkey-patching or briefly opening a history file in the process.
    from mem0 import Memory
    from mem0.utils.factory import EmbedderFactory, LlmFactory, RerankerFactory, VectorStoreFactory

    class WorkspaceMemory(Memory):
        def __init__(self, config):
            self.config = config
            self.db = MySQLHistory(database)
            self.embedding_model = EmbedderFactory.create(
                config.embedder.provider, config.embedder.config, config.vector_store.config
            )
            self.vector_store = VectorStoreFactory.create(
                config.vector_store.provider, config.vector_store.config
            )
            self.llm = LlmFactory.create(config.llm.provider, config.llm.config)
            self.collection_name = config.vector_store.config.collection_name
            self.api_version = config.version
            self.custom_instructions = config.custom_instructions
            self._entity_store = None
            self.reranker = None
            if config.reranker:
                self.reranker = RerankerFactory.create(
                    config.reranker.provider, config.reranker.config
                )

        def reset(self):
            raise RuntimeError("Shared workspace memory cannot be reset via the SDK")

    return WorkspaceMemory.from_config(config)
