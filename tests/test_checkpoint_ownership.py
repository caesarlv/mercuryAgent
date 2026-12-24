"""在临时库模拟历史会话，升级时只把明确归属的图状态复制到新键。"""

import asyncio
import sqlite3

import pytest
from langgraph.checkpoint.base import empty_checkpoint
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from mercury_agent.agent_definitions.models import AgentDefinition
from mercury_agent.application.local_data import LocalDataService, checkpoint_key
from mercury_agent.application.services import AgentService


def test_namespace_handles_default_user_and_revision():
    definition = AgentDefinition(
        name="helper",
        version="1",
        model="offline",
        system_prompt="测试",
        runtime_type="deepagents",
        tool_names=[],
        skill_names=[],
        context_revision=3,
    )
    agents = AgentService({}, definitions={"helper": definition})
    assert agents._checkpoint("helper", "one:two") == "@10:local-user:helper@3:one:two"
    assert agents._checkpoint("plain", "one:two", "a:b") == "@3:a:b:plain:one:two"


async def _old_records(path):
    records = LocalDataService(path)
    await records.initialize()
    await records.ensure_user("alice", "用户甲")
    # 还原到旧版本尚未执行本次迁移的状态，只用于临时库。
    with sqlite3.connect(path) as db:
        db.execute("DELETE FROM mercury_migrations")
    return records


async def _conversation(records, thread, user="alice"):
    await records.get_or_create_for_chat(
        user_id=user, agent_name="helper", conversation_id=thread, message="测试"
    )


async def test_upgrade_preserves_checkpoint_history_namespaces_and_pending_writes(tmp_path):
    path = tmp_path / "legacy.db"
    records = await _old_records(path)
    await _conversation(records, "local", "local-user")
    await _conversation(records, "chat:1")
    pairs = [
        ("helper:local", "@10:local-user:helper:local"),
        ("helper:chat:1", "@5:alice:helper:chat:1"),
        ("helper@2:chat:1", "@5:alice:helper@2:chat:1"),
    ]
    async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
        for old, _ in pairs:
            for ns in ("", "child:1"):
                config = {"configurable": {"thread_id": old, "checkpoint_ns": ns}}
                for step in range(2):
                    config = await saver.aput(config, empty_checkpoint(), {"step": step}, {})
                    await saver.aput_writes(config, [("messages", "test")], "task", "nested")

    await asyncio.gather(records.initialize(), LocalDataService(path).initialize())
    await records.initialize()
    with sqlite3.connect(path) as db:
        for old, new in pairs:
            for table in ("checkpoints", "writes"):
                query = (
                    f"SELECT * FROM {table} WHERE thread_id = ? "
                    "ORDER BY checkpoint_ns, checkpoint_id"
                )
                source = [r[1:] for r in db.execute(query, (old,))]
                target = [r[1:] for r in db.execute(query, (new,))]
                assert len(source) == 4 and source == target
        assert db.execute("SELECT COUNT(*) FROM mercury_migrations").fetchone() == (1,)
    async with AsyncSqliteSaver.from_conn_string(str(path)) as saver:
        item = await saver.aget_tuple({"configurable": {"thread_id": pairs[-1][1]}})
        assert item.metadata["step"] == 1 and item.parent_config
        assert item.pending_writes == [("task", "messages", "test")]


async def test_conflicts_or_untrusted_threads_are_never_adopted(tmp_path):
    path = tmp_path / "mixed.db"
    records = await _old_records(path)
    for thread in ("chat", "other", "new", "pending", "broken", "conflict"):
        await _conversation(records, thread)
    # 模拟旧版 writes 尚无 task_path，BLOB 也无需能被当前 Python 解码。
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE checkpoints(thread_id TEXT, checkpoint BLOB)")
        db.execute("CREATE TABLE writes(thread_id TEXT, value BLOB)")
        db.execute("UPDATE conversations SET user_id = 'deleted' WHERE id='broken'")
        db.execute(
            "UPDATE conversation_messages SET user_id = 'local-user' "
            "WHERE conversation_id='conflict'"
        )
        for key in [
            "helper:chat",
            "other:chat",
            "helper@0:chat",
            "helper@02:chat",
            "helper@x:chat",
            "helper:broken",
            "helper:conflict",
            "helper:missing",
            "helper:other",
            "helper:new",
            "helper:pending",
            "@10:local-user:helper:other",
        ]:
            db.execute("INSERT INTO checkpoints VALUES (?, X'FF')", (key,))
            db.execute("INSERT INTO writes VALUES (?, X'FE')", (key,))
        db.execute("INSERT INTO checkpoints VALUES ('@5:alice:helper:new', X'01')")
        db.execute("INSERT INTO writes VALUES ('@5:alice:helper:pending', X'02')")
    await records.initialize()
    # 初次迁移时没有会话的历史键，在之后创建同名会话和重启时都不能重新认领。
    await _conversation(records, "missing")
    await records.initialize()
    with sqlite3.connect(path) as db:
        assert sorted(
            db.execute("SELECT * FROM checkpoints WHERE thread_id LIKE '@5:alice:%'")
        ) == [("@5:alice:helper:chat", b"\xff"), ("@5:alice:helper:new", b"\x01")]
        assert sorted(db.execute("SELECT * FROM writes WHERE thread_id LIKE '@5:alice:%'")) == [
            ("@5:alice:helper:chat", b"\xfe"),
            ("@5:alice:helper:pending", b"\x02"),
        ]


async def test_fresh_database_marks_migration_before_graph_setup(tmp_path):
    path = tmp_path / "empty.db"
    records = LocalDataService(path)
    await records.initialize()
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE checkpoints(thread_id TEXT, checkpoint BLOB)")
        db.execute("INSERT INTO checkpoints VALUES ('helper:later', X'00')")
    await _conversation(records, "later", "local-user")
    await records.initialize()
    with sqlite3.connect(path) as db:
        assert list(db.execute("SELECT thread_id FROM checkpoints")) == [("helper:later",)]


async def test_failed_migration_rolls_back_checkpoint_and_marker(tmp_path):
    path = tmp_path / "failure.db"
    records = await _old_records(path)
    await _conversation(records, "one")
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE checkpoints(thread_id TEXT, checkpoint BLOB)")
        db.execute("CREATE TABLE writes(thread_id TEXT, value BLOB)")
        db.execute("INSERT INTO checkpoints VALUES ('helper:one', X'FF')")
        db.execute("INSERT INTO writes VALUES ('helper:one', X'FE')")
        db.execute("""CREATE TRIGGER test_rollback BEFORE INSERT ON writes
                      BEGIN SELECT RAISE(ABORT, '模拟写入失败'); END""")
    with pytest.raises(sqlite3.IntegrityError, match="模拟写入失败"):
        await records.initialize()
    with sqlite3.connect(path) as db:
        assert not list(db.execute("SELECT * FROM mercury_migrations"))
        assert list(db.execute("SELECT thread_id FROM checkpoints")) == [("helper:one",)]
        db.execute("DROP TRIGGER test_rollback")
    await records.initialize()
    with sqlite3.connect(path) as db:
        key = checkpoint_key("alice", "helper", "one")
        assert db.execute("SELECT value FROM writes WHERE thread_id=?", (key,)).fetchone() == (
            b"\xfe",
        )
