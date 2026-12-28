"""MySQL history persists independently of Mem0's process lifetime."""

import os
import sqlite3
from uuid import uuid4

import pytest

from mercury_agent.core.config import Settings
from mercury_agent.infra.mysql_memory import MySQLHistory
from mercury_agent.infra.sql_store import MySQLDatabase, database_for


def test_mysql_without_password_never_opens_a_file(tmp_path, monkeypatch):
    monkeypatch.delenv("MYSQL_PASSWORD", raising=False)
    settings = Settings(_env_file=None, database_backend="mysql", data_dir=str(tmp_path))
    with pytest.raises(ValueError, match="MYSQL_PASSWORD"):
        database_for(settings)
    assert not list(tmp_path.iterdir())


def test_mysql_workspace_names_are_isolated(tmp_path):
    settings = Settings(
        _env_file=None,
        database_backend="mysql",
        data_dir=str(tmp_path),
        mysql_password="unused-password",
    )
    first = database_for(settings.model_copy(update={"workspace_id": "south-1"}))
    second = database_for(settings.model_copy(update={"workspace_id": "south-2"}))
    assert first.name != second.name
    assert "unused-password" not in repr(first)


@pytest.mark.skipif(not os.getenv("MERCURY_TEST_MYSQL_DATABASE"), reason="需要独立 MySQL 测试库")
def test_mysql_history_restart_and_scoped_window(tmp_path, monkeypatch):
    db = MySQLDatabase(
        host=os.getenv("MERCURY_TEST_MYSQL_HOST", "127.0.0.1"),
        port=int(os.getenv("MERCURY_TEST_MYSQL_PORT", "13306")),
        user=os.getenv("MERCURY_TEST_MYSQL_USER", "mercury"),
        password=os.environ["MERCURY_TEST_MYSQL_PASSWORD"],
        name=os.environ["MERCURY_TEST_MYSQL_DATABASE"],
        data_dir=tmp_path,
    )
    assert db.name.startswith("mercury_test_")
    monkeypatch.setattr(sqlite3, "connect", lambda *_a, **_k: pytest.fail("Unexpected SQLite"))
    owner = str(uuid4())
    try:
        history = MySQLHistory(db)
        history.add_history(owner, None, "📝", "ADD", created_at="2026-01-01")
        history.batch_add_history(
            [
                dict(
                    memory_id=owner,
                    new_memory="中文",
                    event="UPDATE",
                    old_memory="📝",
                    created_at="2026-01-02",
                )
            ]
        )
        history.save_messages([dict(role="user", content=str(i)) for i in range(13)], owner)
        history.save_messages([dict(role="user", content="另一个会话")], owner + "B")
        history.close()
        reopened = MySQLHistory(db)
        assert [h["new_memory"] for h in reopened.get_history(owner)] == ["📝", "中文"]
        assert [m["content"] for m in reopened.get_last_messages(owner, 100)] == [
            str(i) for i in range(3, 13)
        ]
        assert reopened.get_last_messages(owner + "B")[0]["content"] == "另一个会话"
        with db.connect() as conn:
            assert conn.executemany("SELECT ?", []).rowcount == 0
            assert conn.execute(
                "SELECT '?' AS q, :id AS v, '50%' AS literal", {"id": owner}
            ).fetchone() == ("?", owner, "50%")
    finally:
        with db.connect() as conn:
            conn.execute("DELETE FROM mem0_history WHERE memory_id=?", (owner,))
            conn.execute(
                "DELETE FROM mem0_messages WHERE session_scope IN (?,?)", (owner, owner + "B")
            )
