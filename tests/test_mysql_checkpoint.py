"""MySQL 检查点的连接隔离、长键及真实子图中断恢复。"""

import os
from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command, interrupt

from mercury_agent.infra import mysql_checkpoint as store
from mercury_agent.infra.sql_store import MySQLDatabase


@pytest.mark.parametrize("failed,host", [(False, "127.0.0.1"), (True, "db.example.org")])
async def test_setup_before_yield_and_close_on_error(monkeypatch, tmp_path, failed, host):
    events = []
    database = MySQLDatabase(host, 3307, "test", "a@b:/?%!", "tenant_alpha", tmp_path)

    @asynccontextmanager
    async def pool(**kwargs):
        assert kwargs["database"] == database.name
        assert kwargs["password"] == database.password
        assert kwargs["allow_public_key_retrieval"] == (host == "127.0.0.1")
        assert kwargs["binary_prefix"]
        assert kwargs["autocommit"] and kwargs["charset"] == "utf8mb4"
        events.append("connect")
        try:
            yield object()
        finally:
            events.append("close")

    async def setup(self):
        events.append("setup")
        if failed:
            raise RuntimeError("setup failed")

    async def ensure(_pool):
        events.append("keys")

    monkeypatch.setattr(store.asyncmy, "create_pool", pool)
    monkeypatch.setattr(store.AsyncMySaver, "setup", setup)
    monkeypatch.setattr(store, "_ensure_thread_keys", ensure)

    if failed:
        with pytest.raises(RuntimeError, match="setup failed"):
            async with store.mysql_checkpointer(database):
                pytest.fail("不允许用未初始化的检查点启动服务")
        assert events == ["connect", "setup", "close"]
    else:
        async with store.mysql_checkpointer(database) as saver:
            assert isinstance(saver, store.AsyncMySaver)
            assert events == ["connect", "setup", "keys"]
        assert events[-1] == "close"


async def test_thread_key_upgrade_only_for_incompatible_columns():
    pool = MagicMock()
    connection = MagicMock()
    cursor = AsyncMock()
    pool.acquire.return_value.__aenter__.return_value = connection
    connection.cursor.return_value.__aenter__.return_value = cursor
    cursor.fetchall.return_value = [
        ("checkpoints", 150, "utf8mb4_0900_bin"),
        ("checkpoint_blobs", 440, "utf8mb4_0900_ai_ci"),
        ("checkpoint_writes", 440, "utf8mb4_0900_bin"),
    ]
    await store._ensure_thread_keys(pool)
    _, *updates = [call.args[0] for call in cursor.execute.await_args_list]
    assert len(updates) == 2
    assert "ALTER TABLE checkpoints " in updates[0]
    assert "ALTER TABLE checkpoint_blobs " in updates[1]
    assert all("VARCHAR(440)" in sql and "utf8mb4_0900_bin" in sql for sql in updates)


def _approval_graph(saver):
    def decide(state):
        answer = interrupt({"question": state["messages"][-1].content})
        return {"messages": [AIMessage(content=answer)]}

    child = StateGraph(MessagesState)
    child.add_node("approval", decide)
    child.add_edge(START, "approval")
    child.add_edge("approval", END)
    graph = StateGraph(MessagesState)
    graph.add_node("child", child.compile())
    graph.add_edge(START, "child")
    graph.add_edge("child", END)
    return graph.compile(checkpointer=saver)


@pytest.mark.skipif(
    not os.getenv("MERCURY_TEST_MYSQL_DATABASE"), reason="需要明确指定独立的 MySQL 测试库"
)
async def test_mysql_checkpoint_resume_nested_approval_after_restart(tmp_path):
    database = MySQLDatabase(
        name=os.environ["MERCURY_TEST_MYSQL_DATABASE"],
        host=os.getenv("MERCURY_TEST_MYSQL_HOST", "127.0.0.1"),
        port=int(os.getenv("MERCURY_TEST_MYSQL_PORT", "3306")),
        user=os.environ["MERCURY_TEST_MYSQL_USER"],
        password=os.environ["MERCURY_TEST_MYSQL_PASSWORD"],
        data_dir=tmp_path,
    )
    # 带用户、Agent、版本和会话的完整内部线程键。
    thread = f"@120:{'用户🙂' * 40}:{'a' * 63}@123:{uuid4().hex}{'话' * 95}A"
    config = {"configurable": {"thread_id": thread}}
    async with store.mysql_checkpointer(database) as saver:
        graph = _approval_graph(saver)
        output = await graph.ainvoke({"messages": [HumanMessage(content="是否通过？")]}, config)
        assert output["__interrupt__"][0].value == {"question": "是否通过？"}
        assert await saver.aget({"configurable": {"thread_id": thread[:-1] + "a"}}) is None
        found = [item.config["configurable"] async for item in saver.alist(config)]
        assert all(row["thread_id"] == thread for row in found)
        assert any(row["checkpoint_ns"].startswith("child:") for row in found)

    async with store.mysql_checkpointer(database) as saver:
        output = await _approval_graph(saver).ainvoke(Command(resume="已通过 ✅"), config)
        assert [message.content for message in output["messages"]] == ["是否通过？", "已通过 ✅"]
        restored = await saver.aget_tuple(config)
        assert restored.parent_config is not None
        assert restored.checkpoint["channel_values"]["messages"] == output["messages"]
        await saver.adelete_thread(thread)
        assert await saver.aget_tuple(config) is None
    assert not list(tmp_path.iterdir())
