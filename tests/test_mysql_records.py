"""仅当显式设置 MERCURY_TEST_MYSQL_DATABASE 时运行，使用专用测试库和独立账号。"""

import json
import os
from uuid import uuid4

import pytest
from cryptography.fernet import Fernet

from mercury_agent.application import memory_graph_queue, memory_index, memory_session
from mercury_agent.application.local_data import LocalDataService, _now
from mercury_agent.application.memory_store import MemoryStore, put
from mercury_agent.application.profile import note_key
from mercury_agent.connectors.credentials import CredentialError, CredentialVault
from mercury_agent.connectors.registry import ConnectorRegistry
from mercury_agent.infra.sql_store import MySQLDatabase

AGENT = "agent-common"


@pytest.fixture
def database(tmp_path):
    name = os.getenv("MERCURY_TEST_MYSQL_DATABASE")
    if not name:
        pytest.skip("未配置专用 MySQL 测试库")
    assert name.startswith("mercury_test_"), "仅允许使用独立的 mercury_test_ 测试库"
    return MySQLDatabase(
        host=os.getenv("MERCURY_TEST_MYSQL_HOST", "127.0.0.1"),
        port=int(os.getenv("MERCURY_TEST_MYSQL_PORT", "3306")),
        user=os.getenv("MERCURY_TEST_MYSQL_USER", "mercury"),
        password=os.environ["MERCURY_TEST_MYSQL_PASSWORD"],
        name=name,
        data_dir=tmp_path,
    )


@pytest.fixture
async def records(database):
    data = LocalDataService(database)
    data.memory_graph_enabled = True
    await data.initialize()
    user = "test-" + uuid4().hex
    await data.ensure_user(user, "测试 🪐")
    try:
        yield data, user
    finally:
        await data.delete_user(user)
        with data._connection() as db:
            db.execute("DELETE FROM memory_graph_jobs WHERE user_id=?", (user,))
            db.execute("DELETE FROM chat_images WHERE user_id=?", (user,))


async def test_mysql_message_memory_and_cleanup(records):
    data, user = records
    data.track_memory_sessions = data.memory_per_turn = True
    images = data.images("test-bucket")
    fid = uuid4().hex
    meta = dict(
        file_id=fid, filename="图片.png", content_type="image/png", size=16, uploaded_at=_now()
    )
    images.reserve(user, meta, "hash")
    images.ready(fid)
    mid = uuid4().hex
    thread = await data.get_or_create_for_chat(
        user_id=user,
        conversation_id=None,
        agent_name=AGENT,
        message="我平时在上海工作，喜欢骑自行车上班。",
        message_id=mid,
        attachments=[meta],
    )
    await data.save_assistant_message(
        user_id=user, conversation_id=thread, user_message_id=mid, content="好的。"
    )
    turns = await data.list_messages(thread, user_id=user)
    assert [message["role"] for message in turns] == ["user", "assistant"]
    assert turns[0]["metadata"]["memory_binding"] == [AGENT, "user", ""]
    assert "rowid" not in turns[0]
    assert (await data.weather_history(user, AGENT, ""))[0]["id"] == mid
    assert (await MemoryStore(data).dashboard(user, AGENT))["jobs"][0]["status"] == "queued"
    with data._connection() as db:
        job = db.execute("SELECT * FROM memory_jobs WHERE user_id=?", (user,)).fetchone()
        payload = json.loads(job["payload"])
        assert memory_session.scope_intact(db, job, payload)
        payload["refs"] = [(mid,)]
        memory_session.keep_context(db, job, payload)
        db.execute(
            "INSERT INTO memory_native_runs VALUES (?,?,?,?)", (user, AGENT, thread, "token")
        )
        db.execute("INSERT INTO memory_exclusions VALUES (?,?,?,?)", (mid, 0, 2, "withdrawn"))
        assert not db.execute(
            "SELECT 1 FROM memory_native_runs WHERE user_id=?", (user,)
        ).fetchone()
        assert db.execute(
            "SELECT 1 FROM memory_context_turns WHERE message_id=?", (mid,)
        ).fetchone()
    await data.delete_conversation(thread, user_id=user)
    assert {"user_id": user, "file_id": fid} in images.unreferenced()


async def test_mysql_profile_graph_and_knowledge_history(records):
    data, user = records
    key = note_key("个人笔记")
    await data.set_profile(user, {key: "我喜欢读书。"}, source="manual")
    await data.set_profile(user, {key: "我喜欢读推理小说。"}, source="manual", always_on=False)
    assert (await data.profile_fields(user))[key]["always_on"] is False
    await data.change_memory_preferences(user, city="上海", recent=False)
    enabled = await data.change_memory_preferences(user, recent=True)
    assert enabled["weather_city"] == "上海" and enabled["recent_since"]
    with data._connection() as db:
        card = put(
            db,
            user,
            scope="user",
            target="",
            kind="fact",
            topic="常住地",
            content="长期居住在上海。",
            agent=AGENT,
        )
        memory_index.enqueue(db, user, card)
        memory_index.enqueue(db, user, card)
        assert memory_index.status(db, user, AGENT)["pending"] == 1
        live = memory_graph_queue.visible(db, user, AGENT, "")
        assert {entry["content"] for entry in live} == {"我喜欢读推理小说。", "长期居住在上海。"}
        assert db.execute(
            "SELECT 1 FROM memory_graph_jobs WHERE user_id=? AND op='delete'", (user,)
        ).fetchone()
    tid = await data.save_knowledge_turn(
        user_id=user,
        thread_id=None,
        query="问题",
        answer="请澄清",
        metadata={"kb_id": "test", "status": "clarify", "pending_scope": {"topic": "模型"}},
    )
    questions, clarify, _, scope = await data.knowledge_history(tid, user_id=user, kb_id="test")
    assert (questions, clarify, scope) == (["问题"], "请澄清", {"topic": "模型"})


async def test_mysql_connector_registry_and_vault(database):
    user = "test-" + uuid4().hex
    server = "test"
    registry = ConnectorRegistry(database, {server: "local"})
    vault = CredentialVault(database, Fernet.generate_key().decode())
    try:
        registry.record("request", user, server, "test-tool", "ok", 12)
        assert registry.recent(user)[0]["tool"] == "test-tool"
        vault.put(server, user, "test-only")
        assert (await vault.get(server, user))[0] == "test-only"
        vault.revoke(server, user)
        assert not vault.has(server, user)
    finally:
        vault.revoke_user(user)
        with registry.db() as db:
            db.execute("DELETE FROM connector_calls WHERE user_id=?", (user,))


async def test_mysql_approval_once_and_privacy(records):
    data, user = records
    mid, interrupt = uuid4().hex, uuid4().hex
    thread = await data.get_or_create_for_chat(
        user_id=user,
        agent_name=AGENT,
        conversation_id=None,
        message="天气怎么样？",
        message_id=mid,
        memory_write=False,
    )
    params = dict(user_id=user, conversation_id=thread, user_message_id=mid)
    pending = await data.save_assistant_message(
        **params,
        status="waiting_approval",
        content="",
        metadata={"approval": {"interrupt_id": interrupt}},
    )
    result = await data.save_assistant_message(
        **params, resume_interrupt_id=interrupt, content="已完成"
    )
    assert pending["id"] == result["id"]
    assert not await data.save_assistant_message(
        **params, resume_interrupt_id=interrupt, content="重复"
    )
    assert await data.weather_history(user, AGENT, "") == []


async def test_mysql_password_account_and_explicit_roles(database):
    from mercury_agent.application.accounts import check_password

    data = LocalDataService(database)
    await data.initialize()
    username = "web" + uuid4().hex[:17]
    row = data.accounts.register(username, "temporary test password")
    uid = row["user_id"]
    try:
        assert row["role"] == "user" and not row["enabled"]
        assert check_password("temporary test password", row["password_hash"])
        assert data.accounts.by_username(username.upper())["user_id"] == uid
        reviewer = ("north", "owner")
        for action, state in (
            ("reject", "rejected"),
            ("reopen", "pending"),
            ("approve", "approved"),
        ):
            assert not data.is_registered(uid) and uid not in data.registered_ids()
            assert not data.issue_web_session(uid, "a" * 64, "b" * 64, 1000, 2000)
            for change in ({"enabled": True}, {"role": "admin"}):
                with pytest.raises(CredentialError) as conflict:
                    data.accounts.update_member(uid, {}, change)
                assert conflict.value.status == 409
            data.accounts.update_member(uid, {}, {"review": action}, reviewer=reviewer)
            member = next(m for m in data.accounts.members({}) if m["id"] == uid)
            assert member["registration_status"] == state
            assert member["enabled"] is (state == "approved")
        assert data.is_registered(uid) and uid in data.registered_ids()
        assert data.issue_web_session(uid, "a" * 64, "b" * 64, 1000, 2000)
        assert data.web_session("a" * 64, 1100)["role"] == "user"
        data.accounts.update_member(uid, {}, {"role": "admin"})
        assert data.web_session("a" * 64, 1100)["role"] == "admin"
        data.accounts.update_member(uid, {}, {"role": "user"})
        with data._connection() as db:
            db.execute("INSERT INTO user_roles VALUES (?,'super_admin')", (uid,))
        assert data.web_session("a" * 64, 1100)["role"] == "super_admin"
        assert data.accounts.replace_password(row, "another password")
        assert data.web_session("a" * 64, 1100) is None
    finally:
        await data.delete_user(uid)
