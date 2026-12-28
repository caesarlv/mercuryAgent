"""用临时数据库验证清理后的上文、授权边界和有效期。"""

import pytest
from test_memory_batch import FRENCH, process, snapshot
from test_memory_evolution import A, U, make_state, record_pair

from mercury_agent.application.memory_store import put


@pytest.fixture
async def state(tmp_path):
    state = await make_state(tmp_path)
    state.db.track_memory_sessions = True
    return state


async def purge_jobs(state):
    with state.db._connection() as db:
        db.execute("UPDATE memory_jobs SET created='2000-01-01'")
    assert (await state.s.dream(U))["purged"]
    assert not await state.w.schedule_sessions(user=U, agent=A)


async def test_last_two_turns_outlive_jobs_without_becoming_new_input(state):
    t = await record_pair(state, "我喜欢喝咖啡")
    await record_pair(state, "我在学法语", t)
    await record_pair(state, "同时在练习听力", t)
    await process(state, t)
    await purge_jobs(state)
    with state.db._connection() as db:
        assert db.execute("SELECT COUNT(*) FROM memory_context_turns").fetchone()[0] == 2
        assert not db.execute("SELECT 1 FROM memory_session_turns").fetchone()
    await record_pair(state, "每天半小时", t)
    stats = await process(state, t, FRENCH | {"turn": 1})
    assert stats["turns"] == 1 and stats["added"] == 0
    turns = snapshot(state)["turns"]
    assert [r["text"] for r in turns] == ["我在学法语", "同时在练习听力", "每天半小时"]
    assert [r["context_only"] for r in turns] == [True, True, False]
    with state.db._connection() as db:
        assert db.execute("SELECT COUNT(*) FROM memory_context_turns").fetchone()[0] == 2


@pytest.mark.parametrize("action", ["user", "assistant", "clear", "revoke", "single"])
async def test_context_keeps_no_removed_or_write_only_message(state, action):
    if action == "single":
        state.w.idle_seconds = 0
    t = await record_pair(state, "我在学法语")
    await process(state, t)
    await purge_jobs(state)
    if action in {"user", "assistant"}:
        pair = await state.db.list_messages(t, user_id=U)
        await state.db.delete_message(next(m["id"] for m in pair if m["role"] == action), user_id=U)
    elif action == "clear":
        await state.db.clear_translation(U)
    elif action == "revoke":
        with state.db._connection() as db:
            db.execute(
                """UPDATE conversation_messages
                   SET metadata_json=json_set(metadata_json,'$.review_excluded',1)
                   WHERE role='user'"""
            )
    else:
        state.w.idle_seconds = 600
    if action != "revoke":
        with state.db._connection() as db:
            assert not db.execute("SELECT 1 FROM memory_context_turns").fetchone()
    await record_pair(state, "每天半小时", t)
    await process(state, t)
    assert [r["text"] for r in snapshot(state)["turns"]] == ["每天半小时"]


async def test_same_text_with_different_expiry_is_not_merged(state):
    for topic, days in [("长期计划", None), ("临时计划", 7)]:
        await state.s.run(
            put,
            U,
            scope="user",
            target="",
            kind="fact",
            topic=topic,
            content="用户在学法语",
            agent=A,
            days=days,
            write=True,
        )
    assert (await state.s.dream(U))["merged"] == 0
    assert sum(c["state"] == "active" for c in (await state.s.dashboard(U, A))["cards"]) == 2
