"""抽取前旧事实匹配。SQL 范围、版本和证据始终优先于向量结果。"""

import asyncio
import json
from threading import Event

import pytest
from test_memory_evolution import A, U, make_state, record_pair

from mercury_agent.application import memory_session as session
from mercury_agent.application.memory_store import put
from mercury_agent.application.memory_worker import claim


@pytest.fixture
async def state(tmp_path):
    result = await make_state(tmp_path)
    result.db.track_memory_sessions = True
    return result


def add(db, uid, text="每日清晨喝摩卡", user=U, **kwargs):
    base = {"kind": "fact", "scope": "user", "target": "", "created": "2020-01-01T00:00:00+00:00"}
    put(db, user, uid=uid, content=text, agent=A, **(base | {"topic": uid} | kwargs))


def hit(key, user=U, score=0.92, **kwargs):
    return {
        "user_id": user,
        "score": score,
        "memory": "SDK 返回的伪造正文",
        "metadata": {"source": "ledger", "app_id": "test", "ledger_id": key, **kwargs},
    }


async def queued(state, message="我一向点拿铁", thread=None):
    thread = await record_pair(state, message, thread)
    await state.w.schedule_sessions(user=U, agent=A, thread=thread)
    job = await state.s.run(claim, write=True)
    return job, json.loads(job["payload"])


async def test_use_only_ledger_text_and_same_visible_scope(state):
    with state.db._connection() as db:
        add(db, "lexical", "喝拿铁不加糖")
        add(db, "vector")
        add(db, "project", scope="project", target="甲")
        add(db, "another-user", user=state.other)
        add(db, "expired", days=1)
        add(db, "invalid", state="invalid")
        add(db, "manual", "每周整理邮件", kind="preference")
        add(db, "future", created="2099")
        for uid in ("wrong-app", "wrong-owner", "wrong-source", "low", "nan"):
            add(db, uid)
    state.sdk.search.return_value = {
        "results": [
            hit("vector"),
            hit("vector", score=0.55),
            hit("project"),
            hit("another-user"),
            hit("expired"),
            hit("invalid"),
            hit("future"),
            hit("manual"),
            hit("orphan"),
            hit("wrong-app", app_id="different"),
            hit("wrong-owner", user=state.other),
            hit("wrong-source", source="manual"),
            hit("low", score=0.01),
            hit("nan", score=float("nan")),
        ]
    }
    job, payload = await queued(state)
    result = await session.related_snapshot(state.w, job, payload)
    assert result["known"] == [
        {"ref": "k1", "topic": "vector", "content": "每日清晨喝摩卡"},
        {"ref": "k2", "topic": "lexical", "content": "喝拿铁不加糖"},
    ]
    assert payload["known_ids"] == {"k2": "lexical", "k1": "vector"}
    assert "伪造" not in str(result) + str(payload)
    state.sdk.search.assert_called_once()
    assert state.sdk.search.call_args.kwargs["filters"] == {
        "user_id": U,
        "app_id": "test",
    }
    assert state.sdk.search.call_args.kwargs["explain"]


@pytest.mark.parametrize("mode", ["single", "no-facts", "denied", "out-of-scope"])
async def test_skip_remote_when_unnecessary(state, mode):
    with state.db._connection() as db:
        if mode == "out-of-scope":
            add(db, "other", scope="agent", target="another-agent")
        elif mode != "no-facts":
            add(db, "test")
    if mode == "single":
        state.w.idle_seconds = 0
    if mode == "denied":
        state.w.can_write = lambda *a, **kw: False
    job, payload = await queued(state, "我一向点拿铁")
    result = await session.related_snapshot(state.w, job, payload)
    assert not result or not result["known"]
    state.sdk.search.assert_not_called()


@pytest.mark.parametrize("mode", ["error", "timeout", "malformed"])
async def test_unavailable_search_still_uses_local_bm25(state, mode):
    with state.db._connection() as db:
        add(db, "lexical", "拿铁不加糖")
    release = Event()
    state.m.timeout = 0.02
    if mode == "timeout":
        state.sdk.search.side_effect = lambda *a, **kw: release.wait(3)
    elif mode == "malformed":
        state.sdk.search.return_value = {"results": None}
    else:
        state.sdk.search.side_effect = OSError
    job, payload = await queued(state)
    try:
        async with asyncio.timeout(1):
            result = await session.related_snapshot(state.w, job, payload)
    finally:
        release.set()
    assert result["known"] == [{"ref": "k1", "topic": "lexical", "content": "拿铁不加糖"}]
    state.sdk.search.assert_called_once()


@pytest.mark.parametrize("change", ["fact", "authorization", "source", "binding"])
async def test_recheck_while_vector_query_runs(state, change):
    with state.db._connection() as db:
        add(db, "ledger", "拿铁不加糖")
    job, payload = await queued(state)

    def revoke(*args, **kwargs):
        with state.db._connection() as db:
            if change == "fact":
                db.execute("UPDATE memory_cards SET state='invalid'")
            elif change == "authorization":
                state.w.can_write = lambda *a, **kw: False
            elif change == "binding":
                db.execute("UPDATE memory_threads SET project='其他项目'")
            else:
                db.execute("DELETE FROM conversation_messages")
        return [hit("ledger")]

    state.sdk.search.side_effect = revoke
    result = await session.related_snapshot(state.w, job, payload)
    if change == "fact":
        assert result["known"] == [] and payload["known_ids"] == {}
    else:
        assert result is None


async def test_context_only_used_locally_for_follow_up(state):
    first, _ = await queued(state, "我在学法语")
    with state.db._connection() as db:
        db.execute("UPDATE memory_jobs SET status='done'")
        add(db, "语言计划", "我在学法语")
    job, payload = await queued(state, "这门语言每天练半小时", first["thread"])
    result = await session.related_snapshot(state.w, job, payload)
    assert result["known"] == [{"ref": "k1", "topic": "语言计划", "content": "我在学法语"}]
    assert state.sdk.search.call_args.args[0] == "这门语言每天练半小时"


async def test_cap_query_and_known_facts(state):
    with state.db._connection() as db:
        for i in range(60):
            add(db, f"话题{i}", "咖啡" * 60)
    job, payload = await queued(state, "爱喝咖啡" * 260)
    result = await session.related_snapshot(state.w, job, payload)
    assert len(state.sdk.search.call_args.args[0]) == 1000
    assert 0 < len(result["known"]) <= 30
    assert sum(len(r["topic"] + r["content"]) for r in result["known"]) <= 2400


async def test_mixed_question_participates_in_matching_previous_facts(state):
    with state.db._connection() as db:
        add(db, "办公安排", "用户团队正在试行弹性工时")
    msg = "我们团队改成弹性工时了，打卡怎么安排呢？"
    job, payload = await queued(state, msg)
    result = await session.related_snapshot(state.w, job, payload)
    assert state.sdk.search.call_args.args[0] == msg
    assert [k["topic"] for k in result["known"]] == ["办公安排"]
