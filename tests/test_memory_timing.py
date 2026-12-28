"""按真实聊天入口验证一轮中两件事的处理、时间边界和关闭自动整理。"""

import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from test_memory_batch import COFFEE, FRENCH, JAVA, active, process, response, snapshot
from test_memory_evolution import A, U, make_state, record_pair
from test_memory_tools import chat, decide, graph
from test_web_search import call

from mercury_agent.application.memory_worker import SessionFact, _expires_at


@pytest.fixture
async def state(tmp_path):
    state = await make_state(tmp_path)
    state.db.track_memory_sessions = True
    return state


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("action", ["saved", "rejected"])
async def test_one_explicit_and_one_independent_fact(state, stream, action):
    steps = [
        call("memory_add", content="我喝咖啡不加糖", evidence="记住" if action == "saved" else ""),
        AIMessage("处理完成"),
    ]
    with graph(state, steps, "react") as (client, _):
        result = chat(client, "记住我喝咖啡不加糖。我用 Java 开发。", stream=stream)
        thread = result["thread_id"]
        if action == "rejected":
            assert not await state.w.schedule_sessions(user=U, agent=A)
            result = decide(client, result, "reject")
        assert result["memory_event"]["data"]["status"] == action
    stats = await process(state, thread, JAVA, COFFEE)
    assert stats["added"] == 1
    assert "咖啡" not in str(snapshot(state))
    assert set(await active(state)) == {JAVA["topic"]}
    assert bool(await state.db.profile_fields(U)) == (action == "saved")


@pytest.mark.parametrize(
    "spoken,phrase,period,expected",
    [
        ("2026-12-31T15:57:00+00:00", "本月准备考试", "month", "2026-12-31T16:00:00.000+00:00"),
        ("2026-12-27T15:57:00+00:00", "这周准备考试", "week", "2026-12-27T16:00:00.000+00:00"),
        ("2026-12-27T16:00:00+00:00", "这个星期备考", "week", "2027-01-03T16:00:00.000+00:00"),
    ],
)
def test_period_ends_at_china_midnight(spoken, phrase, period, expected):
    fact = SessionFact(**(JAVA | {"evidence": phrase, "period": period}))
    assert _expires_at(fact, spoken) == expected


async def test_expired_before_worker_claims(state):
    thread = await record_pair(state, "我这个月在学法语")
    with state.db._connection() as db:
        db.execute("UPDATE conversation_messages SET created_at='2020-01-01T00:00:00+00:00'")
    stats = await process(state, thread, FRENCH | {"evidence": "这个月在学法语", "period": "month"})
    assert not await active(state)
    assert stats["reason"] == "已过期"


async def test_capture_disabled_cancels_unfinished_without_backfill(state):
    thread = await record_pair(state, "我用 Java 开发")
    assert await state.w.schedule_sessions(user=U, agent=A)
    await record_pair(state, "我在学法语", thread)
    state.w.auto_capture = False
    await state.w.start()
    await state.w.stop()
    state.w.auto_capture = True
    assert not await state.w.schedule_sessions(user=U, agent=A)
    assert not await state.w.process_one()
    assert len(await state.db.list_messages(thread, user_id=U)) == 4
    job = (await state.s.dashboard(U, A))["jobs"][0]
    assert job["stats"]["reason"] == "自动整理已关闭"
    state.llm.ainvoke.assert_not_called()


async def test_model_overflow_splits_with_context_but_no_duplicate_writes(state):
    thread = await record_pair(state, "我在学法语")
    await record_pair(state, "我用 Java 开发", thread)
    overflow = SimpleNamespace(content=json.dumps({"facts": [], "overflow": True}))
    state.llm.ainvoke.side_effect = [
        overflow,
        response(FRENCH),
        response(FRENCH, JAVA | {"turn": 2}),
    ]
    stats = await process(state, thread)
    assert state.llm.ainvoke.await_count == 3
    assert stats["added"] == 2
    assert snapshot(state)["turns"][0]["context_only"]
    assert set(await active(state)) == {JAVA["topic"], FRENCH["topic"]}


async def test_shared_context_stays_usable_after_a_correction(state):
    thread = await record_pair(state, "我在学法语")
    await process(state, thread, FRENCH)
    await record_pair(state, "这门语言我每天练半小时", thread)
    plan = FRENCH | dict(
        action="update",
        target_ref="k1",
        turn=2,
        context_turn=1,
        context_evidence="学法语",
        evidence="每天练半小时",
        text="用户每天练法语半小时",
    )
    assert (await process(state, thread, plan))["updated"] == 1
    await record_pair(state, "以后我每天练法语一小时", thread)
    updated = FRENCH | dict(
        action="update",
        target_ref="k1",
        turn=3,
        evidence="每天练法语一小时",
        text="用户每天练法语一小时",
    )
    assert (await process(state, thread, updated))["updated"] == 1
    assert snapshot(state)["known"] == [
        {"ref": "k1", "topic": plan["topic"], "content": plan["text"]}
    ]
    assert (await active(state))[FRENCH["topic"]]["content"] == updated["text"]


async def test_no_evidence_for_pronoun_and_no_guess_from_assistant(state):
    thread = await record_pair(state, "这门语言我每天练半小时")
    invalid = FRENCH | dict(evidence="每天练半小时", text="用户每天练法语半小时")
    assert (await process(state, thread, invalid))["skipped"] == 1
    assert not await active(state)
