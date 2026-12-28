"""Mem0 只提供受管条目的版本和分数，所有读取入口复核 SQLite。"""

import pytest
from test_memory_evolution import A, B, U, make_state, record_pair
from test_memory_related import add, queued

from mercury_agent.application import memory_session as session
from mercury_agent.connectors.context import as_user
from mercury_agent.core.errors import MemoryNotFoundError


def inferred(key, *, semantic=0.8, **extra):
    return {
        "id": key,
        "user_id": U,
        "run_id": "mercury:test",
        "metadata": {"app_id": "test", "source": "inferred"},
        "memory": "向量库里的未审原文",
        "score": 0.31,
        "score_details": {"semantic_score": semantic},
        **extra,
    }


@pytest.fixture
async def state(tmp_path):
    state = await make_state(tmp_path)
    state.db.track_memory_sessions = True
    with state.db._connection() as db:
        add(db, "first", "用户喝摩卡不加糖", topic="饮料", source="session")
        add(db, "second", "同事喝拿铁加奶", topic="饮料", source="session")
        add(db, "another", scope="agent", target=B)
        add(db, "mine", scope="agent", target=A)
        add(db, "retired", state="invalid")
        add(db, "expired", days=1)
        add(db, "foreign", user=state.other)
        add(db, "weak")
        add(db, "wrong-app")
    hits = [
        inferred("first"),
        inferred("second"),
        inferred("first", score=0.2),
        inferred("mine"),
        inferred("another"),
        inferred("retired"),
        inferred("expired"),
        inferred("foreign"),
        inferred("not-committed"),
        inferred("weak", semantic=0.1, score=0.9),
        inferred("wrong-app", metadata={"app_id": "other", "source": "inferred"}),
        inferred("missing-source", metadata={}),
        inferred("missing-run", run_id=None),
    ]
    state.sdk.search.return_value = state.sdk.get_all.return_value = {"results": hits}
    return state


async def test_same_topic_hits_keep_distinct_versions_across_surfaces(state):
    # 没有共同词。只要语义分过阈值，就应保留 SDK 的融合分，即使它低于语义阈值。
    query = "口味如何"
    thread = await record_pair(state, query)
    recall = await state.m.recall(query, agent_name=A, thread_id=thread)
    assert {r["card_id"] for r in recall.items} == {"first", "second", "mine"}
    turn = state.agent._memory_turn({}, U, A, thread, query)
    with as_user(U):
        items = await turn.search(query)
    assert {r["content"] for r in items} == {"用户喝摩卡不加糖", "同事喝拿铁加奶", "每日清晨喝摩卡"}
    results = await state.m.search(query)
    assert {r["id"] for r in results} == {"first", "second"}
    assert all(r["origin"] == "card" and r["score"] == 0.31 for r in results)
    page = await state.m.personal(page=1, page_size=30, query=query, agent=A)
    assert {r["id"] for r in page["results"]} == {"first", "second", "mine"}
    assert "未审原文" not in str((items, recall, results, page))
    assert state.sdk.search.call_args.kwargs["filters"] == {"user_id": U, "app_id": "test"}
    assert state.sdk.search.call_args.kwargs["explain"] is True


async def test_related_snapshot_can_find_inferred_ids(state):
    job, payload = await queued(state, "我喜欢甜口")
    snapshot = await session.related_snapshot(state.w, job, payload)
    assert {r["content"] for r in snapshot["known"]} == {"用户喝摩卡不加糖", "同事喝拿铁加奶"}


async def test_direct_mem0_endpoints_cannot_manage_or_expose_card_copies(state):
    assert not (await state.m.list())["results"]
    assert "未审原文" not in str(await state.m.personal(page=1, page_size=30))
    summary = await state.m.summary()
    assert "未审原文" not in str(summary)
    assert "用户喝摩卡不加糖" in summary["summary"]
    for item in state.sdk.get_all.return_value["results"]:
        state.sdk.get.return_value = item
        for method in (state.m.get, state.m.history, state.m.delete):
            with pytest.raises(MemoryNotFoundError):
                await method(item["id"])
        with pytest.raises(MemoryNotFoundError):
            await state.m.update(item["id"], text="新内容", metadata=None)
    state.sdk.update.assert_not_called()
    state.sdk.history.assert_not_called()
    state.sdk.delete.assert_not_called()


@pytest.mark.parametrize("entry", ["recall", "tool", "page"])
async def test_deletion_while_waiting_for_sdk_hides_content(state, entry):
    def search(*args, **kwargs):
        with state.db._connection() as db:
            db.execute("UPDATE memory_cards SET state='invalid' WHERE id='first'")
        return {"results": [inferred("first")]}

    state.sdk.search.side_effect = search
    query = "摩卡"
    if entry == "recall":
        result = await state.m.recall(query, agent_name=A)
    elif entry == "tool":
        thread = await record_pair(state, query)
        turn = state.agent._memory_turn({}, U, A, thread, query)
        with as_user(U):
            result = await turn.search(query)
    else:
        result = await state.m.personal(page=1, page_size=30, query=query, agent=A)
    assert "不加糖" not in str(result)
    assert "未审原文" not in str(result)
