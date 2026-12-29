"""每轮 Mem0 推断的离线联调。运行实际的 SQLite、队列、发布和召回逻辑。"""

import asyncio
import threading
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from test_memory_evolution import BASE, A, B, U, build_api, make_state, record_pair
from test_memory_tools import chat

from mercury_agent.application import memory_index

TEXT = "我常住北京"
FACT = "用户常住北京"
RESULT = {"results": [{"id": "vector-1", "event": "ADD", "memory": FACT}]}


@pytest.fixture
async def state(tmp_path):
    state = await make_state(tmp_path)
    state.w.per_turn = True
    state.w.idle_seconds = 0
    state.w.can_write = state.agent.can_write_memory
    state.db.track_memory_sessions = state.db.memory_per_turn = True
    state.sdk.add.return_value = RESULT
    return state


def receipt(state, uid="vector-1"):
    """模拟 Mem0.get_all 返回的已落库向量，保留本次 add 的归属信息。"""
    params = state.sdk.add.call_args.kwargs
    return {
        "id": uid,
        "memory": FACT,
        **{k: params[k] for k in ("user_id", "agent_id", "run_id", "metadata")},
    }


async def test_one_mem0_call_reuses_vector_and_limits_scope(state):
    await state.s.bind(U, A, "", "agent")
    await record_pair(state, TEXT)
    assert await state.w.process_one()
    data = await state.s.dashboard(U, A)
    [job] = data["jobs"]
    assert job["status"] == "done" and job["stats"]["added"] == 1
    state.sdk.add.assert_called_once()
    args, kwargs = state.sdk.add.call_args
    assert args == ([{"role": "user", "content": TEXT}],)
    assert kwargs["infer"] is True and kwargs["agent_id"] == A and kwargs["user_id"] == U
    assert "prompt" not in kwargs
    assert kwargs["metadata"]["app_id"] == state.m.app_id
    assert kwargs["metadata"]["source"] == "inferred" and kwargs["metadata"]["job_id"] == job["id"]
    [card] = data["cards"]
    assert (card["content"], card["id"], card["scope"]) == (FACT, "vector-1", "agent")
    assert data["index_sync"] == {"done": 1, "pending": 0, "failed": 0}
    state.sdk.get_all.return_value = {"results": [receipt(state)]}
    await state.w.clean_index(U)
    assert not await memory_index.process_one(state.w)
    state.sdk.add.assert_called_once()
    state.llm.ainvoke.assert_not_called()
    # 即使远端返回同一个高分候选，也只能从本地读取当前账号、当前助手的有效版本。
    state.sdk.search.return_value = {
        "results": [receipt(state) | {"score": 0.98, "memory": "从未授权的内容"}]
    }
    recalled = await state.m.recall("住址", agent_name=A)
    assert FACT in recalled.context and "从未授权" not in recalled.context
    assert not (await state.m.recall("住址", agent_name=B)).items
    assert not (await state.m.for_user(state.other).recall("住址", agent_name=A)).items


async def test_run_is_shared_only_within_read_write_session_and_empty_is_success(state):
    state.sdk.add.return_value = {"results": []}
    with TestClient(build_api(state), headers={"Authorization": "Bearer offline"}) as client:
        thread = chat(client, TEXT)["thread_id"]
        chat(client, "还有小王", thread=thread)
        chat(client, "我喜欢梨")
        state.agent._definitions[A] = SimpleNamespace(
            owner_id=U,
            memory_mode="write",
            context_revision=0,
            knowledge_delegate=None,
            private_knowledge=False,
        )
        chat(client, "我学英语", thread=thread)
        chat(client, "我学法语", thread=thread)
        state.agent._definitions.clear()
        data = client.get(BASE + "/ledger", params={"agent_name": A}).json()
        assert data["per_turn"] and data["session_idle_seconds"] == 0
        assert [j["id"].split(":")[0] for j in data["jobs"]] == [
            "single",
            "single",
            "session",
            "session",
            "session",
        ]
    for _ in range(5):
        assert await state.w.process_one()
    data = await state.s.dashboard(U, A)
    assert all(j["status"] == "done" and j["count"] == 0 for j in data["jobs"])
    assert not data["cards"]
    runs = [call.kwargs["run_id"] for call in state.sdk.add.call_args_list]
    assert runs[0] == runs[1] and len(set(runs)) == 4
    assert state.sdk.add.call_args_list[1].args == ([{"role": "user", "content": "还有小王"}],)
    state.llm.ainvoke.assert_not_called()


async def test_cross_session_duplicate_keeps_one_index_and_both_sources(state):
    await record_pair(state, TEXT)
    assert await state.w.process_one()
    original = receipt(state)
    state.sdk.add.return_value = {"results": [dict(id="second", event="ADD", memory=FACT)]}
    await record_pair(state, "我现在的常住城市是北京")
    assert await state.w.process_one()
    duplicate = receipt(state, "second")
    state.sdk.get_all.return_value = {"results": [duplicate, original]}
    await state.w.clean_index(U)
    state.sdk.delete.assert_called_once_with("second")
    assert not await memory_index.process_one(state.w)
    data = await state.s.dashboard(U, A)
    assert data["jobs"][0]["stats"]["merged"] == 1
    assert len(data["cards"]) == data["index_sync"]["done"] == 1
    with state.db._connection() as db:
        assert (
            db.execute(
                "SELECT COUNT(DISTINCT message_id) FROM memory_sources WHERE card_id='vector-1'"
            ).fetchone()[0]
            == 2
        )


@pytest.mark.parametrize("action", ["delete", "invalidate", "clear", "delete_message", "revoke"])
async def test_inflight_result_cannot_revive_withdrawn_source(state, action):
    thread = await record_pair(state, TEXT)
    assert await state.w.process_one()
    first_run = receipt(state)["run_id"]
    await record_pair(state, "我也喜欢咖啡", thread)
    entered, release = threading.Event(), threading.Event()

    def delayed(*args, **kwargs):
        entered.set()
        assert release.wait(4)
        return {"results": [dict(id="late", event="ADD", memory="用户喜欢咖啡")]}

    state.sdk.add.side_effect = delayed
    task = asyncio.create_task(state.w.process_one())
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        if action == "clear":
            await state.m.delete_all()
        elif action == "delete_message":
            msgs = await state.db.list_messages(thread, user_id=U)
            await state.db.delete_message(msgs[-2]["id"], user_id=U)
        elif action == "revoke":
            state.w.can_write = lambda *args, **kwargs: False
        else:
            await state.s.review(U, "vector-1", action)
    finally:
        release.set()
        await task
    late = receipt(state, "late") | {"memory": "用户喜欢咖啡"}
    state.sdk.search.return_value = {"results": [late | {"score": 0.99}]}
    assert "咖啡" not in (await state.m.recall("咖啡", agent_name=A)).context
    state.sdk.get_all.return_value = {"results": [late]}
    await state.w.clean_index(U)
    state.sdk.delete.assert_any_call("late")
    state.sdk.add.side_effect = None
    state.sdk.add.return_value = {"results": []}
    state.w.can_write = state.agent.can_write_memory
    await record_pair(state, "最近学习摄影", thread)
    assert await state.w.process_one()
    assert receipt(state)["run_id"] != first_run


@pytest.mark.parametrize("manual", [False, True])
async def test_retry_reuses_only_the_matching_vector_receipt(state, manual):
    await record_pair(state, TEXT)
    state.sdk.add.side_effect = TimeoutError()
    assert await state.w.process_one()
    row = receipt(state)
    uid = row["metadata"]["job_id"]
    # 模拟超时时向量已落库，但业务库还未发布。对账不得删除仍在重试的写入。
    state.sdk.get_all.return_value = {"results": [row]}
    await state.w.clean_index(U)
    state.sdk.delete.assert_not_called()
    if manual:
        with state.db._connection() as db:
            db.execute("UPDATE memory_jobs SET status='failed',payload='' WHERE id=?", (uid,))
        # 人工重试可能晚于定时维护。保留可重试的回执，直到任务完成或过期清理。
        await state.w.clean_index(U)
        state.sdk.delete.assert_not_called()
        assert await state.w.retry_job(U, A, uid)
    else:
        with state.db._connection() as db:
            db.execute("UPDATE memory_jobs SET due=0 WHERE id=?", (uid,))
    state.sdk.get_all.return_value = {
        "results": [
            row | {"id": "wrong-user", "user_id": state.other, "memory": "别人的数据"},
            row | {"id": "wrong-run", "run_id": "other", "memory": "别的会话"},
            row | {"id": "wrong-job", "metadata": row["metadata"] | {"job_id": "other"}},
            row,
        ]
    }
    assert await state.w.process_one()
    [card] = (await state.s.dashboard(U, A))["cards"]
    assert card["id"] == row["id"] and card["content"] == FACT
    state.sdk.add.assert_called_once()
    assert not await memory_index.process_one(state.w)


async def test_inventory_started_before_publish_does_not_trigger_reindex(state):
    entered, release = threading.Event(), threading.Event()

    def old_inventory(**kwargs):
        entered.set()
        assert release.wait(4)
        return {"results": []}

    state.sdk.get_all.side_effect = old_inventory
    scan = asyncio.create_task(state.w.clean_index(U))
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        await record_pair(state, TEXT)
        assert await state.w.process_one()
    finally:
        release.set()
        await scan
    assert not await memory_index.process_one(state.w)
    state.sdk.add.assert_called_once()


async def test_receipt_after_failure_remains_hidden_and_expires_with_retry_log(state):
    await record_pair(state, TEXT)
    state.sdk.add.side_effect = TimeoutError()
    assert await state.w.process_one()
    row = receipt(state)
    state.sdk.get_all.return_value = {"results": [row]}
    state.sdk.search.return_value = {"results": [row | {"score": 0.98}]}
    with state.db._connection() as db:
        db.execute("UPDATE memory_jobs SET status='failed',payload='',created='2000-01-01'")
    await state.w.clean_index(U)
    state.sdk.delete.assert_not_called()
    assert not (await state.m.personal(page=1, page_size=10, agent=A))["results"]
    assert not (await state.m.recall("北京", agent_name=A)).items
    assert (await state.s.dream(U))["purged"] == 1
    await state.w.clean_index(U)
    state.sdk.delete.assert_called_once_with("vector-1")


async def test_zero_idle_worker_processes_after_commit_without_manual_schedule(state):
    state.db.track_memory_sessions = state.db.memory_per_turn = False
    await state.w.start()
    try:
        assert state.db.memory_per_turn and state.db.memory_wake is not None
        await record_pair(state, TEXT)
        async with asyncio.timeout(3):
            while (await state.s.dashboard(U, A))["jobs"][0]["status"] != "done":
                await asyncio.sleep(0.01)
        [card] = (await state.s.dashboard(U, A))["cards"]
        assert card["content"] == FACT
        state.sdk.add.assert_called_once()
        state.llm.ainvoke.assert_not_called()
    finally:
        await state.w.stop()
    assert not state.db.memory_per_turn and state.db.memory_wake is None


async def test_restart_finishes_registered_batch_once_then_runs_native(state):
    """切换到每轮模式时只收尾已登记的批次，不扫描之前关闭过自动整理的旧消息。"""

    # 启动巡检可能晚于旧批次的索引写入。模拟目录必须反映已写入的向量，
    # 否则巡检会误判索引丢失，额外触发一次 infer=False 补写。
    def add(content, *, user_id, metadata, infer, **kwargs):
        if not infer:
            row = {"id": "vector-1", "user_id": user_id, "metadata": metadata, "memory": content}
            state.sdk.get_all.return_value = {"results": [row]}
        return state.sdk.add.return_value

    state.sdk.add.side_effect = add
    state.db.memory_per_turn = False
    state.db.track_memory_sessions = False
    thread = await record_pair(state, "未登记的发言")
    state.db.track_memory_sessions = True
    await record_pair(state, TEXT, thread)
    assert (await state.s.dashboard(U, A))["waiting_sessions"] == 1
    await state.w.start()
    try:
        async with asyncio.timeout(3):
            while not (await state.s.dashboard(U, A))["index_sync"]["done"]:
                await asyncio.sleep(0.01)
        state.llm.ainvoke.assert_awaited_once()
        assert "未登记的发言" not in str(state.llm.ainvoke.await_args)
        assert state.sdk.add.call_args.kwargs["infer"] is False
        state.sdk.add.return_value = {"results": []}
        await record_pair(state, "这是一道问题吗", thread)
        async with asyncio.timeout(3):
            while (await state.s.dashboard(U, A))["jobs"][0]["status"] != "done":
                await asyncio.sleep(0.01)
        assert len((await state.s.dashboard(U, A))["jobs"]) == 2
        assert [call.kwargs["infer"] for call in state.sdk.add.call_args_list] == [False, True]
        state.llm.ainvoke.assert_awaited_once()
    finally:
        await state.w.stop()


async def test_restart_in_batch_mode_preserves_pending_native_job(state):
    await record_pair(state, TEXT)
    state.w.per_turn = False
    state.w.idle_seconds = 600
    await state.w.process_one()
    assert state.sdk.add.call_args.kwargs["infer"] is True
    state.llm.ainvoke.assert_not_awaited()
