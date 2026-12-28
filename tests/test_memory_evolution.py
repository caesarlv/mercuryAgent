"""七阶段的离线联调。只使用临时 SQLite，模型、向量服务均为替身。"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr

from mercury_agent.api.error_handlers import register_error_handlers
from mercury_agent.api.identity import credential_error
from mercury_agent.api.v1.router import router
from mercury_agent.application import memory_index
from mercury_agent.application.local_data import LocalDataService
from mercury_agent.application.memory import MemoryService
from mercury_agent.application.memory_store import put
from mercury_agent.application.memory_worker import MemoryWorker
from mercury_agent.application.services import (
    AgentApprovalResult,
    AgentResult,
    AgentService,
    ApplicationServices,
)
from mercury_agent.connectors.credentials import CredentialError
from mercury_agent.core.errors import MemoryNotFoundError, ResourceConflictError

U, A, B = "local-user", "agent-common", "other"
BASE = "/api/v1/memories"


def answer(city="北京", **changes):
    fact = dict(
        topic="常住城市",
        text="用户常住" + city,
        evidence=city,
        anchor=city,
        confidence=0.98,
        importance=0.8,
    )
    return SimpleNamespace(content=json.dumps({"facts": [fact | changes]}, ensure_ascii=False))


@pytest.fixture
async def state(tmp_path):
    return await make_state(tmp_path)


async def make_state(tmp_path):
    db = LocalDataService(tmp_path / "temporary.sqlite3")
    await db.initialize()
    other = (await db.create_user(username="other", display_name="其他"))["id"]
    sdk = Mock()
    sdk.search.return_value = {"results": []}
    sdk.get_all.return_value = {"results": []}
    sdk.add.return_value = {"results": [{"id": "mock-id", "event": "ADD"}]}
    m = MemoryService(sdk, user_id=U, app_id="test", records=db)
    model = Mock(ainvoke=AsyncMock(return_value=answer()))
    # 此夹具覆盖原批次协议，逐轮原生模式见 test_memory_native.py。
    worker = MemoryWorker(m, model, 3600, per_turn=False)
    m.worker = worker
    rt = Mock(
        chat=AsyncMock(return_value=AgentResult(answer="RAG 答案 500 元")),
        pending_approvals=AsyncMock(return_value=[]),
    )
    service = AgentService({A: rt, B: rt}, m)
    return SimpleNamespace(
        db=db, m=m, s=m.store, w=worker, llm=model, sdk=sdk, agent=service, rt=rt, other=other
    )


async def send(state, text, thread=None, agent=A):
    t = await state.db.get_or_create_for_chat(
        user_id=U, agent_name=agent, conversation_id=thread, message=text
    )
    result = await state.agent.chat(message=text, thread_id=t, agent_name=agent)
    await state.db.save_assistant_message(user_id=U, conversation_id=t, content=result.answer or "")
    return result


async def test_background_queue_and_scheduled_cleanup(state):
    # 缩短测试时钟，确认自动调度确实运行，不手动调用 process_one 或 dream。
    from mercury_agent.application.memory import memory_time

    assert memory_time("2026-12-24T15:59:59.999+00:00")["datekey"] == 20261224
    boundary = memory_time("2026-12-24T16:00:00+00:00")
    assert boundary["datekey"] == 20261225
    assert boundary["timestamp_ms"] == 1798128000000
    state.w.interval = 0.05
    await state.w.start()
    try:
        await send(state, "我住在北京")
        async with asyncio.timeout(4):
            while True:
                data = await state.s.dashboard(U, A)
                if (
                    data["dream"]
                    and data["index_sync"]["done"]
                    and data["jobs"][0]["status"] == "done"
                ):
                    break
                await asyncio.sleep(0.02)
        assert state.llm.ainvoke.await_count == 1
        assert data["cards"][0]["content"] == "用户常住北京"
        meta = state.sdk.add.call_args.kwargs["metadata"]
        assert memory_time(data["jobs"][0]["created"]) == {
            k: meta[k] for k in ("timestamp_ms", "datekey")
        }
        item = (await state.m.personal(page=1, page_size=10, agent=A))["results"][0]
        assert item["timestamp_ms"] == meta["timestamp_ms"] and item["datekey"] == meta["datekey"]
        assert state.sdk.get_all.called
    finally:
        await state.w.stop()


async def test_question_and_reference(state):
    state.rt.chat.return_value = AgentResult(answer="你现在住在哪个城市？")
    t = (await send(state, "继续")).thread_id
    await send(state, "北京", t)
    state.llm.ainvoke.assert_not_called()
    state.llm.ainvoke.return_value = SimpleNamespace(content='{"facts":[]}')
    assert await state.w.process_one()
    assert await state.w.process_one()
    prompt = state.llm.ainvoke.await_args.args[0][1][1]
    # 裸 SDK 只有当前输入，没有上轮助手回复或从其猜出的提问类型。
    assert [r["text"] for r in json.loads(prompt)["turns"]] == ["北京"]
    assert "你现在住在哪个城市" not in prompt and "常住城市" not in prompt
    assert not (await state.s.dashboard(U, A))["cards"]
    state.rt.chat.return_value = AgentResult(answer="RAG 答案 500 元")
    t = (await send(state, "查报销标准")).thread_id
    turn = await send(state, "记住这个", t)
    assert turn.memory_event["type"] != "memory_saved"
    assert not await state.db.profile_fields(U)
    assert all("500" not in field["value"] for field in (await state.db.profile_fields(U)).values())


async def test_async_versions_filter_evidence_and_user(state):
    await send(state, "我现在住北京")
    assert await state.w.process_one()
    first = (await state.s.dashboard(U, A))["cards"][0]
    assert first["content"] == "用户常住北京"
    assert not state.sdk.add.called
    assert await memory_index.process_one(state.w)
    assert state.sdk.add.call_args.kwargs["infer"] is False
    # 更正必须引用这一批已提供的版本，裸 SDK 单条写入不提供旧事实。
    state.db.track_memory_sessions = True
    state.llm.ainvoke.return_value = answer("上海", action="update", target_ref="k1")
    t = await record_pair(state, "我现在常住上海")
    assert await state.w.schedule_sessions(user=U, agent=A, thread=t)
    await state.w.process_one()
    assert await memory_index.process_one(state.w)
    newest, old = (await state.s.dashboard(U, A))["cards"]
    assert old["state"] == "superseded" and newest["previous"] == old["id"]
    state.sdk.search.return_value = [
        dict(id="a", score=1, user_id=U, memory="北京", metadata={"ledger_id": old["id"]})
    ]
    result = await state.m.recall("常住城市", agent_name=A)
    assert "上海" in result.context and "北京" not in result.context
    assert not (await state.m.for_user(state.other).recall("常住城市", agent_name=A)).items
    await send(state, "我现在住天津")
    await state.w.process_one()
    assert state.sdk.add.call_count == 2
    assert not await state.w.enqueue(U, A, "t", "我的密码是123", [])
    assert await state.w.enqueue(U, A, "t", "北京", [])
    state.llm.ainvoke.return_value = SimpleNamespace(content='{"facts":[]}')
    assert await state.w.process_one()
    assert (await state.s.dashboard(U, A))["jobs"][0]["count"] == 0


async def test_pinned_project_and_private_scope(state):
    await state.s.bind(U, A, "P", "project")
    await state.s.bind(U, B, "P", "user")
    t = (await send(state, "开始")).thread_id
    await state.s.run(
        put,
        U,
        scope="project",
        target="P",
        kind="preference",
        topic="代码风格",
        content="使用中文注释",
        agent=A,
        thread=t,
        write=True,
    )
    assert "中文注释" in (await state.m.recall("写代码", agent_name=B)).context
    await state.s.bind(U, A, "Q", "project")
    assert "中文注释" not in (await state.m.recall("写代码", agent_name=A)).context
    assert "中文注释" in (await state.m.recall("写代码", agent_name=A, thread_id=t)).context
    await state.s.run(
        put,
        U,
        scope="agent",
        target=A,
        kind="preference",
        topic="回答详略",
        content="回答要简洁",
        agent=A,
        write=True,
    )
    assert "简洁" not in (await state.m.recall("回答", agent_name=B)).context
    await state.db.set_profile(U, {"周报顺序": "周报先写风险"}, source="manual")
    await state.db.set_profile(U, {"周报顺序": "周报先写进度，风险放最后"}, source="manual")
    ctx = (await state.m.recall("写周报", agent_name=B)).context
    assert "先写进度" in ctx and "先写风险" not in ctx
    assert (await state.s.dashboard(U, A))["changes"][0]["action"] == "UPDATE"
    assert not (await state.m.for_user(state.other).recall("写周报", agent_name=B)).items


async def test_tool_success_is_not_evidence_of_task_completion(state):
    trace = [("catalog_lookup", True), ("catalog_read", True)]
    for i in range(3):
        await state.w.enqueue(U, A, str(i), "查询文档", trace)
        await state.w.enqueue(U, A, str(i), "查询文档", [("failed_tool", False)])
    assert not (await state.s.dream(U))["proposed"]
    rows = (await state.s.dashboard(U, A))["cards"]
    assert len(rows) == 6 and all(r["kind"] == "episode" for r in rows)
    assert {r["evidence"] for r in rows} == {"success", "failed"}


async def pending_procedure(state):
    """模拟旧版待审数据，清理策略变化不能影响原建议的审核和可见范围。"""
    return await state.s.run(
        put,
        U,
        agent=A,
        scope="agent",
        target=A,
        kind="procedure",
        topic="catalog_lookup → catalog_read",
        content="资料目录查询 catalog_lookup → catalog_read",
        state="pending",
        source="dream",
        write=True,
    )


async def test_dream_and_approval(state):
    uid = await pending_procedure(state)
    assert not (await state.s.dream(U))["proposed"]
    pending = (await state.s.dashboard(U, A))["cards"][0]
    assert pending["state"] == "pending" and pending["id"] == uid
    assert not (await state.m.recall("catalog_lookup", agent_name=A)).context
    with pytest.raises(MemoryNotFoundError):
        await state.s.review(state.other, pending["id"], "approve")
    await state.s.review(U, pending["id"], "approve")
    assert "已确认的经验" in (await state.m.recall("catalog_lookup", agent_name=A)).context
    with pytest.raises(ResourceConflictError):
        await state.s.review(U, pending["id"], "approve")
    assert not (await state.m.recall("catalog_lookup", agent_name=B)).context
    await state.s.review(U, pending["id"], "invalidate")
    assert not (await state.m.recall("catalog_lookup", agent_name=A)).context


async def test_bm25_expiry_merge_and_degraded_recall(state):
    for topic in ["第一条", "第二条"]:
        await state.s.run(
            put,
            U,
            agent=A,
            scope="user",
            target="",
            kind="fact",
            topic=topic,
            content="研究 RAG-99",
            write=True,
        )
    assert (await state.s.dream(U))["merged"] == 1
    state.sdk.search.side_effect = OSError()
    result = await state.m.recall("RAG-99", agent_name=A)
    assert "RAG-99" in result.context and result.status == "unavailable"
    with state.db._connection() as db:
        db.execute("UPDATE memory_cards SET expires='2001' WHERE state='active'")
    assert not (await state.m.recall("RAG-99", agent_name=A)).context
    assert (await state.s.dream(U))["expired"] == 1


async def test_retries_and_recovery(state):
    state.llm.ainvoke.side_effect = [OSError(), answer()]
    await send(state, "我常住北京")
    await state.w.process_one()
    assert (await state.s.dashboard(U, A))["jobs"][0]["status"] == "queued"
    with state.db._connection() as conn:
        conn.execute("UPDATE memory_jobs SET status='running'")
    await state.w.start()
    try:
        async with asyncio.timeout(3):
            while (await state.s.dashboard(U, A))["jobs"][0]["status"] != "done":
                await asyncio.sleep(0.02)
        assert len((await state.s.dashboard(U, A))["cards"]) == 1
    finally:
        await state.w.stop()


async def test_clear_during_extraction(state):
    started = asyncio.Event()
    release = asyncio.Event()

    async def extract(_):
        started.set()
        await release.wait()
        return answer()

    state.llm.ainvoke.side_effect = extract
    await send(state, "我住北京")
    task = asyncio.create_task(state.w.process_one())
    await asyncio.wait_for(started.wait(), 2)
    await state.m.delete_all()
    release.set()
    await task
    state.sdk.add.assert_not_called()
    assert not (await state.s.dashboard(U, A))["cards"]


async def test_stream_and_hitl(state):
    async def stream(**kwargs):
        yield (
            "tool_finished",
            {"tool_name": "query_library", "status": "completed", "output": "RAG 返回 500 元"},
        )
        yield "assistant_message", {"delta": "助手答复"}

    state.rt.stream_events = stream
    events = [
        event
        async for event in state.agent.stream_chat(
            message="我住北京", agent_name=A, thread_id=None, run_id="run", request_id="r"
        )
    ]
    assert [e.type for e in events][-2:] == ["memory_queued", "turn_finished"]
    state.llm.ainvoke.assert_not_called()
    # 时间戳和随机 ID 也可能含 500，检查完整的工具输出片段。
    assert "500 元" not in str(await state.s.dashboard(U, A))
    assert await state.w.process_one()
    assert "助手答复" not in str(state.llm.ainvoke.await_args)
    assert "500 元" not in str(state.llm.ainvoke.await_args)
    state.rt.pending_approvals.return_value = [{"interrupt_id": "a", "request": {"name": "demo"}}]
    state.rt.last_user_message = AsyncMock(return_value="我常住上海")
    state.rt.resume_approval = AsyncMock(
        return_value=AgentApprovalResult("t", "completed", "成功", user_message="我常住上海")
    )
    await state.agent.approve(thread_id="t", agent_name=A, interrupt_id="a", decision="approve")
    assert len((await state.s.dashboard(U, A))["jobs"]) == 2


@pytest.fixture
def client(state):
    app = build_api(state)
    with TestClient(app, headers={"Authorization": "Bearer offline"}) as c:
        yield c


async def test_personal_views_and_fallback(state, client):
    await state.db.set_profile(U, {"instructions": "用中文"}, source="manual")
    await state.db.set_profile(U, {"联系人": "产品是小林"}, source="manual")
    await send(state, "我住北京")
    await state.w.process_one()
    state.sdk.get_all.return_value = {
        "results": [
            {"id": "old", "user_id": U, "memory": "旧内容", "created_at": "2001-01-01"},
            {"id": "not-mine", "user_id": state.other, "memory": "不应出现"},
            {"id": "index", "user_id": U, "memory": "索引", "run_id": "ledger-v3"},
        ]
    }
    response = client.post(BASE + "/personal", json={"agent_name": A}).json()
    assert [x["memory"] for x in response["results"]] == [
        "用户常住北京",
        "联系人：产品是小林",
        "旧内容",
    ]
    state.sdk.get_all.side_effect = OSError()
    response = client.post(BASE + "/personal", json={"agent_name": A}).json()
    assert response["partial"] and len(response["results"]) == 2


def build_api(state):
    app = FastAPI()
    register_error_handlers(app)
    app.add_exception_handler(CredentialError, credential_error)
    app.include_router(router)
    app.state.connector_settings = SimpleNamespace(
        connector_access_keys={U: SecretStr("offline")}, connector_admins=[]
    )
    app.state.services = ApplicationServices(
        langchain=Mock(), agent=state.agent, records=state.db, memory=state.m
    )
    return app


def test_management_api(client, state):
    assert client.get(BASE + "/ledger?agent_name=bad").status_code == 404
    assert (
        client.get(BASE + "/ledger?agent_name=" + A + "&user_id=" + state.other).status_code == 403
    )
    bind = {"agent_name": A, "project": "P", "default_scope": "project"}
    assert client.put(BASE + "/binding", json=bind).status_code == 200
    body = {"agent_name": A, "scope": "project", "topic": "写作", "text": "使用中文", "days": 2}
    assert client.post(BASE + "/cards", json={**body, "days": 0}).status_code == 422
    uid = client.post(BASE + "/cards", json=body).json()["id"]
    assert client.post(BASE + "/dream").status_code == 200
    assert client.get(BASE + "/ledger?agent_name=" + A).json()["cards"][0]["id"] == uid
    assert (
        client.post(BASE + "/cards/" + uid + "/review", json={"action": "approve"}).status_code
        == 409
    )
    assert (
        client.post(BASE + "/cards/" + uid + "/review", json={"action": "delete"}).status_code
        == 200
    )


async def test_duplicate_retry_frozen_and_expired_index(state):
    job_id = await state.w.enqueue(U, A, "t", "我住北京", [])
    key = job_id + "-0"
    state.sdk.add.side_effect = TimeoutError()
    await state.w.process_one()
    assert await memory_index.process_one(state.w)
    result = await state.s.dashboard(U, A)
    assert result["jobs"][0]["status"] == "done"
    assert result["index_sync"]["pending"] == 1
    assert result["cards"][0]["content"] == "用户常住北京"
    row = {
        "user_id": U,
        "id": "vec",
        "run_id": "ledger-v3",
        "memory": "用户常住北京",
        "metadata": {"source": "ledger", "app_id": "test", "ledger_id": key},
    }
    state.sdk.get_all.return_value = {"results": [row]}
    with state.db._connection() as db:
        db.execute("UPDATE memory_index_jobs SET due=0")
    assert await memory_index.process_one(state.w)
    assert state.llm.ainvoke.await_count == 1 and state.sdk.add.call_count == 1
    assert not (await state.m.list())["results"]
    await state.w.clean_index(U)
    state.sdk.delete.assert_not_called()
    await state.s.review(U, key, "invalidate")
    state.sdk.get_all.return_value = {
        "results": [row, row | {"user_id": state.other}, {"user_id": U, "id": "manual"}]
    }
    await state.w.clean_index(U)
    state.sdk.delete.assert_called_once_with("vec")


async def test_same_topic_explicit_precedence_and_weather_not_residence(state):
    await state.db.set_profile(U, {"常住城市": "我住在北京"}, source="manual")
    await state.s.run(
        put,
        U,
        scope="agent",
        target=A,
        kind="preference",
        topic="常住城市",
        content="我住在上海",
        agent=A,
        write=True,
    )
    assert "北京" not in (await state.m.recall("我住哪", agent_name=A)).context
    assert "上海" not in (await state.m.recall("我住哪", agent_name=B)).context
    state.rt.chat.return_value = AgentResult(answer="你现在住在哪个城市？")
    t = (await send(state, "天气预报")).thread_id
    await send(state, "北京", t)
    state.llm.ainvoke.return_value = SimpleNamespace(content='{"facts":[]}')
    assert await state.w.process_one()
    assert await state.w.process_one()
    assert all(j["count"] == 0 for j in (await state.s.dashboard(U, A))["jobs"])
    assert not [c for c in (await state.s.dashboard(U, A))["cards"] if c["kind"] == "fact"]


async def test_rejected_experience_not_resuggested(state):
    uid = await pending_procedure(state)
    await state.s.review(U, uid, "reject")
    for i in range(2):
        trace = [("catalog_lookup", True), ("catalog_read", True)]
        await state.w.enqueue(U, A, str(i), "查询文档", trace)
    assert not (await state.s.dream(U))["proposed"]
    assert "已确认的经验" not in (await state.m.recall("catalog_lookup", agent_name=A)).context


def review_answer(**changes):
    return answer(
        **(
            dict(
                topic="外语计划",
                text="用户计划每天练法语半小时",
                action="upsert",
                context_turn=1,
                context_evidence="学法语",
                anchor="法语",
                turn=2,
                evidence="每天练半小时",
            )
            | changes
        )
    )


async def record_pair(state, text, thread=None, *, user=U, agent=A, write=True, status="completed"):
    thread = await state.db.get_or_create_for_chat(
        user_id=user, agent_name=agent, conversation_id=thread, message=text, memory_write=write
    )
    await state.db.save_assistant_message(
        user_id=user,
        conversation_id=thread,
        content="工具和助手给出的无关答案：地点是上海",
        status=status,
    )
    return thread


async def language_session(state, *, last="这门语言每天练半小时"):
    state.db.track_memory_sessions = True
    t = await record_pair(state, "我在学法语")
    await record_pair(state, last, t)
    return t


async def test_session_long_chat_source_and_isolation(state, client):
    await state.s.bind(U, A, "开发组", "project")
    old = await record_pair(state, "旧消息不回填")
    state.db.track_memory_sessions = True
    t = await record_pair(state, "我在学法语", old)
    for text in (
        "不要记我的家庭信息",
        "我的密码是123",
        "记住，周报格式：先风险",
        "仅本助手：私有内容",
    ):
        await record_pair(state, text, t)
    await record_pair(state, "失败的输入", t, status="failed")
    await record_pair(state, "关闭写入的消息", t, write=False)
    for i in range(18):
        await record_pair(state, f"第{i}个例子", t)
    await record_pair(state, "这门语言每天练半小时", t)
    await state.s.bind(U, A, "产品组", "project")
    state.llm.ainvoke.return_value = review_answer(turn=20)
    await language_session(state)
    other = await record_pair(state, "别的用户", user=state.other)
    await record_pair(state, "也不能被看到", other, user=state.other)
    path = BASE + "/sessions/review"
    req = {"agent_name": A, "thread_id": t}
    assert client.post(path + "?user_id=" + state.other, json=req).status_code == 403
    assert client.post(path, json=req | {"thread_id": other}).status_code == 404
    assert client.post(path, json=req | {"agent_name": B}).status_code == 404
    assert not await state.w.schedule_sessions()
    response = client.post(path, json=req)
    assert response.status_code == 202 and response.json()["queued"] == 1
    assert client.post(path, json=req).json()["queued"] == 0
    await record_pair(state, "后来补充的内容", t)
    await state.w.process_one()
    data = json.loads(state.llm.ainvoke.await_args.args[0][1][1])
    assert [x["text"] for x in data["turns"]] == [
        "我在学法语",
        *[f"第{i}个例子" for i in range(18)],
        "这门语言每天练半小时",
    ]
    assert "上海" not in str(data)
    assert not (await state.s.dashboard(U, A))["cards"]
    assert not (await state.m.recall("法语", agent_name=B)).items
    assert "半小时" in (await state.m.recall("法语", agent_name=A, thread_id=t)).context
    await state.s.bind(U, A, "开发组", "project")
    item = client.post(BASE + "/personal", json={"agent_name": A}).json()["results"][0]
    assert item["target"] == "开发组" and item["source"] == "session"
    assert "第20轮" in item["evidence"]
    job = client.get(BASE + "/ledger?agent_name=" + A).json()["jobs"][0]
    assert job["kind"] == "session" and job["count"] == 1 and "payload" not in job


@pytest.mark.parametrize(
    "bad",
    [
        {"turn": 3},
        {"context_turn": 2},
        {"evidence": "错误引用"},
        {"confidence": 0.2},
        {"context_evidence": "助手生成"},
        {"text": "用户的密码是123"},
        {"text": "用户常住北京"},
        {"action": "retract"},
    ],
)
async def test_session_reject_invalid_sources(state, bad):
    await language_session(state)
    state.llm.ainvoke.return_value = review_answer(**bad)
    await state.w.schedule_sessions(user=U, agent=A)
    assert await state.w.process_one()
    state.sdk.add.assert_not_called()
    assert not (await state.s.dashboard(U, A))["cards"]


async def test_session_autoschedule_idle_and_restart(state):
    t = await language_session(state)
    state.llm.ainvoke.return_value = review_answer()
    with state.db._connection() as db:
        db.execute("UPDATE memory_session_turns SET finished_ms=finished_ms-601000")
    await state.w.start()
    try:
        async with asyncio.timeout(3):
            while not (await state.s.dashboard(U, A))["index_sync"]["done"]:
                await asyncio.sleep(0.02)
    finally:
        await state.w.stop()
    restarted = MemoryWorker(state.m, state.llm, 3600, per_turn=False)
    assert not await restarted.schedule_sessions(user=U, agent=A, thread=t)
    assert state.llm.ainvoke.await_count == 1 and state.sdk.add.call_count == 1
    assert "半小时" in (await state.m.recall("法语", agent_name=A)).context


async def test_session_trigger_size_and_retry(state):
    state.w.max_turns = 2
    await language_session(state)
    assert len(await state.w.schedule_sessions()) == 1
    state.llm.ainvoke.return_value = review_answer()
    state.sdk.add.side_effect = OSError()
    await state.w.process_one()
    assert await memory_index.process_one(state.w)
    assert (await state.s.dashboard(U, A))["index_sync"]["pending"] == 1
    state.sdk.add.side_effect = None
    with state.db._connection() as db:
        db.execute("UPDATE memory_index_jobs SET due=0")
    assert await memory_index.process_one(state.w)
    assert state.llm.ainvoke.await_count == 1
    assert (await state.s.dashboard(U, A))["jobs"][0]["count"] == 1
    assert state.sdk.add.call_count == 2


@pytest.mark.parametrize(
    "case", ["message", "thread", "disabled", "clear", "scope", "newer", "duplicate"]
)
async def test_session_revocation_and_no_overwrite(state, case):
    state.w.can_write = state.agent.can_write_memory
    t = await language_session(state)
    assert await state.w.schedule_sessions(user=U, agent=A)

    async def change(_):
        if case == "message":
            messages = await state.db.list_messages(t, user_id=U)
            await state.db.delete_message(messages[0]["id"], user_id=U)
        elif case == "thread":
            await state.db.delete_conversation(t, user_id=U)
        elif case == "disabled":
            state.agent._definitions[A] = SimpleNamespace(memory_mode="off", owner_id=U)
        elif case == "clear":
            await state.m.delete_all()
        elif case == "scope":
            await state.db.set_profile(U, {"外语计划": "我学英语"}, source="manual")
        else:
            await state.s.run(
                put,
                U,
                scope="user",
                target="",
                kind="fact",
                agent=B,
                topic="外语计划" if case == "newer" else "别的主题",
                content="改学西班牙语" if case == "newer" else "用户计划每天练法语半小时。",
                created="2099-01-01T00:00:00.000+00:00" if case == "newer" else None,
                write=True,
            )
        return review_answer()

    state.llm.ainvoke.side_effect = change
    assert await state.w.process_one()
    state.sdk.add.assert_not_called()
    assert not any(c["source"] == "session" for c in (await state.s.dashboard(U, A))["cards"])


@pytest.mark.parametrize("retract", [True, False])
async def test_session_changes_previous_fact(state, retract):
    old = await state.s.run(
        put,
        U,
        scope="user",
        target="",
        kind="fact",
        agent=A,
        topic="外语计划",
        content="用户每天练法语一小时",
        source="extraction",
        write=True,
    )
    last = "我放弃这个计划了" if retract else "这个计划改成每天练半小时"
    await language_session(state, last=last)
    state.llm.ainvoke.return_value = (
        review_answer(action="retract", target_ref="k1", evidence="放弃这个计划")
        if retract
        else review_answer(action="update", target_ref="k1")
    )
    await state.w.schedule_sessions(user=U, agent=A)
    await state.w.process_one()
    cards = (await state.s.dashboard(U, A))["cards"]
    if retract:
        assert cards[0]["id"] == old and cards[0]["state"] == "invalid"
        state.sdk.add.assert_not_called()
        assert not (await state.m.recall("法语", agent_name=A)).items
    else:
        assert cards[0]["previous"] == old and cards[1]["state"] == "superseded"
        assert "半小时" in cards[0]["content"]


async def test_cleanup_boundaries_and_sequences(state):
    for text, target in [
        ("Python 3.12", ""),
        ("Python 312", ""),
        ("Python 3.12。", ""),
        ("Python 3.12", A),
    ]:
        await state.s.run(
            put,
            U,
            agent=A,
            scope="agent" if target else "user",
            target=target,
            topic=text,
            kind="fact",
            content=text,
            write=True,
        )
    for seq in [
        [("a", True), ("b", True)],
        [("b", True), ("a", True)],
        [("a", True), ("b", False)],
    ]:
        await state.w.enqueue(U, A, "one", "查资料", seq)
    with state.db._connection() as db:
        db.execute("UPDATE memory_cards SET hits=3 WHERE kind='fact'")
    report = await state.s.dream(U)
    assert report["merged"] == 1 and report["proposed"] == 0
    assert any(c["hits"] == 6 for c in (await state.s.dashboard(U, A))["cards"])
    await state.w.enqueue(U, A, "two", "查资料", [("a", True), ("b", True)])
    assert (await state.s.dream(U))["proposed"] == 0


def chat_result(client, text, thread=None, *, stream=False):
    resp = client.post(
        "/api/v1/agent/chat" + ("/stream" if stream else ""),
        json={"agent_name": A, "message": text, "thread_id": thread},
    )
    assert resp.is_success, resp.text
    if not stream:
        row = resp.json()
        return row["thread_id"], row["answer"], row["memory_event"]
    events = [json.loads(line[6:]) for line in resp.text.splitlines() if line.startswith("data: ")]
    result = events[-1]
    assert result["type"] == "turn_finished"
    assert result["data"]["answer"] == "".join(
        e["data"]["delta"] for e in events if e["type"] == "assistant_message"
    )
    event = next(
        (e for e in events if e["type"].startswith("memory_") and e["type"] != "memory_retrieved"),
        None,
    )
    return result["thread_id"], result["data"]["answer"], event


async def test_session_after_mixed_http_modes(state, client):
    state.db.track_memory_sessions = True

    async def stream(**kwargs):
        yield "assistant_message", {"delta": "普通回答"}

    state.rt.stream_events = stream
    t, _, _ = chat_result(client, "我在学法语")
    for mode in ["off", "write", "read"]:
        state.agent._definitions[A] = SimpleNamespace(
            memory_mode=mode,
            owner_id=U,
            private_knowledge=None,
            knowledge_delegate=None,
            context_revision=0,
        )
        chat_result(client, "不参与复盘" + mode, t, stream=True)
    state.agent._definitions.clear()
    chat_result(client, "这门语言每天练半小时", t, stream=True)
    state.llm.ainvoke.return_value = SimpleNamespace(content='{"facts":[]}')
    while await state.w.process_one():
        pass
    resp = client.post(BASE + "/sessions/review", json={"agent_name": A, "thread_id": t})
    assert resp.json()["queued"] == 1
    state.llm.ainvoke.return_value = review_answer()
    assert await state.w.process_one()
    snapshot = json.loads(state.llm.ainvoke.await_args.args[0][1][1])
    assert [row["text"] for row in snapshot["turns"]] == ["我在学法语", "这门语言每天练半小时"]
    assert "半小时" in (await state.m.recall("法语", agent_name=A)).context


async def test_session_ignores_only_questions_and_tasks(state):
    state.db.track_memory_sessions = True
    t = await record_pair(state, "明天下雨吗？")
    await record_pair(state, "请把预报排个表", t)
    state.llm.ainvoke.return_value = SimpleNamespace(content='{"facts":[]}')
    await state.w.schedule_sessions(user=U, agent=A)
    assert await state.w.process_one()
    state.llm.ainvoke.assert_awaited_once()
    data = await state.s.dashboard(U, A)
    assert data["jobs"][0]["status"] == "done"
    assert data["jobs"][0]["stats"]["reason"] == "模型未提取到可保存的事实"
    assert not data["cards"]
    state.sdk.add.assert_not_called()


@pytest.mark.parametrize("action", ["delete", "invalidate"])
async def test_session_cannot_recreate_deleted_version_during_extract(state, action):
    old = await state.s.run(
        put,
        U,
        scope="user",
        target="",
        kind="fact",
        agent=A,
        topic="外语计划",
        content="用户学法语",
        source="extraction",
        write=True,
    )
    await language_session(state)

    async def remove(_):
        await state.s.review(U, old, action)
        return review_answer()

    state.llm.ainvoke.side_effect = remove
    await state.w.schedule_sessions(user=U, agent=A)
    assert await state.w.process_one()
    state.sdk.add.assert_not_called()
    assert not (await state.m.recall("法语", agent_name=A)).items


async def test_delete_while_session_waits_and_job_gc(state):
    t = await language_session(state)
    original = await state.s.run(
        put,
        U,
        scope="user",
        target="",
        kind="fact",
        agent=A,
        thread=t,
        topic="外语计划",
        content="学法语",
        source="extraction",
        write=True,
    )
    await state.s.review(U, original, "delete")
    # 删除只拦截同主题，不应放弃同批里的其他事实。
    assert await state.w.schedule_sessions(user=U, agent=A)
    state.llm.ainvoke.return_value = review_answer()
    await state.w.process_one()
    assert not (await state.s.dashboard(U, A))["cards"]
    t = await record_pair(state, "我在学英语")
    await record_pair(state, "每天练听力半小时", t)
    await state.w.schedule_sessions(user=U, agent=A)
    state.llm.ainvoke.return_value = review_answer(
        topic="英语课程",
        context_evidence="学英语",
        anchor="英语",
        evidence="每天练听力",
        text="用户每天练英语听力半小时",
    )
    await state.w.process_one()
    with state.db._connection() as db:
        db.execute("UPDATE memory_jobs SET created='2000-01-01'")
    assert (await state.s.dream(U))["purged"] == 2
    assert len(await state.db.list_messages(t, user_id=U)) == 4
    assert (await state.s.dashboard(U, A))["cards"][0]["state"] == "active"
    with state.db._connection() as db:
        assert db.execute("SELECT count(*) FROM memory_session_turns").fetchone()[0] == 0
