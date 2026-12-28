"""复现整理超时，用临时库验证按任务重试时的账号、来源和日志边界。"""

import asyncio
import json
import logging
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from test_memory_evolution import BASE, A, B, U, build_api, make_state, record_pair

from mercury_agent.application import memory_session
from mercury_agent.infra.memory_log import start_memory_log, stop_memory_log

ORIGINAL = "我常住北京，正在参加白塔读书会"
ERROR_DETAIL = "模拟服务商私密响应内容"


@pytest.fixture
async def state(tmp_path):
    result = await make_state(tmp_path)
    result.db.track_memory_sessions = True
    result.w.can_write = result.agent.can_write_memory
    return result


@pytest.fixture
def client(state):
    app = build_api(state)
    app.state.connector_settings.connector_access_keys[state.other] = SecretStr("other-test")
    with TestClient(app, headers={"Authorization": "Bearer offline"}) as test_client:
        yield test_client


async def fail_batch(state, *, second=False):
    thread = await record_pair(state, ORIGINAL)
    if second:
        await record_pair(state, "另一条独立发言", thread)
    [uid] = await state.w.schedule_sessions(user=U, agent=A, thread=thread)
    state.llm.ainvoke.side_effect = TimeoutError(ERROR_DETAIL)
    for attempt in range(3):
        # 提前测试时钟，只重试指定的任务。
        with state.db._connection() as db:
            db.execute("UPDATE memory_jobs SET due=0 WHERE id=?", (uid,))
        assert await state.w.process_one()
        [job] = (await state.s.dashboard(U, A))["jobs"]
        assert job["attempts"] == attempt + 1
        assert job["status"] == ("failed" if attempt == 2 else "queued")
    state.llm.ainvoke.side_effect = None
    return uid, thread


def ledger(client):
    response = client.get(BASE + "/ledger", params={"agent_name": A})
    assert response.status_code == 200
    [job] = response.json()["jobs"]
    return job


@pytest.mark.parametrize("legacy", [False, True])
async def test_retry_restores_only_failed_batch_and_original_binding(state, client, legacy):
    await state.s.bind(U, A, "原项目", "project")
    uid, thread = await fail_batch(state)
    with state.db._connection() as db:
        assert db.execute("SELECT payload FROM memory_jobs WHERE id=?", (uid,)).fetchone()[0] == ""
        if legacy:
            # 旧版超时后只保留消息对，没有任务统计。
            db.execute("DELETE FROM memory_job_stats WHERE job_id=?", (uid,))
    await state.s.bind(U, A, "新项目", "project")
    await record_pair(state, "同会话稍后追加的消息", thread)
    await record_pair(state, "其他会话的新消息")
    assert ledger(client)["retryable"]
    url = f"{BASE}/jobs/{uid}/retry"
    result = client.post(url, json={"agent_name": A})
    assert result.status_code == 202
    assert result.json() == {"queued": 1, "job_ids": [uid]}
    job = ledger(client)
    assert job["status"] == "queued" and job["attempts"] == 0
    assert not job["retryable"] and not job["error"] and not job["stats"]
    assert client.post(url, json={"agent_name": A}).status_code == 409
    assert await state.w.process_one()
    assert not await state.w.process_one()
    sent = json.loads(state.llm.ainvoke.await_args.args[0][1][1])
    assert [t["text"] for t in sent["turns"]] == [ORIGINAL]
    with state.db._connection() as db:
        [card] = db.execute("SELECT id,scope,target FROM memory_cards").fetchall()
        assert (card["scope"], card["target"]) == ("project", "原项目")
        assert (
            db.execute(
                """SELECT count(*) FROM memory_sources s JOIN memory_session_turns t
               ON t.message_id=s.message_id WHERE s.card_id=? AND t.job_id=?""",
                (card["id"], uid),
            ).fetchone()[0]
            == 1
        )
    assert (await state.s.dashboard(U, A))["waiting_sessions"] == 2
    assert ledger(client)["status"] == "done"
    assert client.post(url, json={"agent_name": A}).status_code == 409


async def test_retry_is_bound_to_account_and_agent_and_atomic(state, client):
    uid, _ = await fail_batch(state)
    url = f"{BASE}/jobs/{uid}/retry"
    request = {"agent_name": A}
    assert client.post(url, json={"agent_name": B}).status_code == 404
    assert (
        client.post(url, json=request, headers={"Authorization": "Bearer other-test"}).status_code
        == 404
    )
    assert client.post(url + "?user_id=" + state.other, json=request).status_code == 403
    assert client.post(url, json=request | {"thread_id": "tamper"}).status_code == 422
    assert ledger(client)["status"] == "failed"
    attempts = await asyncio.gather(*(state.w.retry_job(U, A, uid) for _ in range(2)))
    assert sorted(attempts) == [False, True]
    assert await state.w.process_one()
    assert not await state.w.process_one()
    assert state.llm.ainvoke.await_count == 4


@pytest.mark.parametrize("reason", ["disabled", "lost_source", "revoked", "scope"])
async def test_retry_cannot_restore_a_batch_after_revocation(state, client, reason):
    uid, thread = await fail_batch(state, second=True)
    if reason == "disabled":
        state.w.auto_capture = False
    elif reason == "lost_source":
        [first, *_] = await state.db.list_messages(thread, user_id=U)
        await state.db.delete_message(first["id"], user_id=U)
    elif reason == "revoked":
        state.w.can_write = lambda *args, **kwargs: False
    else:
        with state.db._connection() as db:
            db.execute(
                "UPDATE memory_threads SET default_scope='agent' WHERE thread_id=?", (thread,)
            )
    assert not ledger(client)["retryable"]
    assert client.post(f"{BASE}/jobs/{uid}/retry", json={"agent_name": A}).status_code == 409
    assert not await state.w.process_one()
    assert state.llm.ainvoke.await_count == 3
    assert not (await state.s.dashboard(U, A))["cards"]


async def test_timeout_stage_and_dedicated_log_are_redacted(state, client, tmp_path):
    directory = tmp_path / "logs"
    logger = logging.getLogger("mercury_agent.memory_jobs")
    level = logger.level
    handler = start_memory_log(directory)
    assert handler
    try:
        uid, thread = await fail_batch(state)
        job = ledger(client)
        stats = job["stats"]
        assert job["error"] == "TimeoutError" and stats["stage"] == "extract"
        assert stats["batch_size"] == 1 and stats["elapsed_ms"] >= 0
        assert "超时" in stats["reason"]
        assert await state.w.retry_job(U, A, uid)
        assert await state.w.process_one()
    finally:
        stop_memory_log(handler)
        logger.setLevel(level)
    log = (directory / "memory-jobs.log").read_text()
    assert f"job={uid} stage=extract attempt=3" in log
    assert "error=TimeoutError" in log and "elapsed_ms=" in log
    assert "model_response" in log and "job_done" in log
    for private in ("白塔读书会", "北京", ERROR_DETAIL, thread, U, "Bearer offline"):
        assert private not in log and private not in str(job)


@pytest.mark.parametrize("stage", ["snapshot", "extract"])
async def test_timeout_distinguishes_snapshot_from_model(state, monkeypatch, stage):
    await record_pair(state, ORIGINAL)
    await state.w.schedule_sessions(user=U, agent=A)
    if stage == "snapshot":
        monkeypatch.setattr(
            memory_session, "related_snapshot", AsyncMock(side_effect=TimeoutError(ERROR_DETAIL))
        )
    else:
        # 让实际 asyncio.timeout 触发，避免测试只覆盖模型直接抛错。
        async def slow_model(_):
            await asyncio.Event().wait()

        state.w.extraction_timeout = 0.01
        state.llm.ainvoke.side_effect = slow_model
    async with asyncio.timeout(2):
        assert await state.w.process_one()
    [job] = (await state.s.dashboard(U, A))["jobs"]
    assert job["error"] == "TimeoutError"
    assert job["stats"]["stage"] == stage
    assert state.llm.ainvoke.await_count == int(stage == "extract")
