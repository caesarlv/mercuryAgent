"""独立索引队列的离线测试。临时账本、伪 SDK，不访问外部服务。"""

import asyncio
import time
from unittest.mock import Mock, call

import pytest

from mercury_agent.application import memory_index as index
from mercury_agent.application.local_data import LocalDataService
from mercury_agent.application.memory import MemoryService
from mercury_agent.application.memory_store import put
from mercury_agent.application.memory_worker import MemoryWorker

USER, AGENT = "local-user", "agent-common"


@pytest.fixture
async def worker(tmp_path):
    records = LocalDataService(tmp_path / "temporary.sqlite3")
    await records.initialize()
    sdk = Mock()
    sdk.get_all.return_value = {"results": []}
    sdk.search.return_value = {"results": []}
    sdk.add.return_value = {"results": [{"id": "new-vector", "event": "ADD"}]}
    mem = MemoryService(sdk, user_id=USER, app_id="test", records=records)
    mem.worker = MemoryWorker(mem, Mock(), 3600)
    return mem.worker


def add(db, uid="fact", *, queue=True, **options):
    values = {
        "scope": "user",
        "target": "",
        "kind": "fact",
        "topic": uid,
        "content": "用户在学法语",
        "agent": AGENT,
        "source": "extraction",
        "created": "2026-12-24T16:00:00.000+00:00",
    }
    put(db, USER, uid=uid, **(values | options))
    if queue:
        index.enqueue(db, USER, uid)


def vector(key="fact", uid="v", *, user=USER, app="test", source="ledger"):
    return {
        "id": uid,
        "user_id": user,
        "metadata": {"ledger_id": key, "app_id": app, "source": source},
    }


async def test_atomic_registration_and_timestamp(worker):
    with pytest.raises(ValueError), worker.store.records._connection() as db:
        add(db)
        raise ValueError
    assert not await index.process_one(worker)
    with worker.store.records._connection() as db:
        add(db)
        index.enqueue(db, USER, "fact")
        add(db, "old", content="用户在学德语", queue=False)
        index.enqueue(db, "wrong-account", "old")
        add(db, "manual", kind="preference", content="用户通常喝咖啡")
        assert index.status(db, USER, AGENT)["pending"] == 1
        assert index.status(db, USER, "another")["pending"] == 0
    assert "法语" in (await worker.memory.recall("法语", agent_name=AGENT)).context
    assert sorted(await asyncio.gather(index.process_one(worker), index.process_one(worker))) == [
        False,
        True,
    ]
    worker.memory._client.add.assert_called_once_with(
        "用户在学法语",
        user_id=USER,
        infer=False,
        run_id="ledger-v3",
        metadata={
            "ledger_id": "fact",
            "source": "ledger",
            "app_id": "test",
            "timestamp_ms": 1798128000000,
            "datekey": 20261225,
        },
    )
    assert (await worker.store.run(index.status, USER, AGENT))["done"] == 1


async def test_backoff_repair_and_recovery(worker, caplog):
    sdk = worker.memory._client
    sdk.add.side_effect = OSError("此处有不应记录的正文")
    with worker.store.records._connection() as db:
        add(db)
    for attempt in range(3):
        before = time.time()
        assert await index.process_one(worker)
        assert not await index.process_one(worker)
        with worker.store.records._connection() as db:
            job = db.execute("SELECT * FROM memory_index_jobs").fetchone()
            assert job["attempts"] == attempt + 1
            assert job["status"] == ("queued" if attempt < 2 else "failed")
            assert "正文" not in job["error"] and "正文" not in caplog.text
            if attempt < 2:
                assert job["due"] >= before + 5 * 2**attempt
                db.execute("UPDATE memory_index_jobs SET due=0")
    assert "法语" in (await worker.memory.recall("法语", agent_name=AGENT)).context
    assert (await worker.store.run(index.status, USER, AGENT))["failed"] == 1
    await index.clean_index(worker, USER)
    assert worker.index_wake.is_set()
    with worker.store.records._connection() as db:
        assert index.status(db, USER, AGENT)["pending"] == 1
        db.execute("UPDATE memory_index_jobs SET status='running'")
    await worker.store.run(index.recover, write=True)
    # SDK 在抛出异常前其实已经写入，重启后不能重复创建。
    sdk.get_all.return_value = {"results": [vector()]}
    assert await index.process_one(worker)
    assert sdk.add.call_count == 3
    worker.model.ainvoke.assert_not_called()
    assert (await worker.store.run(index.status, USER, AGENT))["done"] == 1


async def test_cleanup_and_rebuild_only_new_versions(worker):
    with worker.store.records._connection() as db:
        add(db)
        add(db, "old-indexed", queue=False)
        add(db, "old-unindexed", queue=False)
    assert await index.process_one(worker)
    sdk = worker.memory._client
    worker.memory._catalog = Mock(
        return_value=[
            vector("missing", "orphan"),
            vector("old-indexed", "keep"),
            vector("old-indexed", "duplicate"),
            vector("other", user="someone-else"),
            vector("other", app="another"),
            vector("other", source="manual"),
        ]
    )
    await index.clean_index(worker, USER)
    worker.memory._catalog.assert_called_once_with(USER)
    assert sdk.delete.call_count == 2
    sdk.delete.assert_has_calls([call("orphan"), call("duplicate")], any_order=True)
    assert await index.process_one(worker)
    assert not await index.process_one(worker)
    assert sdk.add.call_args.kwargs["metadata"]["ledger_id"] == "fact"
    await worker.store.run(index.reset, USER, write=True)
    await index.clean_index(worker, USER)
    assert not await index.process_one(worker)


async def test_truncated_catalog_is_not_proof_of_missing_index(worker):
    with worker.store.records._connection() as db:
        add(db)
    assert await index.process_one(worker)
    sdk = worker.memory._client
    sdk.get_all.return_value = {"results": [vector("other-app", app="other")] * 4096}
    await index.clean_index(worker, USER)
    assert not await index.process_one(worker)
    sdk.delete.assert_not_called()


async def test_project_scope_is_pinned_and_verified_before_upload(worker):
    await worker.store.bind(USER, AGENT, "法语项目", "project")
    thread = await worker.store.records.get_or_create_for_chat(
        user_id=USER, agent_name=AGENT, conversation_id=None, message="我在学法语"
    )
    await worker.store.bind(USER, AGENT, "其他项目", "project")
    with worker.store.records._connection() as db:
        add(db, scope="project", target="法语项目", thread=thread)
        add(db, "changed", scope="project", target="其他项目", thread=thread)
    assert await index.process_one(worker)
    assert await index.process_one(worker)
    sdk = worker.memory._client
    assert sdk.add.call_count == 1
    assert sdk.add.call_args.kwargs["metadata"]["ledger_id"] == "fact"


@pytest.mark.parametrize("case", ["expired", "changed", "deleted", "permission", "target"])
async def test_discard_stale_task(worker, case):
    with worker.store.records._connection() as db:
        add(db)
        if case == "expired":
            db.execute("UPDATE memory_cards SET expires='2001'")
        elif case == "changed":
            add(db, "new", topic="fact", content="用户在学德语", queue=False, previous_id="fact")
        elif case == "deleted":
            db.execute("DELETE FROM memory_cards")
        elif case == "permission":
            worker.can_write = lambda *_, **kwargs: False
        else:
            db.execute("UPDATE memory_cards SET scope='agent', target='other'")
    await index.process_one(worker)
    worker.memory._client.add.assert_not_called()
    assert not await index.process_one(worker)


async def test_revoke_while_remote_write_in_progress(worker):
    with worker.store.records._connection() as db:
        add(db)
    started, release = asyncio.Event(), asyncio.Event()
    original = worker.memory._call

    async def wait_for_add(method, *args, **kwargs):
        if method == worker.memory._client.add:
            started.set()
            await release.wait()
        return await original(method, *args, **kwargs)

    worker.memory._call = wait_for_add
    task = asyncio.create_task(index.process_one(worker))
    try:
        async with asyncio.timeout(3):
            await started.wait()
            async with worker.memory._writing():
                await worker.store.review(USER, "fact", "invalidate")
    finally:
        release.set()
        await task
    worker.memory._client.delete.assert_called_once_with("new-vector")
    assert not (await worker.memory.recall("法语", agent_name=AGENT)).items
