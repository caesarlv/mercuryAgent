"""模拟 Mem0 初始化及失联恢复，不连接 Milvus，不启动本机容器。"""

import asyncio
import sys
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
from grpc import RpcError, StatusCode
from pymilvus.client.types import Status
from pymilvus.exceptions import MilvusException

from mercury_agent.application import memory_index
from mercury_agent.application.local_data import LocalDataService
from mercury_agent.application.memory import MemoryService
from mercury_agent.application.memory_store import put
from mercury_agent.application.memory_worker import MemoryWorker
from mercury_agent.core.config import Settings
from mercury_agent.infra import memory


@pytest.fixture
def factory(tmp_path, monkeypatch):
    settings = Settings(
        _env_file=None,
        memory_runtime_dir=str(tmp_path / "runtime"),
        memory_history_db_path=str(tmp_path / "history"),
        memory_milvus_uri="http://example.invalid:19530",
        ark_api_key="test",
    )
    sdk, startup = Mock(), Mock()
    monkeypatch.setenv("MEM0_DIR", str(tmp_path))
    monkeypatch.setenv("MEM0_TELEMETRY", "false")
    monkeypatch.setitem(sys.modules, "mem0", SimpleNamespace(Memory=sdk))
    monkeypatch.setitem(sys.modules, "volcenginesdkarkruntime", SimpleNamespace(Ark=Mock()))
    monkeypatch.setattr(memory, "is_local_milvus", lambda _: True)
    monkeypatch.setattr(memory, "start_local_milvus", startup)
    return settings, sdk.from_config, startup


def test_normal_start_and_config_errors(factory):
    settings, build, startup = factory
    assert memory.create_mem0_client(settings) is build.return_value
    startup.assert_called_once()
    with pytest.raises(ValueError, match="ARK_API_KEY"):
        memory.create_mem0_client(settings.model_copy(update={"ark_api_key": None}))
    with pytest.raises(ValueError):
        memory.create_mem0_client(settings.model_copy(update={"memory_milvus_uri": "http://:0"}))
    build.side_effect = ValueError("invalid config")
    with pytest.raises(ValueError, match="invalid config"):
        memory.create_mem0_client(settings)
    build.side_effect = MilvusException(code=100, message="invalid schema")
    with pytest.raises(MilvusException):
        memory.create_mem0_client(settings)
    denied = MilvusException(code=Status.CONNECT_FAILED)
    denied.__cause__ = RpcError()
    denied.__cause__.code = lambda: StatusCode.UNAUTHENTICATED
    build.side_effect = denied
    with pytest.raises(MilvusException):
        memory.create_mem0_client(settings)


def test_defer_transport_failure(factory):
    settings, build, startup = factory
    build.side_effect = MilvusException(code=Status.CONNECT_FAILED)
    client = memory.create_mem0_client(settings)
    try:
        assert client.connecting
        startup.assert_called_once()
    finally:
        client.close()


async def test_read_and_index_during_cold_start(tmp_path):
    released = Event()
    sdk = Mock()
    sdk.get_all.return_value = {"results": []}
    sdk.search.return_value = {"results": []}
    sdk.add.return_value = {"results": [{"id": "vector-1"}]}

    def connect(first):
        if first:
            raise ConnectionError
        assert released.wait(5)
        return sdk

    build = Mock(side_effect=connect)
    client = memory.ConnectingMem0().start(build, retry=0.01)
    records = LocalDataService(tmp_path / "temporary.sqlite3")
    await records.initialize()
    user, agent = "local-user", "agent-common"
    mem = MemoryService(
        client,
        user_id=user,
        app_id="test",
        records=records,
        catalog=lambda owner: memory.milvus_catalog(client, owner),
    )
    mem.worker = MemoryWorker(mem, Mock(), 3600)
    try:
        with records._connection() as db:
            uid = put(
                db,
                user,
                kind="fact",
                scope="user",
                target="",
                agent=agent,
                content="用户在学法语",
                topic="语言",
            )
            memory_index.enqueue(db, user, uid)
        async with asyncio.timeout(2):
            assert "法语" in (await mem.recall("法语", agent_name=agent)).context
            page = await mem.personal(page=1, page_size=10, agent=agent)
            assert page["partial"] and page["results"][0]["id"] == uid
            assert not await memory_index.process_one(mem.worker)
            with records._connection() as db:
                assert db.execute("SELECT attempts FROM memory_index_jobs").fetchone()[0] == 0
        released.set()
        async with asyncio.timeout(2):
            while client.connecting:
                await asyncio.sleep(0.01)
        assert build.call_args_list == [call(True), call(False)]
        assert await memory_index.process_one(mem.worker)
        sdk.add.assert_called_once()
        assert not (await mem.personal(page=1, page_size=10, agent=agent))["partial"]
    finally:
        released.set()
        await mem.close()
    sdk.close.assert_called_once()


def test_slow_connection_closed_after_shutdown():
    released, closed = Event(), Event()
    sdk = Mock()
    sdk.close.side_effect = closed.set

    def connect(first):
        assert first and released.wait(5)
        return sdk

    client = memory.ConnectingMem0().start(connect, timeout=0.01)
    assert client.connecting
    client.close()
    released.set()
    assert closed.wait(2)
    sdk.close.assert_called_once()
