"""只使用进程内接口和模拟的 Milvus、Mem0、模型。"""

from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from mercury_agent.api.error_handlers import register_error_handlers
from mercury_agent.api.v1.router import router
from mercury_agent.application.memory import MemoryService
from mercury_agent.application.services import AgentResult, AgentService, ApplicationServices
from mercury_agent.infra import local_milvus

URL = "/api/v1/local/milvus"
BASE = "http://127.0.0.1:8000"
HEADERS = {"origin": BASE, "x-mercury-control": "milvus"}


@pytest.fixture
def setup_app(monkeypatch):
    health = AsyncMock(return_value=httpx.Response(200, text="OK"))
    monkeypatch.setattr(httpx.AsyncClient, "get", health)

    def stop():
        health.return_value = httpx.Response(503)
        return "stopped"

    def start():
        health.return_value = httpx.Response(200, text="OK")

    monkeypatch.setattr(local_milvus, "stop_local_milvus", Mock(side_effect=stop))
    monkeypatch.setattr(local_milvus, "start_local_milvus", Mock(side_effect=start))
    sdk = Mock()
    sdk.search.return_value = [{"memory": "blue", "user_id": "local-user"}]
    memory = MemoryService(sdk, user_id="u", app_id="a", local_milvus=local_milvus.LocalMilvus())
    runtime = Mock(chat=AsyncMock(return_value=AgentResult(answer="hi")))
    agent = AgentService({"python-coach": runtime}, memory=memory)
    app = FastAPI()
    register_error_handlers(app)
    app.include_router(router)
    app.state.services = ApplicationServices(langchain=Mock(), agent=agent, memory=memory)
    return app, sdk, runtime


@pytest.mark.parametrize(
    "peer,base,headers",
    [
        ("192.0.2.2", BASE, HEADERS),
        ("127.0.0.1", "http://example.org", {**HEADERS, "origin": "http://example.org"}),
        ("127.0.0.1", BASE, {**HEADERS, "origin": "http://127.0.0.1:8001"}),
        ("127.0.0.1", BASE, {"origin": BASE}),
        ("127.0.0.1", BASE, {"x-mercury-control": "milvus"}),
    ],
)
def test_reject_untrusted_controls(setup_app, peer, base, headers):
    with TestClient(setup_app[0], base_url=base, client=(peer, 40001)) as client:
        assert client.post(URL + "/stop", headers=headers).status_code == 403
    local_milvus.stop_local_milvus.assert_not_called()


def test_stop_and_resume_memory_during_chat(setup_app):
    app, sdk, runtime = setup_app
    with TestClient(app, base_url=BASE, client=("127.0.0.1", 40001), headers=HEADERS) as client:
        assert client.post(URL + "/delete").status_code == 422
        assert client.post(URL + "/stop").json() == {"status": "stopped"}
        assert client.get(URL).json() == {"status": "stopped"}
        assert client.get("/api/v1/memories").status_code == 503
        assert client.post("/api/v1/memories", json={"text": "test"}).status_code == 503
        assert (
            client.post(
                "/api/v1/agent/chat", json={"message": "我喜欢吃苹果", "agent_name": "python-coach"}
            ).json()["answer"]
            == "hi"
        )
        assert runtime.chat.await_args.kwargs["memory_context"] == ""
        assert not sdk.mock_calls
        assert client.post(URL + "/start").json() == {"status": "running"}
        assert client.get(URL).json() == {"status": "running"}
        assert (
            client.post(
                "/api/v1/agent/chat", json={"message": "我喜欢吃苹果", "agent_name": "python-coach"}
            ).status_code
            == 200
        )
        assert runtime.chat.await_args.kwargs["memory_context"] == "- blue"
        sdk.search.assert_called_once()
        sdk.add.assert_called_once()


def test_cannot_stop_while_memory_query_is_pending(setup_app):
    app, sdk, _ = setup_app
    started, release = Event(), Event()

    def query(**kwargs):
        started.set()
        release.wait(5)
        return []

    sdk.get_all.side_effect = query
    with TestClient(app, base_url=BASE, client=("127.0.0.1", 40001), headers=HEADERS) as client:
        with ThreadPoolExecutor(1) as pool:
            request = pool.submit(client.get, "/api/v1/memories")
            try:
                assert started.wait(3)
                assert client.post(URL + "/stop").status_code == 409
                local_milvus.stop_local_milvus.assert_not_called()
            finally:
                release.set()
            assert request.result(timeout=3).status_code == 200
