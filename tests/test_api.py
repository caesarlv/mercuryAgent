"""使用 fake 应用服务测试 API 契约，不会调用真实模型服务。"""

from fastapi.testclient import TestClient

from mercury_agent.application.services import AgentTurn, ApplicationServices
from mercury_agent.main import create_app


class FakeLangChainService:
    def __init__(self) -> None:
        self.messages: list[str] = []

    async def invoke(self, message: str) -> str:
        self.messages.append(message)
        return f"Echo: {message}"


class FakeAgentService:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str | None]] = []

    async def chat(
        self,
        message: str,
        thread_id: str | None = None,
        agent_name: str = "python-coach",
    ) -> AgentTurn:
        self.calls.append((message, thread_id))
        return AgentTurn(thread_id=thread_id or "generated-thread", answer="Agent reply")


def make_client() -> tuple[TestClient, FakeLangChainService, FakeAgentService]:
    langchain = FakeLangChainService()
    agent = FakeAgentService()
    services = ApplicationServices(  # type: ignore[arg-type]  # 测试替身只实现接口实际用到的方法
        langchain=langchain,
        agent=agent,
    )
    app = create_app(services_override=services)
    return TestClient(app), langchain, agent


def test_liveness_and_readiness() -> None:
    client, _, _ = make_client()
    with client:
        live = client.get("/health")
        ready = client.get("/health/ready")
    assert live.status_code == 200
    assert live.json() == {"status": "ok"}
    assert ready.status_code == 200
    assert ready.json() == {"status": "ready"}


def test_single_turn_langchain_contract_and_request_id() -> None:
    client, langchain, _ = make_client()
    with client:
        response = client.post(
            "/api/v1/llm/invoke",
            json={"message": "Hello"},
            headers={"X-Request-ID": "learning-request-1"},
        )
    assert response.status_code == 200
    assert response.json() == {"answer": "Echo: Hello"}
    assert response.headers["x-request-id"] == "learning-request-1"
    assert langchain.messages == ["Hello"]


def test_invalid_request_id_is_replaced() -> None:
    client, _, _ = make_client()
    with client:
        response = client.get("/health", headers={"X-Request-ID": "unsafe id"})
    assert response.status_code == 200
    assert response.headers["x-request-id"] != "unsafe id"
    assert len(response.headers["x-request-id"]) == 36


def test_agent_generates_and_reuses_thread_id() -> None:
    client, _, agent = make_client()
    with client:
        first = client.post(
            "/api/v1/agent/chat", json={"message": "First turn", "agent_name": "python-coach"}
        )
        thread_id = first.json()["thread_id"]
        second = client.post(
            "/api/v1/agent/chat",
            json={"agent_name": "python-coach", "message": "Second turn", "thread_id": thread_id},
        )

    assert first.status_code == second.status_code == 200
    assert first.json()["thread_id"] == "generated-thread"
    assert second.json()["thread_id"] == thread_id
    assert agent.calls == [("First turn", None), ("Second turn", thread_id)]
    assert second.json()["answer"] == "Agent reply"


def test_invalid_or_extra_request_fields_are_rejected() -> None:
    client, _, _ = make_client()
    with client:
        empty = client.post("/api/v1/llm/invoke", json={"message": ""})
        unexpected = client.post(
            "/api/v1/agent/chat",
            json={"message": "Hello", "unexpected": True},
        )
    assert empty.status_code == 422
    assert unexpected.status_code == 422
