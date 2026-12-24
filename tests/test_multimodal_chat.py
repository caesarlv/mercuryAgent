"""对话入口的图片附件、多模态消息和视觉模型切换。"""

import base64
import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError
from test_web_search import ScriptModel

from test_file_uploads import FakeTosStorage

from mercury_agent.agent_definitions import AgentDefinition
from mercury_agent.agent_definitions.models import KNOWLEDGE_AGENT
from mercury_agent.api.v1.schemas import AgentChatRequest
from mercury_agent.application.local_data import LocalDataService
from mercury_agent.application.services import (
    AgentResult,
    AgentRuntimeService,
    AgentService,
    ApplicationServices,
)
from mercury_agent.core.config import Settings
from mercury_agent.core.errors import UploadNotFoundError, VisionModelNotConfiguredError
from mercury_agent.infra import uploads
from mercury_agent.infra.runtime_factories import ReActRuntimeFactory
from mercury_agent.main import create_app

USER = "local-user"
AGENT = "agent-common"


class CapturingRuntime:
    def __init__(self) -> None:
        self.calls = []
        self.stream_calls = []

    async def chat(self, **options):
        self.calls.append(options)
        return AgentResult(answer="图片回答")

    async def stream_events(self, **options):
        self.stream_calls.append(options)
        yield "assistant_message", {"delta": "图片回答"}


def _save_image(content: bytes = b"png-image-content") -> dict[str, object]:
    return uploads.save(USER, "报错截图.png", "image/png", content)


def _service(runtime=None, *, vision_model_factory=None) -> AgentService:
    return AgentService(
        {AGENT: runtime or CapturingRuntime()},
        vision_model_factory=vision_model_factory,
    )


def test_chat_request_limits_attachment_count() -> None:
    assert AgentChatRequest(message="你好").attachments == []

    with pytest.raises(ValidationError):
        AgentChatRequest(message="你好", attachments=[f"{index}.png" for index in range(6)])


def _fake_storage(monkeypatch) -> None:
    storage = FakeTosStorage()
    monkeypatch.setattr(uploads, "_storage_client", lambda: storage)


async def test_chat_builds_standard_blocks_and_caches_vision_model(monkeypatch) -> None:
    _fake_storage(monkeypatch)
    saved = _save_image()
    runtime = CapturingRuntime()
    vision_model = object()
    factory = Mock(return_value=vision_model)
    service = _service(runtime, vision_model_factory=factory)

    first = await service.chat(
        message="描述图片",
        agent_name=AGENT,
        user_id=USER,
        attachments=[saved["file_id"]],
    )
    second = await service.chat(
        message="再描述一次",
        thread_id=first.thread_id,
        agent_name=AGENT,
        user_id=USER,
        attachments=[saved["file_id"]],
    )

    assert second.answer == "图片回答"
    assert factory.call_count == 1
    assert len(runtime.calls) == 2
    for call, text in zip(runtime.calls, ["描述图片", "再描述一次"], strict=True):
        assert call["message"] == text
        assert call["vision_model"] is vision_model
        assert call["content"] == [
            {"type": "text", "text": text},
            {
                "type": "image",
                "base64": base64.b64encode(b"png-image-content").decode("ascii"),
                "mime_type": "image/png",
            },
        ]


async def test_missing_attachment_is_rejected_before_runtime(monkeypatch) -> None:
    _fake_storage(monkeypatch)
    runtime = CapturingRuntime()
    service = _service(runtime, vision_model_factory=Mock(return_value=object()))

    with pytest.raises(UploadNotFoundError):
        await service.chat(
            message="描述图片",
            agent_name=AGENT,
            user_id=USER,
            attachments=[f"{'0' * 32}.png"],
        )

    assert runtime.calls == []


async def test_unconfigured_vision_model_is_rejected_before_runtime(monkeypatch) -> None:
    _fake_storage(monkeypatch)
    saved = _save_image()
    runtime = CapturingRuntime()
    service = _service(runtime)

    with pytest.raises(VisionModelNotConfiguredError) as caught:
        await service.chat(
            message="描述图片",
            agent_name=AGENT,
            user_id=USER,
            attachments=[saved["file_id"]],
        )

    assert caught.value.status_code == 422
    assert runtime.calls == []


@pytest.mark.parametrize("stream", [False, True])
async def test_chat_endpoints_preserve_attachment_metadata(
    tmp_path, monkeypatch, stream: bool
) -> None:
    _fake_storage(monkeypatch)
    saved = _save_image()
    runtime = CapturingRuntime()
    records = LocalDataService(tmp_path / "messages.sqlite3")
    await records.initialize()
    agent = _service(runtime, vision_model_factory=Mock(return_value=object()))
    services = ApplicationServices(langchain=None, agent=agent, records=records)  # type: ignore[arg-type]
    app = create_app(Settings(_env_file=None, connector_access_keys={}), services_override=services)

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/agent/chat" + ("/stream" if stream else ""),
            json={
                "message": "描述图片",
                "agent_name": AGENT,
                "attachments": [saved["file_id"]],
            },
        )

    assert response.status_code == 200, response.text
    if stream:
        events = [
            json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")
        ]
        assert events[-1]["type"] == "turn_finished"
        thread_id = events[-1]["thread_id"]
        call = runtime.stream_calls[0]
    else:
        thread_id = response.json()["thread_id"]
        call = runtime.calls[0]
    assert call["message"] == "描述图片"
    assert call["content"][0] == {"type": "text", "text": "描述图片"}
    messages = await records.list_messages(thread_id, user_id=USER)
    user_message = next(item for item in messages if item["role"] == "user")
    assert user_message["content"] == "描述图片"
    assert user_message["metadata"]["attachments"] == [
        {
            "file_id": saved["file_id"],
            "filename": "报错截图.png",
            "content_type": "image/png",
            "size": len(b"png-image-content"),
        }
    ]


@pytest.mark.parametrize("endpoint", ["chat", "chat/stream"])
def test_knowledge_chat_rejects_attachments(endpoint: str) -> None:
    agent = AgentService({KNOWLEDGE_AGENT: object()})
    services = ApplicationServices(langchain=None, agent=agent)  # type: ignore[arg-type]
    app = create_app(Settings(_env_file=None, connector_access_keys={}), services_override=services)

    with TestClient(app) as client:
        response = client.post(
            f"/api/v1/agent/{endpoint}",
            json={
                "message": "查询知识库",
                "agent_name": KNOWLEDGE_AGENT,
                "kb_id": "kb-1",
                "attachments": [f"{'0' * 32}.png"],
            },
        )

    assert response.status_code == 422
    assert "知识库问答暂不支持附件" in response.text


async def test_react_runtime_overrides_model_for_attachment_turn() -> None:
    definition = AgentDefinition(
        name=AGENT,
        version="1",
        runtime_type="react",
        model="text-model",
        system_prompt="测试助手",
        tool_names=[],
        skill_names=[],
    )
    text_model = ScriptModel(steps=[AIMessage(content="文本模型回答")])
    vision_model = ScriptModel(steps=[AIMessage(content="视觉模型回答")])
    runtime = ReActRuntimeFactory().create(
        definition=definition,
        model=text_model,
        tools=[],
        skill_sources=[],
        approval_required_tools=[],
        checkpointer=InMemorySaver(),
        skills_root=Path("skills"),
    )

    result = await AgentRuntimeService(runtime).chat(
        "描述图片",
        "thread-1",
        content=[
            {"type": "text", "text": "描述图片"},
            {"type": "image", "base64": "aW1hZ2U=", "mime_type": "image/png"},
        ],
        vision_model=vision_model,
    )

    assert result.answer == "视觉模型回答"
    assert vision_model.seen == ["描述图片"]
    assert text_model.seen == []
