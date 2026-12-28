"""对话入口的图片附件、多模态消息和视觉模型切换。"""

import base64
import json
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import ValidationError
from test_web_search import ScriptModel
from test_web_search import call as tool_call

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
from mercury_agent.core.errors import (
    ImageStorageError,
    UploadAccessDeniedError,
    UploadNotFoundError,
    UploadValidationError,
    VisionModelNotConfiguredError,
)
from mercury_agent.infra import uploads
from mercury_agent.infra.runtime_factories import DeepAgentsRuntimeFactory, ReActRuntimeFactory
from mercury_agent.main import create_app
from mercury_agent.tools.word_count import count_words

USER = "local-user"
AGENT = "agent-common"
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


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


async def _save_image(content: bytes = PNG) -> dict[str, object]:
    return await uploads.save(USER, "报错截图.png", "image/png", content)


def _service(runtime=None, *, vision_model_factory=None) -> AgentService:
    return AgentService(
        {AGENT: runtime or CapturingRuntime()},
        vision_model_factory=vision_model_factory,
    )


def test_chat_request_limits_attachment_count() -> None:
    assert AgentChatRequest(message="你好").attachments == []

    with pytest.raises(ValidationError):
        AgentChatRequest(message="你好", attachments=[f"{index}.png" for index in range(6)])


def _fake_storage(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(uploads, "UPLOAD_ROOT", tmp_path)


async def test_chat_builds_standard_blocks_and_caches_vision_model(tmp_path, monkeypatch) -> None:
    _fake_storage(monkeypatch, tmp_path)
    saved = await _save_image()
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
                "base64": base64.b64encode(PNG).decode("ascii"),
                "mime_type": "image/png",
            },
        ]


async def test_missing_attachment_is_rejected_before_runtime(tmp_path, monkeypatch) -> None:
    _fake_storage(monkeypatch, tmp_path)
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


async def test_unconfigured_vision_model_is_rejected_before_runtime(tmp_path, monkeypatch) -> None:
    _fake_storage(monkeypatch, tmp_path)
    saved = await _save_image()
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
    _fake_storage(monkeypatch, tmp_path)
    saved = await _save_image()
    runtime = CapturingRuntime()
    records = LocalDataService(tmp_path / "messages.sqlite3")
    await records.initialize()
    agent = _service(runtime, vision_model_factory=Mock(return_value=object()))
    download = AsyncMock(wraps=agent._image_store.get)
    monkeypatch.setattr(agent._image_store, "get", download)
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
    download.assert_awaited_once_with(USER, saved["file_id"])
    assert base64.b64encode(PNG).decode("ascii") not in response.text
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
            "size": len(PNG),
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


class CapturingModel(ScriptModel):
    """只在测试进程内保存真实模型收到的用户消息块。"""

    human_inputs: list[list] = []

    def _generate(self, messages, *args, **kwargs):
        self.human_inputs.append([m.content for m in messages if isinstance(m, HumanMessage)])
        return super()._generate(messages, *args, **kwargs)


def _graph(saver, text, vision, *, deep=False, approve=False):
    definition = AgentDefinition(
        name=AGENT,
        version="1",
        runtime_type="deepagents" if deep else "react",
        model="text-model",
        system_prompt="测试助手",
        tool_names=["count_words"],
        skill_names=[],
    )
    factory = DeepAgentsRuntimeFactory() if deep else ReActRuntimeFactory()
    graph = factory.create(
        definition=definition,
        model=text,
        tools=[count_words],
        skill_sources=[],
        approval_required_tools=["count_words"] if approve else [],
        checkpointer=saver,
        skills_root=Path("skills"),
    )
    return _service(AgentRuntimeService(graph), vision_model_factory=lambda: vision)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("deep", [False, True])
async def test_real_graph_injects_images_only_for_current_turn(
    tmp_path, monkeypatch, caplog, deep, stream
):
    _fake_storage(monkeypatch, tmp_path)
    saved = await _save_image()
    file_id = saved["file_id"]
    text = CapturingModel(steps=[AIMessage(content="后续纯文本")])
    vision = CapturingModel(
        steps=[tool_call("count_words", text="one two"), AIMessage(content="两词")]
    )
    saver = InMemorySaver()
    agent = _graph(saver, text, vision, deep=deep)
    options = {
        "message": "请读图并数词",
        "thread_id": "t",
        "user_id": USER,
        "agent_name": AGENT,
        "attachments": [file_id],
    }
    if stream:
        events = [
            event async for event in agent.stream_chat(**options, request_id="req", run_id="run")
        ]
        assert events[-1].type == "turn_finished"
        assert "两词" in events[-1].data["answer"]
        assert base64.b64encode(PNG).decode("ascii") not in str(events)
    else:
        assert (await agent.chat(**options)).answer == "两词"

    expected = [
        {"type": "text", "text": options["message"]},
        {"type": "image", "mime_type": "image/png", "base64": base64.b64encode(PNG).decode()},
    ]
    # 工具调用前后都需识图。下轮纯文本不得发送旧图或继续使用视觉模型。
    assert vision.human_inputs == [[expected], [expected]]
    result = await agent.chat("继续", thread_id="t", agent_name=AGENT)
    assert result.answer == "后续纯文本"
    assert text.human_inputs == [[options["message"], "继续"]]
    assert base64.b64encode(PNG).decode("ascii") not in caplog.text
    config = {"configurable": {"thread_id": agent._checkpoint(AGENT, "t", USER)}}
    snapshot = await agent._agents[AGENT]._runtime.aget_state(config)
    original = next(msg for msg in snapshot.values["messages"] if isinstance(msg, HumanMessage))
    assert original.content == options["message"]
    assert original.additional_kwargs["mercury_image_ids"] == [file_id]
    for row in saver.list(config):
        assert base64.b64encode(PNG).decode() not in str(row)


async def test_approval_resume_reloads_only_checkpoint_references(tmp_path, monkeypatch):
    _fake_storage(monkeypatch, tmp_path)
    saved = await _save_image()
    db = tmp_path / "checkpoint.sqlite3"
    text = CapturingModel(steps=[])
    first = CapturingModel(steps=[tool_call("count_words", text="one two")])
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        agent = _graph(saver, text, first, approve=True)
        turn = await agent.chat(
            "请数词", thread_id="abc", agent_name=AGENT, attachments=[saved["file_id"]]
        )
        assert turn.status == "waiting_approval"

    # 重新创建运行时，确保没有依赖原来驻留在内存的图片数据。
    resumed = CapturingModel(steps=[AIMessage(content="两词")])
    async with AsyncSqliteSaver.from_conn_string(str(db)) as saver:
        agent = _graph(saver, text, resumed, approve=True)
        result = await agent.approve(
            agent_name=AGENT,
            thread_id="abc",
            interrupt_id=turn.approval["interrupt_id"],
            decision="approve",
        )
        assert result.answer == "两词"
        assert resumed.human_inputs == first.human_inputs
        assert resumed.human_inputs[0][0][1]["base64"] == base64.b64encode(PNG).decode()
    assert text.human_inputs == []
    assert base64.b64encode(PNG) not in db.read_bytes()


async def test_prepared_images_are_bound_to_actor_and_downloaded_once(tmp_path, monkeypatch):
    _fake_storage(monkeypatch, tmp_path)
    saved = await _save_image()
    agent = _service(vision_model_factory=object)
    download = AsyncMock(wraps=agent._image_store.get)
    monkeypatch.setattr(agent._image_store, "get", download)
    prepared = await agent.prepare_attachments(user_id=USER, attachments=[saved["file_id"]] * 2)
    assert len(prepared.metadata) == len(prepared.images) == 1
    assert base64.b64encode(PNG).decode() not in repr(prepared)
    with pytest.raises(UploadAccessDeniedError):
        await agent.chat("读图", user_id="other", agent_name=AGENT, attachments=prepared)
    await agent.chat("读图", user_id=USER, agent_name=AGENT, attachments=prepared)
    download.assert_awaited_once_with(USER, saved["file_id"])


@pytest.mark.parametrize("suffix", ["", "/stream"])
async def test_image_download_failure_precedes_stream_and_message_write(
    tmp_path, monkeypatch, suffix
):
    _fake_storage(monkeypatch, tmp_path)
    saved = await _save_image()
    agent = _service(vision_model_factory=object)
    monkeypatch.setattr(agent._image_store, "get", AsyncMock(side_effect=ImageStorageError))
    records = AsyncMock(spec=LocalDataService)
    services = ApplicationServices(langchain=None, agent=agent, records=records)
    app = create_app(Settings(_env_file=None, connector_access_keys={}), services_override=services)
    with TestClient(app) as client:
        response = client.post(
            "/api/v1/agent/chat" + suffix,
            json={"message": "图片", "agent_name": AGENT, "attachments": [saved["file_id"]]},
        )
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "image_storage_failed"
    records.get_or_create_for_chat.assert_not_awaited()


async def test_image_budget_checks_unique_metadata_before_downloading():
    agent = _service(vision_model_factory=object)
    metadata = AsyncMock(
        side_effect=lambda user_id, file_id: {
            "file_id": file_id,
            "filename": "photo.png",
            "content_type": "image/png",
            "size": 10 * 1024 * 1024,
        }
    )
    download = AsyncMock(return_value=(PNG, {"content_type": "image/png"}))
    agent._image_store = Mock(metadata=metadata, get=download)
    with pytest.raises(UploadValidationError) as exc:
        await agent.prepare_attachments(user_id=USER, attachments=["1", "2", "3"])
    assert exc.value.status_code == 422
    assert exc.value.code == "attachments_too_large"
    download.assert_not_awaited()
    accepted = await agent.prepare_attachments(user_id=USER, attachments=["1", "1", "2"])
    assert len(accepted.images) == download.await_count == 2


async def test_model_declaring_no_image_support_does_not_silently_drop_pictures(
    tmp_path, monkeypatch
):
    _fake_storage(monkeypatch, tmp_path)
    saved = await _save_image()
    model = CapturingModel(steps=[], profile={"image_inputs": False})
    agent = _service(vision_model_factory=lambda: model)
    download = AsyncMock()
    monkeypatch.setattr(agent._image_store, "get", download)
    with pytest.raises(UploadValidationError) as exc:
        await agent.chat("看图", agent_name=AGENT, attachments=[saved["file_id"]])
    assert exc.value.code == "vision_model_unsupported"
    download.assert_not_awaited()
    assert model.human_inputs == []


async def test_second_image_turn_uses_only_this_turn_image(tmp_path, monkeypatch):
    _fake_storage(monkeypatch, tmp_path)
    first = await _save_image()
    second = await _save_image()
    vision = CapturingModel(steps=[AIMessage(content="收到"), AIMessage(content="再次收到")])
    agent = _graph(InMemorySaver(), CapturingModel(steps=[]), vision, deep=True)
    for saved in [first, second]:
        await agent.chat("看图", thread_id="same", agent_name=AGENT, attachments=[saved["file_id"]])
    assert vision.human_inputs[1][0] == "看图"
    assert vision.human_inputs[1][1] == vision.human_inputs[0][0]


async def test_reject_whole_batch_before_download_if_one_image_is_foreign(tmp_path, monkeypatch):
    _fake_storage(monkeypatch, tmp_path)
    first = await _save_image()
    second = await uploads.save("other", "other.png", "image/png", PNG)
    agent = _service(vision_model_factory=object)
    download = AsyncMock(wraps=agent._image_store.get)
    monkeypatch.setattr(agent._image_store, "get", download)
    with pytest.raises(UploadAccessDeniedError):
        await agent.prepare_attachments(
            user_id=USER, attachments=[first["file_id"], second["file_id"]]
        )
    download.assert_not_awaited()


async def test_chat_openai_receives_private_bytes_not_file_id_or_storage_url(tmp_path, monkeypatch):
    """真正经过 LangChain 的模型适配器，只替换 HTTP 传输层。"""
    _fake_storage(monkeypatch, tmp_path)
    saved = await _save_image()
    requests = []

    def send(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "id": "offline-completion",
                "object": "chat.completion",
                "model": "offline-vision",
                "created": 0,
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "已读图"},
                    }
                ],
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(send), trust_env=False) as client:
        vision = ChatOpenAI(
            model="offline-vision",
            api_key="offline",
            base_url="https://offline.invalid/v1",
            http_async_client=client,
            max_retries=0,
        )
        agent = _graph(InMemorySaver(), CapturingModel(steps=[]), vision, deep=True)
        turn = await agent.chat("看图", agent_name=AGENT, attachments=[saved["file_id"]])
    assert turn.answer == "已读图"
    assert len(requests) == 1
    assert requests[0]["model"] == "offline-vision"
    assert saved["file_id"] not in str(requests)
    assert "报错截图" not in str(requests)
    user = next(item for item in requests[0]["messages"] if item["role"] == "user")
    assert user["content"][0] == {"type": "text", "text": "看图"}
    assert user["content"][1]["type"] == "image_url"
    assert user["content"][1]["image_url"]["url"] == (
        "data:image/png;base64," + base64.b64encode(PNG).decode()
    )
