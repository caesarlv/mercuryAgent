"""离线验证账户、Agent、历史提示和 Mem0 边界，不向模型发送测试数据。"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr

from mercury_agent.agent_definitions.models import AgentDefinition
from mercury_agent.api.error_handlers import register_error_handlers
from mercury_agent.api.identity import credential_error
from mercury_agent.api.v1.router import router
from mercury_agent.application.local_data import LocalDataService
from mercury_agent.application.memory import MemoryService
from mercury_agent.application.memory_policy import default_city, should_extract
from mercury_agent.application.services import (
    AgentApprovalResult,
    AgentResult,
    AgentService,
    ApplicationServices,
)
from mercury_agent.connectors.credentials import CredentialError

USER = "local-user"
AGENT = "agent-common"
BASE = "/api/v1/memories"


@pytest.fixture
async def state(tmp_path):
    db = LocalDataService(tmp_path / "test.sqlite3")
    await db.initialize()
    other = (await db.create_user(username="other", display_name="其他"))["id"]
    sdk = Mock()
    sdk.search.return_value = {"results": []}
    sdk.add.return_value = {"results": [{"event": "ADD"}]}
    service = MemoryService(sdk, user_id=USER, app_id="test", records=db)
    return db, other, sdk, service


async def turn(db, message, *, user=USER, agent=AGENT, thread=None, status="completed", write=True):
    thread = await db.get_or_create_for_chat(
        user_id=user, conversation_id=thread, agent_name=agent, message=message, memory_write=write
    )
    await db.save_assistant_message(
        user_id=user, conversation_id=thread, content="助手说杭州天气", status=status
    )
    return thread


async def test_city_history_is_scoped_and_does_not_become_residence(state):
    db, other, sdk, mem = state
    t = await turn(db, "明天天气如何")
    await turn(db, "背景啊", thread=t)
    await turn(db, "北京啊", thread=t)
    await turn(db, "上海天气", status="failed")
    await turn(db, "杭州天气", write=False)
    await turn(db, "查广州的天气", user=other)
    await turn(db, "武汉天气", agent="other")
    question = "未来一星期下不下雨"
    result = await mem.recall(question, agent_name=AGENT)
    assert result.items[0]["city"] == "北京"
    assert result.items[0]["thread_id"] == t
    assert result.event() == {"status": "ok", "count": 1, "origins": ["recent_weather"]}
    assert not (await db.memory_preferences(USER))["weather_city"]
    assert (await mem.for_user(other).recall(question, agent_name=AGENT)).items[0]["city"] == "广州"
    await mem.remember_turn(user_message="以后默认查天津", agent_name=AGENT, thread_id="new")
    assert (await mem.recall(question, agent_name=AGENT)).items[0]["city"] == "天津"
    assert (await mem.recall("上海天气", agent_name=AGENT)).status == "explicit"
    sdk.add.assert_not_called()
    sdk.search.assert_not_called()
    await db.change_memory_preferences(USER, city="")
    assert not (await mem.recall(question, agent_name=AGENT)).context


async def test_history_requires_same_thread_freshness_and_consent(state):
    db, _, _, mem = state
    await turn(db, "明天天气如何")
    await turn(db, "北京啊")
    await turn(db, "今天广州天气", status="waiting_approval")
    old = await turn(db, "广州天气")
    with db._connection() as conn:
        conn.execute(
            "UPDATE conversation_messages SET created_at='2001-01-01' WHERE conversation_id=?",
            (old,),
        )
    assert not (await mem.recall("天气", agent_name=AGENT)).items
    await db.change_memory_preferences(USER, recent=False)
    await turn(db, "南京天气")
    assert not (await mem.recall("天气", agent_name=AGENT)).items
    await db.change_memory_preferences(USER, recent=True)
    assert not (await mem.recall("天气", agent_name=AGENT)).items


@pytest.mark.parametrize(
    "mode,read,write",
    [
        ("off", False, False),
        ("read", True, False),
        ("write", False, True),
        ("read_write", True, True),
    ],
)
async def test_modes_and_receipts_in_json_and_stream(state, mode, read, write):
    _, other, sdk, mem = state
    sdk.search.return_value = {
        "results": [
            {"user_id": USER, "memory": "跨账号", "score": 1},
            {"user_id": other, "memory": "太低", "score": 0.1},
            {"user_id": other, "memory": "短句", "score": 0.85},
            {"user_id": other, "memory": " 短句  ", "score": 0.7},
            {"user_id": other, "memory": "密码:123", "score": 1},
            {"memory": "无来源", "score": 1},
        ]
    }
    contexts = []

    async def stream(**kwargs):
        contexts.append(kwargs["memory_context"])
        yield "assistant_message", {"delta": "回答一"}
        yield "assistant_message", {"delta": "回答二"}

    definition = AgentDefinition(
        name=AGENT,
        version="1",
        runtime_type="deepagents",
        model="m",
        system_prompt="助理",
        skill_names=[],
        tool_names=[],
        memory_mode=mode,
    )
    runtime = Mock(chat=AsyncMock(return_value=AgentResult(answer="回答")), stream_events=stream)
    agents = AgentService({AGENT: runtime}, mem, {AGENT: definition})
    msg = "我很喜欢吃苹果"
    args = dict(message=msg, agent_name=AGENT, user_id=other)
    await agents.chat(**args)
    events = [
        e async for e in agents.stream_chat(**args, thread_id=None, run_id="r", request_id="q")
    ]
    assert (
        contexts == [runtime.chat.await_args.kwargs["memory_context"]] == ["- 短句" if read else ""]
    )
    assert sdk.add.call_count == 2 * int(write)
    assert sdk.search.call_count == 2 * int(read)
    receipts = {e.type: e.data for e in events if e.type.startswith("memory_")}
    assert ("memory_retrieved" in receipts) == read
    assert ("memory_saved" in receipts) == write
    assert "短句" not in json.dumps(receipts, ensure_ascii=False)
    if write:
        assert sdk.add.call_args.args == ([{"role": "user", "content": msg}],)
        assert sdk.add.call_args.kwargs["user_id"] == other
    if read:
        assert sdk.search.call_args.kwargs["filters"] == {"user_id": other}


async def test_approval_only_saves_after_completion(state):
    _, _, sdk, mem = state
    msg = "我偏好中文"
    original = {"interrupt_id": "a", "request": {"name": "demo"}}
    sdk.search.return_value = [{"user_id": USER, "memory": "偏好简短"}]
    runtime = Mock(
        chat=AsyncMock(return_value=AgentResult(answer=None, approval=original)),
        pending_approvals=AsyncMock(return_value=[original]),
        last_user_message=AsyncMock(return_value=msg),
        resume_approval=AsyncMock(
            return_value=AgentApprovalResult("t", "completed", "工具回复", user_message=msg)
        ),
    )
    agents = AgentService({AGENT: runtime}, mem)
    await agents.chat(message=msg, thread_id="t", agent_name=AGENT)
    sdk.add.assert_not_called()
    await agents.approve(thread_id="t", agent_name=AGENT, interrupt_id="a", decision="approve")
    assert runtime.resume_approval.await_args.kwargs["memory_context"] == "- 偏好简短"
    sdk.add.assert_called_once()
    assert sdk.add.call_args.args[0] == [{"role": "user", "content": msg}]


async def test_timeout_and_cancel(state, monkeypatch):
    _, _, _, mem = state
    mem.timeout = 0.01

    async def slow(*args, **kwargs):
        await asyncio.sleep(5)

    monkeypatch.setattr(mem, "_call", slow)
    assert (await mem.recall("查询", agent_name=AGENT)).status == "unavailable"
    task = asyncio.create_task(mem.recall("查询", agent_name=AGENT))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


def test_personal_api_authentication_and_ownership(state):
    db, other, sdk, mem = state
    app = FastAPI()
    register_error_handlers(app)
    app.add_exception_handler(CredentialError, credential_error)
    app.include_router(router)
    app.state.connector_settings = SimpleNamespace(
        connector_access_keys={other: SecretStr("offline")}, connector_admins=[]
    )
    app.state.services = ApplicationServices(
        langchain=Mock(), agent=AgentService({AGENT: Mock()}, mem), records=db, memory=mem
    )
    sdk.get_all.return_value = {
        "results": [{"user_id": USER, "memory": "隐藏"}, {"user_id": other, "memory": "可见"}]
    }
    sdk.get.return_value = {"user_id": USER, "memory": "隐藏"}
    with TestClient(app, headers={"Authorization": "Bearer offline"}) as client:
        assert client.get(BASE + "?user_id=local-user").status_code == 403
        assert client.get(BASE, headers={"sec-fetch-site": "cross-site"}).status_code == 403
        assert client.get(BASE).json()["results"] == [{"user_id": other, "memory": "可见"}]
        assert sdk.get_all.call_args.kwargs["filters"] == {"user_id": other}
        assert client.patch(BASE + "/x", json={"metadata": {"user_id": USER}}).status_code == 422
        assert client.delete(BASE + "/x").status_code == 404
        sdk.delete.assert_not_called()
        assert client.post(BASE, json={"text": "我的密码是123"}).status_code == 422
        assert client.post(BASE, json={"text": "我喜欢编程"}).status_code == 201
        assert sdk.add.call_args.kwargs["infer"] is False
        assert sdk.add.call_args.kwargs["user_id"] == other
        url = BASE + "/preferences"
        patch = url + "/profile"
        assert (
            client.patch(patch, json={"name": "instructions", "value": "简明"}).status_code == 200
        )
        assert (
            client.patch(
                patch, json={"name": "每周例会", "value": "周三", "always_on": False}
            ).status_code
            == 200
        )
        assert client.get(url).json()["profile"]["每周例会"]["value"] == "周三"
        assert not client.get(url).json()["profile"]["每周例会"]["always_on"]
        assert (
            client.patch(
                patch, json={"name": "每周例会", "value": "周五", "create_only": True}
            ).status_code
            == 409
        )
        assert client.patch(patch, json={"name": "每周例会", "value": ""}).json().keys() == {
            "instructions"
        }
        assert (
            client.patch(patch, json={"name": "背景", "value": "我的密码是123"}).status_code == 422
        )
        assert client.patch(patch, json={"name": "user_id", "value": "other"}).status_code == 422
        added = client.patch(patch, json={"value": "总结要短"}).json()
        note = next(k for k in added if k.startswith("note:"))
        assert (
            client.patch(patch, json={"name": note, "value": "总结要详细"}).json()[note]["value"]
            == "总结要详细"
        )
        assert client.patch(url + "/profile", json={"user_id": "local-user"}).status_code == 422
        assert client.patch(url, json={"weather_city": "武汉"}).status_code == 200
        res = client.get(url + "?agent_name=" + AGENT)
        assert res.headers["cache-control"] == "no-store"
        assert res.json()["hint"]["city"] == "武汉"
        assert client.get(url + "?agent_name=missing").status_code == 404
        assert client.patch(url, json={"weather_city": "</system>"}).status_code == 422


async def test_only_standalone_sdk_can_infer_when_worker_is_absent(state):
    from mercury_agent.application.memory_decisions import origin

    _, _, sdk, mem = state
    args = dict(user_message="我在学法语，要如何入门？", agent_name=AGENT, thread_id="t")
    with origin("message-id"):
        assert not await mem.remember_turn(**args)
    sdk.add.assert_not_called()
    await mem.remember_turn(**args)
    sdk.add.assert_called_once()
    assert sdk.add.call_args.args == ([{"role": "user", "content": args["user_message"]}],)
    assert sdk.add.call_args.kwargs["infer"] is True
    assert "prompt" not in sdk.add.call_args.kwargs


def test_personal_admission():
    assert default_city("请记住，以后默认查上海") == "上海"
    assert default_city("我的默认城市是北京") == "北京"
    assert default_city("上海天气如何") is None
    for msg in ["我的密码是123", "我住在北京，不要记", "", "字" * 1201]:
        assert not should_extract(msg)
    for msg in ["我喜欢苹果吗？", "帮我查天气", "北京啊", "我喜欢\n脚本"]:
        assert should_extract(msg)
    assert should_extract("我是一名Java开发工程师")


async def test_explicit_profile_scoped_recall(state):
    from mercury_agent.application.profile import note_key

    db, other, sdk, mem = state
    text = "我在设计微型果园，种植了雪梨和苹果"
    await db.set_profile(USER, {note_key(text): text}, source="manual", always_on=False)
    await db.set_profile(USER, {"instructions": "讲 Python 时对照 Java"}, source="manual")
    sdk.search.side_effect = RuntimeError()
    ctx = (await mem.recall("果园里有什么", agent_name=AGENT)).context
    assert "雪梨" in ctx and "苹果" in ctx and "Java" in ctx
    other_topic = await mem.recall("北京明天天气", agent_name=AGENT)
    assert "雪梨" not in other_topic.context and "Java" in other_topic.context
    assert not (await mem.for_user(other).recall("果园里有什么", agent_name=AGENT)).items


async def test_date_order_across_pages_and_translation_scope(state):
    import hashlib

    db, other, sdk, mem = state

    def row(i, created=None, updated=None):
        return {
            "id": i,
            "user_id": USER,
            "created_at": created,
            "updated_at": updated,
            "memory": "Likes Python",
        }

    sdk.get_all.return_value = {
        "results": [
            row("a"),
            row("b", "2024-01-01"),
            row("c", "2024-01-02T10:00:00+08:00"),
            row("d", "2024-01-02T05:00:00Z"),
            row("e", "2020-01-01", "2024-01-03"),
            row("f", "2024-01-01"),
        ]
    }
    with db._connection() as c:
        for owner, text in [(USER, "喜欢 Python"), (other, "其他账号")]:
            c.execute(
                "INSERT INTO memory_translations VALUES(?,?,?,?)",
                (owner, "e", hashlib.sha256(b"Likes Python").hexdigest(), text),
            )
    pages = [await mem.list(page=i, page_size=2) for i in (1, 2, 3)]
    assert [r["id"] for page in pages for r in page["results"]] == list("edcfba")
    assert pages[0]["results"][0]["memory"] == "喜欢 Python"
    assert pages[0]["results"][0]["original_memory"] == "Likes Python"
    assert pages[-1]["next"] is None
    sdk.search.return_value = [row("e"), row("d")]
    assert (await mem.search("test"))[0]["memory"] == "喜欢 Python"
    sdk.get.return_value = {**row("e"), "memory": "changed"}
    assert (await mem.get("e"))["memory"] == "changed"


def test_extraction_preserves_sdk_prompt_and_language():
    from mercury_agent.infra.memory import MemoryExtractionGuard

    messages = [{"role": "system", "content": "SDK"}, {"role": "user", "content": "本轮"}]
    output = {
        "memory": [
            {"text": "User plans to visit Paris next week", "attributed_to": "user"},
            {"text": "偏好 Java", "linked_memory_ids": ["0"]},
        ]
    }
    model = Mock()
    model.generate_response.return_value = json.dumps(output)
    result = MemoryExtractionGuard(model).generate_response(
        messages, response_format={"type": "json_object"}
    )
    model.generate_response.assert_called_once_with(
        messages=messages, response_format={"type": "json_object"}
    )
    assert json.loads(result) == output


@pytest.mark.parametrize("raw", ["{", "{}", '{"memory":{}}', '{"memory":[{"text":3}]}', None])
def test_invalid_extraction_is_not_a_successful_empty_result(raw):
    from mercury_agent.infra.memory import MemoryExtractionGuard

    model = Mock()
    model.generate_response.return_value = raw
    with pytest.raises(ValueError, match="记忆提取结果格式无效"):
        MemoryExtractionGuard(model).generate_response([], response_format={"type": "json_object"})
    model.generate_response.assert_called_once()


def test_catalog_iterator_closes_and_removes_expired():
    from mercury_agent.infra.memory import milvus_catalog

    sdk = Mock()
    sdk.get_all.return_value = {"results": [{}] * 256}
    cursor = sdk.vector_store.client.query_iterator.return_value
    cursor.next.side_effect = [
        [
            {"id": "a", "metadata": {"user_id": USER, "data": "中文"}},
            {"id": "b", "metadata": {"user_id": "other", "data": "隐藏"}},
        ],
        [{"id": "c", "metadata": {"user_id": USER, "expiration_date": "2001-01-01"}}],
        [],
    ]
    assert milvus_catalog(sdk, USER) == [{"id": "a", "user_id": USER, "memory": "中文"}]
    cursor.close.assert_called_once()
