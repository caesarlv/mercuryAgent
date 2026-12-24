"""真实 LangGraph + FastAPI + 临时 SQLite，仅替换模型和外部向量服务。"""

import json
from contextlib import contextmanager
from pathlib import Path

import pytest
import test_memory_evolution as fixtures
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver
from test_memory_evolution import A, U, build_api
from test_web_search import ScriptModel, call

from mercury_agent.agent_definitions import AgentDefinition
from mercury_agent.application.services import AgentRuntimeService, AgentService
from mercury_agent.infra.runtime_factories import DeepAgentsRuntimeFactory, ReActRuntimeFactory
from mercury_agent.tools.memory import MEMORY_TOOLS

API = "/api/v1/agent/"


@pytest.fixture
async def state(tmp_path):
    return await fixtures.make_state(tmp_path)


class MemoryModel(ScriptModel):
    """从真实工具返回中取版本号。断言历史消息确实传给了模型。"""

    history: list[list[str]] = []

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if not self.steps:
            raise TimeoutError("模拟最后一次模型请求超时")
        self.history.append([msg.text for msg in messages])
        for item in self.steps[0].tool_calls:
            if item["args"].get("memory_id") == "latest":
                item["args"]["memory_id"] = json.loads(messages[-1].text)["results"][0]["memory_id"]
        return super()._generate(messages, **kwargs)


@contextmanager
def graph(state, steps, engine="deepagents", mode="read_write", saver=None):
    definition = AgentDefinition(
        name=A,
        version="1",
        runtime_type=engine,
        model="fake",
        system_prompt="测试助手",
        tool_names=[],
        skill_names=[],
        memory_mode=mode,
        managed=True,
        owner_id=U,
    )
    model = MemoryModel(steps=steps)
    factory = DeepAgentsRuntimeFactory if engine == "deepagents" else ReActRuntimeFactory
    runtime = factory(memory_enabled=True).create(
        definition=definition,
        model=model,
        tools=[],
        skill_sources=[],
        approval_required_tools=[],
        checkpointer=saver or InMemorySaver(),
        skills_root=Path("skills"),
    )
    state.agent = AgentService(
        {A: AgentRuntimeService(runtime)}, state.m, definitions={A: definition}
    )
    state.db.track_memory_sessions = True
    with TestClient(build_api(state), headers={"Authorization": "Bearer offline"}) as client:
        yield client, model


def chat(client, text, thread=None, stream=False):
    response = client.post(
        API + "chat" + ("/stream" if stream else ""),
        json={"agent_name": A, "message": text, "thread_id": thread},
    )
    assert response.is_success, response.text
    if not stream:
        return response.json()
    events = [
        json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")
    ]
    final = events[-1]
    assert final["type"] in ("turn_waiting_approval", "turn_finished"), events
    return {
        "thread_id": final["thread_id"],
        "events": events,
        **final["data"],
        "memory_event": next((e for e in events if e["data"].get("source") == "explicit"), None),
        "approval": next(
            (e["data"]["approvals"][0] for e in events if e["type"] == "approval_required"), None
        ),
    }


def decide(client, pending, decision="approve", code=200):
    response = client.post(
        API + "approval",
        json={
            "agent_name": A,
            "thread_id": pending["thread_id"],
            "decision": decision,
            "interrupt_id": pending["approval"]["interrupt_id"],
        },
    )
    assert response.status_code == code, response.text
    return response.json()


@pytest.mark.parametrize("engine", ["deepagents", "react"])
@pytest.mark.parametrize("stream", [False, True])
async def test_verbatim_tool_and_receipt(state, engine, stream):
    text = "我的会议材料先列结论"
    steps = [call("memory_add", content=text, evidence="请长期保留"), AIMessage("已保存")]
    with graph(state, steps, engine) as (client, model):
        result = chat(client, "请长期保留 " + text, stream=stream)
        assert MEMORY_TOOLS <= model.tools_seen[-1]
        assert result["memory_event"]["type"] == "memory_saved", result
        assert json.loads(model.seen[-1])["changed"]
        if stream:
            events = result["events"]
            assert text not in str([e for e in events if e["type"].startswith("tool_")])
            assert [e["type"] for e in events].count("memory_saved") == 1
    assert [row["value"] for row in (await state.db.profile_fields(U)).values()] == [text]
    assert not (await state.s.dashboard(U, A))["jobs"]
    assert not await state.w.schedule_sessions(user=U, agent=A)


@pytest.mark.parametrize("engine", ["deepagents", "react"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("decision", ["approve", "reject"])
async def test_short_reference_and_resume(state, engine, stream, decision):
    original = "出行时选靠窗座位，尽量避开夜航"
    steps = [
        AIMessage("已整理出两项出行偏好。"),
        call("memory_add", content=original),
        AIMessage("已处理"),
    ]
    with graph(state, steps, engine) as (client, model):
        first = chat(client, original)
        pending = chat(client, "上面这几条都留着吧", first["thread_id"], stream)
        assert original in model.history[-1]
        assert pending["approval"]["request"]["after"] == original
        assert not await state.db.profile_fields(U)
        done = decide(client, pending, decision)
        assert done["status"] == "completed"
        assert done["memory_event"]["data"]["status"] == (
            "saved" if decision == "approve" else "rejected"
        )
        assert json.loads(model.seen[-1])["ok"] == (decision == "approve")
        assert bool(await state.db.profile_fields(U)) == (decision == "approve")
        assert not (await state.s.dashboard(U, A))["jobs"]


@pytest.mark.parametrize("action", ["append", "replace", "delete"])
@pytest.mark.parametrize("case", ["normal", "edit", "remove", "reject"])
async def test_version_bound_card_after_reload(state, action, case):
    await state.db.set_profile(U, {"行程": "早晨坐船"}, source="manual")
    step = (
        call("memory_delete", memory_id="latest")
        if action == "delete"
        else call("memory_update", memory_id="latest", content="午后爬山", mode=action)
    )
    steps = [call("memory_search", query="行程"), step, AIMessage("已核对执行结果")]
    saver = InMemorySaver()
    with graph(state, steps, saver=saver) as (client, model):
        pending = chat(client, "调整一下之前的行程", stream=True)
        assert pending["memory_event"] is None
        events = pending["events"]
        assert not any(e["data"].get("status") == "failed" for e in events), events
        assert "早晨坐船" not in str([e for e in events if e["type"].startswith("tool_")])
        req = pending["approval"]["request"]
        assert req["before"] == "早晨坐船"
        after = {"append": "早晨坐船\n午后爬山", "replace": "午后爬山", "delete": ""}[action]
        assert req["after"] == after
        assert (await state.db.profile_fields(U))["行程"]["value"] == "早晨坐船"
    if case in ("edit", "remove"):
        await state.db.set_profile(
            U, {"行程": "已经调整" if case == "edit" else ""}, source="manual"
        )
    with graph(state, [AIMessage("操作结束")], saver=saver) as (client, model):
        resumed = client.get(
            API + "pending-approval", params={"thread_id": pending["thread_id"], "agent_name": A}
        ).json()
        assert resumed["approval"] == pending["approval"]
        result = decide(client, resumed, decision="reject" if case == "reject" else "approve")
        outcome = result["memory_event"]
        assert (
            outcome["data"]["status"]
            == {"edit": "failed", "remove": "failed", "normal": "saved", "reject": "rejected"}[case]
        )
        assert json.loads(model.seen[-1])["ok"] == (case == "normal")
        decide(client, resumed, code=404)
        fields = await state.db.profile_fields(U)
        assert (
            fields.get("行程", {}).get("value", "")
            == {"edit": "已经调整", "remove": "", "normal": after, "reject": "早晨坐船"}[case]
        )
        history = await state.db.list_messages(resumed["thread_id"], user_id=U)
        assert len(history) == 2 and history[-1]["metadata"]["activity"][-1] == outcome
        assert not await state.w.schedule_sessions(user=U, agent=A)
        assert not (await state.s.dashboard(U, A))["jobs"]


@pytest.mark.parametrize("engine", ["react", "deepagents"])
@pytest.mark.parametrize(
    "mode,expected",
    [
        ("off", set()),
        ("write", {"memory_add"}),
        ("read", {"memory_search"}),
        ("read_write", MEMORY_TOOLS),
    ],
)
def test_grants(state, mode, expected, engine):
    with graph(state, [AIMessage("已回答")], engine, mode) as (client, model):
        result = chat(client, "普通问题")
        assert result["answer"] == "已回答"
        assert (set().union(*model.tools_seen) & MEMORY_TOOLS) == expected


@pytest.mark.parametrize(
    "case",
    ["missing", "foreign", "sensitive", "optout", "failure", "oversize", "parallel", "duplicate"],
)
async def test_no_implicit_save_on_failure(state, case, monkeypatch):
    text = "乘船选择靠窗"
    user_msg = "请存下 " + text
    step = call("memory_add", content=text, evidence="请存下")
    if case == "foreign":
        await state.db.set_profile(state.other, {"行程": text}, source="manual")
        step = call("memory_delete", memory_id="untrusted")
    elif case == "missing":
        step = call("memory_add", content=text, scope="project")
    elif case == "sensitive":
        user_msg = "请存下 我的密码和出行安排"
    elif case == "optout":
        user_msg = "不要保存 " + text
    elif case == "failure":

        def fail(*args, **kwargs):
            raise OSError("模拟故障")

        monkeypatch.setattr(state.db, "write_profile", fail)
    elif case == "oversize":
        step = call("memory_add", content="过长" * 401)
    elif case == "parallel":
        step.tool_calls.extend(call("memory_add", content="第二条").tool_calls)
    steps = [step, AIMessage("结束")]
    with graph(state, steps) as (client, model):
        result = chat(client, user_msg)
        if case == "duplicate":
            model.steps.extend([step.model_copy(update={"id": None}), AIMessage("内容未变化")])
            duplicate = chat(client, user_msg)
            assert duplicate["memory_event"]["type"] == "memory_unchanged"
            assert len(await state.db.profile_fields(U)) == 1
        else:
            assert result["memory_event"]["type"] == "memory_save_failed", result
            assert not json.loads(model.seen[-1])["ok"]
            assert not await state.db.profile_fields(U)
            assert not (await state.s.dashboard(U, A))["jobs"]


@pytest.mark.parametrize("scope", ["user", "project", "agent"])
async def test_scope_and_search(state, scope):
    from mercury_agent.application.memory_store import put

    await state.s.bind(U, A, "甲", scope)
    await state.db.set_profile(state.other, {"答案": "其他账号"}, source="manual")
    for kind, target in [("agent", "other"), ("project", "乙")]:
        await state.s.run(
            put,
            U,
            scope=kind,
            target=target,
            kind="fact",
            topic="计划",
            agent=A,
            content="不可见",
            write=True,
        )
    steps = [
        call("memory_add", content="每季度更新路线图", evidence="存一下"),
        AIMessage("保存"),
        call("memory_search", query=""),
        AIMessage("查询"),
        call("memory_update", memory_id="latest", content="增加进度表"),
        AIMessage("修改"),
    ]
    with graph(state, steps) as (client, model):
        first = chat(client, "存一下 每季度更新路线图")
        assert first["memory_event"]["type"] == "memory_saved"
        await state.s.bind(U, A, "乙", "user")
        second = chat(client, "看看记录", first["thread_id"])
        matches = json.loads(model.seen[-1])["results"]
        assert len(matches) == 1
        assert matches[0]["scope"] == scope and matches[0]["content"] == "每季度更新路线图"
        model.steps[0].tool_calls[0]["args"]["memory_id"] = matches[0]["memory_id"]
        pending = chat(client, "再加个进度表", second["thread_id"])
        assert pending["approval"]["request"]["scope"] == scope
        done = decide(client, pending)
        assert done["memory_event"]["type"] == "memory_saved"
        assert not (await state.s.dashboard(U, A))["jobs"]
        assert not state.sdk.add.called


@pytest.mark.parametrize(
    "field,content", [("instructions", "使用中文对照 Java 解释"), ("weather_city", "北京")]
)
async def test_account_settings_review(state, field, content):
    steps = [call("memory_add", field=field, content=content, scope="user"), AIMessage("完成")]
    with graph(state, steps) as (client, model):
        pending = chat(client, "长期按这个设置 " + content)
        assert pending["approval"]["request"]["after"] == content
        assert decide(client, pending)["memory_event"]["type"] == "memory_saved"
        if field == "instructions":
            assert (await state.db.profile_fields(U))[field]["value"] == content
        else:
            assert (await state.db.memory_preferences(U))[field] == content


@pytest.mark.parametrize("path", ["stream", "json", "resume"])
async def test_receipt_survives_model_failure_after_commit(state, path):
    steps = [call("memory_add", content="午餐前散步", evidence="请记住")]
    with graph(state, steps) as (client, _):
        result = chat(
            client, "都保存" if path == "resume" else "请记住 午餐前散步", stream=path == "stream"
        )
        if path == "resume":
            result = decide(client, result)
        assert result["memory_event"]["type"] == "memory_saved", result
        assert "已新增记忆" in result["answer"] and "未能完成" in result["answer"]
        assert len(await state.db.profile_fields(U)) == 1
        assert not (await state.s.dashboard(U, A))["jobs"]


@pytest.mark.parametrize("decision", ["approve", "reject"])
async def test_no_second_attempt_in_model_loop(state, decision):
    steps = [
        call("memory_add", content="第一项"),
        call("memory_add", content="第二项"),
        AIMessage("执行完毕"),
    ]
    with graph(state, steps) as (client, model):
        pending = chat(client, "上面的内容都存一下")
        receipt = decide(client, pending, decision)
        assert receipt["status"] == "completed"
        assert not json.loads(model.seen[-1])["ok"]
        items = [row["value"] for row in (await state.db.profile_fields(U)).values()]
        assert items == (["第一项"] if decision == "approve" else [])
        assert receipt["memory_event"]["data"]["status"] == (
            "saved" if decision == "approve" else "rejected"
        )


@pytest.mark.parametrize("action", ["update", "delete"])
async def test_extracted_fact_becomes_managed(state, action):
    from mercury_agent.application.memory_store import put

    uid = await state.s.run(
        put,
        U,
        scope="user",
        target="",
        kind="fact",
        topic="阅读计划",
        content="每周读书",
        agent=A,
        source="extraction",
        write=True,
    )
    step = (
        call("memory_delete", memory_id="latest")
        if action == "delete"
        else call("memory_update", memory_id="latest", mode="replace", content="每天读书")
    )
    steps = [call("memory_search", query="读书"), step, AIMessage("执行完成")]
    with graph(state, steps) as (client, _):
        pending = chat(client, "改一下阅读计划")
        result = decide(client, pending)
        assert result["memory_event"]["data"]["action"] == action
        rows = (await state.s.dashboard(U, A))["cards"]
        if action == "delete":
            assert not rows
        else:
            assert rows[0]["kind"] == "preference" and rows[0]["content"] == "每天读书"
            assert rows[1]["id"] == uid and rows[1]["state"] == "superseded"


def test_injected_runtime_hidden_from_model():
    from mercury_agent.tools.memory import MemoryTools

    for tool in MemoryTools("read_write").tools:
        params = tool.tool_call_schema.model_json_schema()["properties"]
        assert not {"runtime", "user_id", "thread_id", "agent", "target", "review"}.intersection(
            params
        )


async def test_sqlite_checkpoint_reopen_and_continue(state, tmp_path):
    """模拟停止进程后重新装配图。数据库对象和审批权限不能依赖上次的 Python 进程。"""
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    path = str(tmp_path / "temporary.sqlite3")
    steps = [call("memory_add", content="步行路线可经过河堤")]
    async with AsyncSqliteSaver.from_conn_string(path) as saver:
        with graph(state, steps, saver=saver):
            first = await state.db.get_or_create_for_chat(
                user_id=U, agent_name=A, message="按上文存一下", conversation_id=None
            )
            result = await state.agent.chat(
                "按上文存一下", thread_id=first, agent_name=A, user_id=U
            )
            assert result.status == "waiting_approval"
            assert not await state.db.profile_fields(U)
    async with AsyncSqliteSaver.from_conn_string(path) as saver:
        with graph(state, [AIMessage("保存成功")], saver=saver):
            pending = await state.agent.get_pending_approval(
                user_id=U, agent_name=A, thread_id=first
            )
            assert pending.approval == result.approval
            done = await state.agent.approve(
                user_id=U,
                agent_name=A,
                thread_id=first,
                interrupt_id=pending.approval["interrupt_id"],
                decision="approve",
            )
            assert done.memory_event["data"]["count"] == 1
            assert len(await state.db.profile_fields(U)) == 1
