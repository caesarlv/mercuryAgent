"""业务 SQLite 的消息配对。使用临时目录和离线 Agent 验证各个 HTTP 入口。"""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from test_memory_evolution import A, U, build_api, make_state
from test_memory_tools import chat, decide

from mercury_agent.application import memory_decisions, memory_session
from mercury_agent.application.events import AgentEvent
from mercury_agent.application.local_data import LocalDataService
from mercury_agent.application.services import (
    AgentApprovalResult,
    AgentRuntimeService,
    AgentService,
    AgentTurn,
)

TEXT = "我平时喝咖啡不加糖"
HEADERS = {"Authorization": "Bearer offline"}


@pytest.fixture
async def state(tmp_path):
    state = await make_state(tmp_path)
    state.db.track_memory_sessions = True
    return state


def pairs(records):
    with records._connection() as db:
        return dict(db.execute("SELECT message_id,reply_id FROM memory_session_turns"))


def event(options, kind, **data):
    return AgentEvent(
        request_id=options["request_id"],
        run_id=options["run_id"],
        agent_name=A,
        thread_id=options["thread_id"],
        type=kind,
        data=data,
    )


@pytest.mark.parametrize("stream", [True, False])
async def test_reply_tracks_its_own_message_even_with_identical_text(state, stream):
    origins = []

    async def interleave(**options):
        origins.append(memory_decisions.current.get().message_id)
        # 在回复落库前，同一个会话又收到一次完全相同的输入。
        thread = await state.db.get_or_create_for_chat(
            user_id=U, conversation_id=options["thread_id"], agent_name=A, message=TEXT
        )
        return AgentTurn(thread, "已了解")

    async def events(**options):
        turn = await interleave(**options)
        yield event(options, "assistant_message", delta=turn.answer)
        yield event(options, "turn_finished", status="completed", answer=turn.answer)

    state.agent.chat = interleave
    state.agent.stream_chat = events
    with TestClient(build_api(state), headers=HEADERS) as client:
        thread = chat(client, TEXT, stream=stream)["thread_id"]
    first, other, reply = await state.db.list_messages(thread, user_id=U)
    assert first["id"] != other["id"]
    assert origins == [first["id"]]
    assert reply["metadata"]["user_message_id"] == first["id"]
    assert pairs(state.db) == {first["id"]: reply["id"]}


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("memory_review", [True, False])
async def test_multiple_approvals_keep_original_pair_after_restart(
    state, tmp_path, stream, memory_review
):
    kind = "memory_change" if memory_review else "tool_approval"
    first = {"interrupt_id": "one", "request": {"type": kind}}
    second = {"interrupt_id": "two", "request": {"type": "tool_approval"}}
    rejected = {
        "type": "memory_unchanged",
        "data": {"source": "explicit", "action": "add", "status": "rejected"},
    }

    async def pending(**options):
        return AgentTurn(options["thread_id"], None, "waiting_approval", approval=first)

    async def events(**options):
        yield event(options, "approval_required", approvals=[first])
        yield event(options, "turn_waiting_approval", status="waiting_approval")

    state.agent.chat = pending
    state.agent.stream_chat = events
    with TestClient(build_api(state), headers=HEADERS) as client:
        request = chat(client, TEXT, stream=stream)
        thread = request["thread_id"]
        user, waiting = await state.db.list_messages(thread, user_id=U)
        # 图挂起时重发只会拿到原中断。另一轮的失败也不能改写这条待审批回复。
        chat(client, TEXT, thread)
        await state.db.save_assistant_message(
            user_id=U, conversation_id=thread, status="failed", content="本轮失败"
        )

        async def resume(**options):
            assert memory_decisions.current.get().message_id == user["id"]
            if options["interrupt_id"] == "two":
                return AgentApprovalResult(thread, "completed", "已完成")
            return AgentApprovalResult(
                thread,
                "waiting_approval",
                approval=second,
                memory_event=rejected if memory_review else None,
            )

        state.agent.approve = resume
        next_request = decide(client, request, decision="reject")
        assert not pairs(state.db)
        assert (
            await state.db.approval_origin(thread, user_id=U, agent_name=A, interrupt_id="two")
            == user["id"]
        )

    state.db = LocalDataService(tmp_path / "temporary.sqlite3")
    await state.db.initialize()
    state.db.track_memory_sessions = True
    with TestClient(build_api(state), headers=HEADERS) as client:
        decide(client, next_request)
    rows = await state.db.list_messages(thread, user_id=U)
    assert not any(r["status"] == "waiting_approval" for r in rows)
    done = next(r for r in rows if r["id"] == waiting["id"])
    assert done["content"] == "已完成"
    assert "approval" not in done["metadata"]
    if memory_review:
        assert done["metadata"]["activity"] == [rejected]
        assert not pairs(state.db)
    else:
        assert pairs(state.db) == {user["id"]: waiting["id"]}


@pytest.mark.parametrize("remove", ["user", "assistant"])
async def test_deleted_source_cannot_be_substituted_during_approval(state, remove):
    thread = "removed"
    pending = {"interrupt_id": "one", "request": {"type": "tool_approval"}}
    state.agent.chat = AsyncMock(
        return_value=AgentTurn(thread, None, "waiting_approval", approval=pending)
    )
    state.agent.approve = AsyncMock(return_value=AgentApprovalResult(thread, "completed", "完成"))
    with TestClient(build_api(state), headers=HEADERS) as client:
        request = chat(client, TEXT, thread)
        rows = await state.db.list_messages(thread, user_id=U)
        await state.db.delete_message(next(r["id"] for r in rows if r["role"] == remove), user_id=U)
        await state.db.get_or_create_for_chat(
            user_id=U, agent_name=A, conversation_id=thread, message=TEXT
        )
        decide(client, request)
    assert not pairs(state.db)
    if remove == "assistant":
        assert all(r["role"] == "user" for r in await state.db.list_messages(thread, user_id=U))


@pytest.mark.parametrize("stream", [False, True])
async def test_replayed_checkpoint_cannot_attach_to_new_user_message(state, stream):
    # 原会话已经删除，图仍有旧中断。重新使用同一个会话 ID 时不得给新发言挂上旧审批。
    pause = SimpleNamespace(id="old", value={"type": "tool_approval"})
    graph = SimpleNamespace(aget_state=AsyncMock(return_value=SimpleNamespace(interrupts=[pause])))
    state.agent = AgentService({A: AgentRuntimeService(graph)}, state.m)
    with TestClient(build_api(state), headers=HEADERS) as client:
        response = chat(client, TEXT, "recreated", stream)
    assert response["approval"]["interrupt_id"] == "old"
    (user,) = await state.db.list_messages("recreated", user_id=U)
    assert user["role"] == "user" and user["metadata"]["memory_excluded"]
    assert not pairs(state.db)


async def test_explicit_result_after_stream_activity_limit(state):
    async def events(**options):
        for _ in range(151):
            yield event(options, "tool_finished", tool_name="search")
        yield event(options, "memory_unchanged", source="explicit", status="rejected")
        yield event(options, "turn_finished", status="completed", answer="已取消")

    state.agent.stream_chat = events
    with TestClient(build_api(state), headers=HEADERS) as client:
        thread = chat(client, TEXT, stream=True)["thread_id"]
    _, reply = await state.db.list_messages(thread, user_id=U)
    assert len(reply["metadata"]["activity"]) == 150
    assert reply["metadata"]["memory_excluded"]
    assert not pairs(state.db)


async def test_pair_registration_and_reply_rollback_together(state, monkeypatch):
    db = state.db
    thread = await db.get_or_create_for_chat(
        user_id=U,
        agent_name=A,
        conversation_id=None,
        message=TEXT,
    )
    original = memory_session.track_turn

    def fail(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("模拟登记故障")

    monkeypatch.setattr(memory_session, "track_turn", fail)
    with pytest.raises(RuntimeError, match="模拟登记故障"):
        await db.save_assistant_message(user_id=U, conversation_id=thread, content="收到")
    assert len(await db.list_messages(thread, user_id=U)) == 1
    assert not pairs(db)


@pytest.mark.parametrize("stream", [False, True])
async def test_permission_revoked_before_reply_disables_registration_and_tool_trace(state, stream):
    async def revoke(**options):
        memory_decisions.current.get().tools.append(("search", True))
        state.agent._definitions[A] = SimpleNamespace(owner_id=U, memory_mode="off")
        return AgentTurn(options["thread_id"], "已完成")

    async def events(**options):
        turn = await revoke(**options)
        yield event(options, "turn_finished", answer=turn.answer)

    state.agent.chat = revoke
    state.agent.stream_chat = events
    with TestClient(build_api(state), headers=HEADERS) as client:
        thread = chat(client, TEXT, stream=stream)["thread_id"]
    assert len(await state.db.list_messages(thread, user_id=U)) == 2
    assert not pairs(state.db)
    assert not (await state.s.dashboard(U, A))["cards"]


@pytest.mark.parametrize("setting", ["write", "idle_zero", "disabled", "read"])
async def test_approval_cannot_expand_the_original_capture_mode(state, setting):
    state.w.auto_capture = setting != "disabled"
    state.w.idle_seconds = 0 if setting == "idle_zero" else 600
    if setting in ("write", "read"):
        state.agent._definitions[A] = SimpleNamespace(owner_id=U, memory_mode=setting)
    thread = "approval"
    pending = {"interrupt_id": "one", "request": {"type": "tool_approval"}}
    state.agent.chat = AsyncMock(
        return_value=AgentTurn(thread, None, "waiting_approval", approval=pending)
    )
    state.agent.approve = AsyncMock(return_value=AgentApprovalResult(thread, "completed", "完成"))
    with TestClient(build_api(state), headers=HEADERS) as client:
        request = chat(client, TEXT, thread)
        state.agent._definitions.clear()
        state.w.auto_capture = True
        state.w.idle_seconds = 600
        decide(client, request)
    assert not await state.w.schedule_sessions(user=U, agent=A)
    jobs = (await state.s.dashboard(U, A))["jobs"]
    if setting in ("read", "disabled"):
        assert not pairs(state.db) and not jobs
    else:
        assert len(pairs(state.db)) == 1
        assert len(jobs) == 1 and jobs[0]["id"].startswith("single:")


@pytest.mark.parametrize("when", ["before_reply", "before_queue", "before_model", "during_model"])
async def test_missing_or_changed_project_does_not_fall_back_to_account(state, when):
    await state.s.bind(U, A, "旧项目", "project")
    thread = await state.db.get_or_create_for_chat(
        user_id=U, agent_name=A, conversation_id=None, message="我常住北京"
    )

    def change_scope():
        with state.db._connection() as db:
            if when in ("before_reply", "before_model"):
                db.execute("DELETE FROM memory_threads WHERE thread_id=?", (thread,))
            else:
                db.execute(
                    "UPDATE memory_threads SET project='',default_scope='user' WHERE thread_id=?",
                    (thread,),
                )

    if when == "before_reply":
        change_scope()
    await state.db.save_assistant_message(user_id=U, conversation_id=thread, content="已了解")
    if when == "before_reply":
        assert not pairs(state.db)
        return
    if when == "before_queue":
        change_scope()
    assert await state.w.schedule_sessions(user=U, agent=A)
    if when == "before_model":
        change_scope()
    if when == "during_model":

        async def model(_):
            change_scope()
            return state.llm.ainvoke.return_value

        state.llm.ainvoke.side_effect = model
    assert await state.w.process_one()
    assert state.llm.ainvoke.await_count == int(when == "during_model")
    with state.db._connection() as db:
        assert not db.execute("SELECT 1 FROM memory_cards").fetchone()
        assert not db.execute("SELECT 1 FROM memory_index_jobs").fetchone()
