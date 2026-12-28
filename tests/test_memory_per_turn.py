"""每轮完成时原子登记任务，提交后由事件循环通知后台。"""

import asyncio
import json
from unittest.mock import Mock

import pytest
from fastapi.testclient import TestClient
from test_async_memory_ui import NODE, run_js
from test_memory_evolution import BASE, A, U, build_api, make_state, record_pair
from test_memory_tools import chat

from mercury_agent.application import memory_session


@pytest.fixture
async def state(tmp_path):
    state = await make_state(tmp_path)
    state.db.track_memory_sessions = True
    state.w.per_turn = state.db.memory_per_turn = True
    state.db.memory_wake = Mock()
    return state


@pytest.mark.parametrize("stream", [True, False])
def test_http_commit_enqueues_one_job_per_turn(state, stream):
    async def events(**kwargs):
        yield "assistant_message", {"delta": "已完成"}

    state.rt.stream_events = events
    with TestClient(build_api(state), headers={"Authorization": "Bearer offline"}) as client:
        thread = chat(client, "我常住北京", stream=stream)["thread_id"]
        chat(client, "我也在学法语", thread=thread, stream=stream)
        data = client.get(BASE + "/ledger", params={"agent_name": A}).json()
        assert data["per_turn"] and not data["waiting_sessions"]
        assert len(data["jobs"]) == 2
        assert all(j["status"] == "queued" and j["id"].startswith("session:") for j in data["jobs"])
        assert state.db.memory_wake.call_count == 2
        state.sdk.add.assert_not_called()
        state.llm.ainvoke.assert_not_called()


@pytest.mark.parametrize("review", [True, False])
async def test_commit_wakes_once_on_event_loop_and_replay_is_idempotent(state, review):
    records = state.db
    loop = asyncio.get_running_loop()
    observations = []

    def notify():
        # 用另一条连接证明唤醒发生在提交之后。
        with records._connection() as db:
            rows = db.execute(
                """SELECT j.id,j.payload,u.content,a.content FROM memory_jobs j
                   JOIN memory_session_turns t ON t.job_id=j.id
                   JOIN conversation_messages u ON u.id=t.message_id
                   JOIN conversation_messages a ON a.id=t.reply_id"""
            ).fetchall()
            observations.append((asyncio.get_running_loop(), rows))

    records.memory_wake = notify
    t = await records.get_or_create_for_chat(
        user_id=U,
        conversation_id=None,
        agent_name=A,
        message="我在学法语",
        message_id="message",
        session_review=review,
    )
    for _ in range(2):
        row = await records.save_assistant_message(
            user_id=U, conversation_id=t, content="好的", user_message_id="message"
        )
        assert row["content"] == "好的"
    [(notified, [(uid, payload, user, reply)])] = observations
    assert notified is loop and (user, reply) == ("我在学法语", "好的")
    assert uid.startswith("session:" if review else "single:")
    assert json.loads(payload)["single"] is not review
    assert json.loads(payload)["size"] == 1
    assert user not in payload and reply not in payload
    assert len((await state.s.dashboard(U, A))["jobs"]) == 1
    assert not await state.w.schedule_sessions(user=U, agent=A)


async def test_rollback_never_wakes_or_creates_orphan_jobs(state, monkeypatch):
    original = memory_session._queue

    def fail(*args, **kwargs):
        original(*args, **kwargs)
        raise RuntimeError("任务写入中断")

    monkeypatch.setattr(memory_session, "_queue", fail)
    with pytest.raises(RuntimeError, match="任务写入中断"):
        await record_pair(state, "我在学法语")
    state.db.memory_wake.assert_not_called()
    with state.db._connection() as db:
        assert not db.execute("SELECT 1 FROM memory_session_turns").fetchone()
        assert not db.execute("SELECT 1 FROM memory_jobs").fetchone()
        assert not db.execute(
            "SELECT 1 FROM conversation_messages WHERE role='assistant'"
        ).fetchone()


async def test_failed_reply_with_explicit_pair_still_registers(state):
    """回复失败的轮次也登记：用户发言是有效输入，不能因回复失败丢掉记忆提取。"""
    records = state.db
    thread = await records.get_or_create_for_chat(
        user_id=U,
        conversation_id=None,
        agent_name=A,
        message="李成龙现在在做的项目名称叫做H5上链",
        message_id="m1",
    )
    await records.save_assistant_message(
        user_id=U,
        conversation_id=thread,
        user_message_id="m1",
        content="The model provider request failed.",
        status="failed",
        metadata={"error_code": "upstream_model_error"},
    )
    records.memory_wake.assert_called_once_with()
    with records._connection() as db:
        row = db.execute(
            """SELECT u.content FROM memory_session_turns t
               JOIN conversation_messages u ON u.id=t.message_id"""
        ).fetchone()
    assert row["content"] == "李成龙现在在做的项目名称叫做H5上链"
    assert len((await state.s.dashboard(U, A))["jobs"]) == 1


async def test_only_completed_eligible_turns_wake_background(state):
    for status in ["failed", "waiting_approval", "cancelled"]:
        await record_pair(state, "我在学法语", status=status)
    await record_pair(state, "我在学法语", write=False)
    await record_pair(state, "不要记我的发言")
    state.db.memory_wake.assert_not_called()
    state.db.memory_wake.side_effect = RuntimeError("通知失败")
    await record_pair(state, "我在学法语")
    assert len((await state.s.dashboard(U, A))["jobs"]) == 1


async def test_approval_queues_only_after_final_response(state):
    records = state.db
    t = await records.get_or_create_for_chat(
        user_id=U, agent_name=A, conversation_id=None, message="我在学法语", message_id="message"
    )
    params = dict(user_id=U, conversation_id=t, user_message_id="message")
    pending = await records.save_assistant_message(
        **params,
        status="waiting_approval",
        content="",
        metadata={"approval": {"interrupt_id": "a"}},
    )
    records.memory_wake.assert_not_called()
    result = await records.save_assistant_message(**params, resume_interrupt_id="a", content="好的")
    assert result["id"] == pending["id"]
    assert not await records.save_assistant_message(
        **params, resume_interrupt_id="a", content="好的"
    )
    records.memory_wake.assert_called_once_with()
    assert len((await state.s.dashboard(U, A))["jobs"]) == 1


@pytest.mark.skipif(not NODE, reason="需要 Node 运行前端脚本")
def test_per_turn_ui_displays_progress_and_hides_manual_batch_controls():
    run_js(r"""
const html = readFileSync("memories.html","utf8"), fields = {};
for(const [tag,id] of html.matchAll(/<[^>]*\bid="([^"]+)"[^>]*>/g))
  fields[id] = Object.assign(new Element(),{hidden:tag.includes(" hidden")});
const ledger = {per_turn:true, mode:"read_write", session_enabled:true, auto_capture_enabled:true,
  waiting_sessions:1, cards:[], changes:[], jobs:[{id:"old",status:"done",stats:{turns:3}}]};
let poll;
Object.assign(document,{getElementById:id=>fields[id],querySelector:()=>new Element(),
                         addEventListener(){}});
async function fetch(url){
  const path = url.pathname.slice("/api/v1/".length);
  const data={agents:{agents:["test"],definitions:[{name:"test"}],memory_available:true},
    "memories/preferences":{profile:{}}, "memories/personal":{results:[]}, "memories/ledger":ledger
  }[path];
  return {ok:true,json:async()=>structuredClone(data)};
}
runInNewContext(html.split("<script>")[1].split("</script>")[0],{
  document,URL,URLSearchParams,fetch,workspaceAccount:{id:"test",locked:true},
  location:{origin:"https://example.invalid",search:""},
  Option:function(label,value,_,selected){return {value,selected};},
  setTimeout:f=>{poll=f;},clearTimeout:()=>{poll=null;}
});
await new Promise(resolve=>setImmediate(resolve));
assert.match(fields.sessionInfo.textContent,/每轮/);
assert.doesNotMatch(fields.sessionHelp.textContent,/10 分钟|24 轮/);
assert.ok(fields.reviewSessions.hidden && fields.reviewSessions.disabled);
assert.match(fields.jobs.textContent,/处理 3 轮/);
ledger.jobs.unshift({id:"new",status:"queued"});
await fields.reloadLedger.onclick();
assert.match(fields.jobs.textContent,/排队中/);
ledger.jobs[0]={id:"new",status:"failed",retryable:true};
await poll();
assert.match(fields.sessionInfo.textContent,/整理失败/);
assert.ok(fields.jobs.querySelector("button"));
ledger.per_turn=false;
await fields.reloadLedger.onclick();
assert.ok(!fields.reviewSessions.hidden && !fields.reviewSessions.disabled);
""")
