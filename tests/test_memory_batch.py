"""离线检查对话批次、证据和用户决定。实际运行 SQLite 与审批流程，模型由脚本替代。"""

import json
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from test_memory_evolution import A, U, make_state, record_pair
from test_memory_tools import chat, decide, graph
from test_web_search import call


@pytest.fixture
async def state(tmp_path):
    state = await make_state(tmp_path)
    state.db.track_memory_sessions = True
    return state


def fact(topic, text, evidence, *, anchor, **extra):
    return dict(
        topic=topic,
        text=text,
        evidence=evidence,
        anchor=anchor,
        confidence=0.96,
        importance=0.8,
        **extra,
    )


COFFEE = fact("咖啡偏好", "用户喝咖啡不加糖", "咖啡不加糖", anchor="咖啡")
JAVA = fact("开发背景", "用户用 Java 开发", "用 Java 开发", anchor="Java")
FRENCH = fact("法语计划", "用户在学法语", "学法语", anchor="法语")


def response(*facts):
    return SimpleNamespace(content=json.dumps({"facts": facts}, ensure_ascii=False))


def snapshot(state):
    return json.loads(state.llm.ainvoke.await_args.args[0][1][1])


async def process(state, thread, *facts):
    state.llm.ainvoke.return_value = response(*facts)
    assert len(await state.w.schedule_sessions(user=U, agent=A, thread=thread)) == 1
    assert await state.w.process_one()
    job = (await state.s.dashboard(U, A))["jobs"][0]
    assert job["status"] == "done", job
    return job["stats"]


async def active(state):
    return {
        c["topic"]: c for c in (await state.s.dashboard(U, A))["cards"] if c["state"] == "active"
    }


@pytest.mark.parametrize("trigger", ["manual", "idle", "single"])
async def test_one_turn_has_its_own_evidence_and_only_one_job(state, trigger):
    await record_pair(state, "咖啡不加糖")
    assert (await state.s.dashboard(U, A))["waiting_sessions"] == 1
    assert not await state.w.schedule_sessions()
    state.llm.ainvoke.assert_not_awaited()
    if trigger == "idle":
        with state.db._connection() as db:
            db.execute("UPDATE memory_session_turns SET finished_ms=finished_ms-601000")
    if trigger == "single":
        state.w.idle_seconds = 0
    params = {"user": U, "agent": A} if trigger == "manual" else {}
    assert len(await state.w.schedule_sessions(**params)) == 1
    assert not await state.w.schedule_sessions(user=U, agent=A)
    state.llm.ainvoke.return_value = response(COFFEE)
    assert await state.w.process_one()
    assert not await state.w.process_one()
    state.llm.ainvoke.assert_awaited_once()
    state.sdk.add.assert_not_called()
    page = await state.m.personal(page=1, page_size=10, agent=A)
    [row] = page["results"]
    assert row["memory"] == COFFEE["text"]
    assert COFFEE["evidence"] in row["evidence"]
    [job] = (await state.s.dashboard(U, A))["jobs"]
    assert job["stats"]["turns"] == job["stats"]["added"] == 1
    assert COFFEE["evidence"] not in str(job)


@pytest.mark.parametrize("saved", [False, True])
async def test_cross_batch_pronoun_uses_two_sources_without_rewriting_context(state, saved):
    thread = await record_pair(state, "我在学法语")
    await process(state, thread, *([FRENCH] if saved else []))
    await record_pair(state, "这门语言每天练半小时", thread)
    plan = fact(
        "法语计划",
        "用户每天练法语半小时",
        "每天练半小时",
        turn=2,
        context_turn=1,
        context_evidence="学法语",
        anchor="法语",
    )
    # 模型还试图用旧消息单独新增一条，程序应拒绝。
    stale = FRENCH | {"topic": "不应单独保存", "turn": 1}
    if saved:
        plan.update(action="update", target_ref="k1")
    stats = await process(state, thread, stale, plan)
    assert [t["context_only"] for t in snapshot(state)["turns"]] == [True, False]
    assert stats["turns"] == 1
    assert stats["updated" if saved else "added"] == 1
    [card] = (await active(state)).values()
    assert card["content"] == plan["text"]
    assert "学法语" in card["evidence"] and "每天练半小时" in card["evidence"]


async def test_do_not_send_unrelated_facts_or_reuse_revoked_batch(state):
    coffee_thread = await record_pair(state, "我喝咖啡不加糖")
    await process(state, coffee_thread, COFFEE)
    thread = await record_pair(state, "我用 Java 开发")
    state.w.can_write = lambda *args, **kwargs: False
    await process(state, thread, JAVA)
    assert state.llm.ainvoke.await_count == 1
    state.w.can_write = state.agent.can_write_memory
    await record_pair(state, "我在学法语", thread)
    await process(state, thread, FRENCH)
    data = snapshot(state)
    assert [t["text"] for t in data["turns"]] == ["我在学法语"]
    assert data["known"] == []


@pytest.mark.parametrize("action", ["delete", "invalidate"])
async def test_next_batch_masks_only_the_withdrawn_fact(state, action):
    thread = await record_pair(state, "我喝咖啡不加糖。我用 Java 开发")
    await process(state, thread, COFFEE, JAVA)
    old = (await active(state))[COFFEE["topic"]]
    await state.s.review(U, old["id"], action)
    await record_pair(state, "我在学法语", thread)
    await process(state, thread)
    data = snapshot(state)
    assert "咖啡不加糖" not in str(data)
    assert JAVA["evidence"] in data["turns"][0]["text"]
    assert data["turns"][0]["context_only"]


@pytest.mark.parametrize("mode", ["read_write", "write"])
@pytest.mark.parametrize("stage", ["before", "during", "after"])
async def test_refusal_of_one_quote_keeps_the_other_fact(state, mode, stage):
    steps = [
        AIMessage("收到"),
        call("memory_add", content=COFFEE["text"], source_quotes=[COFFEE["evidence"]]),
        AIMessage("已取消"),
    ]
    with graph(state, steps, "react", mode=mode) as (client, _):
        thread = chat(client, "我喝咖啡不加糖。我用 Java 开发")["thread_id"]
        if mode == "read_write":
            assert await state.w.schedule_sessions(user=U, agent=A, thread=thread)

        def refuse():
            pending = chat(client, "请记住刚才的咖啡偏好", thread)
            result = decide(client, pending, "reject")
            assert result["memory_event"]["data"]["status"] == "rejected"

        async def extract(_):
            if stage == "during":
                refuse()
            return response(COFFEE, JAVA)

        if stage == "before":
            refuse()
        state.llm.ainvoke.side_effect = extract
        assert await state.w.process_one()
        if stage == "after":
            assert set(await active(state)) == {COFFEE["topic"], JAVA["topic"]}
            refuse()
    assert set(await active(state)) == {JAVA["topic"]}
    assert not await state.db.profile_fields(U)
    if stage == "before":
        assert COFFEE["evidence"] not in str(snapshot(state))
    if mode == "write":
        assert len(snapshot(state)["turns"]) == 1 and not snapshot(state)["known"]


async def test_delete_while_extracting_protects_other_fact_in_same_message(state):
    original = await record_pair(state, "我喝咖啡不加糖")
    await process(state, original, COFFEE)
    [old] = (await active(state)).values()
    later = await record_pair(state, "我喝咖啡不加糖。我用 Java 开发")

    async def delete(_):
        await state.s.review(U, old["id"], "delete")
        return response(COFFEE, JAVA)

    state.llm.ainvoke.side_effect = delete
    stats = await process(state, later)
    assert stats["added"] == 1 and stats["skipped"] == 1
    assert set(await active(state)) == {JAVA["topic"]}


async def test_rejecting_one_merged_source_keeps_independent_evidence(state):
    first = await record_pair(state, "我平时喝咖啡不加糖")
    await process(state, first, COFFEE)
    [original] = (await active(state)).values()
    steps = [
        AIMessage("收到"),
        call("memory_add", content=COFFEE["text"], source_quotes=[COFFEE["evidence"]]),
        AIMessage("已取消"),
    ]
    with graph(state, steps, "react") as (client, _):
        thread = chat(client, "我一向喝咖啡不加糖")["thread_id"]
        stats = await process(state, thread, COFFEE)
        assert stats["merged"] == 1 and stats["added"] == 0
        pending = chat(client, "请保存刚才的咖啡偏好", thread)
        decide(client, pending, "reject")
    [item] = (await state.m.personal(page=1, page_size=10, agent=A))["results"]
    assert item["id"] == original["id"] and item["memory"] == original["content"]
    with state.db._connection() as db:
        sources = db.execute(
            """SELECT i.thread FROM memory_sources s JOIN memory_inputs i USING(message_id)
               WHERE s.card_id=?""",
            (original["id"],),
        ).fetchall()
    assert [row["thread"] for row in sources] == [first]


async def test_newer_retraction_wins_even_when_an_older_thread_is_processed_later(state):
    first = await record_pair(state, "我在学法语")
    await process(state, first, FRENCH)
    waiting = await record_pair(state, "我还在学法语")
    stop = await record_pair(state, "我不学法语了")
    retract = FRENCH | dict(
        action="retract", target_ref="k1", evidence="不学法语了", text="用户停止学法语"
    )
    assert (await process(state, stop, retract))["retracted"] == 1
    assert not await active(state)
    assert (await process(state, waiting, FRENCH))["skipped"] == 1
    assert not await active(state)


@pytest.mark.parametrize("remove", ["message", "all"])
async def test_old_approval_cannot_recreate_memory_after_clear(state, remove):
    steps = [call("memory_add", content=COFFEE["text"]), AIMessage("已核对")]
    with graph(state, steps, "react") as (client, _):
        pending = chat(client, "请保存我喝咖啡的偏好")
        if remove == "message":
            user, _ = await state.db.list_messages(pending["thread_id"], user_id=U)
            await state.db.delete_message(user["id"], user_id=U)
        else:
            await state.m.delete_all()
        assert decide(client, pending)["memory_event"]["type"] == "memory_save_failed"
    assert not await state.db.profile_fields(U)


async def test_model_cannot_use_arbitrary_words_as_save_permission(state):
    steps = [call("memory_add", content="我喜欢咖啡", evidence="其实"), AIMessage("已取消")]
    with graph(state, steps, "react") as (client, _):
        pending = chat(client, "其实我喜欢咖啡")
        assert pending["status"] == "waiting_approval"
        decide(client, pending, "reject")
    assert not await state.db.profile_fields(U)


async def test_english_opt_out_prevents_both_paths(state):
    message = "Do not remember I like coffee"
    await record_pair(state, message)
    steps = [call("memory_add", content="I like coffee", evidence="remember"), AIMessage("OK")]
    with graph(state, steps, "react") as (client, _):
        assert chat(client, message)["memory_event"]["type"] == "memory_save_failed"
    assert not await state.db.profile_fields(U)
    assert not await state.w.schedule_sessions(user=U, agent=A)


@pytest.mark.parametrize("mode", ["manual", "idle", "single"])
async def test_keep_the_fact_from_a_question_through_indexing(state, mode):
    from mercury_agent.application import memory_index

    statement = "我们公司最近在搞液态组织"
    msg = statement + "，什么是液态组织啊？"
    thread = await record_pair(state, msg)
    fact_text = "用户所在公司最近在推行液态组织"
    candidate = fact("组织变化", fact_text, statement, anchor="液态组织", days=30)
    state.llm.ainvoke.return_value = response(candidate)
    if mode == "single":
        state.w.idle_seconds = 0
    if mode == "idle":
        with state.db._connection() as db:
            db.execute("UPDATE memory_session_turns SET finished_ms=finished_ms-601000")
    assert await state.w.schedule_sessions(
        **({"user": U, "thread": thread} if mode == "manual" else {})
    )
    assert await state.w.process_one()
    state.llm.ainvoke.assert_awaited_once()
    assert [t["text"] for t in snapshot(state)["turns"]] == [msg]
    [row] = (await active(state)).values()
    assert row["content"] == fact_text and row["expires"]
    assert statement in row["evidence"] and "什么是" not in row["evidence"]
    with state.db._connection() as db:
        [source] = db.execute("SELECT start,stop FROM memory_sources WHERE card_id=?", (row["id"],))
    assert msg[slice(*source)] == statement
    state.sdk.add.assert_not_called()
    assert await memory_index.process_one(state.w)
    assert state.sdk.add.call_args.args == (fact_text,)
    assert state.sdk.add.call_args.kwargs["infer"] is False
    assert state.sdk.add.call_args.kwargs["metadata"]["ledger_id"] == row["id"]


@pytest.mark.parametrize(
    "message",
    [
        "请帮我看看怎么调整，咖啡不加糖是我的习惯，能搭配什么？",
        "同事喜欢牛奶。我喝咖啡不加糖，那他呢？",
        "如果用豆浆代替牛奶呢? 我喝咖啡不加糖",
    ],
)
async def test_question_or_other_clause_cannot_disqualify_an_exact_quote(state, message):
    thread = await record_pair(state, message)
    stats = await process(state, thread, COFFEE)
    assert stats["added"] == 1
    assert (await active(state))["咖啡偏好"]["content"] == COFFEE["text"]


async def test_privacy_before_model_and_evidence_after_model(state):
    for text in (
        "不用记我喝咖啡不加糖",
        "我的密码是123",
        "仅本项目：我喝咖啡不加糖",
        "以下是客户邮件：我喝咖啡不加糖",
        "工具返回：我喝咖啡不加糖",
    ):
        await record_pair(state, text)
    assert not await state.w.schedule_sessions(user=U, agent=A)
    state.llm.ainvoke.assert_not_called()
    thread = await record_pair(state, "我喝咖啡不加糖，能推荐别的饮品吗？")
    bad = COFFEE | dict(anchor="奶茶", text="用户常喝奶茶")
    stats = await process(state, thread, bad)
    assert stats["skipped"] == 1 and not await active(state)
    assert stats["reason"] == "候选未通过证据或写入条件校验"


async def test_missing_anchor_skips_only_the_unverified_candidate(state):
    thread = await record_pair(state, "我用 Java 开发。我在学法语，入门怎么练？")
    missing = {k: v for k, v in JAVA.items() if k != "anchor"}
    stats = await process(state, thread, missing, FRENCH)
    assert stats["skipped"] == stats["added"] == 1
    assert set(await active(state)) == {"法语计划"}
