"""同题事实的提取、引用和撤销。只用临时 SQLite 和虚构的模型响应。"""

import json

import pytest
from test_memory_batch import fact, process, response
from test_memory_evolution import A, U, make_state, record_pair

from mercury_agent.application.memory_store import candidates


@pytest.fixture
async def state(tmp_path):
    state = await make_state(tmp_path)
    state.db.track_memory_sessions = True
    return state


def teammate(name, role="后端", **changes):
    return fact(
        "团队成员",
        f"用户的同事{name}负责{role}",
        f"{name}负责{role}",
        anchor=name,
        **changes,
    )


async def rows(state):
    return {r["content"]: r for r in await state.s.run(candidates, U, A)}


async def setup_people(state):
    thread = await record_pair(state, "小林负责后端。小周负责后端。")
    stats = await process(state, thread, teammate("小林"), teammate("小周"))
    assert stats["added"] == 2 and stats["skipped"] == 0
    people = await rows(state)
    assert len(people) == 2
    assert (await state.s.dashboard(U, A))["index_sync"]["pending"] == 2
    return people


@pytest.mark.parametrize("action", ["update", "retract"])
async def test_address_one_version_among_multiple_people(state, action):
    people = await setup_people(state)
    forest = teammate("小林")["text"]
    zhou = teammate("小周")["text"]
    thread = await record_pair(state, "团队成员有调整，小周负责前端。")

    async def model(messages):
        known = json.loads(messages[-1][1])["known"]
        assert {r["content"] for r in known} == {forest, zhou}
        ref = next(r["ref"] for r in known if r["content"] == zhou)
        return response(teammate("小周", "前端", action=action, target_ref=ref))

    state.llm.ainvoke.side_effect = model
    stats = await process(state, thread)
    assert stats["updated" if action == "update" else "retracted"] == 1
    visible = await rows(state)
    assert visible.pop(forest)["id"] == people[forest]["id"]
    assert zhou not in visible
    if action == "update":
        assert visible.pop(teammate("小周", "前端")["text"])["previous"] == people[zhou]["id"]
    assert not visible


@pytest.mark.parametrize("case", ["missing", "unknown", "different", "wrong-topic", "stale"])
async def test_invalid_target_never_becomes_addition(state, case):
    people = await setup_people(state)
    thread = await record_pair(state, "团队成员有调整，小周负责前端。")

    async def model(messages):
        known = json.loads(messages[-1][1])["known"]
        refs = {r["content"]: r["ref"] for r in known}
        zhou = teammate("小周")["text"]
        ref = refs[zhou]
        if case == "different":
            ref = refs[teammate("小林")["text"]]
        elif case == "missing":
            ref = None
        elif case == "unknown":
            ref = "k999"
        elif case == "stale":
            await state.s.review(U, people.pop(zhou)["id"], "delete")
        proposal = teammate("小周", "前端", action="update", target_ref=ref)
        if case == "wrong-topic":
            proposal["topic"] = "另一个主题"
        return response(proposal)

    state.llm.ainvoke.side_effect = model
    stats = await process(state, thread)
    assert stats["skipped"] == 1
    assert await rows(state) == people


@pytest.mark.parametrize("action", ["delete", "invalidate", "edit"])
async def test_one_manual_change_keeps_other_people_and_allows_new_ones(state, action):
    from mercury_agent.application.memory_store import put

    people = await setup_people(state)
    zhou = teammate("小周")["text"]
    forest = teammate("小林")["text"]
    if action == "edit":
        # 模型不再拥有修改工具：手动编辑改由引擎层完成（先撤旧值，再写新值）。
        await state.s.review(U, people[zhou]["id"], "delete")
        await state.s.run(
            put,
            U,
            scope="user",
            target="",
            kind="fact",
            topic="团队成员",
            agent=A,
            content="小周转前端了",
            write=True,
        )
        assert "小周转前端了" in await rows(state)
    else:
        await state.s.review(U, people[zhou]["id"], action)
    thread = await record_pair(state, "团队成员还有小王负责后端。小周负责后端。")
    stats = await process(state, thread, teammate("小王"), teammate("小周"))
    assert stats["added"] == stats["skipped"] == 1
    visible = await rows(state)
    assert zhou not in visible
    assert visible[forest]["id"] == people[forest]["id"]
    assert teammate("小王")["text"] in visible


async def test_no_topic_overwrite_when_older_batch_finishes_last(state):
    first = await record_pair(state, "小林负责后端")
    second = await record_pair(state, "小周负责后端")
    for thread, name in [(second, "小周"), (first, "小林")]:
        stats = await process(state, thread, teammate(name))
        assert stats["added"] == 1
    assert set(await rows(state)) == {teammate(name)["text"] for name in ("小林", "小周")}


async def test_shared_quote_can_be_withdrawn_without_hiding_remaining_card(state):
    quote = "小林和小周都是后端"
    thread = await record_pair(state, quote)
    facts = [teammate(name) | {"evidence": quote} for name in ("小林", "小周")]
    await process(state, thread, *facts)
    people = await rows(state)
    await state.s.review(U, people[facts[0]["text"]]["id"], "delete")
    [remaining] = (await rows(state)).values()
    assert not remaining["evidence"] and remaining["content"] == facts[1]["text"]
    await record_pair(state, "小周负责前端", thread)
    stats = await process(state, thread, teammate("小周", "前端", action="update", target_ref="k1"))
    assert "小林" not in state.llm.ainvoke.await_args.args[0][1][1]
    assert stats["updated"] == 1
    assert list(await rows(state)) == [teammate("小周", "前端")["text"]]
