"""离线观测 Mercury 记忆策略。只用合成文本和临时库，输出可对比的 JSON。"""

import asyncio
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

# 与集成测试共用真实 API 和图，固定模型行为，禁止调用线上模型、Mem0 或 Milvus。
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

import test_memory_evolution as fixtures
from test_memory_tools import AIMessage, call, chat, decide, graph

from mercury_agent.application import memory_index

TOPIC = "咖啡口味"
FACT = "用户喝咖啡不加糖"
MESSAGE = "我喝咖啡一律不加糖"


async def setup(path):
    path.mkdir()
    state = await fixtures.make_state(path)
    state.llm.ainvoke.return_value = fixtures.answer(
        topic=TOPIC, text=FACT, evidence="不加糖", anchor="不加糖"
    )
    return state


async def simulate_idle(state):
    # 只调整临时库中的时间，保留轮次顺序，执行真实的空闲调度。
    with state.db._connection() as db:
        db.execute("UPDATE memory_session_turns SET finished_ms=finished_ms-601000")
    return await state.w.schedule_sessions()


async def observe_turn(path, text, *, mode="read_write", stream=False):
    state = await setup(path)
    with graph(state, [AIMessage("收到")], mode=mode) as (client, _):
        chat(client, text, stream=stream)
    data = await state.s.dashboard(fixtures.U, fixtures.A)
    review = await simulate_idle(state)
    return {
        "输入": text,
        "模式": mode,
        "接口": "SSE" if stream else "JSON",
        "向量查询": state.sdk.search.call_count,
        "单轮排队": len(data["jobs"]),
        "空闲后复盘排队": len(review),
    }


async def observe_session(path):
    state = await setup(path)
    with graph(state, [AIMessage("好"), AIMessage("收到")]) as (client, _):
        first = chat(client, "我在学法语")
        chat(client, "这门语言每天练半小时", first["thread_id"], stream=True)
    # 单轮抽取有意返回空数组，仅让跨轮复盘提供有两处原文依据的候选。
    state.llm.ainvoke.return_value = SimpleNamespace(content='{"facts":[]}')
    single = (await state.s.dashboard(fixtures.U, fixtures.A))["jobs"]
    for _ in single:
        await state.w.process_one()
    state.llm.ainvoke.return_value = fixtures.review_answer()
    review = await simulate_idle(state)
    for _ in review:
        await state.w.process_one()
    data = await state.s.dashboard(fixtures.U, fixtures.A)
    return {
        "单轮排队": len(single),
        "空闲后复盘排队": len(review),
        "抽取调用": state.llm.ainvoke.await_count,
        "最终事实": [row["content"] for row in data["cards"] if row["state"] == "active"],
    }


async def observe_approval(path, decision, original):
    state = await setup(path)
    steps = [AIMessage("好"), call("memory_add", content=original), AIMessage("收到")]
    with graph(state, steps) as (client, _):
        first = chat(client, original)
        if original == MESSAGE:
            await simulate_idle(state)
        before = await state.s.dashboard(fixtures.U, fixtures.A)
        pending = chat(client, "上面这几条都留着吧", first["thread_id"], stream=True)
        result = decide(client, pending, decision)
    after = await state.s.dashboard(fixtures.U, fixtures.A)
    for job in after["jobs"]:
        if job["status"] == "queued":
            await state.w.process_one()
    final = await state.s.dashboard(fixtures.U, fixtures.A)
    return {
        "前一轮": original,
        "审批": decision,
        "写入回执": result["memory_event"]["data"]["status"],
        "用户主动保存条数": len(await state.db.profile_fields(fixtures.U)),
        "审批前任务数": len(before["jobs"]),
        "审批后任务数": len(after["jobs"]),
        "最终自动事实": [row["content"] for row in final["cards"] if row["state"] == "active"],
        "空闲后复盘排队": len(await simulate_idle(state)),
    }


async def compare_search(path):
    state = await setup(path)
    with graph(state, [AIMessage("收到")]) as (client, _):
        chat(client, MESSAGE)
    await simulate_idle(state)
    await state.w.process_one()
    await memory_index.process_one(state.w)
    if not state.sdk.add.called:
        raise RuntimeError("测试前提未满足，样例没有写入向量索引。")
    # 固定相关度，只比较两条读取路径是否消费相同的候选，不评价嵌入模型的效果。
    metadata = state.sdk.add.call_args.kwargs["metadata"]
    state.sdk.search.return_value = {
        "results": [
            {
                "id": "coffee",
                "user_id": fixtures.U,
                "memory": FACT,
                "score": 0.95,
                "metadata": metadata,
            }
        ]
    }
    rows = []
    for query in (TOPIC, "拿铁甜度"):
        state.sdk.search.reset_mock()
        steps = [call("memory_search", query=query), AIMessage("已查")]
        # 每次构建新的图和空 checkpoint，排除上一轮消息对答案的影响。
        with graph(state, steps) as (client, model):
            chat(client, query, stream=True)
            hits = json.loads(model.seen[-1])["results"]
            rows.append(
                {
                    "查询": query,
                    "工具执行前提示含事实": FACT in model.history[0][0],
                    "工具命中事实": any(FACT in item["content"] for item in hits),
                    "向量查询": state.sdk.search.call_count,
                }
            )
    return rows


def set_profile(client, value):
    response = client.patch(
        fixtures.BASE + "/preferences/profile",
        json={"name": TOPIC, "value": value, "always_on": False},
    )
    response.raise_for_status()


async def pending_extraction(path, action):
    state = await setup(path)
    with graph(state, [AIMessage("收到")]) as (client, _):
        set_profile(client, FACT)
        chat(client, MESSAGE)
        await simulate_idle(state)
        before = await state.s.dashboard(fixtures.U, fixtures.A)
        if action == "删除":
            set_profile(client, "")
        elif action == "更正":
            set_profile(client, "用户喝咖啡加一块糖")
        await state.w.process_one()
        response = client.post(fixtures.BASE + "/personal", json={"agent_name": fixtures.A})
        response.raise_for_status()
        items = response.json()["results"]
        return {
            "排队后操作": action,
            "原任务数": len(before["jobs"]),
            "最终个人记忆": [[row["origin"], row["memory"]] for row in items],
        }


async def report(root):
    samples = [
        ("你好", "read_write", False),
        ("你好", "read_write", True),
        (MESSAGE, "read_write", False),
        ("咖啡一律不加糖", "read_write", False),
        ("我这次喝咖啡不加糖", "read_write", False),
        ("不要记录，我喝咖啡不加糖", "read_write", False),
        ("北京明天下雨吗", "read_write", False),
        (MESSAGE, "read", False),
        (MESSAGE, "write", False),
        (MESSAGE, "off", False),
    ]
    return {
        "单轮": [
            await observe_turn(root / str(i), text, mode=mode, stream=stream)
            for i, (text, mode, stream) in enumerate(samples)
        ],
        "跨轮复盘": await observe_session(root / "review"),
        "显式保存": [
            await observe_approval(root / decision, decision, "出行时选靠窗座位，尽量避开夜航")
            for decision in ("approve", "reject")
        ],
        "上轮已排队再拒绝": await observe_approval(root / "prior", "reject", MESSAGE),
        "跨会话": await compare_search(root / "recall"),
        "排队与手工修改": [
            await pending_extraction(root / action, action) for action in ("保留", "更正", "删除")
        ],
    }


if __name__ == "__main__":
    with TemporaryDirectory() as directory:
        print(json.dumps(asyncio.run(report(Path(directory))), ensure_ascii=False, indent=2))
