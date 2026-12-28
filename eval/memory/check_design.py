"""用虚构数据复现设计评审的五个场景。默认只报告差异，--check 用作改造验收。"""

import argparse
import asyncio
import os
import threading
from pathlib import Path
from tempfile import TemporaryDirectory


async def observe(root: Path):
    # 延迟导入测试夹具，避免第三方库从开发环境加载真实密钥或启用追踪。
    from inspect_policy import compare_search
    from test_memory_batch import COFFEE, fact, process, snapshot
    from test_memory_evolution import A, U, make_state, record_pair

    from mercury_agent.application.memory_worker import record_tools

    async def create(name):
        path = root / name
        path.mkdir()
        state = await make_state(path)
        state.db.track_memory_sessions = True
        return state

    async def cards(state):
        return (await state.s.dashboard(U, A))["cards"]

    people = await create("people")
    thread = await record_pair(people, "我们组有两位后端同事，后端有小林，后端有小周。")
    names = ["小林", "小周"]
    facts = [
        fact("后端同事", "用户所在组的后端同事是" + name, "后端有" + name, anchor=name)
        for name in names
    ]
    await process(people, thread, *facts)
    contents = [row["content"] for row in await cards(people) if row["state"] == "active"]
    yield (
        "同一主题可以保留两位同事",
        names,
        [name for name in names if any(name in content for content in contents)],
    )

    results = await compare_search(root / "search")
    latte = next(record for record in results if record["查询"] == "拿铁甜度")
    yield (
        "固定相关候选后，自动召回和工具都能找到不加糖",
        [True, True],
        [
            latte["工具执行前提示含事实"],
            latte["工具命中事实"],
        ],
    )

    race = await create("deletion")
    thread = await record_pair(race, "我喝咖啡不加糖")
    await process(race, thread, COFFEE)
    [card] = [row for row in await cards(race) if row["state"] == "active"]
    started, release = threading.Event(), threading.Event()

    def delayed_search(*args, **kwargs):
        started.set()
        if not release.wait(5):
            raise TimeoutError
        return {"results": []}

    race.sdk.search.side_effect = delayed_search
    pending = asyncio.create_task(race.m.recall("咖啡偏好", agent_name=A, thread_id=thread))
    try:
        if not await asyncio.to_thread(started.wait, 2):
            raise RuntimeError("未进入模拟向量查询，无法验证删除时序。")
        await race.s.review(U, card["id"], "delete")
        if any(row["state"] == "active" for row in await cards(race)):
            raise RuntimeError("临时库删除没有生效。")
    finally:
        release.set()
        answer = await pending
    if answer.status == "unavailable":
        raise RuntimeError("查询已降级，无法验证延迟返回场景。")
    yield "等待查询时删除，返回内容是否仍含旧事实", False, COFFEE["text"] in answer.context

    context = await create("context")
    first = "我们组的后端有小林。"
    thread = await record_pair(context, first)
    await process(context, thread)
    # 只提前任务日志的时间，保持会话、原消息和本人授权不变。
    with context.db._connection() as db:
        db.execute("UPDATE memory_jobs SET created='2020-01-01T00:00:00+00:00'")
    await context.s.dream(U)
    await record_pair(context, "还有小王。", thread)
    await process(context, thread)
    prior = [t["text"] for t in snapshot(context)["turns"] if t["context_only"]]
    yield "旧任务达到清理期，抽取仍能引用近期上文", [first], prior

    tools = await create("tools")
    thread = await record_pair(tools, "搜索项目周报")
    for _ in range(2):
        await tools.s.run(record_tools, U, A, thread, [("search_docs", True)], write=True)
    await tools.s.dream(U)
    proposals = [
        row
        for row in await cards(tools)
        if row["kind"] == "procedure" and row["state"] == "pending"
    ]
    yield "同会话两次调用成功，缺少业务结果时的建议数", 0, len(proposals)


async def run(root):
    total = mismatches = 0
    async for label, expected, actual in observe(root):
        total += 1
        matches = actual == expected
        mismatches += int(not matches)
        print(f"[{'符合' if matches else '差异'}] {label}　期望 {expected}　实际 {actual}")
    print(f"共 {total} 项，{mismatches} 项与设计目标有差异。")
    return mismatches


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="存在差异时返回非零退出码")
    args = parser.parse_args()
    os.environ.update(
        PYTHON_DOTENV_DISABLED="1",
        LANGCHAIN_TRACING_V2="false",
        LANGSMITH_TRACING="false",
        MEM0_TELEMETRY="false",
    )
    with TemporaryDirectory() as directory:
        differences = asyncio.run(run(Path(directory)))
    raise SystemExit(1 if args.check and differences else 0)
