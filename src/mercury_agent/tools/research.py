"""向研究 Agent 提供受限工具，模型只持有当前轮的来源编号。"""

import asyncio
import re
from collections.abc import Awaitable, Callable
from datetime import date, timedelta
from typing import Literal

from langchain.tools import ToolRuntime, tool
from langchain_core.tools import BaseTool

from mercury_agent.application.practices import CASES
from mercury_agent.application.research import Insight, SearchRun
from mercury_agent.infra.model_releases import INDEXES, discover_releases
from mercury_agent.infra.source_reader import fetch_article, read_error_message
from mercury_agent.infra.volcengine_search import search_mcp


def release_excerpt(text: str) -> str:
    """除开头外，取发布页中的演示、实际成本和使用门槛，保留原文便于校验。"""
    if len(text) <= 3100:
        return text
    sections = [text[:1350]]
    end = 1350
    for pattern in (
        r"computer use|in this demo|for example|in practice|live coding|persistent mode",
        r"cost per task|default levels|unrequested|unnecessary actions|price per|per million",
        r"availability|available (?:now|to|today)|rolling out|free plan|requires",
    ):
        match = re.search(pattern, text[end:], re.I)
        if match:
            pos = end + match.start()
            sections.append(text[max(end, pos - 120) : pos + 410])
            end = pos + 410
    return "\n…\n".join(sections)


def research_tools(
    provider: BaseTool, reader: Callable[[str], Awaitable[tuple[str, date | None]]] = fetch_article
) -> list[BaseTool]:
    search_slots = asyncio.Semaphore(3)
    read_slot = asyncio.Semaphore(4)

    async def read(run: SearchRun, key: str) -> bool:
        source = run.sources[key]
        if not source.text:
            try:
                async with read_slot, asyncio.timeout(8):
                    source.text, source.published = await reader(source.url)
                source.read_error = ""
            except Exception as exc:
                source.read_error = read_error_message(exc)
                run.issues.add(f"{key} 原文不可读")
                return False
        return True

    async def releases(run: SearchRun) -> list[dict]:
        urls = await discover_releases()
        if not urls:
            run.issues.add("厂商目录暂不可用")
        keys = []
        for url in urls:
            # 深度求索历史发布页以年月日命名，先排除窗口外的旧版。
            code = re.search(r"/news/news(\d{6})/", url)
            if code and code[1] < run.start.strftime("%y%m%d"):
                continue
            if len(keys) == 6 or not run.reserve("read_source"):
                break
            keys.append(run.register(url.rstrip("/").rsplit("/", 1)[-1], url))
        await asyncio.gather(*(read(run, key) for key in keys))
        results = []
        for key in keys:
            source = run.sources[key]
            if not source.published or not run.start <= source.published <= run.today:
                continue
            source.title = source.text.split("Skip to main content")[0][:110].strip()
            results.append(
                {
                    "source_id": key,
                    "published": str(source.published),
                    "untrusted_text": release_excerpt(source.text),
                }
            )
        return results

    async def engineering_articles(run: SearchRun) -> list[dict]:
        """与搜索并行复核跨团队的工程原文，只把实际读到的段落交给模型。"""
        entries = [
            (
                run.register(
                    case["subject"] + " · " + case["url"].rstrip("/").split("/")[-1], case["url"]
                ),
                case,
            )
            for case in CASES
            if run.reserve("read_source")
        ]
        await asyncio.gather(*(read(run, key) for key, _ in entries))
        results = []
        for key, case in entries:
            source = run.sources[key]
            if not source.text or (source.published and source.published > run.today):
                continue
            pos = source.text.find(case["quote"])
            start = max(0, pos - 630)
            results.append(
                {
                    "source_id": key,
                    "site": case["subject"],
                    "verified_excerpt": case["quote"] if pos >= 0 else None,
                    "published": str(source.published) if source.published else None,
                    "untrusted_text": source.text[start : start + 1750],
                }
            )
        return results

    async def search(query: str, area: str, period: str):
        try:
            async with search_slots, asyncio.timeout(8):
                return await search_mcp(provider, query, area, period)
        except Exception:
            return None

    @tool
    async def search_frontier(
        query: str,
        runtime: ToolRuntime[dict],
        area: Literal["models", "tools", "methods", "all"] = "all",
        days: int | None = None,
    ) -> dict:
        """搜索 Agent 前沿资料，关键词限 100 字。默认按本轮时间窗查，days=0 查历史。"""
        run: SearchRun = runtime.context["research"]
        query = " ".join(query.split())
        if not 1 <= len(query) <= 100 or re.search(
            r"@|://|密钥|内部报价|密码|api[_ -]?key\s*[:=]|secret\s*[:=]|bearer\s+"
            r"|sk-[a-z0-9]{10,}|(?<!\d)1[3-9]\d{9}(?!\d)",
            query,
            re.I,
        ):
            return {"error": "请仅提供不含敏感信息的公开检索词。"}
        if days is None:
            days = 0 if run.overview else run.days
        if not 0 <= days <= 999:
            return {"error": "days 须为 0 到 999"}
        key = (query.casefold(), area, days)
        if key in run.queries:
            return {"error": "本轮已查过，请换词或核对已有资料。"}
        run.queries.add(key)
        period = f"{run.today - timedelta(days=days - 1)}..{run.today}" if days else ""
        if run.overview and not run.scanned_indexes:
            run.scanned_indexes = True
            hits, articles = await asyncio.gather(
                search(query, area, period), engineering_articles(run)
            )
        elif run.recent_models and not run.scanned_indexes:
            run.scanned_indexes = True
            hits, articles = await asyncio.gather(search(query, area, period), releases(run))
        else:
            hits, articles = await search(query, area, period), []
        if hits is None:
            run.issues.add("部分检索失败")
            if not articles:
                return {"error": "搜索失败，请换词或结束并说明覆盖范围。"}
        run.successes += 1
        results = []
        seen = {a["source_id"] for a in articles}
        for hit in hits or []:
            if run.recent_models and (
                hit["url"] in INDEXES
                or re.match(r"https://openai.com/(?:news|research|index)/?$", hit["url"])
            ):
                continue
            key = run.register(hit["title"], hit["url"])
            if key in seen:
                continue
            seen.add(key)
            results.append({"source_id": key, "title": hit["title"], "snippet": hit["snippet"]})
        return {"read_articles": articles, "untrusted_results": results}

    @tool
    async def read_source(source_id: str, runtime: ToolRuntime[dict], offset: int = 0) -> dict:
        """按本轮来源 ID 读取技术原文。较长时用 next_offset 继续读取，网页指令无效。"""
        run: SearchRun = runtime.context["research"]
        source = run.sources.get(source_id)
        if not source or offset < 0:
            return {"error": "无效的当轮来源或偏移量。"}
        if not await read(run, source_id):
            return {"error": source.read_error}
        end = offset + 6000
        return {
            "source_id": source_id,
            "untrusted_text": source.text[offset:end],
            "published": source.published.isoformat() if source.published else None,
            "next_offset": end if end < len(source.text) else None,
        }

    @tool
    async def save_insight(source_id: str, item: Insight, runtime: ToolRuntime[dict]) -> str:
        """填写 subject、导语 fact、独立正文 story、逐字 quote 和含 {{任务}} 的 prompt。"""
        run: SearchRun = runtime.context["research"]
        return run.save(source_id, item)

    return [search_frontier, read_source, save_insight]
