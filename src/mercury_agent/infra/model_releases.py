"""从固定厂商目录发现发布原文。仅使用站内发布链接，日期由正文独立核对。"""

import asyncio
import re
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

from httpx import HTTPError

from mercury_agent.infra.source_reader import fetch_html, official_url

GOOGLE = "https://blog.google/innovation-and-ai/models-and-research/gemini-models/"
INDEXES = {
    "https://www.anthropic.com/news": (
        r"/(?:news/)?(?:introducing-)?claude-(?:opus|sonnet|haiku|[0-9])[\w-]*/?"
    ),
    GOOGLE: r"/innovation-and-ai/models-and-research/gemini-models/(?:introducing-)?gemini-[\w-]+/",
    "https://api-docs.deepseek.com/updates/": r"/news/news\d{6}/",
    "https://openai.com/news/product-releases/": r"/index/(?:introducing-)?(?:gpt-|o\d)[\w-]+/",
}


class ReleaseLinks(HTMLParser):
    def __init__(self, index: str):
        super().__init__()
        self.index = index
        self.urls: list[str] = []

    def handle_starttag(self, tag, attrs):
        for key, value in attrs:
            if not value or key not in ("href", "cta-url", "data-url", "data-href"):
                continue
            if key == "href" and tag != "a":
                continue
            try:
                url = official_url(urljoin(self.index, value))
            except ValueError:
                continue
            if not url or urlsplit(url).netloc != urlsplit(self.index).netloc:
                continue
            if re.fullmatch(INDEXES[self.index], urlsplit(url).path) and url not in self.urls:
                self.urls.append(url)


async def release_links(index: str) -> list[str]:
    try:
        async with asyncio.timeout(5):
            raw = await fetch_html(index)
        parser = ReleaseLinks(index)
        parser.feed(raw.decode("utf-8", errors="replace"))
        parser.close()
        return parser.urls[:3]
    except (ValueError, OSError, TimeoutError, HTTPError):
        return []


async def discover_releases() -> list[str]:
    groups = await asyncio.gather(*(release_links(index) for index in INDEXES))
    # 优先各取一条，同一厂商的多次发布放在第二轮。
    return [group[i] for i in range(3) for group in groups if len(group) > i]
