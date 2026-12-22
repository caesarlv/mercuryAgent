"""只读取已允许的技术发布页、版本说明与论文摘要。"""

import asyncio
import ipaddress
import json
import re
import socket
from datetime import date, datetime
from html.parser import HTMLParser
from urllib.parse import urlsplit

import httpx

SITES = {
    "models": (
        "openai.com",
        "www.anthropic.com",
        "blog.google",
        "deepmind.google",
        "huggingface.co",
        "qwenlm.github.io",
        "api-docs.deepseek.com",
        "mistral.ai",
    ),
    "tools": (
        "github.com",
        "docs.langchain.com",
        "www.langchain.com",
        "blog.langchain.com",
        "modelcontextprotocol.io",
        "developers.openai.com",
        "code.claude.com",
    ),
    "methods": (
        "arxiv.org",
        "www.anthropic.com",
        "openai.com",
        "research.google",
        "huggingface.co",
        "www.langchain.com",
        "blog.langchain.com",
    ),
}
HOSTS = tuple(dict.fromkeys(host for group in SITES.values() for host in group))
MAX_BYTES = 2 * 1024 * 1024


def read_error_message(exc: Exception) -> str:
    """只返回可展示的原因，不透传异常中的 IP、凭证、重定向地址或响应正文。"""
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return "网页响应超时"
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        if 300 <= status < 400:
            return "原文地址已跳转，未自动跟随"
        if status in (401, 403):
            return "网站限制访问"
        if status in (404, 410):
            return "页面已移除或地址失效"
        if status == 429:
            return "网站暂时限流"
        return f"网站未能返回正文（HTTP {status}）"
    if isinstance(exc, (OSError, httpx.RequestError)):
        return "暂时无法连接原文网站"
    reasons = {
        "invalid_url": "链接不在允许的阅读范围内",
        "invalid_destination": "未通过访问地址检查",
        "not_html": "该链接没有返回网页正文",
        "unsupported_encoding": "暂不支持该网页的压缩格式",
        "too_large": "页面超过读取大小上限",
        "access_challenge": "网站要求额外验证",
        "missing_article": "页面未提供足够的正文",
    }
    return reasons.get(str(exc), "未能提取网页正文")


def official_url(value: str) -> str | None:
    """只保留 HTTPS 文章地址，移除跟踪参数和锚点。"""
    if (
        not isinstance(value, str)
        or len(value) > 1500
        or re.search(r"[\s\\\x00-\x1f<>()\[\]]", value)
    ):
        return None
    try:
        url = urlsplit(value)
    except ValueError:
        return None
    if url.scheme != "https" or url.netloc not in HOSTS or url.path in ("", "/"):
        return None
    if ".." in url.path or re.search(r"%(?:25|2e|2f|5c)", url.path, re.I):
        return None
    if url.netloc == "github.com" and not re.fullmatch(
        r"/[\w.-]+/[\w.-]+(?:/releases(?:/tag/[^?#]+)?)?/?", url.path
    ):
        return None
    if url.netloc == "arxiv.org" and not re.fullmatch(r"/abs/\d{4}\.\d{4,5}(?:v\d+)?", url.path):
        return None
    path = url.path
    if url.netloc == "openai.com":
        path = re.sub(
            r"^/[a-z]{2,3}(?:-[A-Za-z]{2,4})?/(?=index/|news/|business/customer-stories/)",
            "/",
            path,
        )
        if path.startswith(("/index/", "/business/customer-stories/")):
            path = path.rstrip("/") + "/"
    if url.netloc == "api-docs.deepseek.com":
        path = re.sub(r"^/zh-cn/news/", "/news/", path)
    # 旧文档入口现已永久迁移。仅规范化已核实的站内路径，不信任动态跳转。
    if url.netloc == "code.claude.com" and path.rstrip("/") == "/docs/en/plugins":
        path = "/docs/en/plugins/overview"
    return url._replace(path=path, query="", fragment="").geturl()


class ArticleHTML(HTMLParser):
    def __init__(self, url: str) -> None:
        super().__init__()
        self.url = url
        self.skip = 0
        self.parts: list[str] = []
        self.published = ""
        self.time_hint = ""
        self.before_heading: str | None = None
        self.main_start: int | None = None
        self.main_end: int | None = None
        self.abstract_start: int | None = None
        self.abstract_end: int | None = None
        self.in_schema = False
        self.schema_date = ""

    def handle_starttag(self, tag, attrs):
        props = dict(attrs)
        if tag == "script" and not self.skip:
            self.in_schema = (props.get("type") or "").lower() == "application/ld+json"
        if tag in {"script", "style", "noscript", "svg", "footer", "nav", "form"}:
            self.skip += 1
        if self.skip:
            return
        if tag == "main" and self.main_start is None:
            self.main_start = len(self.parts)
        if tag == "h1" and self.before_heading is None:
            self.before_heading = "\n".join(
                " ".join(p.split()) for p in self.parts[-8:] if p.strip()
            )
        if (
            tag == "blockquote"
            and "abstract" in (props.get("class") or "").split()
            and self.url.startswith("https://arxiv.org/abs/")
            and self.abstract_start is None
        ):
            self.abstract_start = len(self.parts)
        label = (props.get("property") or props.get("name") or props.get("itemprop") or "").lower()
        if tag == "meta" and label in {
            "article:published_time",
            "datepublished",
            "citation_date",
            "citation_publication_date",
            "publication_date",
            "publishdate",
        }:
            self.published = props.get("content") or ""
        if tag in {"time", "relative-time"} and not self.time_hint:
            self.time_hint = props.get("datetime") or ""

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_schema = False
        if not self.skip:
            if tag == "main" and self.main_start is not None and self.main_end is None:
                self.main_end = len(self.parts)
            if (
                tag == "blockquote"
                and self.abstract_start is not None
                and self.abstract_end is None
            ):
                self.abstract_end = len(self.parts)
        if tag in {"script", "style", "noscript", "svg", "footer", "nav", "form"}:
            self.skip = max(0, self.skip - 1)

    def handle_data(self, data):
        # 仅采用自指文章的首次发布日期。脚本、推荐链接和更新日期不作原文证据。
        if self.in_schema and not self.schema_date and len(data) < 100_000:
            try:
                schema = json.loads(data)
            except (ValueError, RecursionError):
                return
            if (
                isinstance(schema, dict)
                and schema.get("@type") in ("Article", "NewsArticle", "BlogPosting", "TechArticle")
                and official_url(schema.get("url")) == self.url
                and isinstance(schema.get("datePublished"), str)
            ):
                self.schema_date = schema["datePublished"]
        if not self.skip:
            self.parts.append(data)

    def content(self) -> str:
        parts = self.parts
        if self.abstract_start is not None and self.abstract_end is not None:
            parts = parts[self.abstract_start : self.abstract_end]
        elif self.main_start is not None and self.main_end is not None:
            parts = parts[self.main_start : self.main_end]
        return " ".join(" ".join(parts).split())


def parse_article(raw: bytes, url: str) -> tuple[str, date | None]:
    parser = ArticleHTML(url)
    parser.feed(raw.decode("utf-8", errors="replace"))
    parser.close()
    body = parser.content()
    if re.search(
        "just a moment|captcha|access denied|enable javascript to continue", body[:240], re.I
    ):
        raise ValueError("access_challenge")
    if len(body) < 80:
        raise ValueError("missing_article")
    body = re.sub(r"[\w.+-]{1,80}@[\w.-]{1,255}|(?<!\d)1[3-9]\d{9}(?!\d)", "（已隐藏）", body)
    published = parser.published or parser.schema_date
    if not published and url.startswith("https://github.com/") and "/releases/tag/" in url:
        published = parser.time_hint
    try:
        stamp = date.fromisoformat(published[:10].replace("/", "-"))
    except ValueError:
        stamp = None
    if not stamp:
        stamp = release_date(body, url, raw, parser.before_heading)
    return body, stamp


def release_date(body: str, url: str, raw: bytes, before_heading: str | None = None) -> date | None:
    """只在明确的发布位置提取日期，跳过目录和文中提到的历史日期。"""
    if match := re.fullmatch(r"https://api-docs.deepseek.com/news/news(\d{6})/", url):
        code = match[1]
        expected = f"20{code[:2]}/{code[2:4]}/{code[4:]}"
        if expected.encode() in raw:
            try:
                return date.fromisoformat(expected.replace("/", "-"))
            except ValueError:
                return None
    pattern = r"([A-Z][a-z]{2,8} \d{1,2}, \d{4})"
    if url.startswith(
        ("https://openai.com/index/", "https://openai.com/business/customer-stories/")
    ):
        # OpenAI 案例常在标题前只有日期。正文末的 time 标签属于相关阅读。
        categories = r"(?:Release|Product|Research|Company|Safety|Introducing|Engineering)"
        match = (
            re.search(r"(?:^|\n)" + pattern + rf"(?:\s+{categories})*$", before_heading)
            if before_heading is not None
            else re.search(pattern + rf" (?={categories})", body[:550])
        )
    elif (
        url.startswith("https://www.anthropic.com/")
        and url.rstrip("/") != "https://www.anthropic.com/news"
    ):
        match = re.search(r"Published " + pattern, body[:600])
    else:
        return None
    if match:
        for fmt in ("%b %d, %Y", "%B %d, %Y"):
            try:
                return datetime.strptime(match[1], fmt).date()
            except ValueError:
                continue
    return None


async def fetch_html(url: str) -> bytes:
    """连接已检查的公网 IP，TLS 证书和 Host 仍使用原域名。"""
    if official_url(url) != url:
        raise ValueError("invalid_url")
    host = urlsplit(url).netloc
    records = await asyncio.get_running_loop().getaddrinfo(host, 443, type=socket.SOCK_STREAM)
    ips = [ipaddress.ip_address(item[4][0]) for item in records]
    if not ips or any(not ip.is_global or ip.is_multicast for ip in ips):
        raise ValueError("invalid_destination")
    target = httpx.URL(url).copy_with(host=str(ips[0]))
    async with httpx.AsyncClient(trust_env=False, follow_redirects=False, timeout=5) as client:
        async with client.stream(
            "GET",
            target,
            headers={"Host": host, "Accept-Encoding": "identity"},
            extensions={"sni_hostname": host},
        ) as response:
            response.raise_for_status()
            if (
                response.headers.get("content-type", "").split(";")[0].strip().lower()
                != "text/html"
            ):
                raise ValueError("not_html")
            if response.headers.get("content-encoding", "identity") != "identity":
                raise ValueError("unsupported_encoding")
            data = bytearray()
            async for chunk in response.aiter_raw():
                if len(data) + len(chunk) > MAX_BYTES:
                    raise ValueError("too_large")
                data.extend(chunk)
    return bytes(data)


async def fetch_article(url: str) -> tuple[str, date | None]:
    return parse_article(await fetch_html(url), url)
