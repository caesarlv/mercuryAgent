"""原文抓取回归测试，使用与发布站点相同的页面结构，无需联网。"""

import json
from datetime import date

import httpx
import pytest

from mercury_agent.infra.source_reader import official_url, parse_article, read_error_message

BODY = "This is a test article describing a coding agent and the evidence for its release date."
IFOOD = "https://openai.com/business/customer-stories/ifood/"
LANGCHAIN = "https://www.langchain.com/blog/december-2026-langchain-newsletter"


@pytest.mark.parametrize(
    ("url", "metadata", "expected"),
    [
        (IFOOD, "<p>November 24, 2026</p>", date(2026, 11, 24)),
        (
            "https://openai.com/index/unrolling-the-codex-agent-loop/",
            "<p>January 23, 2026</p><a>Engineering</a>",
            date(2026, 1, 23),
        ),
        (IFOOD, "<p>Previous release November 24, 2026</p>", None),
        (IFOOD, "", None),
    ],
)
def test_publication_date_near_title_not_recommended_articles(url, metadata, expected):
    content = (
        "<header>Skip to main content</header><main><article>"
        f"<div>{metadata}</div><h1>Case study</h1><p>{BODY}</p></article>"
        '<time datetime="2026-05-27T11:00">Other stories</time></main>'
    )
    text, published = parse_article(content.encode(), url)
    assert published == expected
    assert "Skip to main content" not in text


def test_schema_publication_must_match_the_current_article():
    schema = {
        "@type": "Article",
        "url": LANGCHAIN,
        "datePublished": "2026-12-10T16:00:00.000Z",
        "dateModified": "2026-12-12T00:51:46.000Z",
    }
    content = (
        '<script type="application/ld+json">invalid</script>'
        f'<script type="application/ld+json">{json.dumps(schema)}</script>'
        f"<main>{BODY}</main>"
    )
    text, published = parse_article(content.encode(), LANGCHAIN)
    assert text == BODY
    assert published == date(2026, 12, 10)
    assert parse_article(content.encode(), LANGCHAIN + "-other")[1] is None


def test_arxiv_uses_only_abstract_text_and_citation_date():
    content = (
        '<meta name="citation_date" content="2026/12/03"><h1>Menu</h1>'
        f'<blockquote class="abstract mathjax"><span>Abstract:</span>{BODY}</blockquote>'
        "<p>References to other papers</p>"
    )
    text, published = parse_article(content.encode(), "https://arxiv.org/abs/2612.05657v1")
    assert published == date(2026, 12, 3)
    assert text == f"Abstract: {BODY}"


def test_only_known_https_paths_are_normalized():
    old = "https://code.claude.com/docs/en/plugins"
    assert official_url(old) == old + "/overview"
    assert official_url(old.replace("https:", "http:")) is None
    assert official_url(old.replace("claude.com", "claude.com.invalid")) is None
    assert official_url("https://openai.com/zh-Hans/business/customer-stories/ifood") == IFOOD


@pytest.mark.parametrize(("status", "message"), [(403, "限制访问"), (308, "跳转"), (429, "限流")])
def test_http_errors_are_actionable_and_sanitized(status, message):
    request = httpx.Request("GET", "https://example.com/?secret=value")
    response = httpx.Response(status, request=request, headers={"Location": "https://example.org/"})
    with pytest.raises(httpx.HTTPStatusError) as exc:
        response.raise_for_status()
    reason = read_error_message(exc.value)
    assert message in reason and "secret" not in reason and "example" not in reason


def test_distinguish_empty_pages_timeouts_and_unexpected_exceptions():
    assert "超时" in read_error_message(TimeoutError())
    assert "正文" in read_error_message(ValueError("missing_article"))
    assert "internal" not in read_error_message(RuntimeError("internal"))
