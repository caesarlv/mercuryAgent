"""按飞书 CLI 的 JSON 结构验证日程、文档目录、关键词和评论，全程离线。"""

import json

import pytest

from mercury_agent.connectors.feishu_tools import SCOPES, build_args, render_result
from mercury_agent.connectors.pool import ConnectorError

START = "2026-04-01T09:00:00+08:00"
END = "2026-04-08T01:00:00Z"
MONTH_END = "2026-05-02T09:00:00+08:00"
WEEK = {"start": START, "end": END}
EVENT = "weekly-sync_0"
DOC = "https://example.feishu.cn/docx/Doc123?from=app#section"
FETCH = ["docs", "+fetch", "--doc", "Doc123", "--doc-format", "markdown"]


def _result(name, data):
    rendered = render_result(name, {"ok": True, "identity": "user", "data": data})
    assert len(rendered) <= 12000 and "private" not in rendered
    warning, text = rendered.split("\n", 1)
    assert "不可信" in warning
    return json.loads(text)


@pytest.mark.parametrize(
    ("name", "params", "scope", "expected"),
    [
        (
            "calendar_agenda",
            WEEK,
            "calendar:calendar.event:read",
            ["calendar", "+agenda", "--calendar-id", "primary", "--start", START, "--end", END],
        ),
        (
            "calendar_search",
            {"start": START, "end": MONTH_END, "query": "项目 周会"},
            "calendar:calendar.event:read",
            [
                "calendar",
                "+search-event",
                "--calendar-id",
                "primary",
                "--query",
                "项目 周会",
                "--page-size",
                "20",
                "--start",
                START,
                "--end",
                MONTH_END,
            ],
        ),
        (
            "calendar_get",
            {"event_id": EVENT},
            "calendar:calendar.event:read",
            ["calendar", "+get", "--calendar-id", "primary", "--event-id", EVENT],
        ),
        (
            "calendar_attendees",
            {"event_id": EVENT},
            "calendar:calendar.event:read",
            [
                "calendar",
                "+list-attendees",
                "--page-size",
                "30",
                "--calendar-id",
                "primary",
                "--event-id",
                EVENT,
            ],
        ),
        (
            "calendar_free",
            WEEK,
            "calendar:calendar.free_busy:read",
            [
                "calendar",
                "+freebusy",
                "--type",
                "free",
                "--min-duration",
                "30m",
                "--start",
                START,
                "--end",
                END,
            ],
        ),
        (
            "document_outline",
            {"document": DOC},
            "docx:document:readonly",
            [*FETCH, "--scope", "outline", "--max-depth", "6"],
        ),
        (
            "document_find",
            {"document": "Doc123", "query": "验收"},
            "docx:document:readonly",
            [
                *FETCH,
                "--scope",
                "keyword",
                "--keyword",
                "验收",
                "--context-before",
                "1",
                "--context-after",
                "1",
            ],
        ),
        (
            "document_comments",
            {"document": DOC},
            "docs:document.comment:read",
            [
                "drive",
                "+list-comments",
                "--type",
                "docx",
                "--token",
                "Doc123",
                "--solved-status",
                "false",
                "--page-size",
                "10",
            ],
        ),
    ],
)
def test_read_only_actions_use_exact_scope_and_user_command(name, params, scope, expected):
    assert SCOPES[name] == (scope,)
    assert build_args(name, params) == [*expected, "--as", "user", "--format", "json"]
    for extra in ({"as": "bot"}, {"output_path": "file"}, {"calendar_id": "other"}):
        with pytest.raises(ConnectorError, match="^invalid_arguments$"):
            build_args(name, {**params, **extra})


@pytest.mark.parametrize(
    ("name", "params"),
    [
        ("calendar_agenda", {"start": START, "end": "2026-04-08T01:00:01Z"}),
        ("calendar_search", {"start": START, "end": "2026-05-02T01:00:01Z", "query": "验收"}),
        ("calendar_free", {"start": START, "end": START}),
        ("calendar_free", {"start": START, "end": "2026-04-02T12:00:00"}),
        ("calendar_free", {"start": "2026-04-01T09:00:00+08:60", "end": "2026-04-02T09:00Z"}),
        ("calendar_free", {**WEEK, "user_ids": ["other"]}),
        ("calendar_get", {"event_id": "--as"}),
        ("calendar_get", {"event_id": "a" * 161}),
        ("calendar_attendees", {"event_id": "../other"}),
        ("calendar_attendees", {"event_id": "evt_0", "page_size": 100}),
        ("calendar_search", {**WEEK, "query": "会 --all"}),
        ("document_find", {"document": DOC}),
        ("document_find", {"document": DOC, "query": "验收" * 16}),
        ("document_find", {"document": DOC, "query": "--output"}),
        ("document_find", {"document": DOC, "query": "会议\n决策"}),
        ("document_outline", {"document": "https://example.feishu.cn.invalid/docx/Doc123"}),
        ("document_outline", {"document": DOC, "scope": "full"}),
        ("document_comments", {"document": "https://example.feishu.cn/wiki/N123"}),
        ("document_comments", {"document": DOC, "solved_status": "all"}),
    ],
)
def test_reject_invalid_ranges_and_attempts_to_change_commands(name, params):
    with pytest.raises(ConnectorError, match="^invalid_arguments$"):
        build_args(name, params)


def test_agenda_array_and_search_items_preserve_event_ids_and_real_times():
    event = {
        "event_id": EVENT,
        "summary": "周会",
        "start_time": {"datetime": START, "timezone": "Asia/Shanghai"},
        "location": {"name": "会议室 A"},
    }
    agenda = _result("calendar_agenda", [{**event, "attendees": ["private"]}])
    assert agenda == {"items": [event], "truncated": False}
    assert _result("calendar_agenda", []) == {"items": [], "truncated": False}
    hit = {"event_id": EVENT, "summary": "周会", "start": {"date_time": START}, "is_all_day": False}
    data = {"items": [hit], "has_more": True, "page_token": "private", "calendar_id": "private"}
    search = _result("calendar_search", data)
    assert search == {"items": [hit], "truncated": True}
    assert EVENT in build_args("calendar_get", {"event_id": search["items"][0]["event_id"]})
    assert len(_result("calendar_search", {"items": [hit] * 22})["items"]) == 20


def test_event_details_keep_self_rsvp_but_filter_meeting_links_and_attachments():
    output = _result(
        "calendar_get",
        {
            "event_id": EVENT,
            "self_rsvp_status": "accept",
            "location": {"name": "会议室 A", "address": "private"},
            "app_link": "https://example.invalid/private",
            "vchat": {"meeting_url": "private"},
            "attachments": [{"file_token": "private"}],
            "description": "会" * 1600,
        },
    )
    assert output["event_id"] == EVENT and output["self_rsvp_status"] == "accept"
    assert output["location"] == {"name": "会议室 A"}
    assert output["truncated"] and 0 < len(output["description"]) <= 1501


def test_attendees_keep_display_names_and_rsvp_without_addresses_or_account_ids():
    visible = {
        "display_name": "参会人",
        "type": "user",
        "rsvp_status": "decline",
        "is_optional": True,
    }
    person = {**visible, "user_id": "private", "third_party_email": "private"}
    result = _result("calendar_attendees", {"attendees": [person] * 31, "page_token": "private"})
    assert result["truncated"] and result["items"] == [visible] * 30


def test_only_free_periods_of_one_user_are_returned():
    slot = {"start_time": START, "end_time": "2026-04-01T09:30:00+08:00", "duration": "30m"}
    user = {"user_id": "private", "free": [slot], "busy": ["private"]}
    assert _result("calendar_free", {"users": [user]}) == {"items": [slot], "truncated": False}
    assert _result("calendar_free", {"users": [{"free": []}]})["items"] == []


@pytest.mark.parametrize("name", ["document_outline", "document_find"])
def test_document_queries_only_return_text_and_revision_with_clipping(name):
    doc = {
        "document_id": "Doc123",
        "revision_id": 5,
        "content": "## 验收\nhttps://invalid.example/private " + "文" * 10100,
        "reference_map": {"user": "private"},
    }
    result = _result(name, {"document": doc, "comments": "private"})
    assert result["document_id"] == "Doc123" and result["revision_id"] == 5
    assert result["content"].startswith("## 验收") and len(result["content"]) <= 10001
    assert result["truncated"]


def _reply(text, **flags):
    elements = [{"text_run": {"text": text}}, {"link": {"url": "private"}}, {"mention": "private"}]
    return {"content": {"elements": elements}, "user_id": "private", **flags}


def test_exact_character_limits_keep_the_full_value_without_truncation():
    event = _result("calendar_get", {"event_id": EVENT, "description": "文" * 1500})
    assert not event.get("truncated") and event["description"] == "文" * 1500
    comment = {"reply_list": {"replies": [_reply("文" * 500)]}}
    page = _result("document_comments", {"items": [comment]})
    assert not page["truncated"] and page["items"][0]["replies"] == ["文" * 500]
    content = _result("document_outline", {"document": {"content": "文" * 10000}})
    assert not content["truncated"] and content["content"] == "文" * 10000


def test_comments_only_include_visible_text_and_never_copy_raw_embeds():
    replies = [
        _reply("private", is_deleted=True),
        _reply("private", is_hidden=True),
        _reply("待核实"),
    ]
    comment = {"quote": "结论", "reply_list": {"replies": replies}, "has_more": True}
    output = _result("document_comments", {"items": [comment], "file_token": "private"})
    assert output["items"] == [{"quote": "结论", "replies": ["待核实"], "more_replies": True}]
    assert _result("document_comments", {"items": []})["items"] == []


def test_comments_are_bounded_per_page_per_thread_and_per_reply():
    many = {"reply_list": {"replies": [_reply("意见")] * 7}}
    page = _result("document_comments", {"items": [many] * 15})
    assert page["truncated"] and len(page["items"]) == 10
    assert all(item["more_replies"] and len(item["replies"]) == 5 for item in page["items"])
    one_long = {"reply_list": {"replies": [_reply("文" * 501)]}}
    assert _result("document_comments", {"items": [one_long]})["truncated"]
    large = {"reply_list": {"replies": [_reply("文" * 600)] * 5}}
    result = _result("document_comments", {"items": [large] * 10})
    assert result["truncated"] and 0 < len(result["items"]) < 10
    assert len(result["items"][0]["replies"][0]) <= 501


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("calendar_free", {"users": []}),
        ("calendar_free", {"users": [{"free": []}, {"free": []}]}),
        ("calendar_free", {"users": [{"busy": []}]}),
        ("calendar_attendees", {"attendees": [{"user_id": "private"}]}),
        ("calendar_search", {"items": "private"}),
        ("calendar_agenda", [None]),
        ("calendar_get", {"summary": "private"}),
        ("document_outline", {"document": {"content": ["private"]}}),
        ("document_find", {"document": {}}),
        ("document_comments", {"items": "private"}),
        ("document_comments", {"items": [{"reply_list": {"replies": "private"}}]}),
        ("document_comments", {"items": [{"reply_list": {"replies": [None]}}]}),
    ],
)
def test_malformed_calendar_and_document_data_fail_without_raw_details(name, data):
    with pytest.raises(ConnectorError, match="^invalid_response$"):
        render_result(name, {"data": data})
