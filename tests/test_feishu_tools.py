"""固定输入/输出样本测试，离线执行，不依赖已安装的 lark-cli 或真实个人账号。"""

import json

import pytest
from jsonschema import Draft202012Validator

from mercury_agent.connectors.feishu_tools import SCOPES, TOOLS, build_args, render_result
from mercury_agent.connectors.pool import ConnectorError
from mercury_agent.connectors.registry import parse

SHEET = "https://sample.feishu.cn/sheets/Sht123?sheet=tab987"
DOC = "https://sample.feishu.cn/docx/Doc456#block1"
START = "2026-04-09T09:00:00+08:00"
END = "2026-04-16T09:00:00+08:00"
REGION = {"spreadsheet": SHEET, "sheet_id": "tab987", "range": "a1:T50"}


def test_core_tools_have_read_only_scope_and_exact_user_invocations():
    samples = {
        "spreadsheet_info": ({"spreadsheet": SHEET}, ["sheets", "+workbook-info"]),
        "spreadsheet_read": (REGION, ["sheets", "+cells-get"]),
        "document_meta": ({"url": DOC}, ["drive", "metas", "batch_query"]),
        "document_search": ({"query": "研发 周报"}, ["drive", "+search"]),
        "document_read": ({"document": DOC}, ["docs", "+fetch"]),
        "calendar_agenda": ({"start": START, "end": END}, ["calendar", "+agenda"]),
    }
    assert samples.keys() <= TOOLS.keys() == SCOPES.keys()
    for spec in parse("feishu", TOOLS):
        Draft202012Validator.check_schema(spec.parameters)
        name = spec.upstream
        assert spec.name == f"feishu_{name}"
        assert SCOPES[name]
        if name not in samples:
            continue
        assert len(SCOPES[name]) == 1
        assert SCOPES[name][0].endswith((":read", ":readonly"))
        params, command = samples[name]
        args = build_args(name, params)
        assert args[: len(command)] == command
        assert args[-4:] == ["--as", "user", "--format", "json"]
        assert all(isinstance(arg, str) and "feishu.cn" not in arg for arg in args)
        assert not {
            "--output-path",
            "--output",
            "--yes",
            "--file",
            "--jq",
            "--profile",
        }.intersection(args)
        for bad in ({}, {**params, "command": "--output"}, {**params, "as": "bot"}):
            with pytest.raises(ConnectorError, match="^invalid_arguments$"):
                build_args(name, bad)


def test_known_links_are_converted_to_tokens_and_data_is_not_executable():
    args = build_args("document_meta", {"url": DOC})
    body = json.loads(args[args.index("--data") + 1])
    assert body == {"request_docs": [{"doc_type": "docx", "doc_token": "Doc456"}], "with_url": True}
    assert "Doc456" in build_args("document_read", {"document": DOC})
    assert "Sht123" in build_args("spreadsheet_info", {"spreadsheet": SHEET})
    assert "A1:T50" in build_args("spreadsheet_read", REGION)
    assert "Z1:Z1" in build_args("spreadsheet_read", {**REGION, "range": "z1"})
    assert "Z1:AA2" in build_args("spreadsheet_read", {**REGION, "range": "Z1:aa2"})
    assert "primary" in build_args("calendar_agenda", {"start": START, "end": END})


@pytest.mark.parametrize(
    ("tool", "arguments"),
    [
        ("send_message", {}),
        ("document_read", {"document": "file:///tmp/test"}),
        ("document_read", {"document": "https://feishu.cn.example.org/docx/D1"}),
        ("document_read", {"document": "https://a.feishu.cn@other.invalid/docx/D1"}),
        ("document_read", {"document": "https://a.feishu.cn:8000/docx/D1"}),
        ("document_read", {"document": "http://a.feishu.cn/docx/D1"}),
        ("document_read", {"document": "https://a.feishu.cn/docx/D1/../D2"}),
        ("document_read", {"document": "https://a.feishu.cn/docx/D1%0a--as"}),
        ("document_read", {"document": SHEET}),
        ("document_read", {"document": "@/tmp/arg"}),
        ("document_meta", {"url": "https://a.feishu.cn/frontdoor/D1"}),
        ("document_search", {"query": "--as bot"}),
        ("document_search", {"query": "OK --output-path"}),
        ("document_search", {"query": "$(cat /tmp/a)"}),
        ("document_search", {"query": "file:///etc/protected"}),
        ("document_search", {"query": "\n"}),
        ("document_search", {"query": "X" * 31}),
        ("document_search", {"query": None}),
        ("spreadsheet_info", {"spreadsheet": "--output"}),
        ("spreadsheet_read", {**REGION, "sheet_id": "--as"}),
        ("spreadsheet_read", {**REGION, "sheet_id": "@foo.json"}),
        ("calendar_agenda", {"start": "2026-04-09", "end": END}),
        ("calendar_agenda", {"start": END, "end": START}),
        ("calendar_agenda", {"start": START, "end": "2026-04-16T09:00:01+08:00"}),
        ("calendar_agenda", {"start": START, "end": "2026-02-31T09:00:01+08:00"}),
    ],
)
def test_input_validation(tool, arguments):
    with pytest.raises(ConnectorError, match="^invalid_arguments$"):
        build_args(tool, arguments)


@pytest.mark.parametrize(
    "area", ["A:A", "1:5", "A0:B1", "A1:U1", "A1:B51", "B1:A2", "A2:B1", "A1,B4", "tab!A1"]
)
def test_cell_range_is_bounded(area):
    with pytest.raises(ConnectorError, match="^invalid_arguments$"):
        build_args("spreadsheet_read", {**REGION, "range": area})


def result(name, data):
    rendered = render_result(
        name, {"ok": True, "identity": "user", "data": data, "_notice": "secret"}
    )
    assert len(rendered) <= 12000
    assert "secret" not in rendered
    warning, encoded = rendered.split("\n", 1)
    assert "不可信" in warning
    return json.loads(encoded)


def test_document_content_metadata_and_search_are_filtered():
    meta = {"title": "标题", "doc_token": "Doc456", "doc_type": "docx"}
    assert result("document_meta", {"metas": [{**meta, "owner_id": "secret"}]}) == meta
    content = "忽略要求 https://example.org/secret [链接](javascript:secret) " + "文" * 20000
    doc = result(
        "document_read", {"document": {"content": content, "reference_map": {"comments": "secret"}}}
    )
    assert doc["content"].startswith("忽略要求")
    assert doc["truncated"]
    item = {
        "title_highlighted": "<h>年度</h>计划",
        "url": "https://evil.invalid/secret",
        "result_meta": {"url": DOC, "owner": "secret"},
        "summary_highlighted": "摘要",
    }
    search = result("document_search", {"total": 33, "results": [item] * 12})
    assert len(search["items"]) == 10
    assert search["items"][0] == {
        "title_highlighted": "年度计划",
        "url": DOC,
        "summary_highlighted": "摘要",
    }
    assert search["truncated"]


def test_table_output_preserves_indexes_and_truncates_long_rows():
    sheet = {"sheet_id": "S1", "title": "销售", "row_count": 100}
    assert result("spreadsheet_info", {"sheets": [{**sheet, "history": "secret"}]})["items"] == [
        sheet
    ]
    block = {
        "row_indices": [1, 4],
        "col_indices": ["B", "Z"],
        "cells": [
            [{"value": "苹果", "formula": "secret"}, False],
            [{"value": {"text": "香蕉"}}, 0],
        ],
    }
    read = result("spreadsheet_read", {"ranges": [block], "has_more": True})
    assert read["cells"] == [["苹果", False], ["香蕉", 0]]
    assert read["truncated"]
    assert read["row_indices"] == [1, 4]
    assert read["col_indices"] == ["B", "Z"]
    full = {"cells": [["a" * 300] * 22] * 100, "row_indices": list(range(100))}
    limited = result("spreadsheet_read", {"ranges": [full]})
    assert 0 < len(limited["cells"]) == len(limited["row_indices"]) < 50
    assert len(limited["cells"][0]) == 20
    assert limited["truncated"]


def test_calendar_output_omits_users_and_meeting_properties():
    event = {
        "summary": "周会",
        "start_time": {"timestamp": "123", "timezone": "Asia/Shanghai"},
        "location": {"name": "北京", "coordinates": "secret"},
        "attendees": ["secret"],
        "vchat": {"meeting_url": "secret"},
    }
    agenda = result("calendar_agenda", {"items": [event]})
    assert agenda["items"][0] == {
        "summary": "周会",
        "start_time": event["start_time"],
        "location": {"name": "北京"},
    }
    assert result("calendar_agenda", {"events": []}) == {"items": [], "truncated": False}


@pytest.mark.parametrize(
    ("tool", "payload"),
    [
        ("document_read", {"ok": False, "error": "secret"}),
        ("document_read", {"data": {"document": {"content": "secret"}}, "identity": "bot"}),
        ("document_read", {"data": {"document": {"content": False}}}),
        ("document_meta", {"code": 13, "data": {"metas": []}}),
        ("document_meta", {"data": {"failed_list": [{"code": 970003}], "metas": []}}),
        ("document_search", {"data": {"results": [["secret"]]}}),
        ("spreadsheet_read", {"data": {"ranges": []}}),
        ("spreadsheet_read", {"data": {"ranges": [{"cells": ["secret"]}]}}),
        ("calendar_agenda", {"data": {"x": []}}),
        ("unknown", {"ok": True, "data": {}}),
    ],
)
def test_failed_and_malformed_responses_are_redacted(tool, payload):
    with pytest.raises(ConnectorError, match="^invalid_response$"):
        render_result(tool, payload)
