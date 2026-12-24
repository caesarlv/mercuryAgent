"""只用离线样本验证表格命令、结果白名单和数据量限制。"""

import json

import pytest
from jsonschema import Draft202012Validator

from mercury_agent.connectors.feishu_sheets import SCOPES, TOOLS, build_args, extract
from mercury_agent.connectors.pool import ConnectorError

SHEET = {"spreadsheet": "https://example.feishu.cn/sheets/Sht123?sheet=Tab1", "sheet_id": "Tab1"}


@pytest.mark.parametrize(
    ("name", "params", "command", "flags"),
    [
        (
            "spreadsheet_search",
            {"query": "产品-A"},
            ["+cells-search"],
            ["--find", "产品-A", "--max-matches", "30"],
        ),
        (
            "spreadsheet_search",
            {"query": "项目", "range": "z1:aa2"},
            ["+cells-search"],
            ["--find", "项目", "--max-matches", "30", "--range", "Z1:AA2"],
        ),
        (
            "spreadsheet_formulas",
            {"range": "B2"},
            ["+cells-get"],
            ["--range", "B2:B2", "--include", "value,formula", "--max-chars", "25000"],
        ),
        ("spreadsheet_charts", {}, ["+chart-list"], []),
        ("spreadsheet_filters", {}, ["spreadsheet.sheet.filters", "get"], []),
    ],
)
def test_sheet_tools_only_use_fixed_user_read_actions(name, params, command, flags):
    args = {**SHEET, **params}
    schema = TOOLS[name]["parameters"]
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    assert validator.is_valid(args)
    assert not validator.is_valid({**args, "output_path": "/tmp/invalid"})
    assert not validator.is_valid({**args, "command": "destroy"})
    assert not validator.is_valid({**args, "as": "bot"})
    assert SCOPES[name] == ("sheets:spreadsheet:read",)
    assert build_args(name, args) == [
        "sheets",
        *command,
        "--spreadsheet-token",
        "Sht123",
        "--sheet-id",
        "Tab1",
        *flags,
        "--as",
        "user",
        "--format",
        "json",
    ]


@pytest.mark.parametrize(
    "fields",
    [
        {"query": "--regex"},
        {"query": "@/tmp/invalid"},
        {"query": "A --output"},
        {"query": "https://example.invalid"},
        {"query": "$(whoami)"},
        {"query": "x" * 31},
        {"sheet_id": "--as"},
        {"sheet_id": "Sheet!A1"},
        {"range": "A1:B51"},
        {"range": "A1:U3"},
        {"range": "B3:A1"},
        {"range": "AA:BB"},
        {"spreadsheet": "https://example.feishu.cn.evil.invalid/sheets/S1"},
        {"spreadsheet": "https://example.feishu.cn/docx/T1"},
    ],
)
def test_search_rejects_flags_domains_and_invalid_ranges(fields):
    with pytest.raises(ConnectorError, match="^invalid_arguments$"):
        build_args("spreadsheet_search", {**SHEET, "query": "文本", **fields})


def test_search_preserves_addresses_and_counts_but_drops_other_content():
    row = {"sheet_id": "Tab1", "address": "C5", "value": "苹果", "comment": "private"}
    data = {"matches": [row] * 32, "total_matches": 34, "next_offset": "private"}
    result = extract("spreadsheet_search", data)
    assert result["total_matches"] == 34 and result["truncated"]
    assert len(result["items"]) == 30
    assert result["items"][0] == {"sheet_id": "Tab1", "address": "C5", "value": "苹果"}
    assert "private" not in str(result)
    assert extract("spreadsheet_search", {"matches": []}) == {"items": [], "truncated": False}


def test_formula_result_reports_true_coordinates_and_never_computes_formulas():
    block = {
        "actual_range": "C2:D8",
        "row_indices": [2, 8],
        "col_indices": ["C", "D"],
        "cells": [
            [{"formula": "=SUM(A2:B2)", "value": 0, "comment": "private"}, False],
            [{"formula": '=HYPERLINK("https://example.invalid/private")', "value": "文本"}, None],
        ],
    }
    result = extract("spreadsheet_formulas", {"ranges": [block]})
    assert result["actual_range"] == "C2:D8"
    assert result["row_indices"] == [2, 8] and result["col_indices"] == ["C", "D"]
    assert result["cells"][0] == [{"formula": "=SUM(A2:B2)", "value": 0}, False]
    assert result["cells"][1][1] is None
    assert "private" not in str(result)
    assert not result["truncated"]
    many = {"cells": [[{"formula": "=" + "A" * 500, "value": 1}] * 25] * 80}
    clipped = extract("spreadsheet_formulas", {"ranges": [many]})
    assert len(clipped["cells"]) == 50
    assert len(clipped["cells"][0]) == 20
    assert clipped["truncated"] and len(clipped["cells"][0][0]["formula"]) <= 301


def test_chart_lists_only_summary_from_snapshot():
    snapshot = {
        "title": {"text": "月度趋势", "style": "private"},
        "plotArea": {"plot": {"type": "line", "data": "private"}},
        "data": {"refs": ["Tab1!A1:A8", {"range": "B1:B8"}], "raw": "private"},
    }
    chart = {"chart_id": "CH1", "position": "B2", "details": {"snapshot": snapshot}}
    data = {"sheets": [{"sheet_id": "Tab1", "charts": [chart] * 21}]}
    result = extract("spreadsheet_charts", data)
    assert result["sheet_id"] == "Tab1" and result["truncated"]
    assert len(result["items"]) == 20
    assert result["items"][0] == {
        "chart_id": "CH1",
        "position": "B2",
        "title": "月度趋势",
        "chart_type": "line",
        "ranges": ["Tab1!A1:A8", "B1:B8"],
    }
    assert "private" not in str(result)
    assert extract("spreadsheet_charts", {"sheets": []})["items"] == []


def test_chart_references_and_positions_from_cli_snapshot():
    refs = [{"value": "'Sheet1'!A1:B5", "metadata": "private"}]
    chart = {
        "chart_id": "CH1",
        "position": {"row": 0, "col": "F", "raw": "private"},
        "details": {"snapshot": {"data": {"refs": refs}}},
    }
    group = {"charts": [chart], "sheet_id": "Tab1"}
    result = extract("spreadsheet_charts", {"data": {"sheets": [group]}})
    assert result["items"] == [
        {"chart_id": "CH1", "position": {"row": 0, "col": "F"}, "ranges": ["'Sheet1'!A1:B5"]}
    ]
    assert not result["truncated"]


@pytest.mark.parametrize("key", ["truncated", "has_more", "is_truncated"])
def test_cli_truncation_signals_are_recognized_in_blocks_and_at_top_level(key):
    assert extract("spreadsheet_search", {key: True, "matches": []})["truncated"]
    assert extract("spreadsheet_charts", {"sheets": [{"charts": [], key: True}]})["truncated"]
    assert extract("spreadsheet_formulas", {"ranges": [{"cells": [], key: True}]})["truncated"]


@pytest.mark.parametrize("data", [{}, {"sheet_filter_info": None}])
def test_optional_sheet_filter_info_is_empty_when_not_present(data):
    assert extract("spreadsheet_filters", data) == {"items": [], "truncated": False}


def test_filter_lists_only_column_rules_counts_and_limited_values():
    condition = {
        "type": "multiValue",
        "compare_type": "equal",
        "values": ["北京", "上海"],
        "raw": "private",
    }
    config = {
        "range": "Tab1!A1:C30",
        "filter_infos": [{"col": "C", "conditions": [condition]}],
        "filtered_out_rows": [3, 5, 19],
    }
    result = extract("spreadsheet_filters", {"sheet_filter_info": config})
    assert result["filtered_out_count"] == 3 and result["range"] == "Tab1!A1:C30"
    assert result["items"] == [
        {
            "col": "C",
            "conditions": [
                {"type": "multiValue", "compare_type": "equal", "values": ["北京", "上海"]}
            ],
        }
    ]
    assert not result["truncated"]
    assert "private" not in str(result) and "filtered_out_rows" not in result
    condition["values"] = ["a"] * 12
    limited = extract("spreadsheet_filters", {"sheet_filter_info": config})
    assert limited["truncated"]
    assert len(limited["items"][0]["conditions"][0]["values"]) == 10


def test_filter_retains_open_api_expected_values_and_compare_type():
    condition = {"filter_type": "number", "compare_type": "less", "expected": [1000]}
    rule = {"col": "E", "conditions": [condition]}
    output = extract(
        "spreadsheet_filters",
        {
            "sheet_filter_info": {
                "range": "Tab1!A1:E10",
                "filter_infos": [rule],
                "filtered_out_rows": [],
            }
        },
    )
    assert output["items"] == [rule]
    assert output["filtered_out_count"] == 0


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("spreadsheet_search", {"matches": [{}]}),
        ("spreadsheet_search", {"matches": 12}),
        ("spreadsheet_charts", {"sheets": [{"charts": ["private"]}]}),
        ("spreadsheet_charts", {"sheets": [{"charts": []}, {"charts": []}]}),
        ("spreadsheet_formulas", {"ranges": [{"cells": ["private"]}]}),
        ("spreadsheet_formulas", {"ranges": []}),
        ("spreadsheet_filters", {"sheet_filter_info": {"filter_infos": [{"col": "D"}]}}),
        ("spreadsheet_filters", {"sheet_filter_info": {"filter_infos": "private"}}),
        ("bad", {}),
    ],
)
def test_invalid_sheet_responses_are_redacted(name, data):
    with pytest.raises(ConnectorError, match="^invalid_response$"):
        extract(name, data)


def test_common_render_clips_whole_formula_rows():
    from mercury_agent.connectors.feishu_tools import render_result

    block = {
        "cells": [[{"formula": "=" + "A" * 250, "value": 1}] * 10] * 40,
        "row_indices": list(range(1, 41)),
    }
    text = render_result(
        "spreadsheet_formulas", {"ok": True, "identity": "user", "data": {"ranges": [block]}}
    )
    warning, body = text.split("\n", 1)
    assert "不可信" in warning and len(text) <= 12000
    result = json.loads(body)
    assert result["truncated"]
    assert 0 < len(result["cells"]) == len(result["row_indices"]) < 40
