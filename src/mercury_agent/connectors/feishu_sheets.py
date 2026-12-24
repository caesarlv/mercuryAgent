"""飞书电子表格进阶查询。固定只读命令，不接受写入操作、正则表达式或输出路径。"""

import re

from .feishu_common import _COLS, _ROWS, _SHEET, _cell, _fields, _range, _resource, _scalar, _tool
from .pool import ConnectorError

_TAB = "用 feishu_spreadsheet_info 查到的目标子表 sheet_id"
_AREA = "单个 A1 区域，如 B2:D8，最多 50 行、20 列，不带工作表前缀"
_MATCHES = 30

TOOLS = {
    "spreadsheet_search": _tool(
        "在指定飞书子表按文本查找单元格，返回前 30 个命中位置和值。省略范围时搜索该子表。",
        spreadsheet=_SHEET,
        sheet_id=_TAB,
        query="要在单元格值中查找的文字，1 至 30 字",
        range="可选，" + _AREA,
    ),
    "spreadsheet_formulas": _tool(
        "只读飞书表格指定区域的公式和计算结果，用于核对合计、引用或计算错误。",
        spreadsheet=_SHEET,
        sheet_id=_TAB,
        range=_AREA,
    ),
    "spreadsheet_charts": _tool(
        "列出飞书子表已有的图表，查看标题、图表类型与数据范围。",
        spreadsheet=_SHEET,
        sheet_id=_TAB,
    ),
    "spreadsheet_filters": _tool(
        "查看飞书子表当前的筛选范围、列条件及被筛掉的行数，不改变表格显示。",
        spreadsheet=_SHEET,
        sheet_id=_TAB,
    ),
}
TOOLS["spreadsheet_search"]["parameters"]["required"].remove("range")
SCOPES = {name: ("sheets:spreadsheet:read",) for name in TOOLS}


def build_args(name: str, arguments: dict) -> list[str]:
    """公共入口先按工具的 JSON Schema 校验字段，这里只拼接固定动作与经过校验的值。"""
    if name not in TOOLS:
        raise ConnectorError("invalid_arguments")
    _, token = _resource(arguments["spreadsheet"], "sheet")
    sheet = arguments["sheet_id"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", sheet):
        raise ConnectorError("invalid_arguments")
    target = ["--spreadsheet-token", token, "--sheet-id", sheet]
    if name == "spreadsheet_search":
        query = arguments["query"]
        if (
            not re.fullmatch(r"[\w【（《][\w .%+【】（）()《》、，。·-]{0,29}", query)
            or "--" in query
        ):
            raise ConnectorError("invalid_arguments")
        args = ["+cells-search", *target, "--find", query, "--max-matches", str(_MATCHES)]
        if "range" in arguments:
            args.extend(["--range", _range(arguments["range"])])
    elif name == "spreadsheet_formulas":
        args = [
            "+cells-get",
            *target,
            "--range",
            _range(arguments["range"]),
            "--include",
            "value,formula",
            "--max-chars",
            "25000",
        ]
    elif name == "spreadsheet_charts":
        args = ["+chart-list", *target]
    else:
        # 直接使用 CLI 的类型化只读 API，明确获取 sheet_filter_info。
        args = ["spreadsheet.sheet.filters", "get", *target]
    return ["sheets", *args, "--as", "user", "--format", "json"]


def _array(value) -> list:
    if not isinstance(value, list):
        raise ConnectorError("invalid_response")
    return value


def _clipped(data: dict) -> bool:
    return any(data.get(key) for key in ("truncated", "has_more", "is_truncated"))


def _matches(data: dict) -> dict:
    matches = _array(data.get("matches"))
    items = []
    for match in matches[:_MATCHES]:
        item = _fields(match, "sheet_id", "address")
        if not item.get("address"):
            raise ConnectorError("invalid_response")
        item["value"] = _cell(match)
        items.append(item)
    total = data.get("total_matches")
    result = {"items": items, "truncated": len(matches) > _MATCHES}
    if type(total) is int and total >= len(items):
        result.update(total_matches=total, truncated=result["truncated"] or total > len(items))
    return result


def _formulas(data: dict) -> dict:
    blocks = _array(data.get("ranges"))
    if len(blocks) != 1 or not isinstance(blocks[0], dict):
        raise ConnectorError("invalid_response")
    block = blocks[0]
    rows = _array(block.get("cells"))
    cells = []
    truncated = len(rows) > _ROWS or _clipped(block)
    for row in rows[:_ROWS]:
        current = []
        truncated |= len(_array(row)) > _COLS
        for cell in row[:_COLS]:
            value = _cell(cell)
            formula = cell.get("formula") if isinstance(cell, dict) else None
            if isinstance(formula, str) and formula:
                truncated |= len(formula) > 300
                current.append({"value": value, "formula": _scalar(formula, 300)})
            else:
                current.append(value)
        cells.append(current)
    # 序号由飞书返回，筛选、隐藏或边界裁剪后不能用数组下标推算。
    return {
        **_fields(block, "actual_range"),
        "row_indices": [_scalar(i, 10) for i in _array(block.get("row_indices", []))[: len(cells)]],
        "col_indices": [_scalar(i, 4) for i in _array(block.get("col_indices", []))[:_COLS]],
        "cells": cells,
        "truncated": truncated,
    }


def _chart(chart: dict) -> dict:
    info = _fields(chart, "chart_id", "title", "chart_type", "position", "data_range")
    if not info.get("chart_id"):
        raise ConnectorError("invalid_response")
    if isinstance(chart.get("position"), dict):
        info["position"] = _fields(chart["position"], "row", "col")
    # 快照可能包含整套样式和原始数据。仅从确定的位置提取可展示的摘要。
    snapshot = chart.get("details", {}).get("snapshot", {})
    plot = snapshot.get("plotArea", {}).get("plot", {})
    if isinstance(plot.get("type"), str):
        info["chart_type"] = _scalar(plot["type"], 64)
    title = snapshot.get("title")
    if isinstance(title, dict):
        title = title.get("text")
    if isinstance(title, str):
        info["title"] = _scalar(title)
    refs = snapshot.get("data", {}).get("refs", [])
    if isinstance(refs, list):
        ranges = [
            ref.get("value", ref.get("range")) if isinstance(ref, dict) else ref for ref in refs[:8]
        ]
        visible = [_scalar(r, 80) for r in ranges if isinstance(r, str)]
        if visible:
            info["ranges"] = visible
        if len(refs) > len(visible):
            info["ranges_truncated"] = True
    return info


def _charts(data: dict) -> dict:
    # +chart-list 按子表分组。此工具只传一个 sheet_id，不跨子表收集快照。
    if isinstance(data.get("data"), dict):
        data = data["data"]
    sheets = _array(data.get("sheets", [data]))
    if not sheets:
        return {"items": [], "truncated": _clipped(data)}
    if len(sheets) != 1:
        raise ConnectorError("invalid_response")
    sheet = sheets[0]
    charts = _array(sheet.get("charts"))
    items = [_chart(chart) for chart in charts[:20]]
    return {
        **_fields(sheet, "sheet_id"),
        "items": items,
        "truncated": _clipped(data)
        or _clipped(sheet)
        or len(charts) > 20
        or any(c.get("ranges_truncated") for c in items),
    }


def _filters(data: dict) -> dict:
    # 该字段在 CLI 的 OpenAPI 输出 schema 中为可选项。
    config = data.get("sheet_filter_info")
    if config is None:
        if "sheet_filter_info" not in data and data:
            raise ConnectorError("invalid_response")
        return {"items": [], "truncated": False}
    rules = _array(config["filter_infos"])
    hidden = _array(config.get("filtered_out_rows", []))
    items = []
    truncated = len(rules) > _COLS
    for rule in rules[:_COLS]:
        conditions = _array(rule["conditions"])
        truncated |= len(conditions) > 5
        visible = []
        for condition in conditions[:5]:
            # OpenAPI 的 filter_type / expected 对应快捷命令中的 type / values。
            item = _fields(condition, "filter_type", "type", "compare_type")
            field = "expected" if "expected" in condition else "values"
            values = _array(condition.get(field) or [])
            if values:
                truncated |= len(values) > 10
                item[field] = [_scalar(v, 64) for v in values[:10]]
            if not item:
                truncated = True
            else:
                visible.append(item)
        items.append({"col": _scalar(rule["col"], 4), "conditions": visible})
    return {
        **_fields(config, "range"),
        "filtered_out_count": len(hidden),
        "items": items,
        "truncated": truncated,
    }


def extract(name: str, data: dict) -> dict:
    """按对应的响应契约过滤字段。最终 JSON 总长度由公共 render_result 再次裁剪。"""
    handlers = {
        "spreadsheet_search": _matches,
        "spreadsheet_formulas": _formulas,
        "spreadsheet_charts": _charts,
        "spreadsheet_filters": _filters,
    }
    try:
        result = handlers[name](data)
    except (AttributeError, KeyError, IndexError, TypeError, ValueError):
        raise ConnectorError("invalid_response") from None
    if _clipped(data):
        result["truncated"] = True
    return result
