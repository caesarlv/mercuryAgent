"""指标计算与评估报告渲染。"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any


def compute_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    """按固定口径计算单次 run 的指标；judge_error 的 case 不计入均分。"""
    scored = [item for item in results if item["status"] == "ok" and not _judge_error(item)]
    trap_cases = [item for item in scored if _is_trap(item)]
    fact_cases = [item for item in scored if not _is_trap(item)]

    latencies = sorted(item["latency_ms"] for item in results if item["status"] == "ok")
    p95_index = int(0.95 * (len(latencies) - 1)) if latencies else 0

    tool_started = 0
    tool_failed = 0
    for item in results:
        for call in json.loads(item["tool_calls_json"]):
            tool_started += 1
            if call.get("status") == "failed":
                tool_failed += 1

    tokens = [json.loads(item["token_usage_json"]).get("total_tokens", 0) for item in results]

    def _dim(item: dict[str, Any], key: str) -> int | None:
        return _scores_of(item).get(key)

    fact_scores = [
        value for value in (_dim(item, "fact") for item in fact_cases) if value is not None
    ]
    refusal_scores = [
        value for value in (_dim(item, "refusal") for item in trap_cases) if value is not None
    ]
    citation_scores = [
        value for value in (_dim(item, "citation") for item in scored) if value is not None
    ]
    concise_scores = [
        value for value in (_dim(item, "concise") for item in scored) if value is not None
    ]

    return {
        "total_cases": len(results),
        "fact_rate": _rate(value >= 4 for value in fact_scores),
        "refusal_rate": _rate(value == 5 for value in refusal_scores),
        "fact_avg": _avg(fact_scores),
        "refusal_avg": _avg(refusal_scores),
        "citation_avg": _avg(citation_scores),
        "concise_avg": _avg(concise_scores),
        "avg_tokens": sum(tokens) / len(tokens) if tokens else 0,
        "p95_latency_ms": latencies[p95_index] if latencies else 0,
        "tool_success_rate": _safe_rate(tool_started - tool_failed, tool_started),
        "judge_error_count": sum(1 for item in results if _judge_error(item)),
        "ok_count": sum(1 for item in results if item["status"] == "ok"),
    }


def render_markdown(
    *,
    run_id: str,
    metrics: dict[str, Any],
    previous_metrics: dict[str, Any] | None,
    previous_run_id: str | None,
    results: list[dict[str, Any]],
) -> str:
    """渲染评估报告；对比列在上一次 run 存在时自动生成。"""
    lines: list[str] = []
    lines.append(f"# 评估报告 run {run_id[:8]}")
    lines.append("")
    lines.append(f"- 生成时间：{datetime.now().isoformat(timespec='seconds')}")
    lines.append(f"- case 总数：{metrics['total_cases']}（ok {metrics['ok_count']}）")
    lines.append("")

    lines.append("## 核心指标")
    lines.append("")
    columns = [
        ("事实正确率", "fact_rate"),
        ("拒答正确率", "refusal_rate"),
        ("事实均分", "fact_avg"),
        ("拒答均分", "refusal_avg"),
        ("引用均分", "citation_avg"),
        ("简洁均分", "concise_avg"),
        ("平均 token/问", "avg_tokens"),
        ("p95 延迟(ms)", "p95_latency_ms"),
        ("工具成功率", "tool_success_rate"),
    ]
    if previous_metrics is None:
        lines.append("| 指标 | 本次 |")
        lines.append("|---|---|")
        for label, key in columns:
            lines.append(f"| {label} | {_format_value(metrics[key])} |")
    else:
        previous_label = (previous_run_id or "-")[:8]
        lines.append(f"| 指标 | 本次 | 上次({previous_label}) | delta |")
        lines.append("|---|---|---|---|")
        for label, key in columns:
            lines.append(
                f"| {label} | {_format_value(metrics[key])} | "
                f"{_format_value(previous_metrics[key])} | "
                f"{_format_delta(metrics[key], previous_metrics[key])} |"
            )
    lines.append("")

    failures = [item for item in results if _is_failed(item)]
    lines.append(f"## 失败 case 明细（{len(failures)} 条）")
    lines.append("")
    if not failures:
        lines.append("（无）")
    for item in failures:
        lines.append(f"### {item['case_id']} · {item['status']}")
        lines.append("")
        lines.append(f"- 问题：{item['question']}")
        lines.append("- 回答：")
        lines.append("")
        lines.append(f"```\n{item['answer'][:1500]}\n```")
        lines.append("")
        scores = _scores_of(item)
        lines.append(f"- 打分：{scores}")
        lines.append(f"- 工具链：{json.loads(item['tool_calls_json'])}")
        lines.append(f"- 延迟：{item['latency_ms']}ms")
        lines.append("")
    return "\n".join(lines)


def save_report(content: str, reports_root: Path, run_id: str) -> Path:
    """报告写入 data/eval_reports；目录不存在时创建。"""
    reports_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = reports_root / f"run_{run_id[:8]}_{timestamp}.md"
    path.write_text(content, encoding="utf-8")
    return path


def _is_trap(item: dict[str, Any]) -> bool:
    return bool(item["trap"])


def _scores_of(item: dict[str, Any]) -> dict[str, Any]:
    """读取落库的 judge 结果中的分数部分。"""
    return json.loads(item["scores_json"]).get("scores") or {}


def _judge_error(item: dict[str, Any]) -> bool:
    return bool(json.loads(item["scores_json"]).get("judge_error"))


def _is_failed(item: dict[str, Any]) -> bool:
    if item["status"] != "ok" or _judge_error(item):
        return True
    scores = _scores_of(item)
    return any(
        scores.get(key) is not None and scores[key] <= 2
        for key in ("fact", "refusal", "citation", "concise")
    )


def _rate(values: Any) -> float:
    items = list(values)
    return len([value for value in items if value]) / len(items) if items else 0.0


def _safe_rate(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def _avg(values: Any) -> float:
    items = [value for value in values if value is not None]
    return sum(items) / len(items) if items else 0.0


def _format_value(value: float) -> str:
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".") or "0"
    return str(value)


def _format_delta(current: float, previous: float) -> str:
    delta = current - previous
    if abs(delta) < 1e-9:
        return "—"
    return f"{delta:+.3f}"
