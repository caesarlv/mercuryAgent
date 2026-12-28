"""只向明确支持思考开关的模型传递对应参数。"""


def extraction_body(model: str | None) -> dict:
    """抽取和证据筛选优先低延迟。通用 Agent 的规划与推理走原模型设置。"""
    if model in {"deepseek-v4-pro", "deepseek-v4-flash", "deepseek-flash"}:
        return {"thinking": {"type": "disabled"}}
    return {}
