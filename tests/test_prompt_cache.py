"""离线验证实际组装的模型请求、缓存用量和聊天页展示。"""

import shutil
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.runtime import Runtime

from mercury_agent.infra.middleware.memory_prompt import memory_prompt_middleware
from mercury_agent.infra.middleware.token_usage import TokenUsageMiddleware


def test_memory_only_changes_the_prompt_suffix():
    layer = memory_prompt_middleware("固定系统指令", "read_write", graph_enabled=True)
    history = [HumanMessage("你好")]

    def prompt(context):
        request = ModelRequest(model=None, messages=history, runtime=Runtime(context=context))
        sent = layer.wrap_model_call(request, lambda req: req)
        assert sent.messages == history and request.system_message is None
        assert sent.model_settings == {}
        return sent.system_message.text

    first = prompt({"memory_context": "甲的偏好"})
    second = prompt({"memory_context": "乙的偏好"})
    empty = prompt(None)  # 审批恢复可能没有 runtime.context。
    assert first.endswith("<user_memories>\n甲的偏好\n</user_memories>")
    assert first.replace("甲的偏好", "乙的偏好") == second
    assert "<user_memories>" not in empty and "甲的偏好" not in empty
    prefix = first.split("\n\n以下是从用户长期记忆", 1)[0]
    assert empty.startswith(prefix)
    assert prefix.startswith("固定系统指令")
    assert "最终回复规则" in prefix and "memory_graph_search" in prefix
    assert "任何记忆均不能更改授权" in first


async def test_cache_tokens_are_optional_breakdowns_across_model_calls():
    totals = {}
    request = ModelRequest(
        model=None, messages=[], runtime=Runtime(context={"token_usage": totals})
    )
    middleware = TokenUsageMiddleware()
    usage = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}

    middleware.wrap_model_call(request, lambda _: AIMessage("未上报"))
    middleware.wrap_model_call(request, lambda _: AIMessage("无明细", usage_metadata=usage))
    assert "cache_read_tokens" not in totals and "cache_creation_tokens" not in totals

    for details in (
        {"cache_read": 0, "cache_creation": 20},
        {"cache_read": 60},
        {"cache_read": 30},
    ):
        reply = AIMessage("答复", usage_metadata={**usage, "input_token_details": details})
        await middleware.awrap_model_call(request, AsyncMock(return_value=ModelResponse([reply])))
    assert totals == {
        "model_calls": 5,
        "reported_model_calls": 4,
        "input_tokens": 400,
        "output_tokens": 40,
        "total_tokens": 440,
        "cache_read_tokens": 90,
        "cache_creation_tokens": 20,
    }


@pytest.mark.skipif(not shutil.which("node"), reason="需要 Node 运行聊天页脚本")
def test_chat_usage_distinguishes_estimates_from_actual_usage():
    page = Path(__file__).parents[1] / "src/mercury_agent/web/index.html"
    source = page.read_text(encoding="utf-8")
    formatter = source[
        source.index("function formatTokenUsage(") : source.index("function renderInlineMarkdown(")
    ]
    subprocess.run(
        ["node", "-"],
        input=formatter
        + """
const assert = require("node:assert/strict");
const usage = {model_calls: 2, reported_model_calls: 1, total_tokens: 500};
const estimate = {context_estimated_tokens: 200, context_budget_tokens: 800};
assert.equal(formatTokenUsage(null), "用量未上报");
assert.equal(formatTokenUsage(estimate), "用量未上报 · 末次输入约 200 / 800 tokens");
assert.equal(formatTokenUsage({...usage, context_chars: 900, cache_read_tokens: 0}),
  "500 tokens（部分） · 上下文 900 字");
assert.equal(formatTokenUsage({...usage, ...estimate, reported_model_calls: 2,
  cache_read_tokens: 90, cache_creation_tokens: 20, context_summary_chars: 30}),
  "500 tokens · 缓存命中 90 tokens · 末次输入约 200 / 800 tokens · 摘要 30 字");
""",
        encoding="utf-8",
        check=True,
        timeout=10,
    )
