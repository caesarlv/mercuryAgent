"""用小窗口核对模型调用边界、阶段压缩、回读和降级行为。"""

from types import SimpleNamespace

import pytest
from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.exceptions import ContextOverflowError
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.runtime import Runtime
from script_model import ScriptModel

from mercury_agent.application.services import _runtime_error
from mercury_agent.connectors.budget import ToolResultBudget
from mercury_agent.connectors.config import ConnectorSettings
from mercury_agent.connectors.context import as_user
from mercury_agent.connectors.context_summary import ContextCompactor
from mercury_agent.connectors.context_tokens import estimate_tokens, input_budget
from mercury_agent.connectors.context_window import ModelContext
from mercury_agent.connectors.results import RESULT_KEY, ResultStore
from mercury_agent.core.errors import ContextWindowError, UpstreamModelError


def _settings(**options):
    return ConnectorSettings(
        context_window_tokens=2048, context_output_reserve_tokens=200, **options
    )


async def _project(messages, *, tools=None, summary="已核实", **options):
    settings = _settings(**options)
    model = ScriptModel(steps=[AIMessage(summary)])
    layer = ModelContext(settings, ContextCompactor(model, settings=settings))
    usage, received = {}, []
    request = ModelRequest(
        model=SimpleNamespace(profile={}),
        tools=tools or [],
        messages=messages,
        system_message=SystemMessage("只回答用户的问题"),
        state={"messages": messages},
        runtime=Runtime(context={"token_usage": usage}),
    )

    async def answer(view):
        received.append(view)
        return ModelResponse(result=[AIMessage("好的")])

    response = await layer.awrap_model_call(request, answer)
    (view,) = received
    size = estimate_tokens([view.system_message, *view.messages], view.tools)
    assert size == usage["context_estimated_tokens"] <= usage["context_budget_tokens"]
    return view, usage, response


def _call(name="lookup", body="依据", ref=None):
    return [
        AIMessage("", tool_calls=[{"name": name, "args": {}, "id": "c"}]),
        ToolMessage(body, name=name, tool_call_id="c", artifact=ref),
    ]


@pytest.mark.parametrize(
    "name", ["ask_knowledge_agent", "query_agent_library", "delegate_private_agent", "task"]
)
async def test_phase_after_delegation_compacts_even_below_trigger(name):
    history = [HumanMessage("明" * 850), *_call(name), AIMessage("核实完毕")]
    question = HumanMessage("多少钱？")
    view, usage, response = await _project([*history, question])
    assert view.messages == [question] and "已核实" in view.system_prompt
    assert usage["context_phase_compactions"] == usage["context_summary_calls"] == 1
    assert response.command.update["context_summary"]["count"] == len(history)
    assert "task_state" in response.command.update


@pytest.mark.parametrize("mode", ["disabled", "failed", "tool_loop", "low_pressure"])
async def test_phase_does_not_remove_affordable_history_on_failure_or_mid_turn(mode):
    size = 20 if mode == "low_pressure" else 850
    history = [HumanMessage("明" * size), *_call("ask_knowledge_agent"), AIMessage("已核实")]
    messages = [*history, HumanMessage("继续")]
    if mode == "tool_loop":
        messages += _call()
    view, usage, response = await _project(
        messages,
        context_phase_enabled=mode != "disabled",
        summary="{" if mode == "failed" else "好",
    )
    assert view.messages == messages and isinstance(response, ModelResponse)
    assert usage["context_phase_compactions"] == 0
    assert (
        usage["context_summary_calls"]
        == usage.get("context_summary_failures", 0)
        == int(mode == "failed")
    )


@pytest.mark.parametrize("last", ["lookup", "search_tools", "failed"])
async def test_dense_phase_requires_three_successful_business_calls(last):
    names = ["lookup", "lookup", last]
    calls = [{"name": name, "args": {}, "id": str(i)} for i, name in enumerate(names)]
    messages = [HumanMessage("明" * 850), AIMessage("", tool_calls=calls)]
    messages.extend(
        ToolMessage(
            "依据",
            tool_call_id=call["id"],
            name=call["name"],
            status="error" if call["name"] == "failed" else "success",
        )
        for call in calls
    )
    messages.extend([AIMessage("已核实"), HumanMessage("继续")])
    _, usage, _ = await _project(messages)
    assert usage["context_phase_compactions"] == int(last == "lookup")


async def test_new_long_summary_is_measured_before_sending_the_same_request():
    history = [HumanMessage("前" * 790), AIMessage("一"), HumanMessage("近" * 790), AIMessage("二")]
    question = HumanMessage("继续")
    view, usage, response = await _project([*history, question], summary="摘" * 1050)
    assert usage["context_summary_calls"] == 1
    assert view.messages == [*history[2:], question]
    assert "摘" in view.system_prompt and usage["context_summary_chars"] < 1050
    assert response.command.update["context_summary"]["count"] == 2
    assert len(response.command.update["context_summary"]["summary"]) == 1050
    assert usage["context_dropped_messages"] == 2


async def test_mask_old_results_before_summarizing_and_keep_original_reference():
    marker = {RESULT_KEY: "a" * 32}
    messages = [
        HumanMessage("查询"),
        *_call(body="明" * 1500, ref=marker),
        AIMessage("已完成"),
        HumanMessage("继续"),
    ]
    view, usage, _ = await _project(messages)
    assert usage["context_summary_calls"] == usage["context_dropped_messages"] == 0
    assert usage["context_masked_tool_results"] == 1
    assert view.messages[2].tool_call_id == view.messages[1].tool_calls[0]["id"]
    assert "read_result" in view.messages[2].text and marker[RESULT_KEY] in view.messages[2].text
    assert view.messages[2].artifact is None
    assert messages[2].artifact == marker and messages[2].text == "明" * 1500


async def test_current_tool_result_shrinks_with_schema_and_preserves_question_and_pair():
    question = HumanMessage("帮忙查询")
    messages = [question, *_call(body="明" * 2300, ref={RESULT_KEY: "c" * 32})]
    tools = [{"name": "lookup", "description": "查询" * 60}]
    view, usage, _ = await _project(messages, tools=tools)
    assert view.messages[:2] == messages[:2]
    assert view.messages[2].tool_call_id == "c" and view.messages[2].artifact is None
    assert "明" * 1000 in view.messages[2].text and "read_result" in view.messages[2].text
    assert usage["context_estimated_tokens"] >= usage["context_budget_tokens"] - 2
    assert messages[2].text == "明" * 2300


async def test_oversized_question_is_not_silently_truncated():
    with pytest.raises(ContextWindowError):
        await _project([HumanMessage("问" * 2100)])


def test_budget_respects_model_profile_settings_output_and_images():
    model = SimpleNamespace(profile={"max_input_tokens": 1500}, max_tokens=250)
    assert input_budget(model, _settings()) == 1175
    assert input_budget(model, _settings(), {"max_completion_tokens": 300}) == 1125
    assert input_budget(None, _settings()) == 1745
    assert input_budget(None) == int(32768 * 0.95) - 4096
    with pytest.raises(ValueError):
        _settings(context_summary_target=0.85)

    def image(size):
        url = "data:image/png;base64," + "a" * size
        return HumanMessage([{"type": "image_url", "image_url": {"url": url}}])

    assert 1024 <= estimate_tokens([image(80)]) == estimate_tokens([image(80000)]) < 1050


def test_only_explicit_provider_window_errors_are_reported_as_overflow():
    error = ValueError("bad request")
    assert isinstance(_runtime_error(error), UpstreamModelError)
    error.code = "context_length_exceeded"
    for exc in (error, ContextWindowError(), ContextOverflowError("too long")):
        mapped = _runtime_error(exc)
        assert mapped.code == "context_window_exceeded" and mapped.status_code == 422


async def test_latest_reads_only_the_last_real_reference_with_current_permissions(tmp_path):
    store = ResultStore(tmp_path, 60, 100000)
    granted = {"first", "second"}

    def result(name):
        message = ToolMessage(name * 1200, name=name, tool_call_id=name)
        return store.compact(message, ("alice", "thread", "agent", name), 1024)

    first, second = result("first"), result("second")
    runtime = SimpleNamespace(
        state={"messages": [first, second, HumanMessage("续读")]},
        config={"configurable": {"thread_id": "thread"}},
    )

    async def active(user):
        return user in {"alice", "bob"}

    guard = ToolResultBudget(store, "agent", lambda _, name: name in granted, _settings(), active)
    read = guard.tools[0].coroutine
    with as_user("bob"):
        assert "不可用" in await read("latest", runtime)
    with as_user("alice"):
        page = await read("latest", runtime, limit=6)
        assert second.artifact[RESULT_KEY] in page and page.endswith("\nsecond")
        assert "不可用" in await read("fake", runtime)
        granted.remove("second")
        assert "不可用" in await read("latest", runtime)
        assert "first" in await read(first.artifact[RESULT_KEY], runtime)
        granted.add("second")
        store.ttl = 0
        assert "不可用" in await read("latest", runtime)
