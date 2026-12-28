"""DSML 工具调用泄漏防御：检测、重试、剥离与流式抑制。"""

from langchain.agents.middleware import ModelRequest, ModelResponse
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage

from mercury_agent.application.services import AgentRuntimeService
from mercury_agent.infra.middleware.dsml_guard import (
    RETRY_NUDGE,
    DeltaLeakFilter,
    DsmlLeakGuard,
    is_leak_reply,
    leak_notice,
    leaked_tools,
    strip_leak,
)

LEAK = (
    "\n<｜｜DSML｜｜ invoke name=\"volcengine_search_web_search\">\n"
    "<｜｜DSML｜｜ parameter name=\"Query\" string=\"true\">北京地铁票价</｜｜DSML｜｜ parameter>\n"
    "</｜｜DSML｜｜ invoke>\n</｜｜DSML｜｜ calls>\n"
)
TOOL = "volcengine_search_web_search"


def _chunks(text: str, size: int) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)]


def test_incident_reply_is_detected_as_leak():
    assert is_leak_reply(LEAK)


def test_ascii_pipe_is_not_a_marker():
    text = '|DSML| invoke name="x"\n|tool_calls_begin|'
    assert not is_leak_reply(text)


def test_code_fence_demo_is_not_touched():
    text = "语法示例：\n```text\n" + LEAK.strip() + "\n```\n以上是内部语法。"
    assert not is_leak_reply(text)


def test_prose_after_block_is_not_touched():
    text = LEAK + "\n根据规则，票价按里程计价。"
    assert not is_leak_reply(text)


def test_unclosed_marker_is_a_leak():
    assert is_leak_reply('\n<｜｜DSML｜｜ invoke name="volcengine_search_web_search">')


def test_tool_calls_marker_is_detected():
    assert is_leak_reply("｜tool▁calls▁begin｜volcengine_search_web_search\n{...}")


def test_strip_keeps_prefix_prose_and_drops_block():
    assert strip_leak("我先查一下。" + LEAK) == "我先查一下。"
    assert strip_leak(LEAK) == ""


def test_leaked_tools_extracts_invoke_names():
    assert leaked_tools(LEAK) == [TOOL]


def test_notice_names_tools_or_falls_back():
    assert "volcengine_search_web_search" in leak_notice([TOOL])
    assert leak_notice([]) == "(模型把工具调用写成了文本，未执行)"


def test_filter_passes_clean_text_through():
    leak_filter = DeltaLeakFilter()
    text = "北京地铁按里程计价，起步 3 元。"
    forwarded = [leak_filter.observe(part) for part in _chunks(text, 2)]
    forwarded.append(leak_filter.flush())
    assert "".join(forwarded) == text
    assert not leak_filter.leaked


def test_filter_suppresses_leak_split_across_chunks():
    leak_filter = DeltaLeakFilter()
    text = "我先查一下。" + LEAK
    forwarded = [leak_filter.observe(part) for part in _chunks(text, 3)]
    forwarded.append(leak_filter.flush())
    assert "".join(forwarded) == "我先查一下。\n"
    assert leak_filter.leaked
    assert leaked_tools(leak_filter.leak_text) == [TOOL]


def test_filter_forwards_code_fence_demo():
    leak_filter = DeltaLeakFilter()
    text = "语法示例：\n```text\n" + LEAK.strip() + "\n```\n以上就是语法。"
    forwarded = [leak_filter.observe(part) for part in _chunks(text, 4)]
    forwarded.append(leak_filter.flush())
    assert "".join(forwarded) == text
    assert not leak_filter.leaked


def test_filter_ignores_ascii_pipes():
    leak_filter = DeltaLeakFilter()
    text = '|DSML| invoke name="x" |tool_calls_begin|'
    forwarded = [leak_filter.observe(part) for part in _chunks(text, 5)]
    forwarded.append(leak_filter.flush())
    assert "".join(forwarded) == text
    assert not leak_filter.leaked


def test_filter_reset_allows_next_model_run():
    leak_filter = DeltaLeakFilter()
    leak_filter.observe(LEAK)
    leak_filter.flush()
    leak_filter.reset()
    text = "这次是正常回复。"
    forwarded = leak_filter.observe(text) + leak_filter.flush()
    assert forwarded == text
    assert not leak_filter.leaked


def _request() -> ModelRequest:
    return ModelRequest(
        model=None,
        messages=[HumanMessage("北京地铁票价怎么算")],
        system_message=SystemMessage(content="你是助手"),
    )


def _sequence_handler(texts: list[str]):
    calls: list[ModelRequest] = []

    async def handle(request: ModelRequest) -> ModelResponse:
        calls.append(request)
        return ModelResponse(result=[AIMessage(content=texts[min(len(calls) - 1, len(texts) - 1)])])

    return handle, calls


async def test_guard_passes_clean_reply_without_retry():
    handle, calls = _sequence_handler(["按里程计价，起步 3 元。"])

    response = await DsmlLeakGuard().awrap_model_call(_request(), handle)

    assert len(calls) == 1
    assert response.result[-1].text == "按里程计价，起步 3 元。"


async def test_guard_retries_once_and_returns_clean_reply():
    handle, calls = _sequence_handler([LEAK, "按里程计价，起步 3 元。"])

    response = await DsmlLeakGuard().awrap_model_call(_request(), handle)

    assert len(calls) == 2
    nudge = calls[1].system_message.text
    assert nudge.startswith("你是助手") and "工具调用" in nudge and RETRY_NUDGE in nudge
    assert response.result[-1].text == "按里程计价，起步 3 元。"


async def test_guard_strips_and_appends_notice_when_retry_leaks_again():
    handle, calls = _sequence_handler([LEAK, "我先查一下。" + LEAK])

    response = await DsmlLeakGuard().awrap_model_call(_request(), handle)

    assert len(calls) == 2
    assert response.result[-1].text == "我先查一下。\n\n" + leak_notice([TOOL])


async def test_guard_keeps_non_final_result_messages():
    calls: list[ModelRequest] = []

    async def handle(request: ModelRequest) -> ModelResponse:
        calls.append(request)
        keep = SystemMessage(content="keep-me")
        return ModelResponse(result=[keep, AIMessage(content=LEAK)])

    response = await DsmlLeakGuard().awrap_model_call(_request(), handle)

    assert response.result[0].content == "keep-me"
    assert response.result[-1].text == "\n\n" + leak_notice([TOOL])


class _FakeRuntime:
    """只提供 stream_events 需要的最小图事件流。"""

    def __init__(self, events: list[dict]) -> None:
        self._events = events

    async def astream_events(self, _input, *, config, version, context):
        for event in self._events:
            yield event

    async def aget_state(self, config):
        return None


async def test_stream_events_suppresses_leaked_run_and_emits_notice():
    events = [
        {
            "event": "on_chat_model_stream",
            "run_id": "r1",
            "parent_ids": [],
            "data": {"chunk": AIMessageChunk(content="我先查一下。")},
        },
        {
            "event": "on_chat_model_stream",
            "run_id": "r1",
            "parent_ids": [],
            "data": {"chunk": AIMessageChunk(content=LEAK[:20])},
        },
        {
            "event": "on_chat_model_stream",
            "run_id": "r1",
            "parent_ids": [],
            "data": {"chunk": AIMessageChunk(content=LEAK[20:])},
        },
        {
            "event": "on_chat_model_end",
            "run_id": "r1",
            "parent_ids": [],
            "data": {"output": AIMessage(content="我先查一下。" + LEAK)},
        },
    ]
    service = AgentRuntimeService(_FakeRuntime(events))

    published = [
        (event_type, data)
        async for event_type, data in service.stream_events("北京地铁票价怎么算", "thread-dsml")
    ]

    deltas = [data["delta"] for event_type, data in published if event_type == "assistant_message"]
    assert "".join(deltas) == "我先查一下。\n\n" + leak_notice([TOOL])


async def test_stream_events_keeps_clean_run_intact():
    answer = "北京地铁按里程计价，起步 3 元。"
    events = [
        {
            "event": "on_chat_model_stream",
            "run_id": "r1",
            "parent_ids": [],
            "data": {"chunk": AIMessageChunk(content=answer[:6])},
        },
        {
            "event": "on_chat_model_stream",
            "run_id": "r1",
            "parent_ids": [],
            "data": {"chunk": AIMessageChunk(content=answer[6:])},
        },
        {
            "event": "on_chat_model_end",
            "run_id": "r1",
            "parent_ids": [],
            "data": {"output": AIMessage(content=answer)},
        },
    ]
    service = AgentRuntimeService(_FakeRuntime(events))

    published = [
        (event_type, data)
        async for event_type, data in service.stream_events("北京地铁票价怎么算", "thread-dsml")
    ]

    deltas = [data["delta"] for event_type, data in published if event_type == "assistant_message"]
    assert "".join(deltas) == answer
