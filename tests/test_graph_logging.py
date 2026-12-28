"""离线验证真实 SDK 的日志链路，禁止调用外部模型。"""

import httpx2 as httpx
import pytest
from graphiti_core.llm_client.config import LLMConfig
from graphiti_core.prompts.models import Message
from openai import AsyncOpenAI, BadRequestError

from mercury_agent.knowledge import graph_log
from mercury_agent.knowledge.graphiti_graph import GraphExtractionClient


@pytest.fixture
def graph_file(tmp_path):
    handler = graph_log.start(tmp_path)
    try:
        yield tmp_path / "graph-jobs.log"
    finally:
        graph_log.stop(handler)


async def test_extract_error_has_provider_reason_and_job_id(graph_file):
    async def reject(request):
        return httpx.Response(
            400,
            headers={"x-request-id": "provider-id"},
            json={"error": {"message": "invalid schema\nfor test-only-key", "code": "invalid"}},
        )

    async with AsyncOpenAI(
        api_key="test-only-key",
        base_url="https://mock.invalid/v1",
        max_retries=0,
        http_client=graph_log.GraphHTTPClient(transport=httpx.MockTransport(reject)),
    ) as client:
        extraction = GraphExtractionClient(
            client=client,
            config=LLMConfig(model="offline", api_key="test-only-key"),
            structured_output_mode="json_object",
        )
        with graph_log.scope(job="doc1", run="run1", chunk="1/2"), pytest.raises(BadRequestError):
            await extraction._generate_response(
                [Message(role="user", content="不要记录正文")], model="offline"
            )
    graph_log.event("after")
    logs = graph_file.read_text()
    assert "test-only-key" not in logs and "不要记录正文" not in logs
    assert "request_id=provider-id" in logs and "code=invalid" in logs
    assert "reason=invalid schema for [redacted]" in logs and "http=400" in logs
    assert "extract.failed job=doc1 run=run1 chunk=1/2 extraction=" in logs
    assert "job=" not in logs.splitlines()[-1]


async def test_transport_timeout_has_no_response(graph_file):
    async def timeout(request):
        raise httpx.ReadTimeout("read timeout", request=request)

    async with graph_log.GraphHTTPClient(transport=httpx.MockTransport(timeout)) as client:
        with pytest.raises(httpx.ReadTimeout):
            await client.get("https://mock.invalid/test")
    logs = graph_file.read_text()
    assert "model.transport_failed" in logs and "error=ReadTimeout" in logs
    assert "model.response" not in logs


@pytest.mark.parametrize("model", ["deepseek-v4-pro", "deepseek-v4-flash", "offline"])
async def test_graph_extraction_request_settings(graph_file, model):
    import json

    from mercury_agent.knowledge.graphiti_graph import GraphModelClient

    requests = []

    async def reply(request):
        requests.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": "{}"}}],
                "usage": {"total_tokens": 20, "completion_tokens_details": {"reasoning_tokens": 0}},
            },
        )

    async with GraphModelClient(
        api_key="test",
        base_url="https://mock.invalid/v1",
        max_retries=0,
        http_client=graph_log.GraphHTTPClient(transport=httpx.MockTransport(reply)),
    ) as client:
        extractor = GraphExtractionClient(
            client=client,
            config=LLMConfig(model=model, api_key="test"),
            structured_output_mode="json_object",
        )
        assert (
            await extractor._generate_response([Message(role="user", content="提取")], model=model)
            == {}
        )
    assert len(requests) == 1
    assert requests[0]["response_format"]["type"] == "json_object"
    if model == "offline":
        assert "thinking" not in requests[0]
    else:
        assert requests[0]["thinking"] == {"type": "disabled"}
        assert "thinking=disabled" in graph_file.read_text()
    assert "reasoning_tokens=0" in graph_file.read_text()
