"""离线贯通上传、后台索引、引用核对与普通对话历史。"""

import asyncio
import json
from time import monotonic, sleep
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from urllib.parse import quote

import pytest
from fastapi.testclient import TestClient

from mercury_agent.application.local_data import LocalDataService
from mercury_agent.application.services import ApplicationServices
from mercury_agent.core.config import Settings
from mercury_agent.knowledge.service import KnowledgeService
from mercury_agent.knowledge.vectors import KnowledgeVectors
from mercury_agent.main import create_app

BASES = "/api/v1/knowledge/bases"
CHAT = "/api/v1/conversations"
FILE = "任务重试.txt"
QUOTE = "SYNC-317 重试上限为 3 次。"
CONTENT = (QUOTE + "仍未完成时，转入人工审核。\r\n").encode()
QUERY = "SYNC-317 重试上限"
UNKNOWN = "ASTRO-995"


def model_response(index=1, text=QUOTE):
    return SimpleNamespace(content=json.dumps({"quotes": [{"source": index, "text": text}]}))


@pytest.fixture
def api(tmp_path):
    records = LocalDataService(tmp_path / "records.sqlite3")
    asyncio.run(records.initialize())
    vectors = Mock(spec=KnowledgeVectors, configured=False, fingerprint="offline")
    vectors.available.return_value = False
    model = SimpleNamespace(ainvoke=AsyncMock(return_value=model_response()))
    knowledge = KnowledgeService(tmp_path / "knowledge.sqlite3", vectors, model)
    services = ApplicationServices(
        langchain=Mock(), agent=Mock(), memory=Mock(), records=records, knowledge=knowledge
    )
    app = create_app(Settings(_env_file=None, memory_enabled=False), services_override=services)
    knowledge.start()
    try:
        with TestClient(app) as client:
            yield client, model.ainvoke
    finally:
        knowledge.close()
    vectors.embed.assert_not_called()
    vectors.search.assert_not_called()
    assert not services.agent.mock_calls
    assert not services.langchain.mock_calls
    assert not services.memory.mock_calls


def create_base(client, name):
    response = client.post(BASES, json={"name": name})
    assert response.status_code == 201, response.text
    return f"{BASES}/{response.json()['id']}"


@pytest.fixture
def indexed(api):
    client, _ = api
    path = create_base(client, "运维资料")
    response = client.post(f"{path}/documents", files={"file": (FILE, CONTENT, "text/plain")})
    assert response.status_code == 202, response.text
    version = response.json()["id"]
    deadline = monotonic() + 5
    while monotonic() < deadline:
        doc = client.get(f"{path}/documents").json()["documents"][0]
        assert doc["versions"][0]["state"] != "failed", doc
        if doc["active_version_id"] == version:
            return path, version
        sleep(0.02)
    pytest.fail("后台索引未能按时发布测试文档")


def test_search_and_download_original(api, indexed):
    client, model = api
    path, version = indexed
    base = client.get(BASES).json()["bases"][0]
    assert base["document_count"] == base["chunk_count"] == 1
    assert base["semantic"] is True and base["hybrid_document_count"] == 0
    duplicate = client.post(f"{path}/documents", files={"file": (FILE, CONTENT)})
    assert duplicate.json()["deduplicated"] and duplicate.json()["id"] == version
    result = client.post(f"{path}/search", json={"query": QUERY, "mode": "lexical"})
    assert result.status_code == 200
    (hit,) = result.json()["hits"]
    assert hit["version_id"] == version and hit["filename"] == FILE
    assert hit["ordinal"] == 0 and QUOTE in hit["text"]
    version_path = f"{path}/versions/{version}"
    chunk = client.get(f"{version_path}/chunks").json()["chunks"][hit["ordinal"]]
    assert chunk["chunk_id"] == hit["chunk_id"]
    original = client.get(f"{version_path}/download")
    assert original.content == CONTENT
    assert quote(FILE) in original.headers["content-disposition"]
    assert original.headers["cache-control"] == "no-store"
    assert client.post(f"{path}/search", json={"query": QUERY, "mode": "dense"}).status_code == 503
    model.assert_not_awaited()


def test_no_hits_skip_model_and_persist_refusal(api, indexed):
    client, model = api
    path, _ = indexed
    response = client.post(f"{path}/ask", json={"query": UNKNOWN})
    assert response.status_code == 200
    result = response.json()
    assert result["grounded"] is False and result["sources"] == []
    assert QUOTE not in result["answer"]
    model.assert_not_awaited()
    history = client.get(f"{CHAT}/{result['thread_id']}/messages").json()["messages"]
    assert history[-1]["metadata"]["grounded"] is False


def test_verified_quotes_and_follow_up_history(api, indexed):
    client, model = api
    path, version = indexed
    first = client.post(f"{path}/ask", json={"query": QUERY}).json()
    thread = first["thread_id"]
    assert first["answer"] == f"{QUOTE} [1]" and first["grounded"]
    assert first["backend"] == "sqlite_fts5"
    (source,) = first["sources"]
    assert source["version_id"] == version and QUOTE in source["text"]
    follow = client.post(f"{path}/ask", json={"query": "具体呢", "thread_id": thread})
    assert follow.json()["thread_id"] == thread
    assert model.await_count == 2
    prompt = json.loads(model.await_args.args[0][-1].content)
    assert prompt["prior_questions"] == [QUERY]
    assert prompt["sources"][0]["text"] == source["text"]
    (conversation,) = client.get(CHAT).json()["conversations"]
    assert conversation["id"] == thread and conversation["agent_name"] == "knowledge-agent"
    messages = client.get(f"{CHAT}/{thread}/messages").json()["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"] * 2
    assert all(m["metadata"]["kb_id"] == first["kb_id"] for m in messages)
    assert messages[1]["metadata"]["sources"] == first["sources"]
    assert messages[1]["content"] == first["answer"]


@pytest.mark.parametrize("index,text", [(1, QUOTE.replace("3", "9")), (2, QUOTE)])
def test_wrong_quote_or_number_falls_back_to_verbatim_text(api, indexed, index, text):
    client, model = api
    path, _ = indexed
    model.return_value = model_response(index, text)
    result = client.post(f"{path}/ask", json={"query": QUERY}).json()
    model.assert_awaited_once()
    assert "引文校验" in result["warning"]
    assert result["answer"] == f"{QUOTE} [1]"
    assert QUOTE in result["sources"][0]["text"]


def test_cross_user_and_cross_base_rejected_before_model_call(api, indexed):
    client, model = api
    path, version = indexed
    thread = client.post(f"{path}/ask", json={"query": QUERY}).json()["thread_id"]
    model.reset_mock()
    other = create_base(client, "另一套资料")
    user = client.post("/api/v1/users", json={"username": "other", "display_name": "另一用户"})
    params = {"user_id": user.json()["id"]}
    assert client.get(BASES, params=params).json()["bases"] == []
    assert client.post(f"{path}/ask", params=params, json={"query": QUERY}).status_code == 404
    assert client.get(f"{CHAT}/{thread}/messages", params=params).status_code == 404
    for action in ("chunks", "download"):
        suffix = f"/versions/{version}/{action}"
        assert client.get(path + suffix, params=params).status_code == 404
        assert client.get(other + suffix).status_code == 404
    assert client.post(f"{other}/search", json={"query": QUERY}).json()["hits"] == []
    result = client.post(f"{other}/ask", json={"query": QUERY, "thread_id": thread})
    assert result.status_code == 409
    assert len(client.get(f"{CHAT}/{thread}/messages").json()["messages"]) == 2
    model.assert_not_awaited()


def test_evaluation_measures_retrieval_without_generation(api, indexed):
    client, model = api
    path, _ = indexed
    cases = [
        {"query": QUERY, "expected_filenames": [FILE, "缺失.txt"]},
        {"query": UNKNOWN, "expected_filenames": [FILE]},
        {"query": UNKNOWN, "expected_filenames": []},
        {"query": QUERY, "expected_filenames": []},
    ]
    report = client.post(f"{path}/evaluate", json={"cases": cases, "mode": "lexical"}).json()
    assert report["answerable_count"] == report["unanswerable_count"] == 2
    assert report["backends"] == {"sqlite_fts5": 4}
    assert all(row["backend"] == "sqlite_fts5" for row in report["results"])
    assert report["hit_rate"] == report["mrr"] == 0.5
    assert report["recall"] == 0.25 and report["full_recall_rate"] == 0
    assert report["rejection_accuracy"] == 0.5 and report["false_positive_count"] == 1
    assert report["results"][0]["missing_filenames"] == ["缺失.txt"]
    saved = client.get(f"{path}/evaluations").json()["evaluations"]
    assert saved[0]["id"] == report["id"] and saved[0]["result"]["results"] == report["results"]
    events = client.get(f"{path}/audit").json()["events"]
    assert events[0]["action"] == "evaluation"
    older = client.get(f"{path}/audit", params={"before": events[0]["id"]}).json()["events"]
    assert older == events[1:]
    model.assert_not_awaited()


def test_remove_base_requires_correct_name_keeps_saved_turn(api, indexed):
    client, _ = api
    path, version = indexed
    first = client.post(f"{path}/ask", json={"query": QUERY}).json()
    assert client.request("DELETE", path, json={"confirm_name": "运维"}).status_code == 409
    assert client.get(f"{path}/versions/{version}/download").content == CONTENT
    assert client.request("DELETE", path, json={"confirm_name": "运维资料"}).json() == {
        "deleted": True
    }
    assert client.get(BASES).json()["bases"] == []
    assert client.get(f"{path}/versions/{version}/download").status_code == 404
    history = client.get(f"{CHAT}/{first['thread_id']}/messages").json()["messages"]
    assert history[-1]["content"] == first["answer"]
    new = create_base(client, "运维资料")
    assert new != path and client.post(f"{new}/search", json={"query": QUERY}).json()["hits"] == []


def decision(action, **values):
    return SimpleNamespace(content=json.dumps({"action": action, **values}, ensure_ascii=False))


def draft(*, source=1, quote=QUOTE, text="最多重试三次。"):
    citation = {"source": source, "quote": quote}
    return decision("answer", claims=[{"text": text, "citations": [citation]}])


def ask_agentic(client, path, query=QUERY, **options):
    body = {"strategy": "agentic", "query": query, **options}
    response = client.post(f"{path}/ask", json=body)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["strategy"] == "agentic"
    assert result["trace"][-1]["stage"] == "finish"
    return result


def test_agentic_recovers_empty_recall_verifies_and_saves_turn(api, indexed):
    client, model = api
    path, version = indexed
    question = "同步作业失败最多还能再跑几回？"
    proposed = draft()
    model.side_effect = [decision("search", queries=[QUERY]), proposed, decision("supported")]
    result = ask_agentic(client, path, question)
    first, second, review = [json.loads(call.args[0][-1].content) for call in model.await_args_list]
    assert first["sources"] == [] and first["can_search"]
    assert second["tried_queries"] == [question, QUERY]
    assert QUOTE in second["sources"][0]["text"]
    assert review["draft"] == json.loads(proposed.content)
    assert review["sources"] == second["sources"]
    assert result["status"] == "answered" and result["grounded"]
    assert result["answer"] == "最多重试三次。 [1]"
    (source,) = result["sources"]
    assert source["version_id"] == version and source["quotes"] == [QUOTE]
    assert result["usage"] == {"model_calls": 3, "searches": 2, "rounds": 2}
    trace = result["trace"]
    assert [e["count"] for e in trace if e["stage"] == "retrieve"] == [0, 1]
    assert [e["stage"] for e in trace[-2:]] == ["verify", "finish"]
    assert all(e["ms"] >= 0 for e in trace)
    assert question not in json.dumps(trace, ensure_ascii=False)
    messages = client.get(f"{CHAT}/{result['thread_id']}/messages").json()["messages"]
    assert [m["content"] for m in messages] == [question, result["answer"]]
    saved = messages[-1]["metadata"]
    for key in (
        "kb_id",
        "strategy",
        "status",
        "backend",
        "sources",
        "grounded",
        "warning",
        "generation",
        "trace",
        "timings_ms",
        "usage",
    ):
        assert saved[key] == result[key]


def test_agentic_clarification_resumes_only_inside_its_knowledge_base(api, indexed):
    client, model = api
    path, _ = indexed
    clarification = "请补充任务的错误码？"
    model.side_effect = [
        decision("clarify", question=clarification),
        draft(),
        decision("supported"),
    ]
    first = ask_agentic(client, path, "任务重试上限是多少？")
    assert first["status"] == "clarify" and first["answer"] == clarification
    assert not first["grounded"] and not first["sources"]
    thread = first["thread_id"]
    other = create_base(client, "隔离库")
    body = {"strategy": "agentic", "query": "SYNC-317", "thread_id": thread}
    assert client.post(f"{other}/ask", json=body).status_code == 409
    assert model.await_count == 1
    second = ask_agentic(client, path, "SYNC-317", thread_id=thread)
    assert second["thread_id"] == thread and second["status"] == "answered"
    context = json.loads(model.await_args_list[1].args[0][-1].content)
    assert context["previous_clarification"] == clarification
    assert context["prior_questions"] == ["任务重试上限是多少？"]
    assert QUOTE in context["sources"][0]["text"]
    history = client.get(f"{CHAT}/{thread}/messages").json()["messages"]
    assert len(history) == 4 and history[1]["metadata"]["status"] == "clarify"


@pytest.mark.parametrize(
    ("invalid", "reason"),
    [
        (draft(source=2), "片段编号"),
        (draft(quote=QUOTE.replace("3 次", "9 次")), "连续原文"),
        (draft(text="重试三次 [9]"), "自行生成的引用编号"),
        (decision("tool_call", name="web_search", arguments={"query": QUERY}), "初次审查"),
        (decision("search", queries=[QUERY], tool="web_search"), "初次审查"),
    ],
    ids=["unknown-source", "fabrication", "forged-reference", "unknown-action", "extra-tool"],
)
def test_agentic_forbids_fake_evidence_and_unavailable_actions(api, indexed, invalid, reason):
    client, model = api
    path, _ = indexed
    model.return_value = invalid
    result = ask_agentic(client, path)
    model.assert_awaited_once()
    assert result["status"] == "degraded" and reason in result["warning"]
    assert not result["grounded"] and result["sources"] == []
    assert result["usage"]["searches"] == 1
    assert "三次" not in result["answer"] and "web_search" not in json.dumps(result)


@pytest.mark.parametrize("verdict", ["insufficient", "conflict"])
def test_agentic_valid_quote_does_not_override_rejected_conclusion(api, indexed, verdict):
    client, model = api
    path, _ = indexed
    unsupported = "允许重试三十次。"
    model.side_effect = [draft(text=unsupported), decision(verdict)]
    result = ask_agentic(client, path)
    assert model.await_count == 2
    assert result["status"] == verdict and not result["grounded"]
    assert result["sources"] == [] and result["trace"][-2]["stage"] == "verify"
    history = client.get(f"{CHAT}/{result['thread_id']}/messages").json()["messages"]
    assert history[-1]["metadata"]["status"] == verdict
    assert unsupported not in json.dumps([result, history], ensure_ascii=False)


def test_agentic_normalized_repeat_queries_stop_without_extra_calls(api, indexed):
    client, model = api
    path, _ = indexed
    model.return_value = decision("search", queries=[QUERY, "sync-317   重试上限"])
    result = ask_agentic(client, path)
    model.assert_awaited_once()
    assert result["status"] == "insufficient" and not result["grounded"]
    assert result["usage"] == {"model_calls": 1, "searches": 1, "rounds": 1}


def test_agentic_limits_new_query_fanout_when_model_keeps_searching(api, indexed):
    client, model = api
    path, _ = indexed
    model.side_effect = [
        decision("search", queries=["任务重试", "人工审核"]),
        decision("search", queries=["同步作业", "次数限制"]),
        decision("search", queries=["更多资料"]),
    ]
    result = ask_agentic(client, path)
    assert result["status"] == "insufficient" and not result["grounded"]
    assert model.await_count == 3
    assert json.loads(model.await_args.args[0][-1].content)["can_search"] is False
    assert result["usage"] == {"model_calls": 3, "searches": 5, "rounds": 3}


@pytest.mark.parametrize("strategy", ["agentic", "direct"])
def test_document_filters_remember_business_question_across_three_clarifications(
    api, indexed, strategy
):
    client, model = api
    path, _ = indexed
    doc = client.get(f"{path}/documents").json()["documents"][0]["id"]
    url = f"{path}/documents/{doc}/metadata"
    assert client.get(url).json()["revision"] == 0
    body = {"dimensions": {"地区": ["燕郊", "北京"], "渠道": ["直销"], "客户级别": ["星标"]}}
    saved = client.put(url, json=body).json()
    assert saved["revision"] == 1
    assert client.put(url, json=body).status_code == 409
    assert client.get(f"{path}/documents").json()["documents"][0]["metadata"] == saved
    thread = None

    def ask(query):
        response = client.post(
            f"{path}/ask", json={"strategy": strategy, "query": query, "thread_id": thread}
        )
        assert response.status_code == 200, response.text
        return response.json()

    for query, key in [(QUERY, "地区"), ("燕郊", "渠道"), ("直销", "客户级别")]:
        reply = ask(query)
        assert reply["status"] == "clarify" and key in reply["answer"]
        assert not reply["sources"] and not reply["grounded"]
        thread = reply["thread_id"]
        model.assert_not_awaited()
    if strategy == "agentic":
        model.side_effect = [draft(), decision("supported")]
    reply = ask("星标")
    assert reply["grounded"] and reply["sources"][0]["applicability"] == saved
    assert reply["scope"]["dimensions"] == {"地区": "燕郊", "渠道": "直销", "客户级别": "星标"}
    history = client.get(f"{CHAT}/{thread}/messages").json()["messages"]
    assert len(history) == 8 and history[-1]["metadata"]["scope"] == reply["scope"]
    assert "pending_scope" not in history[-1]["metadata"]


def test_revoke_knowledge_agent_preserves_manual_management_and_blocks_legacy_ask(api, indexed):
    client, model = api
    path, _ = indexed
    assert client.put(f"{path}/agent-access", json={"enabled": False}).json() == {
        "agent_enabled": False
    }
    assert not client.get(BASES).json()["bases"][0]["agent_enabled"]
    assert client.post(f"{path}/search", json={"query": QUERY}).json()["hits"]
    assert client.post(f"{path}/ask", json={"query": QUERY}).status_code == 403
    assert (
        client.post(f"{path}/ask", json={"query": QUERY, "strategy": "agentic"}).status_code == 403
    )
    model.assert_not_awaited()
    assert client.get(CHAT).json()["conversations"] == []


def test_agentic_rechecks_numeric_limit_even_after_model_approval(api, indexed):
    client, model = api
    path, _ = indexed
    model.side_effect = [draft(text="最多重试 30 次。"), decision("supported")]
    reply = ask_agentic(client, path)
    assert model.await_count == 2
    assert reply["status"] == "degraded" and reply["sources"] == []
    assert "30 次" not in reply["answer"] and "数值" in reply["warning"]
