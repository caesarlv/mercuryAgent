"""真实临时索引与可控的模型响应，覆盖 AgenticRun 的澄清、复核和终止边界。"""

import asyncio
import json
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from mercury_agent.knowledge import agentic
from mercury_agent.knowledge.agentic import AgenticRun
from mercury_agent.knowledge.config import Identity, Problem
from mercury_agent.knowledge.service import KnowledgeService
from mercury_agent.knowledge.vectors import KnowledgeVectors

USER = Identity("owner")
QUESTION = "灰鹭改档最多几次？"
EDITIONS = """# 排期
## 灰鹭改档 · 春季版
原单首次确认早于2026年7月15日09:00的，适用灰鹭改档春季版。每单最多一次。
## 灰鹭改档 · 夏季版
原单首次确认在2026年7月15日09:00整或之后的，适用灰鹭改档夏季版。每单最多两次。"""
RULE = "落款复核需要两份清单。"
ASK = "落款复核需要几份清单？"


def response(action, **fields):
    return SimpleNamespace(content=json.dumps(dict(action=action, **fields), ensure_ascii=False))


def payload(messages):
    return json.loads(messages[-1].content)


def draft(messages, quote, text=None):
    source = next(r["source"] for r in payload(messages)["sources"] if quote in r["text"])
    citation = {"source": source, "quote": quote}
    return response("answer", claims=[dict(text=text or quote, citations=[citation])])


@pytest.fixture
def library(tmp_path):
    vectors = Mock(spec=KnowledgeVectors, fingerprint="local", configured=False)
    vectors.available.return_value = False
    invoke = AsyncMock()
    service = KnowledgeService(tmp_path / "kb.sqlite3", vectors, SimpleNamespace(ainvoke=invoke))
    service.db.initialize()
    kb = service.db.create_base(USER, "临时样例")["id"]

    def add(text, filename="规则.md"):
        job = service.upload(USER, kb, filename, text.encode())
        assert service.indexer._claim() == job["id"]
        service.indexer._process(job["id"])
        with service.db.scope(USER, kb) as db:
            assert (
                db.execute("SELECT status FROM versions WHERE job_id=?", (job["id"],)).fetchone()[0]
                == "ready"
            )

    def turn(question=ASK, history=(), clarification=""):
        return AgenticRun(service, USER, kb, question, list(history), clarification)

    try:
        yield SimpleNamespace(service=service, kb=kb, invoke=invoke, add=add, turn=turn)
    finally:
        service.close()
    vectors.embed.assert_not_called()
    vectors.upsert.assert_not_called()


async def test_graph_evidence_is_merged_into_agentic_sources(tmp_path):
    """图谱命中关系对应的原文切片进入证据池，普通检索没有命中时仍可被引用。"""
    from test_knowledge_graph import FakeGraphiti

    vectors = Mock(spec=KnowledgeVectors, fingerprint="local", configured=False)
    vectors.available.return_value = False
    graph = FakeGraphiti()
    invoke = AsyncMock()
    service = KnowledgeService(
        tmp_path / "kb.sqlite3", vectors, SimpleNamespace(ainvoke=invoke), graph
    )
    service.db.initialize()
    kb = service.db.create_base(USER, "临时样例")["id"]
    job = service.upload(USER, kb, "值班表.md", "林晓负责维护支付网关。".encode())
    assert service.indexer._claim() == job["id"]
    service.indexer._process(job["id"])
    with service.db.connect() as conn:
        episodes = [
            row[0]
            for row in conn.execute(
                "SELECT episode_uuid FROM graph_episodes WHERE job_id=?", (job["id"],)
            )
        ]
    graph.results = [
        {
            "edges": [
                {
                    "fact": "林晓维护支付网关",
                    "relation": "维护",
                    "source": "林晓",
                    "target": "支付网关",
                    "episodes": episodes,
                }
            ],
            "nodes": ["林晓", "支付网关"],
        }
    ]
    invoke.side_effect = lambda messages: (
        response("supported")
        if "draft" in payload(messages)
        else draft(messages, "林晓负责维护支付网关。")
    )
    try:
        reply = await AgenticRun(service, USER, kb, "接口故障找谁", [], "").run()
    finally:
        service.close()
    assert reply["status"] == "answered"
    data = payload(invoke.await_args.args[0])
    assert any(s["filename"] == "值班表.md" for s in data["sources"])


async def test_clarify_then_day_then_clock_keeps_topic_and_only_applicable_sources(library):
    lib = library
    lib.add(EDITIONS)
    first = await lib.turn(QUESTION).run()
    assert first["status"] == "clarify" and "首次确认" in first["answer"]
    day = "2026年7月15日"
    second = await lib.turn(day, [QUESTION], first["answer"]).run()
    assert second["status"] == "clarify" and "时刻" in second["answer"]
    lib.invoke.assert_not_awaited()
    lib.invoke.side_effect = lambda messages: (
        response("supported") if "draft" in payload(messages) else draft(messages, "每单最多两次。")
    )
    run = lib.turn("09:00", [QUESTION, day], second["answer"])
    reply = await run.run()
    assert reply["status"] == "answered" and QUESTION in run.query
    assert reply["usage"]["model_calls"] == 2
    for call in lib.invoke.await_args_list:
        data = payload(call.args[0])
        assert data["question"] == "09:00" and data["prior_questions"] == [QUESTION, day]
        assert [s["section"].split(" · ")[-1] for s in data["sources"]] == ["夏季版"]


async def test_switch_topic_after_clarification_does_not_resend_previous_question(library):
    lib = library
    lib.add(EDITIONS)
    lib.add(RULE, "复核.md")
    pending = await lib.turn(QUESTION).run()
    assert pending["status"] == "clarify"
    lib.invoke.return_value = response("insufficient")
    run = lib.turn(ASK, [QUESTION], pending["answer"])
    reply = await run.run()
    assert reply["status"] == "insufficient" and run.queries == [ASK]
    data = payload(lib.invoke.await_args.args[0])
    assert data["prior_questions"] == [] and data["previous_clarification"] == ""
    assert data["sources"][0]["text"] == RULE


async def test_document_scope_is_added_to_verification_draft_without_cross_file_leak(library):
    lib = library
    scope = "本手册仅适用于纸鸢商户。"
    lib.add(f"# 落款\n## 适用范围\n{scope}\n## 规则\n{RULE}", "纸鸢.md")
    lib.add(
        "# 落款\n## 适用范围\n本手册仅适用于金箔商户。\n## 规则\n落款复核需要三份清单。", "金箔.md"
    )
    lib.invoke.side_effect = lambda messages: (
        response("supported") if "draft" in payload(messages) else draft(messages, RULE)
    )
    result = await lib.turn("纸鸢商户" + ASK).run()
    assert result["status"] == "answered"
    verify = payload(lib.invoke.await_args.args[0])
    assert {r["filename"] for r in verify["sources"]} == {"纸鸢.md", "金箔.md"}
    refs = verify["draft"]["claims"][0]["citations"]
    assert [c["quote"] for c in refs] == [RULE, scope]
    assert all(verify["sources"][c["source"] - 1]["filename"] == "纸鸢.md" for c in refs)
    assert [s["quotes"] for s in result["sources"]] == [[RULE], [scope]]


async def test_pdf_verification_receives_verbatim_extracted_text(library):
    lib = library
    raw = "团队擅⻓ AI 应⽤⼯程和模型评审。"
    lib.add(raw)
    with lib.service.db.scope(USER, lib.kb, write=True) as db:
        db.execute("UPDATE documents SET filename='经验.pdf' WHERE kb_id=?", (lib.kb,))
    lib.invoke.side_effect = [
        response(
            "answer",
            claims=[
                {
                    "text": "团队有 AI 应用工程经验。",
                    "citations": [{"source": 1, "quote": "AI 应用工程和模型评审。"}],
                }
            ],
        ),
        response("supported"),
    ]
    result = await lib.turn("团队模型评审经验").run()
    assert result["status"] == "answered"
    draft = payload(lib.invoke.await_args.args[0])["draft"]
    assert draft["claims"][0]["citations"][0]["quote"] == "AI 应⽤⼯程和模型评审。"
    assert result["sources"][0]["quotes"] == ["AI 应⽤⼯程和模型评审。"]


@pytest.mark.parametrize("change_on", ["review", "verify"])
async def test_draft_cannot_be_published_after_generation_change(library, change_on):
    lib = library
    lib.add(RULE)

    def change(messages):
        verifying = "draft" in payload(messages)
        if verifying == (change_on == "verify"):
            lib.add("新版本，原有规则作废。")
        return response("supported") if verifying else draft(messages, RULE)

    lib.invoke.side_effect = change
    with pytest.raises(Problem) as changed:
        reply = await lib.turn().run()
        lib.service.verify_and_record(USER, lib.kb, ASK, reply["generation"], reply)
    assert changed.value.status == 409 and changed.value.code == "index_changed"
    assert lib.invoke.await_count == (1 if change_on == "review" else 2)
    with lib.service.db.scope(USER, lib.kb) as db:
        assert db.execute("SELECT COUNT(*) FROM answers").fetchone()[0] == 0


async def test_verifier_can_retrieve_then_require_another_review_and_verification(library):
    lib = library
    lib.add(RULE)
    extra = "特批通道改用电子签章。"
    lib.add(extra, "特殊.md")
    calls = []

    def decide(messages):
        data = payload(messages)
        calls.append(data)
        if len(calls) == 1:
            return draft(messages, RULE, "尚未复核的结论")
        if len(calls) == 2:
            return response("search", queries=["特批通道"])
        if len(calls) == 3:
            return draft(messages, extra)
        return response("supported")

    lib.invoke.side_effect = decide
    response_data = await lib.turn().run()
    assert ["draft" in data for data in calls] == [False, True, False, True]
    assert calls[0]["tried_queries"] == [ASK] and calls[2]["tried_queries"] == [ASK, "特批通道"]
    assert not any(extra in s["text"] for s in calls[0]["sources"])
    assert {s["text"] for s in calls[2]["sources"]} == {extra, RULE}
    assert response_data["status"] == "answered" and "尚未复核" not in response_data["answer"]
    assert response_data["sources"][0]["quotes"] == [extra]
    assert response_data["usage"]["rounds"] == 2


async def test_call_budget_never_publishes_unverified_draft(library, monkeypatch):
    library.add(RULE)
    monkeypatch.setattr(agentic, "MAX_CALLS", 1)
    library.invoke.side_effect = lambda messages: draft(messages, RULE)
    result = await library.turn().run()
    assert result["usage"]["model_calls"] == 1
    assert not result["grounded"] and not result["sources"] and RULE not in result["answer"]


async def test_wall_clock_budget_returns_degraded_not_partial_answer(library, monkeypatch):
    library.add(RULE)
    monkeypatch.setattr(agentic, "MAX_SECONDS", 0)
    result = await library.turn().run()
    assert result["status"] == "degraded" and not result["sources"]
    assert "时限" in result["warning"]
    library.invoke.assert_not_awaited()


async def test_cancel_in_flight_model_and_reuse_same_thread(library):
    lib = library
    lib.add(RULE)
    started, stopped = asyncio.Event(), asyncio.Event()

    async def block(messages):
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            stopped.set()

    async def run():
        with lib.service.question_slot(USER, "thread"):
            return await lib.turn().run()

    lib.invoke.side_effect = block
    task = asyncio.create_task(run())
    try:
        await asyncio.wait_for(started.wait(), timeout=3)
        with pytest.raises(Problem) as busy:
            await run()
        assert busy.value.status == 409 and busy.value.code == "turn_busy"
        with lib.service.question_slot(Identity("other"), "thread"):
            pass
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert stopped.is_set()
    lib.invoke.side_effect = None
    lib.invoke.return_value = response("insufficient")
    assert (await run())["status"] == "insufficient"


def test_question_slot_capacity_resets_after_exceptions(library):
    service = library.service
    with ExitStack() as stack:
        for _ in range(6):
            stack.enter_context(service.question_slot(USER, None))
        with pytest.raises(Problem) as exc, service.question_slot(USER, "full"):
            pytest.fail("超过容量不应执行问答")
        assert exc.value.status == 429 and exc.value.code == "busy"
    with pytest.raises(RuntimeError), service.question_slot(USER, "full"):
        raise RuntimeError
    with service.question_slot(USER, "full"):
        pass
