"""库定义驱动的查询编译器。对比真实 FTS5 的命中、模型可见范围和会话恢复。"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import ValidationError

from mercury_agent.agent_definitions.models import KNOWLEDGE_AGENT
from mercury_agent.application.local_data import LocalDataService
from mercury_agent.knowledge import field_schema, metadata
from mercury_agent.knowledge.agent import KnowledgeAgent
from mercury_agent.knowledge.agentic import AgenticRun
from mercury_agent.knowledge.config import Identity, Problem
from mercury_agent.knowledge.field_schema import FieldDefinition, FieldSchema
from mercury_agent.knowledge.scope import QueryScope, plan
from mercury_agent.knowledge.self_query import (
    Predicate,
    ProposalSet,
    apply_proposals,
    compile_question,
)
from mercury_agent.knowledge.service import KnowledgeService
from mercury_agent.knowledge.vectors import KnowledgeVectors

USER = Identity("local-user")
ENV = FieldDefinition(
    name="运行环境",
    description="生产承载真实客户流量，测试用于内部演练。",
    values=["生产", "预发", "测试"],
    aliases={"生产": ["prod", "线上"], "测试": ["test", "测试环境"]},
)
PYTHON = FieldDefinition(name="Python 版本", kind="version", values=["3.9", "3.10", "3.11", "3.12"])
SIZE = FieldDefinition(name="节点数", kind="number", values=["1", "3", "5", "10"])
SCHEMA = FieldSchema(fields=[ENV, PYTHON, SIZE])
Q = "回滚窗口是多久？"


@pytest.mark.parametrize(
    "question,name,values",
    [
        ("ｐＲＯｄ 回滚", "运行环境", {"生产"}),
        ("不查生产，要测试环境", "运行环境", {"测试"}),
        ("线上或者测试环境", "运行环境", {"生产", "测试"}),
        ("节点数 3 到 5", "节点数", {"3", "5"}),
        ("3 到 5 个节点", "节点数", {"3", "5"}),
        ("3个节点以上", "节点数", {"3", "5", "10"}),
        ("5 台节点及以下", "节点数", {"1", "3", "5"}),
        ("节点数 3.0", "节点数", {"3"}),
        ("至少 5 个节点", "节点数", {"5", "10"}),
        ("Python 3.10 及以上", "Python 版本", {"3.10", "3.11", "3.12"}),
        ("Python 3.10 版本及以上", "Python 版本", {"3.10", "3.11", "3.12"}),
        ("Python版本低于3.10", "Python 版本", {"3.9"}),
        ("Python 版本大于 3.9 且小于3.12", "Python 版本", {"3.10", "3.11"}),
        ("Python 3.10.1以上", "Python 版本", {"3.11", "3.12"}),
        ("Python3.9到3.10", "Python 版本", {"3.9", "3.10"}),
        ("Python3.10或3.12", "Python 版本", {"3.10", "3.12"}),
    ],
)
def test_types_and_aliases(question, name, values):
    parsed = compile_question(SCHEMA, question, [])
    assert parsed.options == {name: values}
    assert not parsed.ambiguous


@pytest.mark.parametrize(
    "question",
    [
        "不查测试和生产",
        "除了生产",
        "线上还是测试",
        "Python 3.15",
        "Python 3.9且Python 3.10",
        "不含生产",
        "不选线上",
        "不适用于生产",
        "不包括生产",
        "不查运行环境：生产",
        "别查Python 3.10",
    ],
)
def test_ambiguity_instead_of_guessing(question):
    assert compile_question(SCHEMA, question, []).ambiguous


def test_shared_alias_requires_named_dimension():
    other = FieldDefinition(name="验收阶段", values=["线上", "线下"])
    schema = FieldSchema(fields=[ENV, other])
    assert compile_question(schema, "线上回滚", []).ambiguous
    assert compile_question(schema, "运行环境：线上回滚", []).options == {"运行环境": {"生产"}}
    assert compile_question(schema, "验收阶段是线上", []).options == {"验收阶段": {"线上"}}


@pytest.mark.parametrize(
    "question",
    ["支付 3.10 元", "默认版本是多少？", "订单123", "PROD-01", "截至2026-03-10 使用 3 台机器"],
)
def test_unrelated_codes_and_prices_are_not_user_conditions(question):
    assert not compile_question(SCHEMA, question, []).options


def predicate(name, op, *values):
    return Predicate(field=name, op=op, values=list(values))


@pytest.mark.parametrize(
    "term",
    [
        predicate("kb_id", "eq", "other"),
        predicate("运行环境", "gt", "生产"),
        predicate("节点数", "lt", "2 OR 1=1"),
        predicate("运行环境", "in", "生产", "外网"),
        predicate("Python 版本", "lte", "3.1beta"),
    ],
)
def test_unknown_names_operators_and_values_do_not_compile(term):
    with pytest.raises(Problem) as invalid:
        compile_question(SCHEMA, Q, [term])
    assert invalid.value.status == 422


def test_limits_are_typed():
    with pytest.raises(ValidationError):
        QueryScope.model_validate({"filters": [{"op": "raw", "field": "ID", "values": ["all"]}]})
    with pytest.raises(ValidationError):
        predicate("节点数", "gt", "1", "2")
    with pytest.raises(ValidationError):
        QueryScope.model_validate({"filters": [dict(field="节点数", op="in", values=[2])]})
    with pytest.raises(ValidationError):
        ProposalSet.model_validate({"filters": [], "sql": "SELECT *"})
    assert compile_question(SCHEMA, "测试", [predicate("运行环境", "eq", "生产")]).ambiguous


def test_pinned_business_context_preserves_other_fields_during_clarification():
    previous = QueryScope(
        dimensions={"运行环境": "测试"}, filters=[predicate("Python 版本", "gte", "3.10")]
    )
    current = QueryScope(dimensions={"运行环境": "生产"})
    merged = QueryScope.resume({"scope": previous.model_dump()}, current)
    assert merged.dimensions == current.dimensions
    assert merged.filters == previous.filters


def proposal(name="运行环境", value="生产", quote="真实客户在使用", op="eq"):
    return {"field": name, "values": [value], "op": op, "quote": quote}


@pytest.mark.parametrize(
    "bad",
    [
        proposal("kb", "其他库"),
        proposal(value="演示"),
        proposal(quote="从来没有说过"),
        proposal("节点数", "30", "至少3台", "gte"),
        proposal("节点数", "3", "至少3台", "lt"),
        proposal("节点数", "3", "3", "eq"),
        proposal(value="测试"),
        proposal(quote="至少3台"),
        proposal("Python 版本", "3.9", "真实客户在使用", "lt"),
    ],
)
def test_no_partial_acceptance_if_any_proposal_invalid(bad):
    compiled = compile_question(SCHEMA, Q, [])
    with pytest.raises(ValueError):
        apply_proposals(
            compiled,
            SCHEMA.fields,
            "真实客户在使用，至少3台",
            ProposalSet(filters=[proposal(), bad]),
        )
    assert not compiled.options and not compiled.clauses


@pytest.fixture
async def library(tmp_path):
    records = LocalDataService(tmp_path / "records.sqlite3")
    await records.initialize()
    model = SimpleNamespace(ainvoke=AsyncMock())
    vectors = Mock(spec=KnowledgeVectors, configured=False, fingerprint="local")
    svc = KnowledgeService(tmp_path / "knowledge.sqlite3", vectors, model)
    svc.db.initialize()
    kb = svc.db.create_base(USER, "版本说明")["id"]
    field_schema.update(svc.db, USER, kb, SCHEMA)
    docs = {}

    def add(label, env, versions, time, size=None):
        job = svc.upload(USER, kb, label + ".md", f"回滚窗口为 {time} 分钟。".encode())
        assert svc.indexer._claim() == job["id"]
        svc.indexer._process(job["id"])
        with svc.db.scope(USER, kb) as conn:
            key = conn.execute(
                "SELECT document_id FROM versions WHERE job_id=?", (job["id"],)
            ).fetchone()[0]
        dims = {"运行环境": [env], "Python 版本": versions}
        if size:
            dims["节点数"] = size
        metadata.update(svc.db, USER, kb, key, metadata.Metadata(dimensions=dims))
        docs[label] = key

    add("甲", "生产", ["3.9"], 37)
    add("乙", "生产", ["3.10", "3.11"], 52)
    add("丙", "测试", ["3.10"], 72)
    try:
        yield SimpleNamespace(
            kb=kb,
            docs=docs,
            svc=svc,
            model=model.ainvoke,
            records=records,
            agent=KnowledgeAgent(svc, records),
            add=add,
        )
    finally:
        svc.close()
    vectors.embed.assert_not_called()


def response(**data):
    return SimpleNamespace(content=json.dumps(data, ensure_ascii=False))


def draft():
    return response(
        action="answer",
        claims=[
            {
                "text": "回滚窗口为 52 分钟。",
                "citations": [{"source": 1, "quote": "回滚窗口为 52 分钟。"}],
            }
        ],
    )


def payload(call):
    return json.loads(call.args[0][-1].content)


async def test_explicit_and_natural_filters_share_same_intersection(library):
    lib = library
    natural = plan(lib.svc.db, USER, lib.kb, "线上 Python 3.10及以上，" + Q)
    explicit = plan(
        lib.svc.db,
        USER,
        lib.kb,
        Q,
        QueryScope(
            dimensions={"运行环境": "生产"}, filters=[predicate("Python 版本", "gte", "3.10")]
        ),
    )
    assert natural.allowed == explicit.allowed == {lib.docs["乙"]}
    assert natural.scope == explicit.scope
    assert natural.details()["query_plan"]["eligible_documents"] == 1
    lib.add("双边", "生产", ["3.9", "3.12"], 64)
    bounded = plan(lib.svc.db, USER, lib.kb, "线上 Python 3.10到3.11 的回滚窗口")
    assert bounded.allowed == {lib.docs["乙"]}


async def test_schema_without_tags_does_not_discard_lexical_keywords(library):
    lib = library
    kb = lib.svc.db.create_base(USER, "原文中的版本号")["id"]
    field_schema.update(lib.svc.db, USER, kb, SCHEMA)
    question = "Python 3.10 回滚"
    assert plan(lib.svc.db, USER, kb, question).retrieval_text(question) == question


async def test_catalog_only_dimensions_can_be_used_as_explicit_filters_without_prompting(library):
    lib = library
    catalog_env = ENV.model_copy(update={"catalog_only": True, "required": True})
    field_schema.update(
        lib.svc.db, USER, lib.kb, FieldSchema(revision=1, fields=[catalog_env, PYTHON, SIZE])
    )
    selected = plan(lib.svc.db, USER, lib.kb, "测试 Python 3.10 " + Q)
    assert selected.allowed == {lib.docs["乙"], lib.docs["丙"]}
    assert selected.compiled.pending(selected.active_fields()) == []
    assert not selected.clarification([{"doc_id": lib.docs["乙"]}])
    explicit = plan(
        lib.svc.db, USER, lib.kb, "Python 3.10 " + Q, QueryScope(dimensions={"运行环境": "生产"})
    )
    assert explicit.allowed == {lib.docs["乙"]}


async def test_scope_clarifies_only_the_conflicting_field(library):
    lib = library
    first = await lib.agent.ask(
        user_id=USER.user_id,
        kb=lib.kb,
        message="测试 Python 3.10，" + Q,
        thread_id=None,
        scope=QueryScope(dimensions={"运行环境": "生产"}),
    )
    assert first["status"] == "clarify"
    assert first["scope"]["dimensions"] == {"Python 版本": "3.10"}
    lib.model.assert_not_awaited()
    lib.model.side_effect = [draft(), response(action="supported")]
    second = await lib.agent.ask(
        user_id=USER.user_id, kb=lib.kb, message="线上", thread_id=first["thread_id"]
    )
    assert second["status"] == "answered" and second["scope"]["dimensions"]["运行环境"] == "生产"
    assert [s["filename"] for s in second["sources"]] == ["乙.md"]


@pytest.mark.parametrize("strategy", ["direct", "agentic"])
async def test_revision_change_rejects_pending_even_if_schema_cleared(library, strategy):
    lib = library
    lib.model.return_value = response(filters=[])
    first = await lib.agent.ask(
        user_id=USER.user_id,
        kb=lib.kb,
        message="Python 3.10，" + Q,
        thread_id=None,
        strategy=strategy,
    )
    assert first["status"] == "clarify"
    field_schema.update(lib.svc.db, USER, lib.kb, FieldSchema(revision=1, fields=[]))
    with pytest.raises(Problem) as err:
        await lib.agent.ask(
            user_id=USER.user_id,
            kb=lib.kb,
            message="线上",
            thread_id=first["thread_id"],
            strategy=strategy,
        )
    assert err.value.code == "field_schema_changed"


async def test_exact_bindings_do_not_consume_extra_model_call(library):
    lib = library
    lib.model.side_effect = [draft(), response(action="supported")]
    result = await AgenticRun(lib.svc, USER, lib.kb, "线上 Python 3.10及以上，" + Q, []).run()
    assert result["grounded"] and result["usage"]["model_calls"] == 2
    assert result["query_plan"]["schema_revision"] == 1
    assert {c["origin"] for c in result["query_plan"]["filters"]} == {"rule"}
    for call in lib.model.await_args_list:
        data = payload(call)
        assert "3.10" not in data["tried_queries"][0]
        assert [h["filename"] for h in data["sources"]] == ["乙.md"]


async def test_semantic_projection_is_applied_before_first_and_followup_retrieval(library):
    lib = library
    lib.model.side_effect = [
        response(filters=[proposal()]),
        response(action="search", queries=["回滚窗口 分钟"]),
        draft(),
        response(action="supported"),
    ]
    reply = await lib.agent.ask(
        user_id=USER.user_id,
        kb=lib.kb,
        message="真实客户在使用的 Python 3.10，" + Q,
        thread_id=None,
    )
    assert reply["status"] == "answered"
    assert reply["usage"]["model_calls"] == 4 and reply["usage"]["searches"] == 2
    assert reply["scope"]["dimensions"] == {"运行环境": "生产", "Python 版本": "3.10"}
    assert reply["query_plan"]["eligible_documents"] == 1
    first, *rest = lib.model.await_args_list
    assert set(payload(first)) == {"fields", "question"}
    assert payload(first)["fields"] == [ENV.model_dump()]
    assert any(c["origin"] == "model" for c in reply["query_plan"]["filters"])
    assert all([s["filename"] for s in payload(c)["sources"]] == ["乙.md"] for c in rest)
    history = await lib.records.list_messages(reply["thread_id"], user_id=USER.user_id)
    assert history[-1]["metadata"]["query_plan"] == reply["query_plan"]


async def test_condition_reply_keeps_range_and_original_subject(library):
    lib = library
    lib.model.side_effect = [response(filters=[]), draft(), response(action="supported")]
    first = await lib.agent.ask(
        user_id=USER.user_id, kb=lib.kb, message="Python 3.10及以上，" + Q, thread_id=None
    )
    assert first["status"] == "clarify" and "运行环境" in first["answer"]
    reply = await lib.agent.ask(
        user_id=USER.user_id, kb=lib.kb, message="线上", thread_id=first["thread_id"]
    )
    assert reply["status"] == "answered" and reply["scope"]["filters"] == first["scope"]["filters"]
    assert [s["filename"] for s in reply["sources"]] == ["乙.md"]


async def test_fabricated_filter_clarifies_without_publishing_draft(library):
    lib = library
    lib.model.return_value = response(filters=[proposal(quote="根本没有说")])
    reply = await AgenticRun(lib.svc, USER, lib.kb, Q, []).run()
    assert reply["status"] == "clarify" and not reply["grounded"] and reply["warning"]
    lib.model.assert_awaited_once()
    assert not reply["query_plan"]["filters"]


async def test_revoke_between_model_inference_and_search(library):
    lib = library

    def revoke(messages):
        lib.svc.db.set_agent_access(USER, lib.kb, KNOWLEDGE_AGENT, False)
        return response(filters=[])

    lib.model.side_effect = revoke
    run = AgenticRun(lib.svc, USER, lib.kb, Q, [])
    with pytest.raises(Problem) as error:
        await run.run()
    assert error.value.code == "agent_forbidden"
    assert run.queries == []
