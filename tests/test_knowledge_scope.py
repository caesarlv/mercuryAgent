"""在临时 SQLite 验证从文档适用条件、授权、召回到问答证据的全链路。"""

import json
from datetime import datetime
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from pydantic import ValidationError

from mercury_agent.agent_definitions.models import KNOWLEDGE_AGENT
from mercury_agent.knowledge import metadata, scope
from mercury_agent.knowledge.agentic import AgenticRun
from mercury_agent.knowledge.config import Identity, Problem
from mercury_agent.knowledge.metadata import Metadata
from mercury_agent.knowledge.scope import QueryScope, plan
from mercury_agent.knowledge.service import KnowledgeService
from mercury_agent.knowledge.vectors import KnowledgeVectors

OWNER = Identity("owner")
QUERY = "展位入场核验清单"


@pytest.fixture
def library(tmp_path):
    vectors = Mock(spec=KnowledgeVectors, fingerprint="scope-test")
    vectors.available.return_value = True
    vectors.embed.return_value = [1.0, 0.1]
    invoke = AsyncMock()
    service = KnowledgeService(tmp_path / "scope.sqlite3", vectors, SimpleNamespace(ainvoke=invoke))
    db = service.db
    db.initialize()
    kb = db.create_base(OWNER, "规则", semantic=False)["id"]

    def publish(name, *, base=kb, text=None, pending=False, **fields):
        job = service.upload(
            OWNER, base, name + ".md", (text or QUERY + "，" + name + "。").encode()
        )
        if not pending:
            assert service.indexer._claim() == job["id"]
            service.indexer._process(job["id"])
        if fields:
            metadata.update(db, OWNER, base, job["doc_id"], Metadata(**fields))
        return job["doc_id"]

    def retrieve(selected, question=QUERY, base=kb):
        result = service.search(
            OWNER,
            base,
            question,
            allowed_docs=selected.allowed,
            mode="hybrid" if selected.semantic else "lexical",
        )
        assert result["generation"] == selected.generation
        selected.annotate(result["hits"])
        return {hit["doc_id"]: hit for hit in result["hits"]}

    try:
        yield SimpleNamespace(
            db=db,
            kb=kb,
            svc=service,
            publish=publish,
            retrieve=retrieve,
            invoke=invoke,
            vectors=vectors,
        )
    finally:
        service.close()


def test_plain_and_pending_documents_do_not_impose_unrelated_conditions(library):
    lib = library
    plain = lib.publish("资料")
    lib.publish("待发布", pending=True, dimensions={"场站": ["北砚仓"]})
    selected = plan(lib.db, OWNER, lib.kb, QUERY)
    assert selected.allowed is None and selected.rules == {}
    assert not selected.clarification(list(lib.retrieve(selected).values()))
    assert set(lib.retrieve(selected)) == {plain}
    with pytest.raises(Problem) as unknown:
        plan(lib.db, OWNER, lib.kb, QUERY, QueryScope(dimensions={"场站": "北砚仓"}))
    assert (unknown.value.status, unknown.value.code) == (422, "invalid_scope")


def test_dimensions_are_conjunctive_but_per_dimension_choices_and_unrestricted_docs_remain(library):
    lib = library
    unrestricted = lib.publish("通用")
    joint = lib.publish("多地办理", dimensions={"场站": ["北砚仓", "南汀仓"], "渠道": ["联营"]})
    one = lib.publish("场站专用", dimensions={"场站": ["北砚仓"]})
    lib.publish("直营办理", dimensions={"场站": ["北砚仓"], "渠道": ["直营"]})
    lib.publish("异地办理", dimensions={"场站": ["南汀仓"], "渠道": ["联营"]})
    manual = QueryScope(dimensions={" 渠道 ": " 联营 "})
    selected = plan(lib.db, OWNER, lib.kb, "在北砚仓办理，" + QUERY, manual)
    assert manual.dimensions == {"渠道": "联营"}
    assert selected.scope.dimensions == {"渠道": "联营", "场站": "北砚仓"}
    hits = lib.retrieve(selected)
    assert set(hits) == selected.allowed == {unrestricted, joint, one}
    assert "applicability" not in hits[unrestricted]
    assert hits[joint]["applicability"]["dimensions"]["场站"] == ["北砚仓", "南汀仓"]
    assert selected.clarification(list(hits.values())) == ""


def test_explicit_policy_days_are_inclusive_and_event_days_do_not_set_policy_date(
    library, monkeypatch
):
    lib = library

    class Clock:
        @staticmethod
        def now(tz):
            assert tz.key == "Asia/Shanghai"
            return datetime(2032, 2, 29, 0, 1, tzinfo=tz)

    monkeypatch.setattr(scope, "datetime", Clock)
    old = lib.publish("旧", valid_to="2032-02-28")
    leap = lib.publish("当日", valid_from="2032-02-29", valid_to="2032-02-29")
    new = lib.publish("新", valid_from="2032-03-01")
    for question, expected in [
        ("截至2032年2月28日", old),
        ("按2032/2/28的规则查询", old),
        ("截止到2032-03-01", new),
        ("按2032年3月1日当日的口径", new),
        ("按2032年2月28日首次确认的原单，今天怎么办？", leap),
        ("按2032年2月28日申请的单据，今天怎么办？", leap),
        ("按2032年2月28日提交的单据，截至2032-03-01怎么办？", new),
        ("2032年3月1日开场，今天的政策是什么？", leap),
    ]:
        selected = plan(lib.db, OWNER, lib.kb, question)
        assert set(lib.retrieve(selected)) == selected.allowed == {expected}
    manual = plan(lib.db, OWNER, lib.kb, QUERY, QueryScope(as_of="2032-03-01"))
    assert manual.allowed == {new}
    with pytest.raises(Problem) as bad:
        plan(lib.db, OWNER, lib.kb, "截至2031年2月29日")
    assert (bad.value.status, bad.value.code) == (422, "invalid_day")
    with pytest.raises(ValidationError):
        QueryScope(as_of="2031-02-29")


def test_overlapping_names_resolve_only_if_the_short_name_is_not_independently_mentioned(library):
    lib = library
    lib.publish("总仓", dimensions={"场站": ["北砚仓"]})
    east = lib.publish("东区", dimensions={"场站": ["北砚仓东区"]})
    assert plan(lib.db, OWNER, lib.kb, "请查北砚仓东区").allowed == {east}
    for query in ("北砚仓和北砚仓东区", "北砚仓东区与北砚仓"):
        selected = plan(lib.db, OWNER, lib.kb, query)
        assert "场站" in selected.ambiguous and not selected.allowed
    assert scope._matched("资料编号AX-421", {"AX-42", "AX-421"}) == {"AX-421"}
    assert scope._matched("资料编号AX-421-1", {"AX-42", "AX-421"}) == set()


def test_negation_never_selects_a_rejected_subject_or_explicit_conflict(library):
    lib = library
    lib.publish("京", dimensions={"城市": ["北京"]})
    sh = lib.publish("沪", dimensions={"城市": ["上海"]})
    for query in ("不是北京，是上海", "查上海而非北京", "北京除外，只看上海"):
        selected = plan(lib.db, OWNER, lib.kb, query)
        assert selected.scope.dimensions == {"城市": "上海"}
        assert set(lib.retrieve(selected)) == {sh}
    for query, scope_value in [
        ("不是北京", None),
        ("北京以外", None),
        ("排除北京、上海", None),
        ("北京与上海以外", None),
        ("不要查北京", None),
        ("不是北京，是上海", QueryScope(dimensions={"城市": "北京"})),
        ("上海", QueryScope(dimensions={"城市": "北京"})),
    ]:
        selected = plan(lib.db, OWNER, lib.kb, query, scope_value)
        assert "城市" in selected.ambiguous and selected.allowed == frozenset()
        assert lib.retrieve(selected) == {}


def test_inference_cannot_bypass_query_dimension_limit(library):
    lib = library
    first = {f"维度{i}": [f"地区{i:02}"] for i in range(16)}
    lib.publish("甲", dimensions=first)
    lib.publish("乙", dimensions={"来源": ["专项"]})
    terms = "、".join(v[0] for v in first.values())
    assert len(plan(lib.db, OWNER, lib.kb, terms).scope.dimensions) == 16
    with pytest.raises(Problem) as overflow:
        plan(lib.db, OWNER, lib.kb, terms + "、专项")
    assert (overflow.value.status, overflow.value.code) == (422, "invalid_scope")
    with pytest.raises(Problem):
        plan(
            lib.db,
            OWNER,
            lib.kb,
            "专项",
            QueryScope(dimensions={k: v[0] for k, v in first.items()}),
        )


def test_user_authorization_precedes_metadata_and_agent_access_is_separate(library):
    lib = library
    doc = lib.publish("标签", dimensions={"渠道": ["联营"]})
    lib.db.set_agent_access(OWNER, lib.kb, KNOWLEDGE_AGENT, False)
    with pytest.raises(Problem) as refused:
        plan(lib.db, OWNER, lib.kb, QUERY)
    assert (refused.value.status, refused.value.code) == (403, "agent_forbidden")
    for agent in (False, True):
        with pytest.raises(Problem) as unknown:
            plan(
                lib.db,
                Identity("outside", role="admin"),
                lib.kb,
                QUERY,
                QueryScope(dimensions={"无效": "标签"}),
                agent=agent,
            )
        assert unknown.value.status == 404
    manual = plan(lib.db, OWNER, lib.kb, "联营", agent=False)
    assert set(lib.retrieve(manual)) == {doc}


async def test_only_relevant_metadata_is_requested_before_calling_the_model(library):
    lib = library
    lib.publish("门店", dimensions={"渠道": ["直营", "联营"]})
    lib.publish("无关", text="软件证书在月底更新。", dimensions={"系统": ["本地"]})
    lib.publish("过期", dimensions={"渠道": ["直供"]}, valid_to="2001-02-01")
    result = await AgenticRun(
        lib.svc, OWNER, lib.kb, QUERY, [], scope=QueryScope(as_of="2030-01-01")
    ).run()
    assert result["status"] == "clarify" and "渠道" in result["answer"]
    assert "联营" in result["answer"] and "直营" in result["answer"]
    assert "系统" not in result["answer"] and "直供" not in result["answer"]
    lib.invoke.assert_not_awaited()


async def test_native_preselection_is_kept_through_agent_retrieval_and_model_payload(library):
    lib = library
    kb = lib.db.create_base(OWNER, "原生", semantic=True)["id"]
    doc = lib.publish("授权档", base=kb, dimensions={"场站": ["南汀仓"]})
    lib.publish("非适用档", base=kb, dimensions={"场站": ["北砚仓"]})
    with lib.db.scope(OWNER, kb) as conn:
        rows = conn.execute(
            """SELECT d.id, v.job_id, c.chunk_id FROM documents d
               JOIN versions v ON v.document_id=d.id JOIN chunks c ON c.job_id=v.job_id
               WHERE d.kb_id=?""",
            (kb,),
        ).fetchall()
    expected = next(r[1] for r in rows if r[0] == doc)
    lib.vectors.hybrid.return_value = [(r[2], 2 / 33) for r in rows]
    lib.invoke.side_effect = [
        SimpleNamespace(content='{"action":"search","queries":["核验清单"]}'),
        SimpleNamespace(content='{"action":"insufficient"}'),
    ]
    result = await AgenticRun(lib.svc, OWNER, kb, "南汀仓的" + QUERY, []).run()
    assert result["status"] == "insufficient" and result["usage"]["searches"] == 2
    assert [c.args[:2] for c in lib.vectors.hybrid.call_args_list] == [(kb, [expected])] * 2
    for call in lib.invoke.await_args_list:
        data = json.loads(call.args[0][-1].content)
        assert [s["filename"] for s in data["sources"]] == ["授权档.md"]
        assert data["scope"]["dimensions"] == {"场站": "南汀仓"}
