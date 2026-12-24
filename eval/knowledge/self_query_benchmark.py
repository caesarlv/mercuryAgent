"""真实模型回归。仅处理本文件的合成手册，--hybrid 会额外调用方舟和本机临时集合。"""

import argparse
import asyncio
import json
import re
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from mercury_agent.agent_definitions import load_agent_definitions
from mercury_agent.agent_definitions.models import KNOWLEDGE_AGENT
from mercury_agent.application.local_data import LocalDataService
from mercury_agent.application.services import AgentService
from mercury_agent.core.config import Settings
from mercury_agent.infra.runtime import _create_chat_model
from mercury_agent.knowledge import discovery, extraction, field_schema, metadata, sections
from mercury_agent.knowledge.agent import KnowledgeAgent
from mercury_agent.knowledge.config import Identity
from mercury_agent.knowledge.scope import QueryScope, plan
from mercury_agent.knowledge.service import KnowledgeService
from mercury_agent.knowledge.vectors import KnowledgeVectors

if __package__:
    from .native_benchmark import URI, temporary_store
else:
    from native_benchmark import URI, temporary_store

ACTOR = Identity("synthetic-self-query")
ENV, PY = "运行环境", "Python 版本"
SCHEMA = field_schema.FieldSchema(
    fields=[
        {
            "name": ENV,
            "description": "生产承载真实客户流量，测试用于内部演练。",
            "values": ["生产", "测试"],
            "aliases": {"生产": ["prod", "线上"], "测试": ["test"]},
        },
        {"name": PY, "kind": "version", "values": ["3.9", "3.10", "3.11"]},
    ]
)
# 3.9 会排在 3.10 的字典序和小数序之后，用它检查版本比较是否按段执行。
MANUALS = [
    ("甲.md", "本手册仅适用于线上集群。", "生产", ["3.10", "3.11"], "47"),
    ("乙.md", "运行环境：生产", "生产", ["3.9"], "13"),
    ("丙.md", "运行环境：测试", "测试", ["3.10", "3.11"], "26"),
]
QUESTION = "夜航集群回滚后要连续观察多少分钟才能恢复流量？"


def report(ok, **row):
    print(json.dumps({"pass": ok, **row}, ensure_ascii=False), flush=True)
    return ok


async def prepare(service, kb):
    revision = field_schema.update(service.db, ACTOR, kb, SCHEMA)["revision"]
    chunks = {}
    for name, scope, env, versions, minutes in MANUALS:
        text = (
            f"# 夜航集群回滚手册\n## 适用范围\n{scope}\nPython 版本：{'、'.join(versions)}\n"
            f"## 恢复流量\n夜航集群回滚后必须连续观察 {minutes} 分钟，才能恢复流量。"
        )
        job = service.upload(ACTOR, kb, name, text.encode())
        if service.indexer._claim() != job["id"]:
            raise RuntimeError("临时索引任务异常。")
        service.indexer._process(job["id"])
        doc = job["doc_id"]
        with service.db.scope(ACTOR, kb) as db:
            rows = db.execute(
                """SELECT chunk_id,job_id version_id,position-1 ordinal,section,text
                   FROM chunks WHERE job_id=?""",
                (job["id"],),
            )
            chunks.update({r["chunk_id"]: dict(r, minutes=minutes) for r in rows})
        before = metadata.read(service.db, ACTOR, kb, doc)
        start = perf_counter()
        preview = await extraction.suggest(service, ACTOR, kb, doc)
        suggested = {}
        for item in preview["suggestions"]:
            suggested.setdefault(item["field"], []).append(item["value"])
        ok = (
            metadata.read(service.db, ACTOR, kb, doc) == before
            and preview["revision"] == before["revision"]
            and preview["schema_revision"] == revision
            and preview["version_id"] == job["id"]
            and suggested == {ENV: [env], PY: versions}
            and all(
                located(row, chunks, job["id"]) and row["quote"] in chunks[row["chunk_id"]]["text"]
                for row in preview["suggestions"]
            )
            and (
                name != "甲.md"
                or any(r["field"] == ENV and r["origin"] == "model" for r in preview["suggestions"])
            )
        )
        if not report(
            ok,
            document=name,
            suggestions=suggested,
            origins={r["field"]: r["origin"] for r in preview["suggestions"]},
            warning=preview["warning"],
            ms=round((perf_counter() - start) * 1000),
        ):
            return None
        # 核对提议后才能提交预览值，不能用预期标签代替抽取结果。
        metadata.update(
            service.db,
            ACTOR,
            kb,
            doc,
            metadata.Metadata(dimensions=suggested, revision=preview["revision"]),
            schema_revision=preview["schema_revision"],
            version_id=preview["version_id"],
        )
    return chunks


def located(row, chunks, version):
    source = chunks.get(row["chunk_id"])
    return (
        source
        and source["version_id"] == version
        and row["ordinal"] == source["ordinal"]
        and row["section"] == source["section"]
    )


def amounts(text):
    return set(re.findall(r"(\d+)\s*分钟", text))


async def evaluate(service: KnowledgeService, hybrid: bool) -> bool:
    service.db.initialize()
    kb = service.db.create_base(ACTOR, "夜航合成回归", semantic=hybrid)["id"]
    if not (chunks := await prepare(service, kb)):
        return False
    records = LocalDataService(service.db.path.with_name("synthetic-chat.sqlite3"))
    await records.initialize()
    await records.ensure_user(ACTOR.user_id, "合成测试")
    definition = load_agent_definitions(Path(__file__).resolve().parents[2] / "agent_definitions")[
        KNOWLEDGE_AGENT
    ]
    service.instructions = definition.system_prompt
    agents = AgentService(
        {KNOWLEDGE_AGENT: KnowledgeAgent(service, records)},
        definitions={KNOWLEDGE_AGENT: definition},
    )
    backend = "milvus_hybrid" if hybrid else "sqlite_fts5"
    checks = []

    async def check(text, expected, minutes=None, thread=None):
        turn = await agents.chat(
            message=text,
            agent_name=KNOWLEDGE_AGENT,
            kb_id=kb,
            user_id=ACTOR.user_id,
            thread_id=thread,
        )
        data = turn.knowledge
        plan = data["query_plan"]
        filters = plan["filters"]
        actual = {f["field"]: (f["op"], f["values"], f["origin"]) for f in filters}
        sources = data["sources"]
        quotes = [q for row in sources for q in row["quotes"]]
        ok = (
            actual == expected
            and len(filters) == len(expected)
            and plan["eligible_documents"] == (1 if minutes else 2)
            and data["backend"] == backend
            and data["usage"]["model_calls"] > 0
            and data["timings_ms"]["total"] > 0
            and (not thread or thread == turn.thread_id)
        )
        if minutes:
            ok = (
                ok
                and data["status"] == "answered"
                and data["grounded"]
                and amounts(turn.answer) == amounts(" ".join(quotes)) == {minutes}
                and all(
                    located(r, chunks, r["version_id"])
                    and chunks[r["chunk_id"]]["minutes"] == minutes
                    and r["text"] == chunks[r["chunk_id"]]["text"]
                    and r["quotes"]
                    and all(q in r["text"] for q in r["quotes"])
                    for r in sources
                )
            )
        else:
            ok = ok and data["status"] == "clarify" and not sources and not data["grounded"]
        checks.append(
            report(
                ok,
                query=text,
                status=data["status"],
                answer=turn.answer,
                plan=plan,
                citations=len(quotes),
                backend=data["backend"],
                usage=data["usage"],
                ms=data["timings_ms"]["total"],
                warning=data["warning"],
            )
        )
        return turn.thread_id

    await check(
        "prod，Python 3.10 及以上，" + QUESTION,
        {ENV: ("eq", ["生产"], "rule"), PY: ("gte", ["3.10"], "rule")},
        "47",
    )
    await check(
        "真实客户正在使用的那套，Python 3.10，" + QUESTION,
        {ENV: ("eq", ["生产"], "model"), PY: ("eq", ["3.10"], "rule")},
        "47",
    )
    thread = await check("Python 3.11，" + QUESTION, {PY: ("eq", ["3.11"], "rule")})
    await check(
        "test", {ENV: ("eq", ["测试"], "rule"), PY: ("eq", ["3.11"], "explicit")}, "26", thread
    )
    print(f"提取 3/3，问答 {sum(checks)}/{len(checks)}")
    return all(checks)


async def sales(service: KnowledgeService, hybrid: bool) -> bool:
    """从无模型的空库开始，审核真实建议，再按同一个问题检查不同申请主体。"""
    service.db.initialize()
    kb = service.db.create_base(ACTOR, "销售业务合成回归", semantic=hybrid)["id"]
    manual = Path(__file__).with_name("星渡计划·销售申请手册.md")
    job = service.upload(ACTOR, kb, manual.name, manual.read_bytes())
    assert service.indexer._claim() == job["id"]
    service.indexer._process(job["id"])
    preview = await discovery.discover(service, ACTOR, kb)
    assert field_schema.read(service.db, ACTOR, kb)["fields"] == []
    by_name = {s["field"]["name"]: s["field"] for s in preview["suggestions"]}
    print("字段发现", {k: v["values"] for k, v in by_name.items()}, preview["warning"], flush=True)
    axes = {"签约类型": {"首签", "续签"}, "商户类型": {"单店", "连锁"}}
    assert all(set(by_name[k]["values"]) == values for k, values in axes.items())
    schema = field_schema.FieldSchema(
        revision=preview["revision"], fields=[{**by_name[k], "required": True} for k in axes]
    )
    field_schema.update(service.db, ACTOR, kb, schema, expected_generation=preview["generation"])
    question = "这家店申请星渡计划扶持时，销售须提交什么材料？"
    assert not plan(service.db, ACTOR, kb, question).allowed
    review = await extraction.suggest_sections(service, ACTOR, kb, job["id"])
    entries = {}
    for p in review["suggestions"]:
        assert p["value"] in p["quote"] and p["section"]
        entries.setdefault(p["section"], {}).setdefault(p["field"], []).append(p["value"])
    assert len(entries) == 6
    assert not any(
        s["dimensions"] for s in sections.read(service.db, ACTOR, kb, job["id"])["sections"]
    )
    body = sections.SectionEdit(
        revision=review["revision"],
        schema_revision=review["schema_revision"],
        sections=[{"section": path, "dimensions": dims} for path, dims in entries.items()],
    )
    sections.update(service.db, ACTOR, kb, job["id"], body)
    print("章节建议", len(entries), "条，已核对并保存", flush=True)
    records = LocalDataService(service.db.path.with_name("sales-chat.sqlite3"))
    await records.initialize()
    await records.ensure_user(ACTOR.user_id, "合成测试")
    service.instructions = load_agent_definitions(
        Path(__file__).resolve().parents[2] / "agent_definitions"
    )[KNOWLEDGE_AGENT].system_prompt
    agent = KnowledgeAgent(service, records)
    cases = {
        ("首签", "单店"): ("青帆首访单", "门头照片"),
        ("首签", "连锁"): ("青帆统签单", "总部授权书"),
        ("续签", "单店"): ("归航复核单", "上期履约记录"),
        ("续签", "连锁"): ("归航联营单", "总部续约确认函"),
    }

    async def ask(dims, message=question, thread=None):
        return await agent.ask(
            user_id=ACTOR.user_id,
            kb=kb,
            message=message,
            thread_id=thread,
            scope=QueryScope(dimensions=dims),
        )

    def correct(row, key):
        dims = dict(zip(axes, key, strict=True))
        return report(
            row["grounded"]
            and row["backend"] == ("milvus_hybrid" if hybrid else "sqlite_fts5")
            and row["scope"]["dimensions"] == dims
            and row["query_plan"]["excluded_chunks"] == 6
            and len(row["sources"]) == 1
            and all(
                s in row["answer"] and s in " ".join(row["sources"][0]["quotes"])
                for s in cases[key]
            )
            and not any(pair[0] in row["answer"] for k, pair in cases.items() if k != key)
            and row["sources"][0]["applicability"]["dimensions"]
            == {k: [v] for k, v in dims.items()},
            context=dims,
            answer=row["answer"],
            backend=row["backend"],
            plan=row["query_plan"],
        )

    checked = [correct(await ask(dict(zip(axes, key, strict=True))), key) for key in cases]
    partial = {"签约类型": "续签"}
    first = await ask(partial)
    checked.append(
        report(
            first["status"] == "clarify" and "商户类型" in first["answer"] and not first["sources"],
            answer=first["answer"],
        )
    )
    checked.append(correct(await ask(partial, "连锁", first["thread_id"]), ("续签", "连锁")))
    print(f"销售问答 {sum(checked)}/{len(checked)}")
    return all(checked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hybrid", action="store_true")
    parser.add_argument(
        "--sales", action="store_true", help="使用同一份销售手册验证字段发现和章节隔离"
    )
    args = parser.parse_args()
    hybrid = args.hybrid
    scenario = sales if args.sales else evaluate
    settings = Settings(memory_milvus_uri=URI)
    model = _create_chat_model(settings, settings.openai_model)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "synthetic.sqlite3"
        if hybrid:
            with temporary_store(settings) as (vectors, _):
                ok = asyncio.run(scenario(KnowledgeService(path, vectors, model), True))
        else:
            with closing(KnowledgeVectors(settings)) as vectors:
                ok = asyncio.run(scenario(KnowledgeService(path, vectors, model), False))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
