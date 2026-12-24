"""真实模型验证。仅在临时库里索引合成资料，不连接工作台数据文件。"""

import argparse
import asyncio
import json
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from mercury_agent.agent_definitions import load_agent_definitions
from mercury_agent.agent_definitions.models import KNOWLEDGE_AGENT
from mercury_agent.application.local_data import LocalDataService
from mercury_agent.application.services import AgentService
from mercury_agent.core.config import Settings
from mercury_agent.infra.runtime import _create_chat_model
from mercury_agent.knowledge import metadata
from mercury_agent.knowledge.agent import KnowledgeAgent
from mercury_agent.knowledge.config import Identity
from mercury_agent.knowledge.service import KnowledgeService
from mercury_agent.knowledge.vectors import KnowledgeVectors

if __package__:
    from .native_benchmark import URI, temporary_store
else:
    from native_benchmark import URI, temporary_store

MANUAL = Path(__file__).with_name("候雨计划·商户展具预订与变更手册.md")
NOTICE = """# 预订须知
## 适用对象
本通知仅适用于{product}。
## 改期时限
改期申请最迟须在开场前 {hours} 小时提交。
"""


async def evaluate(service: KnowledgeService, hybrid: bool) -> bool:
    actor = Identity("synthetic-evaluation")
    service.db.initialize()
    records = LocalDataService(service.db.path.with_name("conversations.sqlite3"))
    await records.initialize()
    await records.ensure_user(actor.user_id, "合成测试")
    definition = load_agent_definitions(Path(__file__).resolve().parents[2] / "agent_definitions")[
        KNOWLEDGE_AGENT
    ]
    service.instructions = definition.system_prompt
    agents = AgentService(
        {KNOWLEDGE_AGENT: KnowledgeAgent(service, records)},
        definitions={KNOWLEDGE_AGENT: definition},
    )
    kb = service.db.create_base(actor, "合成问答回归", semantic=hybrid)["id"]
    fixtures = {
        MANUAL.name: MANUAL.read_bytes(),
        "甲区通知.md": NOTICE.format(product="松塔架", hours=37).encode(),
        "乙区通知.md": NOTICE.format(product="银杏箱", hours=52).encode(),
    }
    for filename, data in fixtures.items():
        job = service.upload(actor, kb, filename, data)
        if service.indexer._claim() != job["id"]:
            raise RuntimeError("无法领取临时索引任务。")
        service.indexer._process(job["id"])
    with service.db.scope(actor, kb) as db:
        active = db.execute(
            "SELECT count(*) FROM documents WHERE kb_id=? AND active_version IS NOT NULL", (kb,)
        ).fetchone()[0]
        if active != len(fixtures):
            raise RuntimeError("临时资料索引失败。")

    results = []
    slots = asyncio.Semaphore(2)

    async def check(query, expected, wanted="", forbidden="", *, previous=None):
        async with slots:
            turn = await agents.chat(
                agent_name=KNOWLEDGE_AGENT,
                kb_id=kb,
                message=query,
                user_id=actor.user_id,
                thread_id=previous,
            )
            result = {**turn.knowledge, "answer": turn.answer, "thread_id": turn.thread_id}
        sources = result["sources"]
        quotes = [quote for source in sources for quote in source["quotes"]]
        ok = (
            result["status"] == expected
            and result["backend"] == ("milvus_hybrid" if hybrid else "sqlite_fts5")
            and (not wanted or wanted in result["answer"] and wanted in "".join(quotes))
            and (not forbidden or forbidden not in result["answer"] + "".join(quotes))
            and all(q in s["text"] for s in sources for q in s["quotes"])
        )
        for product in ("银杏箱", "松塔架"):
            if product in query:
                ok = ok and product in "".join(quotes) and len(sources) >= 2
        results.append(ok)
        print(
            json.dumps(
                {
                    "pass": ok,
                    "query": query,
                    "status": result["status"],
                    "answer": result["answer"],
                    "backend": result["backend"],
                    "usage": result["usage"],
                    "ms": result["timings_ms"]["total"],
                    "warning": result["warning"],
                    "citations": len(quotes),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return result

    q = "灰鹭改档最迟要提前多久提交？"
    response = await check(q, "clarify")
    await asyncio.gather(
        check("2026年7月15日09:00", "answered", "43", "61", previous=response["thread_id"]),
        check(
            "灰鹭改档原单2026年7月15日08:59首次确认，8月才申请，最迟提前多久？",
            "answered",
            "61",
            "43",
        ),
        check("银杏箱改期申请最迟提前多少小时提交？", "answered", "52", "37"),
        check("松塔架改期最迟提前多久提交？", "answered", "37", "52"),
        check("改期申请最迟提前多少小时提交？", "clarify"),
        check("雨燕架逾期归还一天扣多少押金？", "insufficient"),
        check(
            "灰鹭改档原单首次确认在2026-07-15 09:00，第二次改档要提前多久？", "answered", "43", "61"
        ),
    )
    with service.db.scope(actor, kb) as db:
        ids = dict(db.execute("SELECT filename,id FROM documents WHERE kb_id=?", (kb,)))
    for filename, region in [
        ("甲区通知.md", "燕郊"),
        ("乙区通知.md", "通州"),
        (MANUAL.name, "廊坊"),
    ]:
        metadata.update(
            service.db, actor, kb, ids[filename], metadata.Metadata(dimensions={"地区": [region]})
        )
    first = await check("改期申请最迟提前多少小时提交？", "clarify")
    await check("通州", "answered", "52", "37", previous=first["thread_id"])
    print(f"通过 {sum(results)}/{len(results)}", flush=True)
    return all(results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hybrid", action="store_true", help="同时验证本机 Milvus 和方舟向量")
    options = parser.parse_args()
    settings = Settings(memory_milvus_uri=URI)
    model = _create_chat_model(settings, settings.openai_model)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "synthetic.sqlite3"
        if options.hybrid:
            with temporary_store(settings) as (vectors, _):
                ok = asyncio.run(evaluate(KnowledgeService(path, vectors, model), True))
        else:
            with closing(KnowledgeVectors(settings)) as vectors:
                ok = asyncio.run(evaluate(KnowledgeService(path, vectors, model), False))
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
