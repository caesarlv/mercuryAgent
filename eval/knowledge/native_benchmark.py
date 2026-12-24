"""用本机 Milvus 对照原检索与原生混合检索。仅处理随仓库提供的合成题集。"""

import argparse
import json
import sqlite3
from array import array
from collections.abc import Iterator
from contextlib import closing, contextmanager
from uuid import uuid4

from pydantic import SecretStr
from pymilvus import MilvusClient

from mercury_agent.core.config import Settings
from mercury_agent.knowledge import fulltext
from mercury_agent.knowledge.ranking import cosine, fuse, terms
from mercury_agent.knowledge.vectors import KnowledgeVectors

if __package__:
    from .benchmark import CONCEPTS, K, fixture, scores, vector
else:
    from benchmark import CONCEPTS, K, fixture, scores, vector

URI = "http://127.0.0.1:19530"
LIMIT = max(24, 6 * K)


@contextmanager
def temporary_store(settings: Settings) -> Iterator[tuple[KnowledgeVectors, MilvusClient]]:
    # 名称和地址均不接受命令行输入。查重失败时禁止进入清理路径。
    name = "mercury_eval_" + uuid4().hex
    with closing(KnowledgeVectors(settings, collection_name=name)) as store:
        if store.collection_name != name or not store.available():
            raise RuntimeError("请先启动本机 Milvus，并检查评测配置。")
        with closing(MilvusClient(uri=URI, dedicated=True, timeout=5)) as client:
            if client.has_collection(name, timeout=5):
                raise RuntimeError("临时集合名称冲突，未写入或清理任何数据。")
            try:
                yield store, client
            finally:
                if client.has_collection(name, timeout=5):
                    client.drop_collection(name, timeout=20)


def embedding(store: KnowledgeVectors, text: str, *, ark: bool, query: bool) -> list[float]:
    if ark:
        values = store.embed(text, query=query)
    else:
        # 两个相互正交的占位方向让零命中样本成为合法向量，同时保持其跨路点积为零。
        values = vector(text) + ([1e-6, 0.0] if query else [0.0, 1e-6])
    return array("f", values).tolist()


def compare(*, ark: bool = False, holdout: bool = False) -> dict:
    settings = (
        Settings(memory_milvus_uri=URI)
        if ark
        else Settings(
            _env_file=None,
            memory_milvus_uri=URI,
            memory_embedder_model="synthetic-concepts",
            memory_embedding_dimensions=len(CONCEPTS) + 2,
            ark_api_key=SecretStr("synthetic-only"),
        )
    )
    dataset = "holdout.jsonl" if holdout else "cases.jsonl"
    corpus, cases = fixture("corpus.jsonl"), fixture(dataset)
    kb, job = uuid4().hex, uuid4().hex
    chunks, vectors, rows = {}, {}, []
    with temporary_store(settings) as (store, client), closing(sqlite3.connect(":memory:")) as db:
        fulltext.create(db, kb)
        db.execute("CREATE TABLE chunks(chunk_id TEXT NOT NULL UNIQUE)")
        for row in corpus:
            cid = row["id"]
            chunks[cid] = {
                "chunk_id": cid,
                "doc_id": row["doc"],
                "filename": row["doc"] + ".md",
                "section": row["section"],
                "text": row["text"],
                "version_id": job,
                "ordinal": 0,
                "page": 1,
            }
            parts = [row["doc"], row["section"], row["text"]]
            content = "\n".join(parts)
            vectors[cid] = embedding(store, content, ark=ark, query=False)
            rows.append((cid, vectors[cid], content))
            key = db.execute("INSERT INTO chunks VALUES (?)", (cid,)).lastrowid
            db.execute(
                f"INSERT INTO {fulltext.table(kb)}(rowid,title,section,body) VALUES (?,?,?,?)",
                (key, *(" ".join(terms(field)) for field in parts)),
            )
        store.upsert(kb, job, rows)
        client.flush(store.collection_name, timeout=60)
        for case in cases:
            query = case["query"]
            qv = embedding(store, query, ark=ark, query=True)
            legacy = fulltext.recall(db, kb, query, LIMIT)
            dense = store.search(kb, [job], qv, LIMIT)
            bm25 = store.bm25(kb, [job], query, LIMIT)
            fused = store.hybrid(kb, [job], query, qv, LIMIT)
            # 原生 RRF 分数不等于余弦。仅复核原生召回的候选，禁止补入未召回的片段。
            checked = [(cid, cosine(qv, vectors[cid])) for cid, _ in fused]
            rankings = {
                "sqlite_bm25": fuse(query, legacy, [], chunks, mode="lexical", top_k=K),
                "milvus_bm25": fuse(query, bm25, [], chunks, mode="lexical", top_k=K),
                "legacy_hybrid": fuse(query, legacy, dense, chunks, mode="hybrid", top_k=K),
                "milvus_hybrid": fuse(
                    query, [], checked, chunks, mode="hybrid", native=fused, top_k=K
                ),
            }
            case["results"] = {
                method: [hit["chunk_id"] for hit in hits] for method, hits in rankings.items()
            }
            case["results"]["raw_milvus_rrf"] = [cid for cid, _ in fused[:K]]

    return {
        "protocol": "Local Milvus + SQLite FTS5, identical corpus and shared embeddings",
        "dataset": dataset,
        "model": settings.memory_embedder_model,
        "dimensions": settings.memory_embedding_dimensions,
        "ark": ark,
        "chunks": len(corpus),
        "answerable": sum(bool(case["gold"]) for case in cases),
        "unanswerable": sum(not case["gold"] for case in cases),
        "hard_pairs": sum(bool(case.get("avoid")) for case in cases),
        "metrics": {method: scores(cases, method) for method in cases[0]["results"]},
        "runs": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ark", action="store_true", help="将合成片段和问题发送至方舟生成向量")
    parser.add_argument("--holdout", action="store_true", help="改用独立的 12 道留出题")
    parser.add_argument("--details", action="store_true", help="输出逐题标签和各方法的结果 ID")
    args = parser.parse_args()
    report = compare(ark=args.ark, holdout=args.holdout)
    if not args.details:
        del report["runs"]
    print(json.dumps(report, ensure_ascii=False, indent=2))
