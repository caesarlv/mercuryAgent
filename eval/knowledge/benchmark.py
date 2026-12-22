"""离线检索测试。仅访问本目录合成样例，不初始化应用、模型或本地 Milvus。"""

import argparse
import json
import math
import sqlite3
import unicodedata
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path

from mercury_agent.knowledge import fulltext
from mercury_agent.knowledge.ranking import fuse, terms

ROOT = Path(__file__).resolve().parent
K = 3
# 固定语义坐标，仅用于模拟“意思相近但词面不同”和“编号相近”的两类压力场景。
# 向量由文本独立生成，不查问题对应的 gold 标签。
CONCEPTS = (
    ("口令", "密码"),
    ("忘记", "遗失", "不见", "丢失"),
    ("令牌设备", "手机", "认证器"),
    ("资料", "文件"),
    ("删掉", "误删", "回收站"),
    ("找回来", "还原"),
    ("服务密钥", "业务凭据"),
    ("轮换", "换新"),
    ("快照", "snapshot"),
    ("握手", "handshake"),
    ("重试", "retry"),
    ("限流", "频率"),
    ("导出", "export"),
    ("增量", "delta"),
    ("符号表", "symbols"),
    ("索引", "index"),
    ("切词", "二元组"),
    ("全文检索", "bm25"),
    ("向量检索", "相似度"),
    ("cache", "缓存"),
    ("invalidation", "失效"),
)


def vector(text: str) -> list[float]:
    source = unicodedata.normalize("NFKC", text).casefold()
    values = [float(any(alias in source for alias in group)) for group in CONCEPTS]
    scale = math.hypot(*values) or 1.0
    return [v / scale for v in values]


def fixture(name: str) -> list[dict]:
    return [json.loads(line) for line in (ROOT / name).read_text("utf-8").splitlines()]


def scores(runs: list[dict], method: str) -> dict:
    positives, negatives, hard = [], [], []
    for case in runs:
        ids = case["results"][method]
        gold = set(case["gold"])
        if not gold:
            negatives.append(not ids)
            continue
        hits = [int(cid in gold) for cid in ids]
        ideal = [1] * min(len(gold), K)
        positives.append(
            {
                "hit@1": int(bool(hits) and hits[0]),
                "recall@3": sum(hits) / len(gold),
                "mrr@3": 1 / (hits.index(1) + 1) if any(hits) else 0,
                "ndcg@3": dcg(hits) / dcg(ideal),
            }
        )
        if avoid := case.get("avoid"):
            hard.append(bool(set(ids) & set(avoid)))
    result = {k: sum(p[k] for p in positives) / len(positives) for k in positives[0]}
    result["reject@empty"] = sum(negatives) / len(negatives)
    result["hard_negative@3"] = sum(hard) / len(hard)
    return {k: round(v, 4) for k, v in result.items()}


def dcg(hits: Iterable[int]) -> float:
    return sum(hit / math.log2(i + 2) for i, hit in enumerate(hits))


def benchmark() -> dict:
    corpus, cases = fixture("corpus.jsonl"), fixture("cases.jsonl")
    chunks, vectors = {}, {}
    with closing(sqlite3.connect(":memory:")) as db:
        kb = "0" * 32
        fulltext.create(db, kb)
        db.execute("CREATE TABLE chunks(chunk_id TEXT NOT NULL UNIQUE)")
        for row in corpus:
            cid = row["id"]
            assert cid not in chunks
            chunks[cid] = {
                "chunk_id": cid,
                "doc_id": row["doc"],
                "filename": row["doc"] + ".md",
                "section": row["section"],
                "text": row["text"],
                "version_id": "fixture",
                "ordinal": 0,
                "page": 1,
            }
            title = row["doc"] + " " + row["section"]
            vectors[cid] = vector(title + " " + row["text"])
            key = db.execute("INSERT INTO chunks VALUES (?)", (cid,)).lastrowid
            fields = [" ".join(terms(row[k])) for k in ("doc", "section", "text")]
            db.execute(
                f"INSERT INTO {fulltext.table(kb)}(rowid,title,section,body) VALUES (?,?,?,?)",
                (key, *fields),
            )
        for case in cases:
            assert set(case["gold"]) | set(case.get("avoid", [])) <= chunks.keys()
            query = case["query"]
            lexical = fulltext.recall(db, kb, query, limit=len(corpus))
            qv = vector(query)
            dense = sorted(
                ((cid, math.sumprod(qv, dv)) for cid, dv in vectors.items()),
                key=lambda pair: (-pair[1], pair[0]),
            )
            results = {
                "raw_bm25": [cid for cid, _ in lexical[:K]],
                "raw_synthetic_cosine": [cid for cid, score in dense[:K] if score > 0],
            }
            for mode in ("lexical", "dense", "hybrid"):
                result = fuse(query, lexical, dense, chunks, top_k=K, mode=mode)
                results[mode] = [r["chunk_id"] for r in result]
            case["results"] = results

    return {
        "protocol": "SQLite FTS5 BM25 + synthetic concept vectors (no Ark or Milvus)",
        "chunks": len(corpus),
        "answerable": sum(bool(case["gold"]) for case in cases),
        "unanswerable": sum(not case["gold"] for case in cases),
        "hard_pairs": sum(bool(case.get("avoid")) for case in cases),
        "metrics": {method: scores(cases, method) for method in cases[0]["results"]},
        "runs": cases,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true", help="保留逐题标签和各方法的结果 ID")
    report = benchmark()
    if not parser.parse_args().details:
        del report["runs"]
    print(json.dumps(report, ensure_ascii=False, indent=2))
