"""仅在本轮可见的记忆中做 BM25、语义融合和整条预算裁剪。"""

import math
from collections import Counter
from datetime import UTC, datetime
from html import escape

from mercury_agent.application.memory_policy import safe_text
from mercury_agent.application.profile import relevant_note, topic_for
from mercury_agent.knowledge.ranking import bm25_text, terms


def bm25(query, documents):
    """复用知识库的中文二元分词，小型个人集合直接算 BM25，不需要额外索引。"""
    words = set(bm25_text(query, query=True).split())
    docs = [Counter(terms(d)) for d in documents]
    avg = sum(d.total() for d in docs) / max(len(docs), 1) or 1
    freq = Counter(term for d in docs for term in d.keys() & words)
    for doc in docs:
        score = 0
        for word in words & doc.keys():
            idf = math.log(1 + (len(docs) - freq[word] + 0.5) / (freq[word] + 0.5))
            score += idf * doc[word] * 2.2 / (doc[word] + 1.2 * (0.25 + 0.75 * doc.total() / avg))
        yield score / (1 + score)


def pack(items):
    result = []
    budget = 1800
    for item in items:
        cost = len(escape(item["memory"], quote=False)) + 3
        if cost <= budget:
            result.append(item)
            budget -= cost
    return result


def rank(query, cards, semantic, fields, limit):
    """明确偏好优先。同一主题选更具体的范围，时间、频率只加分，不能单独召回。"""
    vectors = {}
    legacy = []
    for item in semantic:
        meta = item.get("metadata") or {}
        if (
            item.get("run_id") == "ledger-v3"
            or meta.get("source") == "ledger"
            or "ledger_id" in meta
        ):
            vectors[meta.get("ledger_id")] = item.get("score", 0)
        elif topic_for(item["memory"]) not in fields:
            legacy.append(item)
    order = {"user": 0, "project": 1, "agent": 2}
    visible = {}
    for row in sorted(
        cards, key=lambda r: (r["kind"] == "preference", order[r["scope"]]), reverse=True
    ):
        if row["kind"] == "episode" and not any(
            t in query for t in ("上次", "之前", "曾经", "工具", "执行记录")
        ):
            continue
        if not safe_text(row["content"]):
            continue
        if (
            row["kind"] == "preference"
            and row["topic"].startswith("note:")
            and not relevant_note(query, row["content"])
        ):
            continue
        if row["kind"] == "fact" and row["topic"] in fields:
            continue
        group = row["kind"] if row["kind"] in ("procedure", "episode") else "personal"
        visible.setdefault((group, row["topic"]), row)
    rows = list(visible.values())
    scores = bm25(
        query, [r["topic"] + " " + r["content"] for r in rows] + [i["memory"] for i in legacy]
    )
    ranked = []
    for r in rows:
        lex = next(scores)
        sim = vectors.get(r["id"], 0) or 0
        if not (lex or sim or r["kind"] == "preference"):
            continue
        age = max((datetime.now(UTC) - datetime.fromisoformat(r["created"])).days, 0)
        score = (
            0.45 * sim
            + 0.25 * lex
            + 0.1 / (1 + age / 30)
            + 0.08 * r["importance"]
            + 0.07 * r["confidence"]
            + 0.05 * min(r["hits"] / 10, 1)
        )
        if r["kind"] == "preference":
            score += 1
        prefix = {
            "preference": "用户主动保存",
            "fact": "个人事实",
            "episode": "历史工具记录",
            "procedure": "已确认的经验，仅供参考",
        }[r["kind"]]
        ranked.append(
            (
                score,
                {
                    "memory": prefix + "：" + r["content"],
                    "source": r["kind"],
                    "card_id": r["id"],
                    "scope": r["scope"],
                },
            )
        )
    for item in legacy:
        ranked.append((0.45 * (item.get("score") or 0.6) + 0.25 * next(scores), item))
    return [row for _, row in sorted(ranked, key=lambda pair: pair[0], reverse=True)[:limit]]
