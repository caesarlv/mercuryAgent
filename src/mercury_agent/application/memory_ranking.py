"""仅在本轮可见的记忆中做 BM25、语义融合和整条预算裁剪。"""

import math
from collections import Counter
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


def match_scores(query, keys, documents, scores):
    """先用 Mem0 的融合分。仅对没命中的旧记录、未建索引项等用本地关键词补充。"""
    missing = [doc for key, doc in zip(keys, documents, strict=True) if key not in scores]
    local = bm25(query, missing)
    return [scores[key] if key in scores else next(local) for key in keys]


def rank(query, cards, scores, legacy, fields, limit):
    """偏好同名时按具体范围优先。独立事实按版本区分，允许同题。"""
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
        if row["kind"] == "fact":
            if row["topic"] in fields or ("preference", row["topic"]) in visible:
                continue
            visible["fact", row["id"]] = row
        else:
            visible.setdefault((row["kind"], row["topic"]), row)
    rows = list(visible.values())
    weights = match_scores(
        query,
        [r["id"] if r["kind"] == "fact" else None for r in rows],
        [r["topic"] + " " + r["content"] for r in rows],
        scores,
    )
    ranked = []
    for r, score in zip(rows, weights, strict=True):
        if r["kind"] == "preference":
            score += 1
        if score <= 0:
            continue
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
        if topic_for(item["memory"]) not in fields:
            ranked.append((item.get("score") or 0.6, item))
    return [row for _, row in sorted(ranked, key=lambda pair: pair[0], reverse=True)[:limit]]
