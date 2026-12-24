"""检索层回归：真实内存 FTS5 与独立构造的余弦分数，不调用模型或访问用户数据。"""

import math
import re
import sqlite3
from contextlib import closing

import pytest

from mercury_agent.knowledge.ranking import fuse, match_query, terms


def chunks(*texts: str) -> dict[str, dict]:
    return {
        str(i): {
            "chunk_id": str(i),
            "text": text,
            "doc_id": f"d{i}",
            "version_id": "v",
            "filename": "guide.md",
            "section": "指南",
            "ordinal": i,
            "page": i + 1,
        }
        for i, text in enumerate(texts)
    }


def retrieve(query, rows):
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE VIRTUAL TABLE docs USING fts5(cid UNINDEXED, body)")
        db.executemany(
            "INSERT INTO docs VALUES (?,?)",
            [(cid, " ".join(terms(row["text"]))) for cid, row in rows.items()],
        )
        return db.execute(
            "SELECT cid,-bm25(docs) AS score FROM docs WHERE docs MATCH ? ORDER BY score DESC",
            (match_query(query),),
        ).fetchall()


def test_terms_keep_frequency_and_bound_match_expression():
    assert terms("向量索引 Ｍｉｌｖｕｓ Milvus") == ["向量", "量索", "索引", "milvus", "milvus"]
    assert terms("C++ C#")[0] != terms("C++ C#")[1]
    assert match_query(" * ？\x00 ") == ""
    assert match_query("请问是什么？") == ""
    query = match_query(" ".join(f"word{i}" for i in range(1000)))
    assert len(query.split(" OR ")) == 64
    assert re.fullmatch(r'"\w+"(?: OR "\w+")*', query)
    hostile = '授权" OR (cid:*) -x NEAR(alpha) }\x00* NOT ""'
    assert [cid for cid, _ in retrieve(hostile, chunks("授权", "无关"))] == ["0"]


@pytest.mark.parametrize(
    ("query", "expected", "near_miss"),
    [
        ("ERR‑42", "err-42", "ERR-420"),
        ("CVE-2025-001", "ＣＶＥ－２０２５－００１", "CVE-2025-001A"),
        ("v2.6.27", "V2.6.27", "v2.6.270"),
        ("C++", "C++", "C#"),
        ("A123", "A123", "A1234"),
        ("HTTP 404", "HTTP 404", "HTTP 4040"),
    ],
)
def test_strict_code_boundary_even_when_dense_prefers_the_wrong_answer(query, expected, near_miss):
    rows = chunks(f"{expected} 节点故障，需重启", f"{near_miss} 节点故障，需重启")
    lexical = retrieve(query, rows)
    assert any(cid == "0" for cid, _ in lexical)
    result = fuse(query + " 节点故障", lexical, [("1", 0.99), ("0", 0.87)], rows)
    assert [r["chunk_id"] for r in result] == ["0"]
    assert result[0]["dense_rank"] == 2
    assert result[0]["page"] == 1
    assert "score" not in rows["0"]


def test_modes_and_scores_are_explainable():
    rows = chunks("向量索引可以加速相似性查询", "近邻搜索依赖图结构")
    lexical, dense = [("0", 4.0)], [("1", 0.82), ("0", 0.80)]
    query = "向量索引"
    combined = fuse(query, lexical, dense, rows)
    assert combined[0]["chunk_id"] == "0"
    assert combined[0]["rrf_score"] == pytest.approx(0.45 / 33 + 0.55 / 34)
    assert combined[0]["coverage"] == combined[0]["phrase_score"] == 1
    assert combined[1]["lexical_rank"] is combined[1]["lexical_score"] is None
    assert all(0 < r["score"] <= 1 for r in combined)
    lexical_only = fuse(query, lexical, dense, rows, mode="lexical")
    assert lexical_only == fuse(query, lexical, [], rows) and len(lexical_only) == 1
    assert lexical_only[0]["rrf_score"] == pytest.approx(1 / 33)
    assert all(r["lexical_rank"] is None for r in fuse(query, lexical, dense, rows, mode="dense"))
    with pytest.raises(ValueError):
        fuse(query, lexical, dense, rows, mode="oracle")


def test_reject_noise_stale_ids_and_nonfinite_scores():
    rows = chunks("安装方法和配置说明", "共享密钥", " ")
    lexical = [("missing", 100), ("0", 3), ("1", math.inf), ("2", 0.5)]
    dense = [("missing", 1), ("1", math.nan), ("0", 0.54), ("2", 0.88)]
    assert not fuse("天文台如何配置", lexical, dense, rows)
    assert not fuse("如何", lexical, dense, rows)
    assert not fuse("安装", lexical, dense, rows, top_k=0)
    assert not fuse("密钥", [], [("1", -0.05)], rows, mode="dense")


def test_semantic_margin_does_not_require_a_keyword_or_example_count():
    rows = chunks("口令遗失时通过邮件找回", "如何开通账号")
    result = fuse("请举 3 个密码重置例子", [], [("0", 0.9), ("1", 0.64)], rows)
    assert [r["chunk_id"] for r in result] == ["0"]
    assert result[0]["coverage"] == 0
    assert not fuse("登录", [], [("1", 0.57)], rows)


def test_phrase_evidence_wins_over_scattered_tokens():
    rows = chunks("cache eviction", "the eviction algorithm controls cache")
    result = fuse("cache eviction", [("1", 9), ("0", 3)], [], rows)
    assert [r["phrase_score"] for r in result] == [1.0, 0.0]
    assert result[0]["lexical_rank"] == 2


def test_exact_duplicates_ties_and_document_diversity():
    rows = chunks("备份 周一", "备份 周二", "备份 周三", "备份   周一")
    rows["1"]["doc_id"] = rows["0"]["doc_id"]
    lexical = [(k, 0.8) for k in ("3", "2", "1", "0", "2")]
    result = fuse("备份", lexical, [], rows)
    assert [r["chunk_id"] for r in result] == ["0", "2", "1"]
    assert {r["lexical_rank"] for r in result} == {1}
    assert result[2]["diversity_penalty"] > 0
    assert result == fuse("备份", list(reversed(lexical)), [], rows)
    assert result[:2] == fuse("备份", lexical, [], rows, top_k=2)


def test_native_scores_are_evidence_checked_without_invented_branch_ranks():
    rows = chunks("重置密码", "备份方式", "共享链接", "发布状态", "打开目录", "导出流程")
    fused = [(str(i), 1 / (33 + i)) for i in range(5)]
    dense = [(str(i), score) for i, score in enumerate([0.43, 0.21, 0.22, 0.25, 0.28, 0.99])]
    hits = fuse("口令遗失", [], dense, rows, native=fused)
    assert [h["chunk_id"] for h in hits] == ["0"]
    assert hits[0]["rrf_score"] == 1 / 33 and hits[0]["dense_score"] == 0.43
    assert hits[0]["dense_rank"] is hits[0]["lexical_rank"] is None
    flat = [(str(i), 0.43 - i * 0.01) for i in range(5)]
    assert fuse("口令遗失", [], flat, rows, native=fused) == []
    assert fuse("ERR-42", [], dense, rows, native=fused) == []
    assert fuse("口令遗失", [], dense, rows, native=[]) == []
