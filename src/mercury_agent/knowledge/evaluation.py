"""按文件名标注、按片段排名的离线检索评测。"""

from __future__ import annotations

from statistics import fmean


def summarize(cases: list[dict], ranked_hits: list[list[dict]]) -> dict:
    """汇总同一检索配置下的结果。正例与应拒答样本分别计分，不评测生成文本。"""
    if len(cases) != len(ranked_hits):
        raise ValueError("评测问题和检索结果数量须一致，无命中的问题请传入空列表")

    results = []
    for case, hits in zip(cases, ranked_hits, strict=True):
        expected = list(dict.fromkeys(case["expected_filenames"]))
        relevant = set(expected)
        # 一个文件可能占用多个上下文位置。保留重复项，避免抬高后续文件的排名。
        actual = [hit["filename"] for hit in hits]
        found = relevant.intersection(actual)
        recall = reciprocal_rank = None
        if expected:
            recall = len(found) / len(expected)
            reciprocal_rank = next(
                (1 / rank for rank, name in enumerate(actual, 1) if name in relevant), 0.0
            )
        results.append(
            {
                "query": case["query"],
                "expected_filenames": expected,
                "actual_filenames": actual,
                "passed": bool(found) if expected else not actual,
                "recall": recall,
                "reciprocal_rank": reciprocal_rank,
                "missing_filenames": [name for name in expected if name not in found],
            }
        )

    positives = [r for r in results if r["expected_filenames"]]
    negatives = [r for r in results if not r["expected_filenames"]]
    return {
        "hit_rate": fmean(r["passed"] for r in positives) if positives else None,
        "recall": fmean(r["recall"] for r in positives) if positives else None,
        "mrr": fmean(r["reciprocal_rank"] for r in positives) if positives else None,
        "full_recall_rate": (
            fmean(not r["missing_filenames"] for r in positives) if positives else None
        ),
        "rejection_accuracy": fmean(r["passed"] for r in negatives) if negatives else None,
        "answerable_count": len(positives),
        "unanswerable_count": len(negatives),
        "false_positive_count": sum(not r["passed"] for r in negatives),
        "results": results,
    }
