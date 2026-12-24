"""在调用方授权的候选集内做混合检索。评分表示相对相关性，不代表事实为真的概率。"""

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Iterator
from itertools import pairwise
from pathlib import PurePath
from statistics import median

_HAN = r"\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U0002fa1f"
_WORD = re.compile(rf"[{_HAN}]+|[a-z0-9]+(?:[-_./][a-z0-9]+)*(?:\+\+|#)?")
_DASHES = str.maketrans({c: "-" for c in "‐‑‒–—−"})
_QUESTION = re.compile(
    r"请告诉我|我想知道|请问|为什么|是什么|有什么|能不能|如何|怎么|怎样|什么|多少|哪些|是否|"
    r"可以|需要|应该|有没有|[的呢吗了]"
)
_STOP = frozenset(
    "a an and are as at by can do does for from how i in is it of on or that the "
    "this to was what when where which who why with would you 的 了 是 吗 呢 请 我".split()
)
_GENERIC = frozenset(
    "操作 管理 设置 配置 规定 标准 要求 方法 相关 处理 问题 使用 说明 解决 情况 功能 "
    "方式 步骤 流程 支持 报错 错误 system process policy error guide".split()
)
# 硬约束只用于完整技术标识，不把“举 3 个例子”里的数字当作必须出现的编号。
_CODE = re.compile(
    r"(?=.*[0-9])(?:[a-z0-9]+[-_./]|[a-z]{1,12}\d{2,}$|(?:v|p|e|err)\d$)"
    r"|[a-z0-9]+(?:\+\+|#)$"
)
_NUMERIC_PREFIX = frozenset("http rfc iso port 端口 误码 障码 态码 编号 代码".split())
_MAX_TERMS = 64
RRF_K = 32
# 这是待结合本地标注样本校准的初始阈值，不能把“总有一个最近邻”当成有答案。
_MIN_DENSE = 0.58
_DENSE_MARGIN = 0.15
_WEAK_DENSE = 0.32


def _normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).casefold().translate(_DASHES)


def _words(text: str) -> Iterator[str]:
    """输入已规范化。中文相邻二元组保留次数，英文保留技术名称和完整编号。"""
    for match in _WORD.finditer(text):
        unit = match.group()
        if unit in _STOP:
            continue
        if not unit.isascii():
            if len(unit) == 1:
                yield unit
            else:
                for i in range(len(unit) - 1):
                    yield unit[i : i + 2]
        elif len(unit) <= 128:
            yield unit
            # 让 cache_control 也能被 cache 命中，但 ERR-42 不能靠 ERR 或 42 命中。
            if not any(c.isdigit() for c in unit) and re.search(r"[-_./]", unit):
                yield from (s for s in re.split(r"[-_./]", unit) if s not in _STOP)


def _fts_atom(word: str) -> str:
    # unicode61 会在 - . / # + 等符号处切开。编码后 C++、C# 及版本号各占一个词位。
    if word.isalnum() and not word.startswith("zzq"):
        return word
    return "zzq" + word.encode().hex()


def terms(text: str) -> list[str]:
    """用空格拼接返回值写入 FTS5 的 unicode61 列，保留词频供 BM25 使用。"""
    return [_fts_atom(t) for t in _words(_normalize(text))]


def _query_words(text: str) -> list[str]:
    words = dict.fromkeys(_words(_QUESTION.sub(" ", _normalize(text[:4096]))))
    if len(words) > _MAX_TERMS:
        # 防止长问题里靠后的故障码被截掉。选完仍恢复原序，供短语重排使用。
        keep = set(sorted(words, key=lambda w: not _CODE.match(w))[:_MAX_TERMS])
        return [w for w in words if w in keep]
    return list(words)


def match_query(text: str) -> str:
    """生成有界 MATCH 表达式，调用方仍须通过 SQL 参数绑定整个返回值。"""
    return " OR ".join(f'"{_fts_atom(w)}"' for w in _query_words(text))


def bm25_text(text: str, *, query: bool = False) -> str:
    """给 Milvus whitespace 分词器提供词元，保留正文词频，限制查询词数量。"""
    if query:
        return " ".join(_fts_atom(w) for w in _query_words(text))
    return " ".join(terms(text))


def cosine(query: list[float], vector: list[float]) -> float:
    """只对原生 RRF 候选复核语义证据，避免把融合排名当作相似度。"""
    if len(query) != len(vector) or not query:
        return 0.0
    norm = math.hypot(*query) * math.hypot(*vector)
    if not norm or not math.isfinite(norm):
        return 0.0
    return math.sumprod(query, vector) / norm


def _semantic_floor(scores: list[float], *, adaptive: bool) -> float:
    """高分候选保留原有门槛。中等相似度还需明显高于本次查询的背景分。"""
    best = max(scores, default=0.0)
    strict = max(_MIN_DENSE, best - _DENSE_MARGIN)
    if not adaptive or len(scores) < 5:
        return strict
    # 同义改写的绝对余弦可能很低。背景分过于集中时保守拒绝，避免强行选最近邻。
    relative = max(0.35, median(scores) + 0.12, best - 0.04)
    return min(strict, relative)


def _ranks(
    items: list[tuple[str, float]], chunks: dict[str, dict], *, dense: bool = False
) -> dict[str, tuple[int, float]]:
    """保留每个片段的最高分，同分同名次。缺失的片段不参与排名。"""
    scores: dict[str, float] = {}
    for cid, value in items:
        score = float(value)
        if cid not in chunks or not math.isfinite(score):
            continue
        if dense and not (-1.000001 <= score <= 1.000001):
            continue
        if dense or score > 0:
            scores[cid] = max(scores.get(cid, score), score)
    result = {}
    rank, previous = 0, None
    for i, (cid, score) in enumerate(sorted(scores.items(), key=lambda p: -p[1]), 1):
        if score != previous:
            rank = i
            previous = score
        result[cid] = (rank, score)
    return result


def _diverse(rows: list[tuple[dict, list[str]]], top_k: int) -> list[dict]:
    """精确去重。近似重复按三词碎片相似度降权，避免直接丢掉金额或否定词的差异。"""
    pool = {}
    for hit, words in sorted(rows, key=lambda x: (-x[0]["score"], x[0]["chunk_id"])):
        key = " ".join(_normalize(hit["text"]).split())
        if key not in pool:
            pool[key] = (hit, set(zip(words, words[1:], words[2:], strict=False)))
    selected = []
    counts = Counter()
    similarity = dict.fromkeys(pool, 0.0)
    while pool and len(selected) < top_k:

        def adjusted(key: str) -> float:
            hit = pool[key][0]
            return hit["score"] / (1 + 0.12 * counts[hit["doc_id"]] + 0.35 * similarity[key])

        best = max(pool, key=adjusted)
        score = adjusted(best)
        hit, shingles = pool.pop(best)
        counts[hit["doc_id"]] += 1
        hit["diversity_penalty"] = hit["score"] - score
        hit["score"] = score
        selected.append(hit)
        for key, (_, other) in pool.items():
            if min(len(other), len(shingles)) >= 5:
                common = len(other & shingles)
                jaccard = common / (len(other) + len(shingles) - common)
                similarity[key] = max(similarity[key], jaccard)
    return selected


def fuse(
    query: str,
    lexical: list[tuple[str, float]],
    dense: list[tuple[str, float]],
    chunks: dict[str, dict],
    *,
    top_k: int = 5,
    mode: str = "hybrid",
    native: list[tuple[str, float]] | None = None,
) -> list[dict]:
    """原生混合保留 Milvus 融合分。独立分路仅用于单路、补充召回和离线基线。"""
    if mode not in {"lexical", "dense", "hybrid"}:
        raise ValueError("mode 须为 lexical、dense 或 hybrid")
    words = _query_words(query)
    if not words or not chunks or top_k <= 0:
        return []
    wanted = set(words)
    informative = wanted - _GENERIC or wanted
    codes = {w for w in wanted if _CODE.match(w)}
    pairs = set(pairwise(words))
    codes.update(b for a, b in pairs if a in _NUMERIC_PREFIX and b.isdigit())
    lex = _ranks(lexical, chunks) if mode != "dense" else {}
    vec = _ranks(dense, chunks, dense=True) if mode != "lexical" else {}
    fused = _ranks(native or [], chunks)
    if native is not None:
        # dense 在原生模式中只提供本地算出的余弦，不允许它额外引入候选或产生单路名次。
        vec = {cid: pair for cid, pair in vec.items() if cid in fused}
    best_dense = max((score for _, score in vec.values()), default=0.0)
    floor = _semantic_floor(
        [v for _, v in vec.values()], adaptive=native is not None or mode == "dense"
    )
    # 版本和错误码侧重精确通路，自然语言略偏向语义。单路时归一化到 1。
    wl = (0.70 if codes else 0.45) if lex and best_dense >= _WEAK_DENSE else float(bool(lex))
    wd = 1.0 - wl
    rows = []
    for cid in sorted(lex.keys() | vec.keys() | fused.keys()):
        row = chunks[cid]
        if not row["text"].strip():
            continue
        filename = PurePath(row.get("filename") or "").stem
        heading = list(_words(_normalize(f"{filename} {row.get('section') or ''}")))
        body = list(_words(_normalize(row["text"])))
        found = wanted.intersection(heading + body)
        if codes and not (codes & found):
            continue
        lr, ls = lex.get(cid, (None, None))
        dr, ds = vec.get(cid, (None, None))
        if native is not None:
            dr = None
        coverage = len(found) / len(wanted)
        # 单个无区分度的词、长问题偶然碰到的一个二元组，都不足以作为词法证据。
        lexical_ok = (lr is not None or cid in fused) and (
            bool(codes)
            or (
                coverage >= 0.25
                and not informative.isdisjoint(found)
                and (len(found) >= 2 or len(wanted) <= 2)
            )
        )
        dense_ok = ds is not None and ds >= floor
        if not lexical_ok and not dense_ok:
            continue
        title = len(wanted.intersection(heading)) / len(wanted)
        phrase = (
            len(pairs.intersection(set(pairwise(body)) | set(pairwise(heading)))) / len(pairs)
            if pairs
            else coverage
        )
        # rank 从 1 开始，原始 BM25 与余弦量纲不同，不直接相加。
        if cid in fused:
            # Milvus 使用两路倒数排名之和，理论上限为 2/(k+1)。
            rrf = fused[cid][1]
            rank_signal = min(1.0, (RRF_K + 1) * rrf / 2)
        elif native is not None:
            # 尚无向量的版本只能用 FTS5 补召回，不为其伪造 Milvus 分数。
            rrf = None
            rank_signal = (RRF_K + 1) / (RRF_K + lr)
        else:
            rrf = wl / (RRF_K + lr) if lr else 0.0
            if dr and ds >= _WEAK_DENSE:
                rrf += wd / (RRF_K + dr)
            rank_signal = (RRF_K + 1) * rrf
        evidence = 0.70 * coverage + 0.20 * phrase + 0.10 * title
        semantic = max(0.0, min(1.0, ds or 0.0))
        score = 0.32 * rank_signal + 0.38 * max(evidence, semantic) + 0.30 * evidence
        hit = {
            **row,
            "score": min(1.0, score),
            "lexical_score": ls,
            "dense_score": ds,
            "lexical_rank": lr,
            "dense_rank": dr,
            "rrf_score": rrf,
            "coverage": coverage,
            "phrase_score": phrase,
            "title_coverage": title,
        }
        rows.append((hit, body))
    return _diverse(rows, top_k)
