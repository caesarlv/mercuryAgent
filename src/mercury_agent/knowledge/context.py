"""按命中版本的章节路径补齐上下文，只返回能定位到原文的新增片段。"""

import re
import sqlite3

from .config import Identity, Problem
from .database import Database
from .ranking import terms
from .search import hydrate

# 只查 (job_id, position) 索引上的小窗口和卷首。先看标题与短前缀，最后回表取正文。
_SEEDS = 16
_RADIUS = 12
_HEAD = 4
_NUMBER = re.compile(
    r"^(?:第[零一二三四五六七八九十百0-9]+[章节条款]|[（(]?[一二三四五六七八九十0-9]{1,3}[、.．）)])"
)
_LABEL = re.compile(
    r"(?P<exception>例外情形|例外情况|例外|除外|豁免|特殊情况|特殊情形|exceptions?)"
    r"|(?P<scope>适用范围|适用对象|适用主体|适用条件|前置条件|参与方|总则|主体|定义|术语|"
    r"名词解释|对象|范围|资格|scope|definitions?|eligibility)"
    r"|(?P<rule>一般规则|通用规则|常规规则|办理流程|规则|条款|规定|要求|rules?)",
    re.IGNORECASE,
)
_JOIN = "、 ，·：:‐-—的与和及或"
_EDITION = re.compile(
    r"(?:[春夏秋冬]季?版|初版|新版|旧版|修订版|试行版|现行版|历史版|第[一二三四五六七八九十\d]+版|"
    r"20\d\d年(?:\d{1,2}月)?版|v\d+(?:\.\d+){0,3})$",
    re.IGNORECASE,
)
_EXCEPTION = re.compile(r"^(?:但|除非|不适用|作为例外|特殊情况下|以下情形除外)")
_SCOPE = re.compile(r"^(?:仅适用|只适用|本[条节章款].{0,9}(?:适用|所称)|所谓)")
_PRIORITY = {"scope": 4, "exception": 4, "version": 4, "parent": 3, "neighbor": 2}
_EXCEPT_QUERY = re.compile(r"例外|除外|豁免|特殊|还能|能否|是否可以")
_QUOTED = re.compile(r'[“「《"]([^”」》"\n，。]{2,20})[”」》"]')


def _label(title: str) -> tuple[str, str]:
    """区分通用标题和带主体的标题。保留产品名及版本限定，避免合并两套规则。"""
    title = _NUMBER.sub("", title).strip(_JOIN).removesuffix("说明")
    label = _LABEL.search(title)
    if not label or _LABEL.sub("", title[label.start() :]).strip(_JOIN):
        return "", title
    return label.lastgroup or "", title[: label.start()].rstrip(_JOIN)


def _edition(title: str) -> tuple[str, str]:
    name = _NUMBER.sub("", title).strip(_JOIN).rstrip("）)")
    suffix = _EDITION.search(name)
    if not suffix:
        return name, ""
    return name[: suffix.start()].rstrip(_JOIN + "（("), suffix.group()


def _intro(text: str) -> str:
    if _EXCEPTION.match(text):
        return "exception"
    if _SCOPE.match(text):
        return "scope"
    label = _LABEL.match(text)
    return (label.lastgroup or "") if label and label.lastgroup != "rule" else ""


def _origin(
    seed: tuple[str, ...], path: tuple[str, ...], delta: int, intro: str, query: str, text: str
) -> str:
    if path == seed:
        # 同一标题内优先补定义和例外，普通正文只补紧邻两段。
        return _intro(intro) or ("neighbor" if abs(delta) == 1 else "")
    if delta < 0 and seed[: len(path)] == path:
        return _intro(intro) or "parent"
    # 允许同一父标题下的共用小节，也允许命中条款自己的子节。
    # 绝不因两个产品下都叫「适用范围」就越过分支。
    parent = path[:-1]
    if not path or seed[: len(parent)] != parent:
        return ""
    if len(seed) == len(path):
        # 同一主题的另一版只供下游比较时效。用户点名具体版本时不引入未提及的版本。
        topic, edition = _edition(path[-1])
        source, other = _edition(seed[-1])
        if edition:
            if (
                other
                and edition != other
                and topic == source
                and (topic or parent)
                and (other not in query or edition in query)
            ):
                return "version"
            return ""
        # 独立小节只有明确的术语依赖才可跨越。要求标题、引号内的专名与命中正文三者一致。
        if any(term in path[-1] and term in text for term in _QUOTED.findall(intro)):
            return "scope"
    role, topic = _label(path[-1])
    if not role:
        return ""
    anchor, subject = _label(seed[len(parent)]) if len(parent) < len(seed) else ("", "")
    if topic and topic != subject:
        return ""
    if role == "scope" and (delta < 0 or parent == seed):
        return role
    if role == "exception":
        return role
    if role == "rule" and (anchor in {"scope", "exception"} or parent == seed):
        return "neighbor"
    return ""


def _nearby(conn: sqlite3.Connection, job: str, pos: int):
    start = max(1, pos - _RADIUS)
    ranges = [(start, pos + _RADIUS)]
    if start > 1:
        ranges.append((1, min(start - 1, _HEAD)))
    for first, last in ranges:
        yield from conn.execute(
            """SELECT chunk_id,position,section,substr(text,1,160)
               FROM chunks WHERE job_id=? AND position BETWEEN ? AND ? ORDER BY position""",
            (job, first, last),
        )


def expand(
    db: Database,
    actor: Identity,
    kb: str,
    generation: int,
    hits: list[dict],
    query: str,
    *,
    limit: int = 12,
    excluded_chunks: frozenset[str] = frozenset(),
) -> list[dict]:
    """在同一授权快照校验命中、选择关联片段并回表。调用者保留原始命中顺序。"""
    with db.scope(actor, kb) as conn:
        if (
            conn.execute("SELECT generation FROM bases WHERE id=?", (kb,)).fetchone()[0]
            != generation
        ):
            raise Problem(409, "index_changed", "检索期间资料发生了变化，请重试。")
        if limit <= 0 or not hits:
            return []
        supplied = {}
        for hit in hits:
            cid = hit.get("chunk_id")
            if isinstance(cid, str) and cid and cid not in excluded_chunks:
                supplied.setdefault(cid, hit)
        seeds = list(supplied)[:_SEEDS]
        restrictions = {"excluded_chunks": excluded_chunks} if excluded_chunks else {}
        verified = hydrate(conn, kb, set(seeds), **restrictions)
        wanted = set(terms(query[:1500]))
        favor_exceptions = bool(_EXCEPT_QUERY.search(query))
        choices = {}
        for rank, cid in enumerate(seeds):
            row = verified.get(cid)
            if not row or any(
                k in supplied[cid] and row[k] != supplied[cid][k]
                for k in ("doc_id", "version_id", "version", "ordinal")
            ):
                continue
            pos = row["ordinal"] + 1
            seed = tuple(row["section"].split(" > ")) if row["section"] else ()
            for key, at, section, intro in _nearby(conn, row["version_id"], pos):
                # 关联章节不能越过适用范围，也不能占用优先级排序和补取名额。
                if key in supplied or key in excluded_chunks:
                    continue
                path = tuple(section.split(" > ")) if section else ()
                origin = _origin(seed, path, at - pos, intro, query, row["text"])
                if not origin:
                    continue
                leaf = path[-1] if path else ""
                overlap = min(4, len(wanted.intersection(terms(leaf + " " + intro))))
                priority = _PRIORITY[origin] + int(origin == "exception" and favor_exceptions)
                order = (priority, overlap, -rank, -abs(at - pos), -at)
                if key not in choices or order > choices[key][0]:
                    choices[key] = (order, origin)
        keys = sorted(choices, key=lambda k: choices[k][0], reverse=True)[: min(limit, 32)]
        extra = hydrate(conn, kb, set(keys), **restrictions)
        return [{**extra[k], "origin": choices[k][1]} for k in keys if k in extra]
