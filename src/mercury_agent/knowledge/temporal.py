"""仅用成对且边界互补的生效条款限制候选。日期无法归属到相应事件时不猜版本。"""

import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta

# 不推断年份或时区。保留日期精度，以便区分「当天」与「当天九点整」。
_DATE = re.compile(
    r"(?<!\d)(\d{4})(?:年|[-./])(\d{1,2})(?:月|[-./])(\d{1,2})(?!\d)[日号]?"
    r"(?:[ T]?(凌晨|早上|上午|中午|下午|晚上)?(\d{1,2})"
    r"(?::(\d{2})(?::(\d{2}))?|[时点](?:(\d{1,2})分?|半)?)(?:整)?)?"
)
_BEFORE = {"早于", "之前", "以前", "前", "<"}
_SINCE = {"不早于", "自", "从", "及以后", "及之后", "或之后", "或以后", "起", ">=", "含以后"}
_OPS = sorted(
    _BEFORE | _SINCE | {"在", "于", "晚于", "不晚于", "之后", "以后", "后"}, key=len, reverse=True
)
_EVENT = re.compile(r"^([\u4e00-\u9fffA-Za-z]{2,24}?)(" + "|".join(_OPS) + r")$")
_APPLIES = re.compile(
    r"^(?:的|的订单|的记录|的申请)?[,、:]?(?:均|仍|应|一律)?"
    r"(?:适用|执行|采用|使用|沿用|按|归入|套用)([^,。;!?\n]{1,30}?版)"
)
# 只剥离明确的版本后缀，保留分支与适用对象。共同开头未必表示同一对象。
_EDITION = re.compile(
    r"(?:新|旧|老|初|修订|现行|试行|正式|[春夏秋冬]季|[上下]半年|"
    r"第[一二三四五六七八九十\d]+|(?:[vV])?\d+(?:\.\d+)*年?)版$"
)
_ORDINAL = re.compile(r"^(?:第?[一二三四五六七八九十\d]+[章节、.)])")
_COMPARE = re.compile(
    r"对比|比较|区别|差别|差异|分别|各自|两(?:个)?版|新旧|前后|改了什么|有何变化|"
    r"分界|分水岭|如何区分|怎么区分|以什么为准|按哪个时间|怎么选版|如何选版|"
    r"(?:何时|什么时候|哪天)(?:切版|生效)|切版(?:时间|依据|规则)|"
    r"先.{1,12}还是先|先后顺序|什么是|看.{1,10}还是|"
    r"(?:按|以|依据|用).{1,18}(?:日期|时间|时刻|戳),?还是|(?:选版|切版).{0,6}以.{1,16}为准"
)
_ZONE = re.compile(r"UTC|GMT|[+-]\d\d:\d\d|\dZ|当地时间|美东时间", re.I)
_DIGITS = "零一二三四五六七八九"
_CLARIFY = "请补充{event}的具体日期和时间。适用规则以{when}为分界。"
_ASK_CLOCK = "请补充{event}在{day}的具体时刻。适用规则以{when}为分界。"
_DAY = r"\d{4}年\d{1,2}月\d{1,2}日"
_PROMPT = re.compile(
    rf"请补充(?P<event>[\u4e00-\u9fffA-Za-z]{{2,24}}?)"
    rf"(?:的具体日期和时间|在(?P<day>{_DAY})的具体时刻)。"
    rf"适用规则以(?P<cut>{_DAY}) \d{{2}}:\d{{2}}(?::\d{{2}})?为分界。"
)


def _normalize(value: str) -> str:
    def number(match: re.Match) -> str:
        text = match[0]
        a, sep, b = text.partition("十")
        if sep:
            return str(10 * _DIGITS.index(a or "一") + _DIGITS.index(b or "零"))
        return "".join(str(_DIGITS.index(ch)) for ch in text)

    value = unicodedata.normalize("NFKC", value)
    value = re.sub(r"(?<=\d)\s+(?=\d{1,2}[:时点])", "T", value)
    value = re.sub(r"[ \t]", "", value)
    nums = rf"[{_DIGITS}]"
    return re.sub(rf"(?:{nums}?十{nums}?|{nums}{{1,2}})(?=[月日号时点分])", number, value)


def _stamp(m: re.Match) -> tuple[datetime, bool] | None:
    year, month, day, period, hour, minute, second, spoken = m.groups()
    h = int(hour or 0)
    if period and not 1 <= h <= 12:
        return None
    if period in {"下午", "晚上", "中午"} and h < 12:
        h += 12
    if period == "凌晨" and h == 12:
        h = 0
    try:
        value = datetime(
            int(year),
            int(month),
            int(day),
            h,
            int(minute or spoken or (30 if "半" in m[0] else 0)),
            int(second or 0),
        )
    except ValueError:
        return None
    return value, hour is not None


def _operator(value: str) -> tuple[str, str]:
    for op in _OPS:
        if value.startswith(op):
            return op, value[len(op) :]
    return "", value


def bind_temporal_reply(question: str, clarification: str) -> str:
    """仅对本模块上轮明确追问的时间补回事件名，不改写已包含其他事件的回复。"""
    prompt = _PROMPT.fullmatch(clarification)
    if not prompt:
        return question
    value = _normalize(question).removeprefix("是").removeprefix("北京时间").rstrip("。.!?")
    # 分界日只是规则中的日期。只有上轮已明确待判断的事件也在当天，才能套回日期。
    if value and not _DATE.fullmatch(value) and prompt["day"] == prompt["cut"]:
        value = prompt["day"] + value
    if (m := _DATE.fullmatch(value)) and _stamp(m):
        return f"{prompt['event']}是{value}"
    return question


@dataclass(frozen=True)
class _Rule:
    event: str
    cut: datetime
    before: bool
    topic: str
    edition: str
    section: str
    key: str


def _branch(section: str) -> tuple[str, ...]:
    """完整保留上级标题，叶标题只去掉序号、版名和相邻分隔符。"""
    if not section:
        return ()
    parts = _normalize(section).split(">")
    leaf = _ORDINAL.sub("", parts.pop())
    leaf = _EDITION.sub("", leaf).rstrip("·:|-(")
    return (*parts, leaf)


def _rule(hit: dict) -> _Rule | None:
    text = _normalize(hit.get("text") or "")
    if _ZONE.search(text):
        return None
    found = []
    for sentence in re.split(r"[。;!?\n]", text):
        m = _DATE.search(sentence)
        if not m or not (stamp := _stamp(m)):
            continue
        event = _EVENT.fullmatch(sentence[: m.start()].removesuffix("北京时间"))
        op, tail = _operator(sentence[m.end() :])
        applies = _APPLIES.match(tail)
        if not event or not applies:
            continue
        if op and event[2] not in {"于", "在", "自", "从"}:
            continue
        op = op or event[2]
        if op not in _BEFORE | _SINCE:
            continue
        label = applies[1].strip("“「《")
        edition = _EDITION.search(label)
        if not edition:
            continue
        found.append(
            _Rule(
                event[1],
                stamp[0],
                op in _BEFORE,
                label[: edition.start()].rstrip("·:|-("),
                edition[0],
                hit.get("section") or "",
                hit["chunk_id"],
            )
        )
    # 一段同时出现两个版本时，不允许把整个片段当作单个版本排除。
    return found[0] if len(found) == 1 else None


def _aliases(event: str) -> set[str]:
    stem = re.sub(r"(?:的?(?:时间|时刻|日期|时间戳))$", "", event)
    aliases = {event, stem}
    if "首次" in stem:
        subject, action = stem.split("首次", 1)
        aliases.update({"首次" + action, "第一次" + action, "首" + action + "戳", "首" + action})
        if subject:
            aliases.add(subject + action)
    return {a for a in aliases if len(a) >= 2}


def _other_subject(subject: str, alias: str, left: str, right: str = "") -> bool:
    """短别名不能覆盖紧邻的其他单据主体，同时检查「某单在某日首次…」两种语序。"""
    if not subject or alias.startswith(subject):
        return False
    prefix = re.split(r"[,。;!?、\n]", left)[-1]
    if left.endswith(subject[-1] + ","):
        prefix = left[:-1]
    prefix = re.sub(r"(?:时间|日期|显示|登记|记载|[的是在于上为:])+$", "", prefix)
    if prefix.endswith(subject):
        return False
    if prefix.endswith((subject[-1], "单据", "回执", "凭证", "申请", "合同", "记录")):
        return True
    tail = right.removeprefix("了").removeprefix("的").removeprefix("是")
    entity = re.match(r"[\u4e00-\u9fff]{1,4}?" + re.escape(subject[-1]), tail)
    return bool(entity and entity[0] not in {subject, "订单"})


@dataclass(frozen=True)
class _Selection:
    before: bool | None = None
    clock_needed: bool = False


def _side(question: str, event: str, cut: datetime) -> _Selection:
    aliases = "|".join(re.escape(a) for a in sorted(_aliases(event), key=len, reverse=True))
    before = re.compile(
        rf"({aliases})(?:的?(?:时间戳?|日期|时刻|戳))?(?:却?显示|发生)?(?:刚好|正好|恰好)?"
        rf"(?:是|为|于|在|是在|落在|:)?(?:早于|不早于|晚于|不晚于)?(?:北京时间)?$"
    )
    after = re.compile(rf"^的?(?:才|就|刚好|正好|恰好|已)?(?:完成|写入|进行)?了?({aliases})")
    subject, first, action = event.partition("首次")
    subject = subject if first else ""
    action = re.sub(r"时间|日期|时刻", "", action)
    decisions = set()
    unresolved_day = False
    other_day = False
    for m in _DATE.finditer(question):
        left, right = question[: m.start()], question[m.end() :]
        suffix, tail = _operator(right)
        # 支持「某单在…确认」。单独的动词不足以判断是否首次，要求原条款的主语紧邻。
        split_event = (
            action
            and subject
            and re.search(re.escape(subject) + r"(?:是|于|在|是在)?$", left)
            and tail.startswith(action)
        )
        prior, following = before.search(left), after.match(tail)
        prior_ok = prior and not _other_subject(subject, prior[1], left[: prior.start()])
        following_ok = following and not _other_subject(
            subject, following[1], left, tail[following.end() :]
        )
        if not (prior_ok or following_ok or split_event):
            continue
        stamp = _stamp(m)
        if not stamp or re.search(
            r"大概|左右|约莫|大约|不确定|可能|好像|并非|不是|没有|尚未|并未|不到",
            left[-12:] + right[:4],
        ):
            return _Selection()
        value, exact = stamp
        other_day |= value.date() != cut.date()
        if (not exact and re.match(r"[T\d]", right)) or right.startswith(":"):
            return _Selection()
        if suffix in _BEFORE | _SINCE | {"后", "之后", "以后"} or left.endswith(("早于", "晚于")):
            if value != cut:
                return _Selection()
            if left.endswith("不晚于") or suffix and left.endswith(("早于", "晚于")):
                return _Selection()
            decisions.add(
                suffix in _BEFORE or left.endswith("早于") and not left.endswith("不早于")
            )
        elif exact or value >= cut:
            decisions.add(value < cut)
        elif cut - value >= timedelta(days=1):
            decisions.add(True)
        else:  # 切换当天仅给日期。若用户在澄清轮补齐当天的时分，可据此继续。
            unresolved_day = True
    if unresolved_day and other_day:
        return _Selection()
    if len(decisions) == 1:
        return _Selection(before=decisions.pop())
    return _Selection(clock_needed=unresolved_day and not decisions)


def temporal_scope(question: str, hits: list[dict]) -> dict:
    """只排除证据充分的互斥版本，其他文档、章节和无法确认的规则原样保留。"""
    result = {"excluded": [], "needs_clarification": False, "clarification": ""}
    question = _normalize(question)
    if not question or _COMPARE.search(question) or _ZONE.search(question):
        return result

    groups = defaultdict(list)
    for hit in hits:
        if rule := _rule(hit):
            source = (hit.get("doc_id") or hit.get("filename"), hit.get("version_id"))
            groups[source, rule.event, rule.cut, rule.topic, _branch(rule.section)].append(rule)
    # 同一时间点存在多套规则时，优先限定到用户点名的主题或标题分支。
    selected = {
        key
        for key in groups
        if any(len(name) >= 2 and name in question for name in (key[3], *key[4]))
    }
    for key, rules in groups.items():
        if selected and key not in selected:
            continue
        source, event, cut, topic, _ = key
        names = {rule.before: rule.edition for rule in rules}
        if len(set(names.values())) != 2 or len({rule.edition for rule in rules}) != 2:
            continue
        mentions = {
            side
            for side, name in names.items()
            if len(name) >= 2 and name in question or ("旧版" if side else "新版") in question
        }
        if len(mentions) > 1:
            continue
        named = bool(mentions) and not re.search(
            r"算不算|属于|是不是|还是|哪[个一]?版|适用吗|并非|不是|不按|是否适用", question
        )
        topical = any(topic[i : i + 2] in question for i in range(len(topic) - 1))
        related = any(alias in question for alias in _aliases(event))
        selection = _side(question, event, cut)
        side = selection.before
        if side is None and not (topical or related or any(n in question for n in names.values())):
            continue
        if named:
            if side is not None and side not in mentions:
                continue
            side = next(iter(mentions))
        if side is None:
            if mentions:
                continue
            day = f"{cut.year}年{cut.month}月{cut.day}日"
            when = f"{day} {cut:%H:%M}"
            if cut.second:
                when += f":{cut.second:02}"
            result["needs_clarification"] = True
            template = _ASK_CLOCK if selection.clock_needed else _CLARIFY
            result["clarification"] = template.format(event=event, day=day, when=when)
            return result
        excluded = {rule.key for rule in rules if rule.before != side}
        sections = {
            rule.section
            for rule in rules
            if rule.before != side and names[rule.before] in rule.section
        }
        sections -= {rule.section for rule in rules if rule.before == side}
        for hit in hits:
            own = (hit.get("doc_id") or hit.get("filename"), hit.get("version_id"))
            if hit["chunk_id"] in excluded or own == source and hit.get("section") in sections:
                result["excluded"].append(hit["chunk_id"])
    return result
