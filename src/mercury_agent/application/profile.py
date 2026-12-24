"""个人记忆的字段约束、主题标识与按需召回。"""

import re
from html import escape

from mercury_agent.application.memory_policy import safe_text

# 只有个人指令、天气和无标题条目有特殊语义，业务主题由用户自由命名。
INSTRUCTIONS = "instructions"
NOTE = "note:"
_RESERVED = {
    "weather_city",
    "user_id",
    "owner_id",
    "admin",
    "role",
    "agent_name",
    "tools",
    "__proto__",
    "constructor",
    "prototype",
    "默认天气城市",
    "默认城市",
    "个人指令",
}
_KEY = re.compile(r"[\w一-鿿][\w一-鿿 ·./+-]{0,39}")


def note_key(text: str) -> str:
    # 相同内容重复提交时更新同一条，不用模型生成名称。
    from hashlib import sha256

    return NOTE + sha256(text.strip().encode()).hexdigest()[:24]


def valid_field(key: str, value: str) -> bool:
    if key in _RESERVED or not safe_text(key):
        return False
    if not (_KEY.fullmatch(key) or re.fullmatch(r"note:[0-9a-f]{24}", key)):
        return False
    limit = 800 if key == INSTRUCTIONS else 500
    return not value or (safe_text(value) and len(value) <= limit and "\x00" not in value)


def topic_for(text: str) -> str:
    """稳定主题优先，其余内容保留原文指纹，避免把不同偏好互相覆盖。"""
    if re.search("常住|居住地|我(?:现在)?住在", text) and not re.search("酒店|出差|旅馆", text):
        return "常住城市"
    if "周报" in text and re.search("先|顺序|最后|开头", text):
        return "周报顺序"
    if re.search("回答|回复|答复", text) and re.search("简短|简洁|详细|精简|展开|简明", text):
        return "回答详略"
    if re.search("回答|回复|答复", text) and re.search("中文|英文|英语|汉语", text):
        return "回复语言"
    return note_key(text)


def _terms(text: str) -> set[str]:
    """保留中文相邻词和英文标识，用于按需参考的条目。"""
    words = set(re.findall(r"[a-z0-9_]+", text.lower()))
    for chunk in re.findall("[一-鿿]+", text):
        words.update(chunk[i : i + 2] for i in range(len(chunk) - 1))
    return words - {
        "我的",
        "的是",
        "一下",
        "现在",
        "以后",
        "默认",
        "如何",
        "怎么",
        "这个",
        "帮我",
        "今天",
    }


def relevant_note(query: str, text: str) -> bool:
    """按内容相关性参考，不假定条目的行业、主题或措辞。"""
    return bool(_terms(query) & _terms(text))


def profile_items(fields: dict, query: str) -> list[dict]:
    """个人指令优先；常用项按更新时间，按需项按问题匹配度，整条放入预算。"""
    terms = _terms(query)
    ranked = []
    for key, row in fields.items():
        value = row["value"]
        named = not key.startswith(NOTE)
        text = f"{key}：{value}" if named else value
        if key == INSTRUCTIONS:
            rank = 3
            text = "个人指令（回答风格与偏好）：" + value
        else:
            if not row.get("always_on", True) and not relevant_note(query, text):
                continue
            rank = 2 if row.get("always_on", True) else 1
            text = "用户主动保存：" + text
        ranked.append((rank, len(terms & _terms(text)), row.get("updated_at", ""), text))
    result = []
    remaining = 1400
    for _, _, _, text in sorted(ranked, reverse=True):
        cost = len(escape(text, quote=False)) + 3
        if cost <= remaining:
            result.append({"source": "explicit", "memory": text})
            remaining -= cost
    return result
