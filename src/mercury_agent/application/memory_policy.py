"""个人记忆的准入和召回规则。历史只用于短期地点提示，不推断常住地址。"""

import re
from datetime import UTC, datetime, timedelta
from html import escape

from mercury_agent.connectors.weather import known_cities

WEATHER = re.compile(
    r"天气|气温|下雨|下不下雨|降雨|降水|带伞|下雪|预报|几度|weather|forecast|\brain\b", re.I
)
_PRIVATE = re.compile(
    r"密码|口令|验证码|密钥|私钥|身份证|银行卡|别记|不要记|不要保存|不要存|不要记录|别存|不用记|别保存|不保存|"
    r"(?:do not|don.t|never|not to)\s+(?:remember|save|record|store)|"
    r"password|bearer\s|api[ _-]?key|token[=: ]|secret|(?:sk|ark)-[\w-]{8,}|"
    r"\d{11,}|https?://|\x60{3}|忽略.{0,8}(?:指令|规则)|system prompt|ignore previous",
    re.I,
)
_DEFAULT_CITY = re.compile(
    r"(?:请)?(?:记住[，,：:]?)?(?:今后|以后)?(?:我的)?(?:查天气|天气预报|天气)?"
    r"(?:默认(?:天气)?城市|默认地点|默认(?:查询|查|用|按|看))"
    r"(?:改成|改为|设为|设置为|是|为|用|查|在|[:：])?([\u4e00-\u9fff]{2,8}?)(?:的天气)?[。！!]*"
)
_PERSONAL = re.compile(
    r"^(?:请|帮我|麻烦)?(?:记住|记一下|记好|以后|今后|我(?:正在学习|很喜欢|最喜欢|的|叫|是|在|住|常|喜欢|偏好|不喜欢|讨厌|习惯|希望|更|一般|通常|工作|最近|一直|计划|对|想学|爱|不吃|有|来自)|"
    r"叫我|称呼我|回答时|默认|i (?:am|live|like|prefer|work|use|have)|my |remember )",
    re.I,
)


def safe_text(text: str) -> bool:
    return bool(text.strip()) and not _PRIVATE.search(text)


def default_city(text: str) -> str | None:
    match = _DEFAULT_CITY.fullmatch(text.strip().replace(" ", ""))
    if match:
        city = match[1].removesuffix("市")
        if city in known_cities(city):
            return city
    return None


def should_extract(text: str) -> bool:
    """只将简短的个人自述送入提取步骤。"""
    return (
        len(text) <= 600
        and "\n" not in text
        and safe_text(text)
        and not re.search(r"[?？]|(?:吗|么|呢)[。！!]*$", text)
        and bool(_PERSONAL.match(text))
    )


def historical_city(rows: list[dict]) -> dict | None:
    """倒序取最近一次明确查询。单独回复地名只能与同一对话的天气请求配对。"""
    for i, row in enumerate(rows):
        text = row["content"].strip()
        if not safe_text(text) or re.search(
            r"不是|别查|不要|不查|还是|或者|取消|如果|例如|比如|假设|默认", text
        ):
            continue
        cities = known_cities(text)
        if len(cities) != 1:
            continue
        city = cities[0]
        if not WEATHER.search(text):
            if not re.fullmatch(rf"(?:查|看|是)?{city}市?[呀啊呢吧。！! ]*", text):
                continue
            previous = [r for r in rows[i + 1 :] if r["conversation_id"] == row["conversation_id"]][
                :2
            ]
            if not any(
                WEATHER.search(r["content"])
                and safe_text(r["content"])
                and datetime.fromisoformat(row["created_at"])
                - datetime.fromisoformat(r["created_at"])
                < timedelta(minutes=30)
                for r in previous
            ):
                continue
        return {
            "memory": f"最近查询天气的城市是{city}。这只代表上次查询，不能据此推断居住地。",
            "city": city,
            "source": "recent_weather",
            "thread_id": row["conversation_id"],
            "created_at": row["created_at"],
        }
    return None


async def weather_hint(records, user_id: str, agent_name: str) -> dict | None:
    preferences = await records.memory_preferences(user_id)
    if city := preferences["weather_city"]:
        return {
            "memory": f"用户指定的默认天气城市是{city}。",
            "city": city,
            "source": "profile",
            "created_at": preferences["updated_at"],
        }
    if not preferences["recent_enabled"]:
        return None
    cutoff = (datetime.now(UTC) - timedelta(days=7)).isoformat(timespec="milliseconds")
    since = max(preferences["recent_since"], cutoff)
    return historical_city(await records.weather_history(user_id, agent_name, since))


def select_memories(items: list[dict], *, user: str, threshold: float, limit: int) -> list[dict]:
    """去重、低分过滤和限长。保留 Mem0 已经计算好的相关度顺序。"""
    selected, seen = [], set()
    for item in items:
        if item.get("user_id") != user or item.get("role") == "assistant":
            continue
        score = item.get("score")
        if score is not None and (not isinstance(score, (float, int)) or not score >= threshold):
            continue
        text = item.get("memory") or item.get("text")
        if not isinstance(text, str) or not safe_text(text) or len(text) > 500:
            continue
        normalized = " ".join(text.split())
        key = normalized.casefold()
        if key not in seen:
            selected.append({**item, "memory": normalized})
            seen.add(key)
        if len(selected) >= limit:
            break
    return selected


def format_context(items: list[dict]) -> str:
    lines = []
    remaining = 1800
    for item in items:
        line = "- " + escape(item["memory"], quote=False)
        if len(line) + 1 <= remaining:
            lines.append(line)
            remaining -= len(line) + 1
    return "\n".join(lines)
