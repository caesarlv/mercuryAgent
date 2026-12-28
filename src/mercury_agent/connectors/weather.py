"""天气 MCP 的中文地名适配。"""

import re

# 只规范化查询工具的地名，不改动收藏名称。
WEATHER_QUERIES = frozenset(
    {
        "get_weather_summary",
        "get_forecast",
        "get_current_conditions",
        "get_alerts",
        "get_historical_weather",
        "check_service_status",
        "search_location",
        "get_air_quality",
        "get_marine_conditions",
        "get_weather_imagery",
        "get_lightning_activity",
        "get_river_conditions",
        "get_wildfire_info",
        "get_aviation_weather",
        "get_space_weather",
        "get_agricultural_weather",
        "get_climate_trend",
    }
)

# 上游的英文地名索引有时无法命中中文。只替换完整城市名，保留区县等更具体的地点。
_CITY_NAMES = {
    "北京": "Beijing",
    "天津": "Tianjin",
    "上海": "Shanghai",
    "重庆": "Chongqing",
    "广州": "Guangzhou",
    "深圳": "Shenzhen",
    "成都": "Chengdu",
    "杭州": "Hangzhou",
    "南京": "Nanjing",
    "武汉": "Wuhan",
    "西安": "Xi'an",
    "长沙": "Changsha",
    "石家庄": "Shijiazhuang",
    "廊坊": "Langfang",
    "济南": "Jinan",
    "青岛": "Qingdao",
    "郑州": "Zhengzhou",
    "合肥": "Hefei",
    "福州": "Fuzhou",
    "厦门": "Xiamen",
    "沈阳": "Shenyang",
    "大连": "Dalian",
    "哈尔滨": "Harbin",
    "长春": "Changchun",
    "呼和浩特": "Hohhot",
    "太原": "Taiyuan",
    "南昌": "Nanchang",
    "昆明": "Kunming",
    "海口": "Haikou",
    "三亚": "Sanya",
    "南宁": "Nanning",
    "贵阳": "Guiyang",
    "乌鲁木齐": "Urumqi",
    "拉萨": "Lhasa",
    "银川": "Yinchuan",
    "兰州": "Lanzhou",
    "西宁": "Xining",
    "苏州": "Suzhou",
    "宁波": "Ningbo",
    "香港": "Hong Kong",
    "澳门": "Macau",
}


def known_cities(text: str) -> list[str]:
    """识别短句中明确出现的城市，避免把未知地名猜成用户所在地。"""
    return [city for city in _CITY_NAMES if city in text]


def weather_arguments(upstream: str, args: dict) -> dict:
    """原始参数通过 JSON schema 后再处理，不修改模型消息和已审批的参数。"""
    if upstream not in WEATHER_QUERIES:
        return args
    key = "query" if upstream == "search_location" else "city_name"
    value = args.get(key)
    if isinstance(value, str):
        city = re.sub(r"^中国[，, ]*|[，, ]*中国$", "", value.strip()).removesuffix("市")
        if city in _CITY_NAMES:
            return {**args, key: _CITY_NAMES[city]}
    return args


# 只识别缺地点的简短天气问句。不要因词表里没有某个区县就拒绝该地的查询。
_NO_LOCATION = re.compile(
    r"(?:请问|请|麻烦)?(?:帮我|给我)?(?:查一下|查查|查下|看看|看下|查询|查)?"
    r"(?:当地|这里|这边|本地|我这边|我这里)?"
    r"(?P<day>今天|明天|后天|今晚|明早|明晚|周末|这周末|下周|最近|现在)?的?"
    r"(?:天气(?:预报)?|气温|温度|会不会下雨|下不下雨|会下雨|下雨|要不要带伞|需要带伞|会下雪)"
    r"(?:怎么样|咋样|如何|好不好|好|多少度|几度|是多少|多少|情况)?[吗呢啊呀嘛]?[。？?！!]*"
)


def weather_clarification(questions: list[str]) -> str | None:
    """仅使用同一会话近期的明确天气地点，不从无关历史推断用户位置。"""
    current = re.sub(r"\s+", "", questions[-1])
    match = _NO_LOCATION.fullmatch(current)
    if not match:
        return None
    for index in range(len(questions) - 2, -1, -1):
        previous = questions[index]
        if _NO_LOCATION.fullmatch(previous.strip()):
            continue
        location_reply = index > 0 and _NO_LOCATION.fullmatch(questions[index - 1].strip())
        if (location_reply or re.search("天气|气温|下雨|带伞|下雪", previous)) and len(
            known_cities(previous)
        ) == 1:
            return None
        break
    return "你想查哪个城市或区县的天气？直接回复地名就行。"


def forecast_target(questions: list[str]) -> tuple[str, str] | None:
    """只给明确的单城市、单日天气问题启用预报表核对。"""
    current = re.sub(r"\s+", "", questions[-1]).rstrip("。？?！!啊呀")
    cities = known_cities(current)
    if len(cities) != 1:
        return None
    city = cities[0]
    query = current.replace(city + "市", city).replace(city, "", 1)
    if not query and len(questions) > 1:
        query = re.sub(r"\s+", "", questions[-2])
    match = _NO_LOCATION.fullmatch(query)
    if match and match["day"] in {"今天", "明天", "后天"}:
        return city, match["day"]
    return None
