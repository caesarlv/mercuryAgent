"""天气 MCP 的中文地名适配和只读查询范围。"""

import re

from langchain_core.tools import ToolException

from .pool import ConnectorError

# 新增动作须经确认才能加入只读清单，不能访问服务所在主机的收藏地点。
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


def weather_arguments(upstream: str, args: dict, *, read_only: bool) -> dict:
    """原始参数通过 JSON schema 后再处理，不修改模型消息和已审批的参数。"""
    if read_only:
        if "location_name" in args:
            raise ConnectorError("saved_location_forbidden")
        if upstream not in {
            "check_service_status",
            "search_location",
            "get_space_weather",
        } and not (
            (args.get("city_name") or "").strip() or {"latitude", "longitude"} <= args.keys()
        ):
            raise ToolException("天气只读查询需要城市名或经纬度，请向用户确认地点。")
    if upstream not in WEATHER_QUERIES:
        return args
    key = "query" if upstream == "search_location" else "city_name"
    value = args.get(key)
    if isinstance(value, str):
        city = re.sub(r"^中国[，, ]*|[，, ]*中国$", "", value.strip()).removesuffix("市")
        if city in _CITY_NAMES:
            return {**args, key: _CITY_NAMES[city]}
    return args
