"""飞书工具的分组、检索示例与授权诊断。实际执行权限由 FeishuBinding 单独判断。"""

from .feishu_gateway import PATHS
from .feishu_tools import SCOPES

GROUPS = {
    "群聊与消息": {
        "chat_list": ("我的群聊", "列出最近活跃的飞书群聊"),
        "chat_search": ("搜索群聊", "帮我找一下项目群，准备查看聊天记录"),
        "message_history": ("最近消息", "总结项目群最近的聊天记录"),
        "message_search": ("搜索消息", "搜一下飞书消息里提到上线的讨论"),
        "message_get": ("消息详情", "查看搜索命中的那条消息的详细内容"),
    },
    "日程": {
        "calendar_agenda": ("日程列表", "今天有什么会议，明天有什么安排"),
        "calendar_search": ("搜索日程", "查一下本周的项目周会"),
        "calendar_get": ("日程详情", "查看项目周会的会议详情和地点"),
        "calendar_attendees": ("参会人员", "查一下项目周会有哪些人参加"),
        "calendar_free": ("空闲时段", "查一下明天什么时候有空"),
    },
    "云文档": {
        "document_meta": ("文档信息", "查看飞书文档标题和最后修改时间"),
        "document_search": ("搜索文档", "搜索标题含项目计划的飞书云文档"),
        "document_read": ("读取正文", "读取并总结这篇飞书知识库文档的正文"),
        "document_outline": ("文档大纲", "提取这篇文档的目录和大纲"),
        "document_find": ("文中查找", "在文档中定位验收标准附近的内容"),
        "document_comments": ("未解决评论", "查看这篇文档里尚未解决的评论"),
        "wiki_node": ("知识库节点", "解析飞书知识库 wiki 链接，找到对应的文档或表格"),
    },
    "电子表格": {
        "spreadsheet_info": ("表格结构", "列出飞书电子表格的子表和行列数"),
        "spreadsheet_read": ("读取单元格", "读取表格中 A1 到 D10 的数据"),
        "spreadsheet_search": ("表内搜索", "在子表中查找待确认的单元格"),
        "spreadsheet_formulas": ("单元格公式", "查看表格的计算公式"),
        "spreadsheet_charts": ("图表列表", "列出子表里已有的图表"),
        "spreadsheet_filters": ("筛选条件", "查看子表设置的筛选条件"),
    },
}


def tool_details(user_scopes: frozenset[str], app_scopes: frozenset[str] | None) -> list[dict]:
    """只返回工具要求的权限名。应用权限未知时留空，不能据此认定已开通。"""
    details = []
    for group, tools in GROUPS.items():
        for name, (label, example) in tools.items():
            required = SCOPES[name]
            details.append(
                {
                    "name": f"feishu_{name}",
                    "group": group,
                    "command": PATHS[name],
                    "label": label,
                    "example": example,
                    "scopes": list(required),
                    "missing_scopes": [s for s in required if s not in user_scopes],
                    "missing_app_scopes": [
                        s for s in required if app_scopes is not None and s not in app_scopes
                    ],
                }
            )
    return details
