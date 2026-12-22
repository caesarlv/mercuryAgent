"""公开工程案例的人工选读。原文日期与在线查新分开，示例均是建议。"""

from datetime import date

READINGS = (
    {
        "date": "2026-12-11",
        "url": "https://openai.com/index/introducing-gpt-6-3-astra/",
        "title": "把失败测试交给 Agent，让它自己跑完修复和回归",
        "fact": (
            "以前你看完补丁，还得把报错贴回聊天框。"
            "现在可以先给一条失败测试和退出条件，让 Agent 自己复现、"
            "改代码、重跑，人只审差异和测试证据。"
        ),
        "story": (
            "OpenAI 为 Codex 和 Responses API "
            "推出了持续工作模式，允许 Astra 用数小时处理一次请求。"
            "关键在于每次尝试后都能判定对错。例如导出漏行，"
            "先固定一份输入和预期行数，模型就能淘汰那些看起来合理、"
            "实际仍然漏行的改法。"
        ),
        "benefit": ("先挑能稳定复现的旧缺陷。即使没有持续模式，也能在普通编程助手中试一轮。"),
        "risk": ("禁止为通过测试而改低断言标准。无法复现时先交诊断报告，别让它一直计费。"),
        "steps": [
            "留一个失败样例，再留一份独立验收数据。",
            "最多尝试三轮，最后比较测试输出和改动的文件。",
        ],
        "prompt": (
            "处理{{任务}}。先复现失败，在独立分支修复并回归。"
            "禁止修改已有断言、提交或部署。连续两次无改善或三轮后停止，"
            "交付差异、失败和通过证据。"
        ),
    },
    {
        "date": "2026-12-18",
        "url": "https://blog.google/innovation-and-ai/models-and-research/gemini-models/introducing-gemini-helium/",
        "title": "三个 Agent 同时排查一个 Bug，最后只让一个改代码",
        "fact": (
            "把排查拆成独立问题。一个查请求参数，一个查数据库查询，"
            "一个找历史回归。各自带着文件位置和反例回来，"
            "再由一个执行者改代码，省去多人同时改一个文件的冲突。"
        ),
        "story": (
            "Google 发布 Gemini Helium 时介绍了大模型"
            "负责规划、子任务交给多个轻量助手并行处理的做法。"
            "这里把分工用在排错上。要检验它是否划算，连同拆任务、"
            "汇总和返工一起计时。"
        ),
        "benefit": ("适合横跨前端、接口和数据层的排查。独立的只读任务最容易并行。"),
        "risk": "如果第二步必须等第一步的结论，并行只会重复劳动。",
        "steps": [
            "把问题分成三个互相独立的只读调查，写清各自的交付物。",
            "汇总证据，只派一个执行者修复，再跑同一条回归测试。",
        ],
        "prompt": (
            "针对{{任务}}，列出三个互不依赖的只读调查，各自返回文件位置、"
            "证据和反例。若支持子任务则并行执行，汇总后只给一份修复方案，"
            "不改文件。"
        ),
    },
    {
        "date": "2026-04-27",
        "url": "https://openai.com/index/open-source-codex-orchestration-symphony/",
        "title": "从聊天派活到工单派活，代码改完自动交给人审",
        "fact": (
            "OpenAI 的 Symphony 让编程 Agent 从项目"
            "看板接任务。人负责写清需求、优先级和验收条件，再从看板看进度、"
            "审结果，减少在多个聊天窗口里来回追问。"
        ),
        "story": (
            "适合从一类重复工单试起。比如依赖升级，工单带上目标版本、"
            "允许修改的文件和回归命令。每张单独立工作，失败就回报阻塞原因。"
            "先保留人工合并权，确认返工率可控再扩大范围。"
        ),
        "benefit": "工单描述清晰、测试自动化的团队可以先试。",
        "risk": "需求还在反复变化时，自动派单会把不明确的要求放大。",
        "steps": ["用三条已关闭工单回放流程。", "比较等待时长、人工干预次数和需要返工的结果。"],
        "prompt": (
            "把{{任务}}写成可交给编程助手的工单，含输入、文件边界、"
            "验收命令、超时退出、交付物。遇到缺少的需求先列问题，不推送改动。"
        ),
    },
)


def selected_readings(start: date, today: date) -> list[dict]:
    return [
        {
            **entry,
            "category": "方法",
            "freshness": "编辑选读" if entry["date"] >= str(start) else "背景资料",
            "verdict": "值得试" if i == 0 else "按需用",
            "quote": "",
            "curated": True,
        }
        for i, entry in enumerate(READINGS)
        if entry["date"] <= str(today)
    ]


def explain(cards: list[dict], online: int) -> str:
    if not cards:
        return "本轮没有可核实的新内容。可以换用具体项目名或扩大时间范围。"
    if online:
        lines = [f"## {cards[0]['title']}", "", cards[0]["fact"], ""]
    else:
        lines = [
            "## 先把验收写清楚，再让 AI 接手开发",
            "",
            "本次联网未确认新案例。下面是标有原始日期的编辑选读。",
            "",
        ]
    for i, c in enumerate(cards, 1):
        label = "编辑选读" if c.get("curated") else "本次查新"
        if c["freshness"] == "背景资料":
            label += " · 背景资料"
        lines.extend(
            [
                *([] if online and i == 1 else [f"### {c['title']}", "", c["fact"], ""]),
                f"**建议**　{c['benefit']}",
                "",
                f"**注意**　{c['risk']}",
                "",
                f"[{label} · {c['date'] or '日期待核'} · 阅读原文]({c['url']})",
                "",
            ]
        )
    lines.extend(
        [
            "### 用一条旧缺陷验证效果",
            "",
            (
                "拿一个已修好的 Bug，在修复前的分支重做一次。"
                "比较人工介入次数、回归结果和总耗时，再决定是否推广。"
            ),
            "",
            "给编程助手的任务可以这样写。",
            "",
            "```text",
            (
                "复现 CSV 导出漏行问题。"
                "输入 100 条含空字段和换行的记录，"
                "解析导出文件后应有 100 条数据且 ID 不重不漏。"
            ),
            (
                "先给出失败测试，再修复并复跑。禁止改弱断言、提交或部署。"
                "最多尝试三轮，交付前后结果、代码差异和未验证项。"
            ),
            "```",
        ]
    )
    return "\n".join(lines)
