"""跨团队开发实践。每个参考案例保留原文和日期，供定向阅读及断网时的编辑选读。"""

import re
from datetime import date
from urllib.parse import urlsplit

CASES = (
    {
        "subject": "OpenAI",
        "url": "https://openai.com/index/harness-engineering/",
        "date": "2026-02-11",
        "quote": "error messages to inject remediation instructions into agent context",
        "title": "OpenAI 把代码评审里反复说的话，写进了报错信息",
        "fact": (
            "OpenAI 团队用静态检查和结构测试限制各层代码能依赖谁。"
            "规则触发时，报错里直接写明怎么改，Codex 在提交评审前就能修正。"
        ),
        "story": (
            "举例说，接口层不该直接访问数据库。检查器除了指出违规文件，"
            "还可以给出正确的服务层入口。下次再犯同样的错，评审人就不用从头讲一次架构。"
        ),
        "benefit": "翻最近十条评审意见，把出现次数最多、对错能自动判断的那条做成检查。",
        "risk": "先只告警。团队还在争论的风格偏好一旦阻断构建，会让小改动也寸步难行。",
        "steps": [
            "选一条依赖规则，分别准备合规和违规的最小示例。",
            "让检查器报告文件、原因和可替代的调用路径。",
            "回放一条旧提交，确认误报率和人工返工次数。",
        ],
        "prompt": (
            "针对{{任务}}，找一个反复出现的评审问题，设计一条能自动判断的检查。"
            "给出正反例、可操作的错误提示和验证命令，先只给方案。"
        ),
    },
    {
        "subject": "Anthropic",
        "url": "https://www.anthropic.com/research/effective-harnesses-for-long-running-agents",
        "date": "2025-11-26",
        "quote": "work on only one feature at a time",
        "title": "Anthropic 让下一轮 Agent 接着干，靠的是一份能复验的交接记录",
        "fact": (
            "长任务换个会话就容易重复劳动。Anthropic 先让初始化助手列出功能、搭好环境，"
            "后续每次只做一项，结束前留下进度记录和代码变更。"
        ),
        "story": (
            "试验时可以故意换一个空白会话。只给它项目、启动命令和上一轮的验收记录，"
            "看它能否复现当前状态并选对下一个任务。"
        ),
        "benefit": "适合跨天改造。每次结束记下验收命令、最后一次运行结果和下一项未完成工作。",
        "risk": "进度文件也会过期。接手时先复跑关键路径，别把勾选框直接当成通过证据。",
        "steps": [
            "把需求拆成可验证的用户操作，先选一项。",
            "只做这一项，留下验收命令、运行结果和未解决问题。",
            "新开会话复跑，再看接手者能否独立选出下一步。",
        ],
        "prompt": (
            "把{{任务}}拆成可逐条验证的功能。只计划第一项，并给出下一次会话能独立使用的交接模板，"
            "包含启动方式、验收命令、未完成项。未运行的测试请标为待验证。"
        ),
    },
    {
        "subject": "Google",
        "url": "https://research.google/blog/advancing-science-engineering-with-antigravitys-teamwork-feature/",
        "date": "2026-11-13",
        "quote": "scheduling each module only after its dependencies compile",
        "title": "Google 做大规模代码迁移，先让依赖编译通过，再派下一个模块",
        "fact": (
            "迁移时，多个 Agent 同时改上下游，容易靠临时替身把测试跑绿。"
            "Google 的做法是按依赖顺序启动模块，用原有测试检查迁移后的行为。"
        ),
        "story": (
            "例如迁移订单服务，先跑通共享数据结构，再让互不依赖的导出和查询模块并行。"
            "在同一批输入上比较新旧输出，可以发现编译通过却改变了含义的字段。"
        ),
        "benefit": "先画模块依赖图。只有能各自验收、不会改同一接口的分支才并行。",
        "risk": "旧测试本来就漏掉的行为不会自动得到保护。关键路径还要补一组独立对照数据。",
        "steps": [
            "画出模块依赖关系，标出共享接口。",
            "把原有测试作为基准，先迁移最底层模块。",
            "依赖通过后再分派下游任务，对比新旧实现输出。",
        ],
        "prompt": (
            "为{{任务}}做迁移计划，列出模块依赖顺序、可以并行的工作和每一步的验收命令。"
            "保留原有测试，不能用空实现绕过依赖，证据不足时标记阻塞。"
        ),
    },
)


def mentions_companies(question: str) -> bool:
    return bool(re.search(r"大厂|各家|各个厂商|各公司|头部公司|头部企业|各大厂商", question))


def is_overview(question: str) -> bool:
    """仅无时间、地域、技术栈等限制的通用跨厂问题可用编辑案例补充。"""
    if not mentions_companies(question):
        return False
    if not re.search(
        r"(开发|编程|研发|写代码|软件工程).{0,10}(方式|模式|方法|实践|流程|范式|经验|技巧|怎么做)"
        r"|(?:如何|咋|怎么).{0,10}(?:开发|编程|研发|写代码)",
        question,
    ):
        return False
    return not re.search(
        r"最新|最近|近[一二三四五六七八九十百\d]|近期|过去|本[周月年]|今天|刚发布|今年|去年|"
        r"仅|只|不要|限于|排除|国内|国外|中国|开源|前端|后端|移动端|游戏|安卓|测试|安全|"
        r"阿里|腾讯|华为|字节|百度|美团|京东|[a-z]{3,}|\d",
        re.sub(r"agents?|llms?", "", question, flags=re.I),
        re.I,
    )


def company(url: str) -> str:
    parsed = urlsplit(url)
    domain = (parsed.hostname or "").removeprefix("www.")
    if domain == "openai.com" and parsed.path.startswith("/business/customer-stories/"):
        return parsed.path.rstrip("/").split("/")[-1]
    if domain in {"research.google", "blog.google", "deepmind.google"}:
        return "google"
    return domain.split(".")[0]


def supplement(cards: list[dict], today: date) -> None:
    represented = {company(c["url"]) for c in cards}
    for case in CASES:
        if len(cards) >= 3:
            break
        if company(case["url"]) in represented or case["date"] > str(today):
            continue
        cards.append(
            {
                **case,
                "category": "方法",
                "freshness": "编辑选读",
                "verdict": "值得试" if case is CASES[0] else "按需用",
                "curated": True,
            }
        )
        represented.add(company(case["url"]))


def comparison(cards: list[dict]) -> str:
    """事实和建议按来源组织，避免把历史案例展示成近期新闻。"""
    lines = [
        "## 用 AI 写代码，哪些返工可以提前避免？",
        "",
        "建议从最近一次被打回的代码改动开始。把评审意见变成一条可以反复运行的检查，"
        "再让助手重做这项任务。比较人工纠正次数和测试结果，决定是否推广。",
        "",
    ]
    for card in cards:
        label = "编辑选读" if card.get("curated") else "本次核对"
        lines.extend(
            [
                "### " + card["title"],
                "",
                card["fact"],
                "",
                "**先试这一步**　" + card["benefit"],
                "",
                "**代价与限制**　" + card["risk"],
                "",
                f"[{label} · {card['date'] or '日期待核'} · 查看原文]({card['url']})",
                "",
            ]
        )
    lines.extend(
        [
            "### 直接拿一条旧需求试试",
            "",
            "```text",
            "回看这次需求的返工记录，只选一个可以提前发现的问题。",
            "给出一条可复跑的检查、一个应当失败的反例、一个应当通过的正例。",
            "先列方案，不改代码。明确指出哪些结果还没有验证。",
            "```",
        ]
    )
    return "\n".join(lines)
