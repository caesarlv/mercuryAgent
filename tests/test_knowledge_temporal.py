"""校验规则适用时间的保守判定，所有数据仅来自示例资料或测试内构造的文字。"""

from pathlib import Path

import pytest

from mercury_agent.knowledge.parsing import parse_document
from mercury_agent.knowledge.temporal import bind_temporal_reply, temporal_scope

_EMPTY = {"excluded": [], "needs_clarification": False, "clarification": ""}


def _hit(key, text, section=""):
    return dict(
        chunk_id=key,
        text=text,
        section=section,
        doc_id="sample",
        version_id="fixture",
        filename="手册.md",
        ordinal=0,
    )


@pytest.fixture(scope="module")
def handbook():
    path = Path(__file__).resolve().parents[1] / "eval/knowledge/候雨计划·商户展具预订与变更手册.md"
    chunks = parse_document(path.name, path.read_bytes(), chunk_size=650, overlap=100)
    return [_hit(c.section.split(" · ")[-1], c.text, c.section) for c in chunks]


@pytest.mark.parametrize(
    ("question", "excluded"),
    [
        ("原单首次确认在 2026 年 7 月 15 日 08:59:59，灰鹭改档用哪一版？", "夏季版"),
        ("原单首次确认时间为 2026 年 7 月 15 日 09:00，能改几次？", "春季版"),
        ("2026-07-15 09:01 首次确认的订单改档要什么材料？", "春季版"),
        ("我在2026/07/15 09:00:01第一次确认了原单，是哪版？", "春季版"),
        ("候雨卡首确认戳：２０２６年７月１５号０９：００整，最多几次？", "春季版"),
        ("2026年七月十五日上午八点五十九分首次确认的，最晚提前多久？", "夏季版"),
        ("2026年7月15日9点整的首确认戳，改档可以办两次吗？", "春季版"),
        ("灰鹭改档时，原单在2026年7月14日确认，7月16日才提出申请。", "夏季版"),
        ("原单首次确认在2026年7月16日，要补什么材料？", "春季版"),
        ("2026年7月16日申请，2026年7月15日8点半首次确认的原单。", "夏季版"),
        ("2026年7月13日留位，2026年7月15日09:00写入首确认戳，怎么算？", "春季版"),
        ("原单首次确认早于2026年7月15日09:00，最晚可在开场前多久申请？", "夏季版"),
        ("原单首次确认不早于2026年7月15日09:00，要求是什么？", "春季版"),
        ("春季版的灰鹭改档需要交什么？", "夏季版"),
        ("只看灰鹭改档新版的要求", "春季版"),
    ],
)
def test_handbook_boundary_and_trigger(handbook, question, excluded):
    for hits in (handbook, handbook[::-1]):
        assert temporal_scope(question, hits) == {**_EMPTY, "excluded": [excluded]}


@pytest.mark.parametrize(
    "question",
    [
        "灰鹭改档最多可以申请几次？",
        "申请灰鹭改档的日期是2026年7月16日，按哪版？",
        "2026年7月15日09:01客服接的电话，想问灰鹭改档还来得及吗？",
        "2026年7月14日先留位，2026年7月15日09:00申请改档，走哪个版本？",
        "原单首次确认时间为2026年7月15日，适用哪个版本？",
        "原单首次确认是在2026年7月15日上午，走哪个版本？",
        "首确认戳为7月15日09:00，能改几次？",
        "原单首次确认时间为2026年7月15日09:00左右，还能申请吗？",
        "原单首次确认时间为2026年7月15日25:11，还能申请吗？",
        "原单首次确认不是2026年7月14日，灰鹭改档期限呢？",
        "首确认戳是2026年7月14日，原单首次确认时间却显示2026年7月16日。",
    ],
)
def test_unknown_date_or_wrong_event_is_not_a_date_for_the_rule(handbook, question):
    result = temporal_scope(question, handbook)
    assert result["excluded"] == []
    assert result["needs_clarification"]
    assert "首次确认" in result["clarification"] and "09:00" in result["clarification"]


@pytest.mark.parametrize(
    "first", ["改档能办几次？", "灰鹭改档的原单首次确认是2026年7月15日，最多几次？"]
)
def test_bare_timestamp_is_only_bound_to_a_local_temporal_followup(handbook, first):
    prompt = temporal_scope(first, handbook)["clarification"]
    reply = bind_temporal_reply("2026-07-15 09:00", prompt)
    assert temporal_scope(first + " " + reply, handbook) == {**_EMPTY, "excluded": ["春季版"]}
    for unrelated in ("是2026年7月16日申请的", "2026年7月15日 08:59 UTC", "2026-13-22"):
        assert bind_temporal_reply(unrelated, prompt) == unrelated
    assert bind_temporal_reply("2026-07-15", "请说明申请时间。") == "2026-07-15"


@pytest.mark.parametrize(
    ("clock", "excluded"),
    [
        ("08:59", "夏季版"),
        ("09:00", "春季版"),
        ("上午九点整", "春季版"),
        ("是北京时间09:01。", "春季版"),
    ],
)
def test_clock_only_reply_for_a_known_day(handbook, clock, excluded):
    first = "2026年7月15日首次确认的原单，灰鹭改档能办几次？"
    prompt = temporal_scope(first, handbook)["clarification"]
    assert "具体时刻" in prompt
    reply = bind_temporal_reply(clock, prompt)
    assert temporal_scope(first + " " + reply, handbook) == {**_EMPTY, "excluded": [excluded]}
    for invalid in ("", "25:00", "08:66", "可能九点", "09:00是申请时间"):
        assert bind_temporal_reply(invalid, prompt) == invalid


@pytest.mark.parametrize("first", ["灰鹭改档的规则？", "2026年7月15日申请灰鹭改档，需要哪些材料？"])
def test_clock_only_reply_never_assumes_the_cutover_date(handbook, first):
    prompt = temporal_scope(first, handbook)["clarification"]
    assert "具体日期和时间" in prompt
    assert bind_temporal_reply("09:00", prompt) == "09:00"


@pytest.mark.parametrize(
    "question",
    [
        "灰鹭改档的春季版和夏季版有什么区别？",
        "灰鹭改档前后各限几次？",
        "灰鹭改档切版时间如何确定？",
        "灰鹭改档到底是看申请时间还是看首次确认？",
        "灰鹭改档按申请日期，还是按原单首次确认时间选版？",
        "什么是候雨卡上的首确认戳？",
        "我在2026年7月16日申请移砚，怎么换仓？",
        "先灰鹭改档还是先换仓？",
        "原单首次确认在2026-07-15 01:00 UTC，按哪版？",
        "原单首次确认是2026年7月14日，我只要夏季版的材料清单。",
        "",
    ],
)
def test_no_interference_with_comparisons_or_unrelated_questions(handbook, question):
    assert temporal_scope(question, handbook) == _EMPTY


def test_general_policy_uses_date_only_midnight_and_inherits_only_matching_section():
    old = _hit("a", "合同签署日期在2031-01-06之前的，适用分润旧版。", "分润旧版")
    new = _hit("b", "合同签署日期不早于2031-01-06的，适用分润新版。", "分润新版")
    details = _hit("c", "剩余金额退回。", "分润旧版")
    other = {**details, "doc_id": "elsewhere", "chunk_id": "d"}
    assert temporal_scope("合同签署时间是2031年1月6日，怎么分润？", [old, new, details, other]) == {
        **_EMPTY,
        "excluded": ["a", "c"],
    }


def test_unrelated_thresholds_must_not_be_joined():
    old = _hit("a", "建档时间早于2030年5月6日14:30的，适用验收初版。")
    new = _hit("b", "建档时间在2030年5月6日14:30及之后的，适用验收修订版。")
    query = "建档时间是2030年5月6日14:29，按哪个版本验收？"
    assert temporal_scope(query, [old, new]) == {**_EMPTY, "excluded": ["b"]}
    for changes in (
        {"doc_id": "other"},
        {"version_id": "other"},
        {"text": new["text"].replace("建档时间", "签约时间")},
        {"text": new["text"].replace("14:30", "15:30")},
        {"text": new["text"].replace("及之后", "之前")},
        {"text": new["text"].replace("及之后", "之后")},
        {"text": old["text"] + new["text"]},
    ):
        assert temporal_scope(query, [old, {**new, **changes}]) == _EMPTY
    assert temporal_scope(query, [old]) == _EMPTY
    assert temporal_scope(query, []) == _EMPTY


@pytest.mark.parametrize(
    "foreign",
    [
        "补单首次确认是2026年7月14日",
        "改签单的首确认戳为2026年7月14日",
        "补单在2026年7月14日第一次确认",
        "补单，2026年7月14日第一次确认",
        "2026年7月14日首次确认的是补单",
        "补单上的首确认时间是2026年7月14日",
        "回执首次确认是2026年7月14日",
    ],
)
def test_foreign_subject_does_not_supply_the_trigger(handbook, foreign):
    result = temporal_scope(f"灰鹭改档时{foreign}，原单时间我不知道", handbook)
    assert result["excluded"] == []
    assert result["needs_clarification"] and "原单首次确认" in result["clarification"]


@pytest.mark.parametrize(
    "question",
    [
        "补单首次确认是2026年7月14日，原单首次确认是2026年7月16日，灰鹭改档怎么办？",
        "原单首次确认是2026年7月16日，补单在2026年7月14日首次确认，灰鹭改档怎么办？",
        "2026年7月16日首次确认的是原单，补单首次确认是2026年7月14日，怎么办？",
    ],
)
def test_explicit_subject_has_priority_over_other_records(handbook, question):
    assert temporal_scope(question, handbook) == {**_EMPTY, "excluded": ["春季版"]}


@pytest.mark.parametrize(
    ("old_label", "new_label", "old_heading", "new_heading"),
    [
        ("甲架旧版", "乙架新版", "", ""),
        ("灰鹭甲架旧版", "灰鹭乙架新版", "灰鹭改档", "灰鹭改档"),
        ("旧版", "新版", "展具 > 甲架 > 改档旧版", "展具 > 乙架 > 改档新版"),
        ("旧版", "新版", "甲架旧版", "乙架新版"),
        ("改档旧版", "改档新版", "手册 > 甲架 > 改档", "手册 > 乙架 > 改档"),
    ],
)
def test_distinct_entities_or_heading_branches_are_not_two_editions(
    old_label, new_label, old_heading, new_heading
):
    old = _hit("a", f"原单首次确认早于2026年7月15日9点的，适用{old_label}。", old_heading)
    new = _hit("b", f"原单首次确认不早于2026年7月15日9点的，适用{new_label}。", new_heading)
    for hits in ([old, new], [new, old]):
        assert temporal_scope("乙架原单首次确认是2026年7月14日，该怎么办？", hits) == _EMPTY
        assert temporal_scope("乙架的原单首次确认时间未知，怎么办？", hits) == _EMPTY


def test_only_named_subject_is_filtered_when_several_policies_share_a_cutoff():
    hits = []
    for topic in ("甲架", "乙架"):
        for operator, name in (("早于", "旧版"), ("不早于", "新版")):
            hits.append(
                _hit(topic + name, f"原单首次确认{operator}2026年7月15日9点的，适用{topic}{name}。")
            )
    assert temporal_scope("乙架原单首次确认是2026年7月14日，怎么办？", hits) == {
        **_EMPTY,
        "excluded": ["乙架新版"],
    }
