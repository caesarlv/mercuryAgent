"""临时库中按真实段落边界测试父子关系、版本时效和回表隔离。"""

from types import SimpleNamespace

import pytest

from mercury_agent.knowledge import documents
from mercury_agent.knowledge.config import Identity, Problem
from mercury_agent.knowledge.context import expand
from mercury_agent.knowledge.database import Database
from mercury_agent.knowledge.indexer import Indexer
from mercury_agent.knowledge.search import hydrate

ACTOR = Identity("local-editor")


@pytest.fixture
def library(tmp_path):
    db = Database(tmp_path / "knowledge.sqlite3")
    db.initialize()
    kb = db.create_base(ACTOR, "测试手册", semantic=False)["id"]
    return db, kb


def publish(db, kb, text, name="规则.md"):
    with db.scope(ACTOR, kb, write=True) as conn:
        job = documents.enqueue(conn, ACTOR, kb, name, text.encode(), "local", size=160, overlap=0)
    worker = Indexer(db, SimpleNamespace())
    assert worker._claim() == job["id"]
    worker._process(job["id"])
    with db.scope(ACTOR, kb) as conn:
        gen = conn.execute("SELECT generation FROM bases WHERE id=?", (kb,)).fetchone()[0]
        ids = conn.execute(
            "SELECT chunk_id FROM chunks WHERE job_id=? ORDER BY position", (job["id"],)
        ).fetchall()
        assert ids
        verified = hydrate(conn, kb, {i for (i,) in ids})
        return gen, [verified[i] for (i,) in ids]


def test_subject_rule_and_exception_have_shared_context(library):
    db, kb = library
    gen, rows = publish(
        db,
        kb,
        """# 展务手册
以下条款仅限本届展期。
## 第一节 主体与定义
参展方指在主办方名册登记的公司。
## 第二节 受理规则
每个参展方可申请一张主卡。
## 第三节 例外情形
如有并场批复，可以申请附卡。
## 场地清洁
非开放日不得作业。""",
    )
    result = expand(db, ACTOR, kb, gen, [rows[2]], "主卡申请有例外吗")
    assert [r["origin"] for r in result] == ["exception", "scope", "parent"]
    assert result == [
        {**rows[n], "origin": role} for n, role in [(3, "exception"), (1, "scope"), (0, "parent")]
    ]
    assert expand(db, ACTOR, kb, gen, [rows[2]], "谁算参展方", limit=1) == [
        {**rows[1], "origin": "scope"}
    ]
    # 两次检索命中同一条，已有命中仍排除，整段邻居只补一次。
    result = expand(db, ACTOR, kb, gen, [rows[1], rows[1], rows[2]], "申请")
    assert sorted(h["ordinal"] for h in result) == [0, 3]


def test_common_heading_never_bridges_distinct_products(library):
    db, kb = library
    gen, rows = publish(
        db,
        kb,
        """# 使用协议
## 甲方案
由柜台登记。
### 适用范围
仅供代理商使用。
### 规则
只发纸卡。
### 例外
节日可增发电子卡。
## 乙方案
由商户自助登记。
### 适用范围
仅供商户使用。
### 规则
只发电子卡。
### 例外
预约后可发纸卡。""",
    )
    hits = expand(db, ACTOR, kb, gen, [rows[2]], "能发电子卡吗")
    assert sorted(h["ordinal"] for h in hits) == [0, 1, 3]
    assert all(h["section"].startswith("使用协议 > 甲方案") for h in hits)


def test_flat_product_names_and_temporal_siblings(library):
    db, kb = library
    gen, rows = publish(
        db,
        kb,
        """# 展商手册
## 一、甲架适用范围
仅限挂牌公司。
## 二、甲架规则
每次不超过两套。
## 三、乙架例外
另发临时许可。
## 四、改期 · 春季版
截止至开场前五十小时。
## 五、改期 · 夏季版
截止至开场前四十小时。
## 六、续约 · 秋季版
须事先登记。""",
    )
    assert expand(db, ACTOR, kb, gen, [rows[1]], "甲架") == [{**rows[0], "origin": "scope"}]
    assert expand(db, ACTOR, kb, gen, [rows[3]], "改期按哪个时间算") == [
        {**rows[4], "origin": "version"}
    ]
    assert expand(db, ACTOR, kb, gen, [rows[4]], "夏季版的改期规则") == []


def test_only_bounded_neighbors_and_shared_intro_from_far_away(library):
    db, kb = library
    gen, rows = publish(db, kb, "# 指南\n本章适用测试账号。\n## 细则\n" + "条文" * 4000)
    assert len(rows) > 40
    result = expand(db, ACTOR, kb, gen, [rows[30]], "细则")
    assert result[0] == {**rows[0], "origin": "scope"}
    assert {r["ordinal"] for r in result[1:] if r["origin"] == "neighbor"} == {29, 31}
    assert len(result) == 3
    assert expand(db, ACTOR, kb, gen, [rows[30]], "细则", limit=0) == []


def test_forgery_and_version_switch_do_not_cross_scope(library):
    db, kb = library
    other = db.create_base(ACTOR, "另一知识库", semantic=False)["id"]
    text = "# 适用对象\n管理员。\n# 规则\n仅限柜台。"
    _, foreign = publish(db, other, text)
    _, another = publish(db, kb, text, "补充.md")
    gen, old = publish(db, kb, text)
    seed = old[1]
    assert expand(db, ACTOR, kb, gen, [foreign[1]], "规则") == []
    assert expand(db, ACTOR, kb, gen, [{**seed, "doc_id": another[1]["doc_id"]}], "规则") == []
    assert expand(db, ACTOR, kb, gen, [{**seed, "version_id": "伪造版本"}], "规则") == []
    assert expand(db, ACTOR, kb, gen, [{**seed, "ordinal": -1}], "规则") == []
    # 行文与标题以实际命中为准，调用者不能伪造其上下文路径。
    forged = {**seed, "section": "另类 > 伪造标题", "text": "伪造正文"}
    assert expand(db, ACTOR, kb, gen, [forged], "规则") == [{**old[0], "origin": "scope"}]
    with pytest.raises(Problem) as denied:
        expand(db, Identity("someone-else"), kb, gen, [seed], "规则")
    assert denied.value.status == 404
    current, latest = publish(db, kb, text.replace("管理员", "新会员"))
    with pytest.raises(Problem) as stale:
        expand(db, ACTOR, kb, gen, [seed], "规则")
    assert stale.value.status == 409 and stale.value.code == "index_changed"
    assert expand(db, ACTOR, kb, current, [seed], "规则") == []
    assert expand(db, ACTOR, kb, current, [latest[1]], "规则") == [{**latest[0], "origin": "scope"}]


def test_quoted_definition_requires_matching_title_and_explicit_reference(library):
    db, kb = library
    gen, rows = publish(
        db,
        kb,
        """# 权限指南
## 入场凭证与松签
入场时签发“松签”，签面标有登记人。
## 专用陪同单
陪同单里的“登记人”必须是本人。
## 入库凭证与竹签
入库凭“竹签”识别。
## 领取钥匙
松签上的登记人可领取钥匙。""",
    )
    assert expand(db, ACTOR, kb, gen, [rows[3]], "如何领取钥匙") == [{**rows[0], "origin": "scope"}]
