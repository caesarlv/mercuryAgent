"""只有单义 PDF 排版差异可回填；存储和复核均使用实际原文。"""

import pytest

from mercury_agent.knowledge import evidence


def review(text, quote, filename="工作说明.PDF"):
    rows = [{"text": text, "filename": filename, "version_id": "v", "chunk_id": "c"}]
    draft = evidence.Answer.model_validate(
        {
            "action": "answer",
            "claims": [{"text": "核对结果", "citations": [{"source": 1, "quote": quote}]}],
        }
    )
    checked = evidence.with_scopes(draft, rows)
    _, sources = evidence.render(checked, rows)
    return checked.claims[0].citations[0].quote, sources[0]["quotes"]


@pytest.mark.parametrize(
    ("text", "quote", "original"),
    [
        ("擅⾧规划。", "擅長规划", "擅⾧规划"),
        ("团队负责项⽬管 理。", "项目管理", "项⽬管 理"),
        ("负责 Python ⼯程。", "负责Python工程", "负责 Python ⼯程"),
        ("团队善于业\n务分析。", "业务分析", "业\n务分析"),
        ("善于项⽬管理，擅长项目管理。", "项目管理", "项目管理"),
    ],
)
def test_unique_equivalent_pdf_span_is_used_for_review_and_display(text, quote, original):
    assert review(text, quote) == (original, [original])


@pytest.mark.parametrize(
    ("text", "quote", "filename"),
    [
        ("最擅⾧业务。", "最擅長业务。", "说明.txt"),
        ("项⽬管理及项 目管理。", "项目管理", "说明.pdf"),
        ("善于项\n\n目。", "善于项目。", "说明.pdf"),
        ("善于项\t目。", "善于项目。", "说明.pdf"),
        ("不可退款。", "可退全款。", "说明.pdf"),
        ("不得退款。", "得退款！", "说明.pdf"),
        ("不得退款。", "不得退款！", "说明.pdf"),
        ("退 1 2 元。", "退 12 元。", "说明.pdf"),
        ("上限三 十元。", "上限三十元。", "说明.pdf"),
        ("上限 2 千元。", "上限 2 元。", "说明.pdf"),
        ("需读取 Sales Ops。", "读取 SalesOps", "说明.pdf"),
        ("编号①适用。", "编号1适用。", "说明.pdf"),
        ("编号Ａ适用。", "编号A适用。", "说明.pdf"),
        ("项⽬管理", "项目管理", "说明.md"),
    ],
)
def test_non_layout_changes_do_not_produce_valid_quotes(text, quote, filename):
    with pytest.raises(ValueError, match="找不到连续原文"):
        review(text, quote, filename)
