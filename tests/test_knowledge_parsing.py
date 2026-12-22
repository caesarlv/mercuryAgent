"""由内存生成各类文件，核对检索片段能否准确指回源文档。"""

from io import BytesIO
from zipfile import ZipFile

import pytest
from docx import Document
from openpyxl import Workbook
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from mercury_agent.knowledge.parsing import Chunk, parse_document


def test_markdown_headings_and_code_comments_do_not_bleed_across_sections():
    source = "# 开发\r\n## C#\r\n~~~sh\r\n# 注释\r\n~~~\r\n## 构建 ###\r\n第二段"
    assert parse_document("示例.MD", source.encode("utf-16")) == [
        Chunk("~~~sh\n# 注释\n~~~", section="开发 > C#"),
        Chunk("第二段", section="开发 > 构建"),
    ]


def test_html_extracts_visible_text_and_nested_heading():
    source = (
        "<head><title>隐藏标题</title></head><h1>部署</h1>"
        "<h2>Linux <em>服务</em></h2><script>忽略脚本</script>"
        "<p>启动 &amp; 检查</p><template>未展示</template>"
    )
    assert parse_document("服务.html", source.encode()) == [
        Chunk("启动 & 检查", section="部署 > Linux 服务")
    ]


def test_docx_preserves_paragraph_table_order_with_heading():
    doc = Document()
    doc.add_heading("参数", level=1)
    doc.add_paragraph("前文")
    table = doc.add_table(rows=2, cols=1)
    table.cell(0, 0).text = "名称"
    table.cell(1, 0).text = "限速"
    doc.add_paragraph("后文")
    data = BytesIO()
    doc.save(data)
    assert parse_document("配置.docx", data.getvalue()) == [
        Chunk("前文", section="参数"),
        Chunk("名称\n限速", section="参数 > 表 1 > 第 2 行"),
        Chunk("后文", section="参数"),
    ]


def test_workbook_keeps_sheet_names_and_original_row_numbers_without_running_formulas():
    book = Workbook()
    sheet = book.active
    sheet.title = "路由"
    sheet.append(["参数", "默认值"])
    sheet.append([])
    sheet.append(["端口", 8080])
    sheet.append(["=1+1"])
    archive = book.create_sheet("历史")
    archive.append(["时间"])
    archive.append(["昨日"])
    data = BytesIO()
    book.save(data)
    book.close()
    assert parse_document("导出.xlsx", data.getvalue()) == [
        Chunk("参数 | 默认值\n端口 | 8080", section="路由 > 第 3 行"),
        Chunk("时间\n昨日", section="历史 > 第 2 行"),
    ]


def test_long_csv_row_repeats_header_and_honours_window_and_overlap():
    data = "编号,说明\n\n1,abcdefghijabcdefghij\n".encode("gb18030")
    parts = parse_document("字段.csv", data, chunk_size=18, overlap=2)
    assert len(parts) > 1
    assert all(p.section == "第 3 行" and len(p.text) <= 18 for p in parts)
    assert all(p.text.startswith("编号 | 说明\n") for p in parts)
    bodies = [p.text.split("\n", 1)[1] for p in parts]
    assert bodies[0] + "".join(s[2:] for s in bodies[1:]) == "1 | abcdefghijabcdefghij"


def test_pdf_skips_blank_page_but_retains_its_page_number():
    writer = PdfWriter()
    for text in ("First", "", "Third"):
        page = writer.add_blank_page(width=180, height=200)
        if text:
            font = DictionaryObject(
                {
                    NameObject("/Type"): NameObject("/Font"),
                    NameObject("/Subtype"): NameObject("/Type1"),
                    NameObject("/BaseFont"): NameObject("/Helvetica"),
                }
            )
            page[NameObject("/Resources")] = DictionaryObject(
                {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
            )
            body = DecodedStreamObject()
            body.set_data(f"BT /F1 12 Tf 20 90 Td ({text}) Tj ET".encode())
            page[NameObject("/Contents")] = body
    data = BytesIO()
    writer.write(data)
    assert parse_document("分页.pdf", data.getvalue()) == [
        Chunk("First", page=1),
        Chunk("Third", page=3),
    ]


def test_office_archive_entry_budget_is_checked_before_parsing():
    data = BytesIO()
    with ZipFile(data, "w") as archive:
        for i in range(2049):
            archive.writestr(f"parts/{i}", b"")
    with pytest.raises(ValueError, match="2048"):
        parse_document("条目过多.docx", data.getvalue())
