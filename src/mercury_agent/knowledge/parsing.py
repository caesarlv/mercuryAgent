"""从上传字节得到可引用的片段。各格式负责识别结构，分块规则集中在一处。"""

import csv
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from html.parser import HTMLParser
from io import BytesIO, StringIO
from pathlib import PurePath
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from openpyxl import load_workbook
from pypdf import PdfReader

SUPPORTED_EXTENSIONS: set[str] = {
    ".txt",
    ".md",
    ".markdown",
    ".csv",
    ".html",
    ".htm",
    ".pdf",
    ".docx",
    ".xlsx",
}
_MIB = 1024 * 1024
_MAX_CHARS = 2_000_000
_MAX_CHUNKS = 10_000
_MAX_ROWS = 50_000
_MAX_COLUMNS = 512


@dataclass(frozen=True)
class Chunk:
    text: str
    page: int | None = None
    section: str = ""


class _ParseError(ValueError):
    """只把本模块自己写的提示原样交给用户，第三方异常保留在异常链中。"""


def _split(text: str, size: int, overlap: int) -> Iterator[str]:
    """优先在段落或句尾断开。窗口按字符计数，中文也能直接切分。"""
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # 切点一定越过旧窗口的重叠区，否则遇到相同的标点会一直原地循环。
            left = start + max(size // 2, overlap)
            for separators in ("\n", "。！？.!?", "；;，, "):
                pos = max(text.rfind(mark, left, end) for mark in separators)
                if pos >= left:
                    end = pos + 1
                    break
        part = text[start:end].strip()
        if part:
            yield part
        if end == len(text):
            break
        start = end - overlap if part else end


class _Builder:
    """每份文档独享一个收集器。标题、换页和表格都是不可跨越的边界。"""

    def __init__(self, size: int, overlap: int):
        self.size = size
        self.overlap = overlap
        self.chunks: list[Chunk] = []
        self._titles: dict[int, str] = {}
        self._body = StringIO()
        self._source_chars = 0
        self._output_chars = 0

    def _count(self, length: int) -> None:
        self._source_chars += length
        if self._source_chars > _MAX_CHARS:
            raise _ParseError("文档内容超过 200 万字符，请拆分后上传。")

    def _emit(self, text: str, section: str, page: int | None = None) -> None:
        # 重叠和重复表头也会消耗内存，单独限制分块后的总量。
        self._output_chars += len(text)
        if len(self.chunks) >= _MAX_CHUNKS or self._output_chars > 2 * _MAX_CHARS:
            raise _ParseError("分块超过 1 万块或 400 万字符，请拆分文件或减小重叠。")
        self.chunks.append(Chunk(text=text, page=page, section=section))

    def append(self, text: str) -> None:
        self._count(len(text))
        self._body.write(text)

    def flush(self, page: int | None = None) -> None:
        section = " > ".join(self._titles.values())
        for part in _split(self._body.getvalue().strip(), self.size, self.overlap):
            self._emit(part, section, page)
        self._body = StringIO()

    def heading(self, level: int, title: str) -> None:
        self.flush()
        title = " ".join(title.split())
        self._titles = {k: v for k, v in self._titles.items() if k < level}
        if title:
            self._count(len(title[:160]))
            self._titles[level] = title[:160]
            if len(title) > 160:
                self.append(title[160:] + "\n")

    def table(self, rows: Iterable[Iterable[object]], name: str = "") -> None:
        """同一块尽量保留多行，携带表头，行号始终对应源表（包括空行）。"""
        self.flush()
        path = " > ".join(filter(None, [*self._titles.values(), name]))

        def emit(text: str, first: int, last: int) -> None:
            numbers = str(first) if first == last else f"{first}–{last}"
            location = " > ".join(filter(None, [path, f"第 {numbers} 行"]))
            self._emit(text, location)

        prefix = buffer = ""
        first = last = header_row = 0
        for number, cells in enumerate(rows, start=1):
            if number > _MAX_ROWS:
                raise _ParseError("单张表超过 5 万行，请拆分后上传。")
            # XLSX 允许不同单元格引用同一个长字符串。先计量，避免拼出巨大的行。
            values = []
            for column, cell in enumerate(cells, start=1):
                if column > _MAX_COLUMNS:
                    raise _ParseError("单张表超过 512 列，请拆分后上传。")
                value = "" if cell is None else str(cell)
                self._count(len(value))
                values.append(" ".join(value.split()))
            while values and not values[-1]:
                values.pop()
            if not values:
                continue
            self._count(3 * (len(values) - 1))
            row = " | ".join(values)
            if not header_row:
                header_row = number
                if len(row) + 1 <= self.size // 2:
                    prefix = row + "\n"
                else:
                    # 超宽表头会挤占数据行的窗口，单独切分并保留表头行号。
                    for part in _split(row, self.size, self.overlap):
                        emit(part, number, number)
                continue

            room = self.size - len(prefix)
            if buffer and len(buffer) + 1 + len(row) > room:
                emit(prefix + buffer, first, last)
                buffer = ""
            if len(row) > room:
                for part in _split(row, room, min(self.overlap, room // 2)):
                    emit(prefix + part, number, number)
            else:
                if not buffer:
                    first = number
                buffer = f"{buffer}\n{row}" if buffer else row
            last = number

        if buffer:
            emit(prefix + buffer, first, last)
        elif prefix and not last:
            emit(prefix.rstrip(), header_row, header_row)


def _decode(data: bytes) -> str:
    # 优先遵循 BOM。无 BOM 时兼顾 UTF-8 导出和常见的中文 Windows 文本。
    encodings = (
        ("utf-16",) if data.startswith((b"\xff\xfe", b"\xfe\xff")) else ("utf-8-sig", "gb18030")
    )
    for encoding in encodings:
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        if re.search(r"[\x00-\x08\x0b\x0e-\x1f]", text):
            break
        if len(text) > _MAX_CHARS:
            raise _ParseError("文本文件超过 200 万字符，请拆分后上传。")
        return text.replace("\r\n", "\n").replace("\r", "\n")
    raise _ParseError("无法识别文本编码，请确认是文本文件并另存为 UTF-8。")


def _markdown(text: str, out: _Builder) -> None:
    fence = ""
    for line in StringIO(text):
        # 围栏代码中的“# 注释”不应变成新的一级标题。
        if fence:
            marker = line.strip()
            if marker.startswith(fence) and not marker.strip(fence[0]):
                fence = ""
        elif match := re.match(r"^ {0,3}(`{3,}|~{3,})", line):
            fence = match[1]
        elif match := re.match(r"^ {0,3}(#{1,6})[ \t]+(.+)", line):
            title = match[2].rstrip()
            trimmed = title.rstrip("#")
            if trimmed and trimmed[-1].isspace():
                title = trimmed.rstrip()
            out.heading(len(match[1]), title)
            continue
        out.append(line)


class _HTMLBody(HTMLParser):
    """只接收正文文本，不加载链接、样式或图片。"""

    _HIDDEN = {"head", "title", "script", "style", "template", "noscript", "svg", "iframe"}
    _BLOCK = {"article", "section", "p", "div", "br", "li", "tr", "td", "th", "blockquote", "pre"}

    def __init__(self, out: _Builder):
        super().__init__()
        self.out = out
        self.hidden: list[str] = []
        self.level = 0
        self.title = StringIO()

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in self._HIDDEN:
            self.hidden.append(tag)
        elif not self.hidden:
            if re.fullmatch(r"h[1-6]", tag):
                self.level = int(tag[1])
            elif tag in self._BLOCK:
                self.handle_data("\n")

    def handle_endtag(self, tag: str) -> None:
        if self.hidden:
            if self.hidden[-1] == tag:
                self.hidden.pop()
        elif self.level and tag == f"h{self.level}":
            self.out.heading(self.level, self.title.getvalue())
            self.level = 0
            self.title = StringIO()
        elif tag in self._BLOCK:
            self.handle_data("\n")

    def handle_data(self, data: str) -> None:
        if not self.hidden:
            if self.level:
                self.title.write(data)
            else:
                self.out.append(data)


def _check_office(data: bytes) -> None:
    """OOXML 是 ZIP。先查目录，再交给解析库，避免直接展开超大压缩包。"""
    if data.startswith(b"\xd0\xcf\x11\xe0"):
        raise _ParseError("Office 文件可能已加密或使用旧格式，请解密后另存为 DOCX 或 XLSX。")
    with ZipFile(BytesIO(data)) as archive:
        entries = archive.infolist()
        if len(entries) > 2048 or sum(e.file_size for e in entries) > 64 * _MIB:
            raise _ParseError("Office 压缩包超过 2048 项或解压后超过 64 MiB，请拆分后上传。")
        for entry in entries:
            if entry.flag_bits & 1:
                raise _ParseError("Office 文件已加密，请先解密。")
            if (
                entry.compress_type not in {ZIP_STORED, ZIP_DEFLATED}
                or entry.file_size > 16 * _MIB
                or entry.file_size > max(_MIB, 250 * entry.compress_size)
            ):
                raise _ParseError("Office 内部文件过大或压缩方式异常，请精简文件后重新导出。")


def _docx(data: bytes, out: _Builder) -> None:
    _check_office(data)
    table_number = 0
    document = Document(BytesIO(data))
    # python-docx 读取 row.cells 时按横跨列数展开合并单元格，需先限制展开宽度。
    for row in document.element.iter(qn("w:tr")):
        if sum(cell.grid_span for cell in row.tc_lst) > _MAX_COLUMNS:
            raise _ParseError("Word 表格展开后超过 512 列，请拆分后上传。")

    # 分别遍历 paragraphs 和 tables 会打乱原顺序，导致表格引用到错误章节。
    for block in document.iter_inner_content():
        if isinstance(block, Table):
            table_number += 1
            rows = ((cell.text for cell in r.cells) for r in block.rows)
            out.table(rows, f"表 {table_number}")
            continue
        style = block.style.name if block.style else ""
        if match := re.fullmatch(r"(?:heading|标题)\s*([1-9])", style, re.I):
            out.heading(int(match[1]), block.text)
        elif style.lower() in {"title", "标题"}:
            out.heading(0, block.text)
        elif block.text.strip():
            out.append(block.text + "\n")


def _xlsx(data: bytes, out: _Builder) -> None:
    _check_office(data)
    # 只读取保存时缓存的结果，不执行公式，不读取外部链接缓存。
    book = load_workbook(BytesIO(data), read_only=True, data_only=True, keep_links=False)
    try:
        for sheet in book.worksheets:
            # 部分导出工具会把最后一行标为 1048576。以实际 XML 中的行为准。
            sheet.reset_dimensions()
            out.table(sheet.iter_rows(values_only=True), sheet.title)
    finally:
        book.close()


def _pdf(data: bytes, out: _Builder) -> None:
    reader = PdfReader(BytesIO(data))
    if reader.is_encrypted:
        raise _ParseError("PDF 已加密，请先解密。")
    if len(reader.pages) > 500:
        raise _ParseError("PDF 超过 500 页，请拆分后上传。")
    for number, page in enumerate(reader.pages, start=1):
        out.append(page.extract_text() or "")
        out.flush(page=number)
    if not out.chunks:
        raise _ParseError("PDF 没有可提取的文字。扫描件请先做 OCR 文字识别，再上传。")


def parse_document(
    filename: str, data: bytes, *, chunk_size: int = 650, overlap: int = 100
) -> list[Chunk]:
    """只使用文件名的后缀选择解析器，绝不按上传者提供的路径读写文件。"""
    if type(chunk_size) is not int or not 1 <= chunk_size <= 8192:
        raise ValueError("分块大小必须是 1 到 8192 之间的整数。")
    if type(overlap) is not int or not 0 <= overlap < chunk_size:
        raise ValueError("重叠长度必须是非负整数，且小于分块大小。")
    suffix = PurePath(filename).suffix.lower() if isinstance(filename, str) else ""
    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError("不支持的文件格式，支持 " + "、".join(sorted(SUPPORTED_EXTENSIONS)))
    if not isinstance(data, bytes) or not data:
        raise ValueError("文件为空，请上传有内容的文件。")
    if len(data) > 20 * _MIB:
        raise ValueError("文件超过解析器的 20 MiB 限制，请拆分后上传。")

    out = _Builder(chunk_size, overlap)
    try:
        if suffix == ".pdf":
            _pdf(data, out)
        elif suffix == ".docx":
            _docx(data, out)
        elif suffix == ".xlsx":
            _xlsx(data, out)
        else:
            text = _decode(data)
            if suffix in {".md", ".markdown"}:
                _markdown(text, out)
            elif suffix in {".html", ".htm"}:
                parser = _HTMLBody(out)
                parser.feed(text)
                parser.close()
            elif suffix == ".csv":
                out.table(csv.reader(StringIO(text, newline=""), strict=True))
            else:
                out.append(text)
        out.flush()
    except _ParseError:
        raise
    except csv.Error as exc:
        raise ValueError("CSV 格式有误或字段过长，请检查引号和单元格长度。") from exc
    except Exception as exc:
        raise ValueError(f"无法解析 {suffix} 文件，请检查格式、加密状态或重新导出。") from exc
    if not out.chunks:
        raise ValueError("文档没有可提取的正文，请检查文件内容。")
    return out.chunks
