"""扫描课程资料目录：PPT 解析 .pptx/.pdf；电子书目录支持 .md/.txt/.pdf。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE
from pypdf import PdfReader

from .config import BOOK_TEXT_SUFFIXES, COURSE_BOOK_DIR, COURSE_PPT_DIR
from .models import ParsedDocument, ParsedPage, ScanReport
from .text_utils import clean_text


SUPPORTED_SUFFIXES = {".pptx", ".pdf"} | set(BOOK_TEXT_SUFFIXES)
BOOK_SUPPORTED_SUFFIXES = set(BOOK_TEXT_SUFFIXES) | {".pdf"}
_PLACEHOLDER_TITLE_PREFIXES = (
    "单击此处",
    "点击此处",
    "请输入标题",
    "在此输入标题",
)
_DECK_MARKER_TEXTS = {"《深度学习》", "深度学习", "谢谢", "谢谢观看", "THANK YOU"}
_CHAPTER_RE = re.compile(r"第\s*([0-9]{1,2})\s*章")
_LEADING_NUMBER_RE = re.compile(r"^\s*(\d{1,2})")


class DocumentParseError(RuntimeError):
    """某个课程文件无法解析时抛出；扫描器捕获后继续处理其他文件。"""


def _file_sort_key(path: Path) -> tuple[int, int, str]:
    """按文件名中的章节号排序，让“第1章”到“第十二章”在界面中自然排列。"""

    match = _CHAPTER_RE.search(path.name)
    if match:
        return (0, int(match.group(1)), path.name.lower())
    match = _LEADING_NUMBER_RE.match(path.name)
    if match:
        return (1, int(match.group(1)), path.name.lower())
    return (2, 0, path.name.lower())


def _default_title(path: Path) -> str:
    """从文件名构造兜底标题，避免极短或纯图片页缺少可读标题。"""

    stem = clean_text(path.stem).replace("\n", " ")
    return stem[:80] or path.name


def _is_placeholder_title(text: str) -> bool:
    return any(text.startswith(prefix) for prefix in _PLACEHOLDER_TITLE_PREFIXES)


def _clean_title_candidate(text: str) -> str:
    """清理标题占位符、项目符号和幻灯片软换行，并只保留首行标题。"""

    title = clean_text(text).replace("\n", " ")
    title = title.strip(" \t●•◆◇■□▶►▪-—:：")
    title = re.sub(r"\s+", " ", title).strip()
    return title[:100]


def _choose_title(
    explicit_title: str,
    body_blocks: list[str],
    previous_title: str,
    fallback_title: str,
) -> tuple[str, bool]:
    """
    选择一页的标题并返回 (title, 是否为新识别出的有效标题)。

    优先级：真实标题占位符 > 正文首行短标题 > 上一页有效标题 > 文件名。
    """

    explicit = _clean_title_candidate(explicit_title)
    if (
        explicit
        and not _is_placeholder_title(explicit)
        and explicit not in _DECK_MARKER_TEXTS
    ):
        return explicit, True

    first_line = ""
    for block in body_blocks:
        for line in block.splitlines():
            candidate = clean_text(line)
            if candidate:
                first_line = candidate
                break
        if first_line:
            break

    first_line = _clean_title_candidate(first_line)
    looks_like_heading = (
        2 <= len(first_line) <= 48
        and not _is_placeholder_title(first_line)
        and first_line not in _DECK_MARKER_TEXTS
        and not re.search(r"[。；;！？!?]$", first_line)
        and not first_line.startswith(("如图", "如图为", "下图为", "下面", "考虑", "假设"))
    )
    if looks_like_heading:
        return first_line, True
    return previous_title or fallback_title, False


def _walk_shapes(shapes: Iterable) -> Iterable:
    """递归展开组合形状，保证组合里的文本框和表格也能被读取。"""

    for shape in shapes:
        if getattr(shape, "shape_type", None) == MSO_SHAPE_TYPE.GROUP:
            yield from _walk_shapes(shape.shapes)
        else:
            yield shape


def _shape_text(shape) -> str:
    """提取文本框段落或表格单元格文本，保留段落/行之间的分隔。"""

    pieces: list[str] = []
    try:
        if getattr(shape, "has_text_frame", False):
            for paragraph in shape.text_frame.paragraphs:
                text = clean_text(paragraph.text)
                if text:
                    pieces.append(text)
        if getattr(shape, "has_table", False):
            for row in shape.table.rows:
                cells = [clean_text(cell.text).replace("\n", " ") for cell in row.cells]
                row_text = " | ".join(cell for cell in cells if cell)
                if row_text:
                    pieces.append(row_text)
        if getattr(shape, "has_chart", False):
            chart = shape.chart
            if getattr(chart, "has_title", False):
                chart_title = clean_text(chart.chart_title.text_frame.text)
                if chart_title:
                    pieces.append(chart_title)
    except (AttributeError, ValueError, TypeError):
        # 个别嵌入对象（例如损坏的图表）没有可读文本，跳过即可，不影响整份文档。
        pass
    return "\n".join(pieces)


def _extract_notes(slide) -> str:
    """读取演讲者备注；默认占位提示不属于课程内容，会被丢弃。"""

    if not slide.has_notes_slide:
        return ""
    try:
        frame = slide.notes_slide.notes_text_frame
        notes = clean_text(frame.text) if frame is not None else ""
    except (AttributeError, ValueError):
        notes = ""
    if _is_placeholder_title(notes) or notes in _DECK_MARKER_TEXTS:
        return ""
    return notes


def parse_pptx(path: Path) -> list[ParsedPage]:
    """解析一个 .pptx，逐页提取标题、正文（含表格）和备注。"""

    try:
        presentation = Presentation(str(path))
    except Exception as exc:  # python-pptx 对损坏文件可能抛出多种底层异常
        raise DocumentParseError(f"无法打开 PPTX（{type(exc).__name__}）：{exc}") from exc

    pages: list[ParsedPage] = []
    fallback_title = _default_title(path)
    previous_title = fallback_title

    for page_number, slide in enumerate(presentation.slides, start=1):
        title_shape = slide.shapes.title
        explicit_title = ""
        title_shape_id: int | None = None
        if title_shape is not None:
            try:
                explicit_title = title_shape.text_frame.text
                title_shape_id = title_shape.shape_id
            except (AttributeError, ValueError):
                explicit_title = ""

        body_blocks: list[str] = []
        for shape in _walk_shapes(slide.shapes):
            if title_shape_id is not None and getattr(shape, "shape_id", None) == title_shape_id:
                continue
            block = _shape_text(shape)
            if block:
                body_blocks.append(block)

        # 有些课件把封面标题放在副标题或普通文本框中；此时候选可为空字符串。
        title, newly_identified = _choose_title(
            explicit_title, body_blocks, previous_title, fallback_title
        )
        if newly_identified:
            previous_title = title

        pages.append(
            ParsedPage(
                source_file=path.name,
                page=page_number,
                title=title,
                body=clean_text("\n".join(body_blocks)),
                notes=_extract_notes(slide),
            )
        )
    return pages


def parse_pdf(path: Path) -> list[ParsedPage]:
    """解析数字版 PDF，逐页提取文本；纯扫描图片 PDF 需先做 OCR 才能检索。"""

    try:
        reader = PdfReader(str(path), strict=False)
        if reader.is_encrypted:
            try:
                unlocked = reader.decrypt("")
            except Exception as exc:
                raise DocumentParseError("PDF 已加密且无法用空密码打开") from exc
            if not unlocked:
                raise DocumentParseError("PDF 已加密，请先解除密码保护后再放入课程目录")

        pages: list[ParsedPage] = []
        fallback_title = _default_title(path)
        previous_title = fallback_title
        for page_number, pdf_page in enumerate(reader.pages, start=1):
            try:
                raw_text = pdf_page.extract_text() or ""
            except Exception as exc:
                raise DocumentParseError(
                    f"PDF 第 {page_number} 页文本提取失败（{type(exc).__name__}）：{exc}"
                ) from exc
            text = clean_text(raw_text)
            title, newly_identified = _choose_title(
                "", [text] if text else [], previous_title, fallback_title
            )
            if newly_identified:
                previous_title = title
            pages.append(
                ParsedPage(
                    source_file=path.name,
                    page=page_number,
                    title=title,
                    body=text,
                    notes="",
                )
            )
        return pages
    except DocumentParseError:
        raise
    except Exception as exc:
        raise DocumentParseError(f"无法打开 PDF（{type(exc).__name__}）：{exc}") from exc


def scan_course_files(source_dir: Path | str = COURSE_PPT_DIR) -> ScanReport:
    """
    递归扫描资料目录并解析受支持的文件。

    - .pptx 使用 python-pptx；.pdf 使用 pypdf；
    - 旧版二进制 .ppt 不能被 python-pptx 读取：记录明确提示并继续处理其他文件；
    - 单个文件损坏只记入 errors，不会中断整个知识库的构建。
    """

    root = Path(source_dir)
    report = ScanReport()
    if not root.exists():
        report.warnings.append(f"课程资料目录不存在：{root}。请将 PPT/PDF 放入后重建索引。")
        return report

    candidates = [path for path in root.rglob("*") if path.is_file()]
    candidates.sort(key=lambda path: (_file_sort_key(path), str(path.relative_to(root)).lower()))

    for path in candidates:
        if path.name.startswith("~$"):
            # Office 打开文档时生成的临时所有者文件不是课程资料。
            continue
        suffix = path.suffix.lower()
        relative_name = path.relative_to(root).as_posix()
        if suffix == ".ppt":
            report.old_ppt_files.append(relative_name)
            report.warnings.append(
                f"检测到旧版 .ppt 文件：{relative_name}。python-pptx 无法读取旧版二进制 .ppt，"
                "请在 PowerPoint 或 WPS 中“另存为 .pptx”后放入 data/course_ppts/ 并重建索引；"
                "其余受支持的文件已继续处理。"
            )
            continue
        if suffix not in SUPPORTED_SUFFIXES:
            continue
        try:
            if suffix in BOOK_TEXT_SUFFIXES:
                pages = parse_book_text(path)
                detected_source_type = "book"
            elif suffix == ".pptx":
                pages = parse_pptx(path)
                detected_source_type = "pptx"
            else:
                pages = parse_pdf(path)
                detected_source_type = "pdf"
            if not pages:
                report.warnings.append(f"{relative_name} 没有可解析的页面，已跳过。")
                continue
            report.documents.append(
                ParsedDocument(
                    source_file=path.name,
                    source_type=detected_source_type,
                    pages=pages,
                )
            )
            if all(not page.body.strip() and not page.notes.strip() for page in pages):
                report.warnings.append(
                    f"{relative_name} 未提取到可检索正文（可能是纯图片或扫描版），"
                    "本版本不做 OCR，建议使用可复制文字的 PDF/PPTX。"
                )
        except Exception as exc:
            report.errors.append(f"{relative_name}：{exc}")

    return report


_MARKDOWN_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def parse_book_text(path: Path) -> list[ParsedPage]:
    """
    解析电子书抽取出的 Markdown/TXT：ATX 标题作为章节，空行分隔段落。

    只读取本项目的轻量文本格式，不修改或访问原始大 PDF；每个标题下的正文
    作为一个 ParsedPage，page 是该文件内的顺序节号（非 PDF 原始页码）。
    """

    try:
        raw = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError as exc:
        raise DocumentParseError(f"无法读取电子书文本（{type(exc).__name__}）：{exc}") from exc
    heading_stack: list[tuple[int, str]] = []
    buffer: list[str] = []
    pages: list[ParsedPage] = []

    def flush() -> None:
        nonlocal buffer
        body = clean_text("\n".join(buffer))
        buffer = []
        if not body:
            return
        title = " / ".join(text for _level, text in heading_stack).strip()
        if not title:
            title = clean_text(path.stem).replace("\n", " ") or path.name
        pages.append(
            ParsedPage(
                source_file=path.name,
                page=len(pages) + 1,
                title=title[:180],
                body=body,
                notes="",
            )
        )

    for line in raw.splitlines():
        if line.startswith("\\#"):
            buffer.append(line[1:])
            continue
        match = _MARKDOWN_HEADING_RE.match(line)
        if match:
            flush()
            level = len(match.group(1))
            title = clean_text(match.group(2)).replace("\n", " ").strip()
            if not title:
                continue
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            continue
        buffer.append(line)
    flush()
    return pages


def scan_book_files(source_dir: Path | str = COURSE_BOOK_DIR) -> ScanReport:
    """
    扫描电子书目录中的 .md/.txt（抽取后的轻量文本）以及 .pdf。

    原始大 PDF 由 extract_course_books.py 在成功后移到 data/course_books_raw/，
    该备份目录不在本函数的扫描范围内。
    """

    root = Path(source_dir)
    report = ScanReport()
    if not root.exists():
        report.warnings.append(f"电子书目录不存在：{root}。")
        return report
    candidates = sorted(
        (path for path in root.rglob("*") if path.is_file()),
        key=lambda path: (path.suffix.lower() not in BOOK_TEXT_SUFFIXES, str(path.relative_to(root)).lower()),
    )
    for path in candidates:
        if path.name.startswith("~$"):
            continue
        suffix = path.suffix.lower()
        if suffix not in BOOK_SUPPORTED_SUFFIXES:
            continue
        relative_name = path.relative_to(root).as_posix()
        try:
            pages = parse_pdf(path) if suffix == ".pdf" else parse_book_text(path)
            if not pages:
                report.warnings.append(f"{relative_name} 没有可检索的段落，已跳过。")
                continue
            report.documents.append(
                ParsedDocument(
                    source_file=path.name,
                    source_type="book",
                    pages=pages,
                )
            )
            if all(not page.body.strip() for page in pages):
                report.warnings.append(
                    f"{relative_name} 未提取到可检索正文，已保留空章节记录。"
                )
        except Exception as exc:
            report.errors.append(f"{relative_name}：{exc}")
    return report
