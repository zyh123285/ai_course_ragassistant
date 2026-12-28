"""电子书 PDF 文本抽取：按书签/章节和段落生成轻量 Markdown 分卷。

只提取文字，不读取或保存 PDF 内的图片；原始 PDF 可由调用方在成功后移到备份目录。
"""

from __future__ import annotations

import math
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pypdf import PdfReader

from .config import COURSE_BOOK_RAW_DIR, MAX_BOOK_TEXT_BYTES
from .text_utils import clean_text


_SPECIAL_HEADINGS = {"封面", "译者序", "序言", "前言", "目录", "封底"}
_CHAPTER_PREFIX_RE = re.compile(r"^第\s*\S+\s*章\s*")
_CHAPTER_TITLE_RE = re.compile(r"^(第\s*\d+\s*章|附录\s*[A-Z]|封面$|译者序$|序言$|前言$|目录$|封底$)")
_NUMBERED_HEADING_RE = re.compile(r"^\d+(?:\.\d+){1,3}\s+[^\s]")
_SHORT_CHAPTER_MARK_RE = re.compile(r"^第\s*[/0-9一二三四五六七八九十]+\s*章\s*$")


class BookExtractionError(RuntimeError):
    """电子书无法抽取、不是文字版或输出校验失败。"""


@dataclass(slots=True)
class ExtractedBook:
    """一次 PDF 抽取的结果摘要。"""

    source_pdf: Path
    output_dir: Path
    page_count: int = 0
    text_page_count: int = 0
    total_chars: int = 0
    paragraph_count: int = 0
    outputs: list[Path] = field(default_factory=list)
    moved_to: Path | None = None

    @property
    def file_sizes(self) -> dict[str, int]:
        return {path.name: path.stat().st_size for path in self.outputs}


def _walk_outline(reader: PdfReader) -> list[Any]:
    def walk(items: Any):
        if isinstance(items, list):
            for item in items:
                yield from walk(item)
        else:
            yield items

    try:
        return list(walk(reader.outline))
    except Exception:
        return []


def _outline_entries(reader: PdfReader) -> list[tuple[int, str]]:
    """返回按书签原始顺序排列的 (PDF 页码, 标题)。"""

    entries: list[tuple[int, str]] = []
    for item in _walk_outline(reader):
        title = clean_text(str(getattr(item, "title", "") or "")).replace("\n", " ")
        title = re.sub(r"\s+", " ", title).strip()
        if not title:
            continue
        try:
            page = int(reader.get_destination_page_number(item)) + 1
        except Exception:
            continue
        entries.append((page, title))
    return entries


def _outline_by_page(entries: list[tuple[int, str]]) -> dict[int, list[str]]:
    mapping: dict[int, list[str]] = {}
    for page, title in entries:
        mapping.setdefault(page, []).append(title)
    return mapping


def _chapter_units(
    entries: list[tuple[int, str]],
    page_count: int,
    fallback_title: str,
) -> list[dict[str, Any]]:
    starts: list[tuple[int, str]] = []
    for page, title in entries:
        if _CHAPTER_TITLE_RE.match(title):
            starts.append((page, title))
    if not starts:
        return [{"title": fallback_title, "start": 1, "end": max(1, page_count)}]
    # 同一页偶尔出现多个章节级标题时只采用第一个，避免产生空章节。
    starts.sort(key=lambda item: item[0])
    deduped: list[tuple[int, str]] = []
    for page, title in starts:
        if not deduped or deduped[-1][0] != page:
            deduped.append((page, title))
    units: list[dict[str, Any]] = []
    for index, (start, title) in enumerate(deduped):
        end = (deduped[index + 1][0] - 1) if index + 1 < len(deduped) else page_count
        if start <= end:
            units.append({"title": title, "start": start, "end": end})
    return units


def _norm_title(value: str) -> str:
    return re.sub(r"\s+", "", clean_text(value or ""))


def _heading_level(title: str) -> int:
    text = clean_text(title).strip()
    if text in _SPECIAL_HEADINGS or _CHAPTER_TITLE_RE.match(text):
        return 1
    if re.match(r"^\d+\.\d+\.\d+\.\d+\s+", text):
        return 4
    if re.match(r"^\d+\.\d+\.\d+\s+", text):
        return 3
    return 2


def _join_wrapped_lines(previous: str, current: str) -> str:
    prev = previous.rstrip()
    nxt = current.lstrip()
    if not prev:
        return nxt
    if not nxt:
        return prev
    if prev.endswith("-") and nxt[:1].isalpha():
        return prev[:-1] + nxt
    if prev[-1].isascii() and nxt[0].isascii():
        return prev + " " + nxt
    return prev + nxt


def _is_running_header(line: str) -> bool:
    text = line.strip()
    if not text or len(text) > 100:
        return False
    if "理解深度学习" in text:
        return True
    if re.match(r"^第\s*\S+\s*章.{0,40}\s+\d+\s*$", text):
        return True
    return False


def _clean_layout_events(
    layout_text: str,
    *,
    chapter_title: str,
    outline_titles: list[str],
    known_titles: set[str],
) -> list[tuple[str, str]]:
    """把一页 layout 文本转成 heading/paragraph 事件，保留段落与标题。"""

    lines = [line.replace("\r", "").rstrip() for line in str(layout_text or "").split("\n")]
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()

    first_nonempty = next((i for i, line in enumerate(lines) if line.strip()), None)
    if first_nonempty is not None:
        first = lines[first_nonempty].strip()
        short_chapter = _CHAPTER_PREFIX_RE.sub("", chapter_title).strip()
        next_nonempty = next(
            (i for i in range(first_nonempty + 1, len(lines)) if lines[i].strip()),
            None,
        )
        if _is_running_header(first):
            lines[first_nonempty] = ""
        elif (
            _SHORT_CHAPTER_MARK_RE.match(first)
            and next_nonempty is not None
            and short_chapter
            and _norm_title(lines[next_nonempty]) == _norm_title(short_chapter)
        ):
            lines[first_nonempty] = ""
            lines[next_nonempty] = ""

    events: list[tuple[str, str]] = []
    paragraphs: list[str] = []
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        if not buffer:
            return
        paragraph = ""
        for line in buffer:
            paragraph = _join_wrapped_lines(paragraph, line)
        paragraph = clean_text(paragraph)
        if paragraph:
            events.append(("paragraph", paragraph))
            paragraphs.append(paragraph)
        buffer = []

    for raw_line in lines:
        stripped = raw_line.strip()
        if not stripped:
            flush()
            continue
        leading_spaces = len(raw_line) - len(raw_line.lstrip(" "))
        normalized = _norm_title(stripped)
        # 只用 PDF 书签目录里的标题做精确匹配；目录页的 “第1章 引言......1”
        # 或正文中以“第7章讨论…”开头的句子不能误判为标题。
        if normalized in known_titles:
            flush()
            heading = clean_text(stripped).replace("\n", " ")
            heading = re.sub(r"\s+", " ", heading).strip()
            events.append(("heading", heading))
            continue
        if buffer and leading_spaces >= 2:
            flush()
        buffer.append(stripped)
    flush()

    # 有些页面的标题在 PDF 文本层里错字/断行，使用书签补齐；已出现的标题不重复插入。
    found_headings = {_norm_title(text) for kind, text in events if kind == "heading"}
    missing = [title for title in outline_titles if _norm_title(title) not in found_headings]
    if missing:
        events = [("heading", title) for title in missing] + events
    return events


def _render_page_events(events: list[tuple[str, str]]) -> str:
    blocks: list[str] = []
    for kind, text in events:
        if kind == "heading":
            blocks.append(f"{'#' * _heading_level(text)} {text}")
        else:
            # 电子书里的代码示例常以 "# create ..." 注释开头；转义后避免被
            # Markdown 解析器误当成标题。
            blocks.append(re.sub(r"(?m)^(#)", r"\\\1", text))
    return "\n\n".join(block for block in blocks if block.strip())


def _partition_chapter_blocks(
    blocks: list[dict[str, Any]],
    part_count: int,
) -> list[list[dict[str, Any]]]:
    """按章节边界连续分卷，动态规划尽量让每卷字节/字符量均衡。"""

    n = len(blocks)
    k = max(1, min(int(part_count), n))
    if k == 1:
        return [blocks]
    sizes = [int(block.get("char_count", len(block.get("text", "")))) for block in blocks]
    prefix = [0]
    for size in sizes:
        prefix.append(prefix[-1] + size)
    inf = float("inf")
    dp = [[inf] * (k + 1) for _ in range(n + 1)]
    parent = [[-1] * (k + 1) for _ in range(n + 1)]
    dp[0][0] = 0.0
    for parts in range(1, k + 1):
        for end in range(parts, n + 1):
            for start in range(parts - 1, end):
                if dp[start][parts - 1] == inf:
                    continue
                score = max(dp[start][parts - 1], float(prefix[end] - prefix[start]))
                if score < dp[end][parts]:
                    dp[end][parts] = score
                    parent[end][parts] = start
    groups: list[list[dict[str, Any]]] = []
    end = n
    for parts in range(k, 0, -1):
        start = parent[end][parts]
        groups.append(blocks[start:end])
        end = start
    groups.reverse()
    return groups


def extract_book_pdf(
    pdf_path: Path | str,
    output_dir: Path | str,
    *,
    part_count: int = 5,
    max_part_bytes: int = MAX_BOOK_TEXT_BYTES,
    min_text_page_ratio: float = 0.5,
    move_pdf: bool = False,
    raw_dir: Path | str = COURSE_BOOK_RAW_DIR,
) -> ExtractedBook:
    """抽取文字版 PDF 为分卷 Markdown；默认不移动原 PDF，由调用方显式请求。"""

    source = Path(pdf_path)
    target_dir = Path(output_dir)
    if not source.is_file():
        raise BookExtractionError(f"PDF 不存在：{source}")
    reader = PdfReader(str(source), strict=False)
    if reader.is_encrypted:
        try:
            unlocked = reader.decrypt("")
        except Exception as exc:
            raise BookExtractionError("PDF 已加密且无法用空密码打开") from exc
        if not unlocked:
            raise BookExtractionError("PDF 已加密，请先解除密码保护")
    page_count = len(reader.pages)
    if page_count <= 0:
        raise BookExtractionError("PDF 没有可读取的页面")

    layout_pages: list[str] = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text(extraction_mode="layout") or ""
        except Exception:
            text = ""
        if not text.strip():
            try:
                text = page.extract_text() or ""
            except Exception:
                text = ""
        layout_pages.append(text)
    text_page_count = sum(1 for text in layout_pages if len(text.strip()) >= 20)
    text_ratio = text_page_count / page_count
    if text_ratio < float(min_text_page_ratio):
        raise BookExtractionError(
            f"PDF 似乎不是文字版（有文本的页 {text_page_count}/{page_count}，"
            f"比例 {text_ratio:.1%}），未生成文件也未移动原文件"
        )

    entries = _outline_entries(reader)
    outline_by_page = _outline_by_page(entries)
    known_titles = {_norm_title(title) for _page, title in entries}
    units = _chapter_units(entries, page_count, source.stem)
    page_to_title: dict[int, str] = {}
    chapter_blocks: list[dict[str, Any]] = []
    total_chars = 0
    paragraph_count = 0

    for unit in units:
        start, end = int(unit["start"]), int(unit["end"])
        parts: list[str] = []
        for page_number in range(start, end + 1):
            if page_number < 1 or page_number > page_count:
                continue
            events = _clean_layout_events(
                layout_pages[page_number - 1],
                chapter_title=str(unit["title"]),
                outline_titles=outline_by_page.get(page_number, []),
                known_titles=known_titles,
            )
            paragraph_count += sum(1 for kind, _ in events if kind == "paragraph")
            rendered = _render_page_events(events)
            if rendered.strip():
                parts.append(rendered)
            page_to_title[page_number] = str(unit["title"])
        text = "\n\n".join(parts).strip()
        if not text:
            continue
        total_chars += sum(len(value) for value in parts)
        chapter_blocks.append(
            {"title": str(unit["title"]), "text": text, "char_count": len(text)}
        )

    if not chapter_blocks:
        raise BookExtractionError("PDF 文字层没有产出任何可保存内容")

    # 目标分卷数同时受单文件 5MB 上限约束；章节块只按章节边界切分。
    total_bytes_estimate = sum(len(block["text"].encode("utf-8")) + 64 for block in chapter_blocks)
    needed_parts = max(1, math.ceil(total_bytes_estimate / max(1, int(max_part_bytes))))
    groups = _partition_chapter_blocks(chapter_blocks, max(int(part_count), needed_parts))
    target_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for part_index, group in enumerate(groups, start=1):
        header = f"# {source.stem}（分卷 {part_index}/{len(groups)}）"
        content = header + "\n\n" + "\n\n".join(block["text"] for block in group) + "\n"
        encoded = content.encode("utf-8")
        if len(encoded) > int(max_part_bytes):
            raise BookExtractionError(
                f"分卷 {part_index} 超过 {int(max_part_bytes)} 字节（实际 {len(encoded)}），"
                "请增加 part_count 或拆分章节"
            )
        output_path = target_dir / f"{source.stem}_part{part_index}.md"
        output_path.write_text(content, encoding="utf-8")
        outputs.append(output_path)

    moved_to: Path | None = None
    if move_pdf:
        raw_directory = Path(raw_dir)
        raw_directory.mkdir(parents=True, exist_ok=True)
        destination = raw_directory / source.name
        if destination.exists():
            if destination.stat().st_size == source.stat().st_size:
                source.unlink()
                moved_to = destination
            else:
                raise BookExtractionError(f"备份目标已存在且大小不同：{destination}")
        else:
            shutil.move(str(source), str(destination))
            moved_to = destination

    return ExtractedBook(
        source_pdf=source,
        output_dir=target_dir,
        page_count=page_count,
        text_page_count=text_page_count,
        total_chars=total_chars,
        paragraph_count=paragraph_count,
        outputs=outputs,
        moved_to=moved_to,
    )


def extract_all_books(
    book_dir: Path | str,
    *,
    raw_dir: Path | str = COURSE_BOOK_RAW_DIR,
    part_count: int = 5,
    max_part_bytes: int = MAX_BOOK_TEXT_BYTES,
    move_pdf: bool = True,
) -> list[ExtractedBook]:
    """抽取目录中的全部文字版 PDF；失败的文件保留原位置并让调用方报告。"""

    directory = Path(book_dir)
    reports: list[ExtractedBook] = []
    for pdf_path in sorted(directory.glob("*.pdf")):
        if pdf_path.name.startswith("~$"):
            continue
        reports.append(
            extract_book_pdf(
                pdf_path,
                directory,
                part_count=part_count,
                max_part_bytes=max_part_bytes,
                move_pdf=move_pdf,
                raw_dir=raw_dir,
            )
        )
    return reports
