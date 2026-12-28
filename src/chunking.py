"""按页感知的滑窗切块：目标约 450 字、重叠约 50 字，并保留完整来源元数据。"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Sequence

from .config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    MAX_CHUNK_CHARS,
    MIN_CHUNK_CHARS,
)
from .models import Chunk, ParsedDocument, ParsedPage
from .text_utils import clean_text


_BREAK_RE = re.compile(r"\n+|[。！？；!?;]")


def format_page_block(page: ParsedPage) -> str:
    """把一页格式化成带页码标记的块；备注只在存在时加入，避免无意义占位。"""

    header = f"【第{page.page}页｜{clean_text(page.title).replace(chr(10), ' ')}】"
    sections = [header]
    body = clean_text(page.body)
    if body:
        sections.append(body)
    notes = clean_text(page.notes)
    if notes:
        sections.append(f"〔备注〕\n{notes}")
    return "\n".join(sections)


def _natural_break_score(text: str, end: int, desired: int) -> float:
    """在目标长度附近优先选择自然段/句末，避免把句子拦腰截断。"""

    distance = abs(end - desired)
    if text[max(0, end - 2) : end] == "\n\n":
        return distance - 36.0
    if text[max(0, end - 1) : end] == "\n":
        return distance - 14.0
    if text[max(0, end - 1) : end] in {"。", "！", "？", "；", "!", "?", ";"}:
        return distance - 8.0
    return distance


def _select_window_end(
    text: str,
    start: int,
    target: int,
    limit: int,
    min_chars: int,
) -> int:
    """在 [start + min_chars, limit] 内选择最接近目标长度的自然边界。"""

    total = len(text)
    hard_end = min(total, limit)
    if hard_end - start < min_chars:
        return hard_end
    if hard_end == total:
        return total

    desired = min(total, start + target, hard_end)
    low = start + min_chars
    boundaries: list[int] = []
    for match in _BREAK_RE.finditer(text, low, hard_end):
        boundaries.append(match.end())
    if not boundaries:
        return hard_end
    return min(boundaries, key=lambda end: (_natural_break_score(text, end, desired), -end))


def _can_partition_suffix(
    remaining_chars: int,
    min_chars: int,
    max_chars: int,
    overlap: int,
) -> bool:
    """
    判断从某个结束点之后（含下一块需与当前块重叠的 overlap 字）能否继续切成合法块。

    k 个后续块能覆盖的字数范围为：
      [min + (k-1)(min-overlap), max + (k-1)(max-overlap)]
    前一块结束后，下一块的起点已经回退 overlap 字，因此 remaining 为剩余原文加上 overlap。
    """

    if remaining_chars == 0:
        return True
    if remaining_chars < min_chars:
        return False
    low = min_chars
    high = max_chars
    while low <= remaining_chars:
        if remaining_chars <= high:
            return True
        low += min_chars - overlap
        high += max_chars - overlap
    return False


def _window_ranges(
    total_chars: int,
    text: str,
    chunk_size: int,
    overlap: int,
    min_chars: int,
    max_chars: int,
) -> list[tuple[int, int]]:
    """
    生成连续覆盖全文的字符窗口。

    窗口优先在自然边界结束，并检查结束点之后的剩余文本仍能被切成合法长度，
    从而尽量让每一块都落在约 300–500 字，而不是留下很短的尾部碎片。
    """

    if total_chars <= 0:
        return []
    if not (0 <= overlap < chunk_size <= max_chars):
        raise ValueError("切块参数需满足：0 <= overlap < chunk_size <= max_chars")
    if min_chars <= overlap:
        raise ValueError("min_chars 必须大于 overlap，否则可能出现无法推进的窗口")

    ranges: list[tuple[int, int]] = []
    start = 0
    while start < total_chars:
        limit = min(total_chars, start + max_chars)
        # 当整段剩余内容可放入一块时直接收尾，避免制造只有几十字的碎片尾块。
        if total_chars - start <= max_chars:
            end = total_chars
        else:
            desired = min(total_chars, start + chunk_size, limit)
            feasible_boundaries: list[int] = []
            for match in _BREAK_RE.finditer(text, start + min_chars, limit):
                candidate_end = match.end()
                suffix_chars = total_chars - candidate_end + overlap
                if _can_partition_suffix(suffix_chars, min_chars, max_chars, overlap):
                    feasible_boundaries.append(candidate_end)

            if feasible_boundaries:
                end = min(
                    feasible_boundaries,
                    key=lambda position: (
                        _natural_break_score(text, position, desired),
                        abs((position - start) - chunk_size),
                        -position,
                    ),
                )
            else:
                # 自然边界都不满足尾部可切分条件时，在 300–500 内寻找最接近目标长度的可行硬切点。
                picked: int | None = None
                lengths = sorted(
                    range(min_chars, max_chars + 1),
                    key=lambda length: (abs(length - chunk_size), -length),
                )
                for length in lengths:
                    candidate_end = start + length
                    if candidate_end >= total_chars:
                        continue
                    suffix_chars = total_chars - candidate_end + overlap
                    if _can_partition_suffix(suffix_chars, min_chars, max_chars, overlap):
                        picked = candidate_end
                        break
                end = picked if picked is not None else _select_window_end(
                    text=text,
                    start=start,
                    target=desired,
                    limit=limit,
                    min_chars=min_chars,
                )
        if end <= start:
            end = min(total_chars, start + max_chars)
        ranges.append((start, end))
        if end >= total_chars:
            break
        start = end - overlap
    return ranges


def chunk_document(
    document: ParsedDocument,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    min_chars: int = MIN_CHUNK_CHARS,
    max_chars: int = MAX_CHUNK_CHARS,
) -> list[Chunk]:
    """切分一个文档；每个块记录 source_file、page、pages、title、chunk_id。"""

    if not document.pages:
        return []

    blocks: list[str] = [format_page_block(page) for page in document.pages]
    text_parts: list[str] = []
    spans: list[tuple[int, int, ParsedPage]] = []
    cursor = 0
    for index, block in enumerate(blocks):
        if index:
            text_parts.append("\n\n")
            cursor += 2
        block_start = cursor
        text_parts.append(block)
        cursor += len(block)
        spans.append((block_start, cursor, document.pages[index]))
    full_text = "".join(text_parts)
    if not full_text.strip():
        return []

    ranges = _window_ranges(
        total_chars=len(full_text),
        text=full_text,
        chunk_size=chunk_size,
        overlap=overlap,
        min_chars=min_chars,
        max_chars=max_chars,
    )

    pages_by_number = {page.page: page for page in document.pages}
    chunks: list[Chunk] = []
    stem = Path(document.source_file).stem
    for local_index, (start, end) in enumerate(ranges, start=1):
        piece = full_text[start:end].strip()
        if not piece:
            continue
        covered = sorted(
            {
                page.page
                for block_start, block_end, page in spans
                if start < block_end and end > block_start
            }
        )
        if not covered:
            # 理论上不会发生；为极端空白页保留保底来源信息。
            covered = [document.pages[0].page]
        first_page = covered[0]
        title = pages_by_number.get(first_page, document.pages[0]).title
        chunks.append(
            Chunk(
                chunk_id=f"{stem}-p{first_page:04d}-{local_index:03d}",
                source_file=document.source_file,
                page=first_page,
                title=title,
                text=piece,
                pages=covered,
                source_type="book" if document.source_type == "book" else "ppt",
            )
        )
    return chunks


def chunk_documents(
    documents: Sequence[ParsedDocument],
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
    min_chars: int = MIN_CHUNK_CHARS,
    max_chars: int = MAX_CHUNK_CHARS,
) -> list[Chunk]:
    """批量切分全部已解析文档。"""

    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(
            chunk_document(
                document,
                chunk_size=chunk_size,
                overlap=overlap,
                min_chars=min_chars,
                max_chars=max_chars,
            )
        )
    return chunks
