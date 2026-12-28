"""从 data/course_books/ 的文字版 PDF 抽取分卷 Markdown。

用法：
    .\\.venv\\Scripts\\python.exe extract_course_books.py
    .\\.venv\\Scripts\\python.exe extract_course_books.py --keep-pdf

只抽取文本（pypdf layout 模式），不读取/保存 PDF 图片；成功后默认把原始大 PDF
移动到 data/course_books_raw/ 备份（该目录被 .gitignore 排除）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.book_extraction import BookExtractionError, extract_all_books
from src.config import (
    BOOK_TEXT_SUFFIXES,
    COURSE_BOOK_DIR,
    COURSE_BOOK_RAW_DIR,
    MAX_BOOK_TEXT_BYTES,
)


def _prepare_console() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def _format_size(size_bytes: int) -> str:
    if size_bytes >= 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.2f} MB"
    if size_bytes >= 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes} B"


def main(argv: list[str] | None = None) -> int:
    _prepare_console()
    parser = argparse.ArgumentParser(description="抽取课程电子书 PDF 为轻量 Markdown 分卷")
    parser.add_argument("--book-dir", type=Path, default=COURSE_BOOK_DIR)
    parser.add_argument("--raw-dir", type=Path, default=COURSE_BOOK_RAW_DIR)
    parser.add_argument("--part-count", type=int, default=5)
    parser.add_argument(
        "--max-part-mb",
        type=int,
        default=max(1, MAX_BOOK_TEXT_BYTES // (1024 * 1024)),
    )
    parser.add_argument(
        "--keep-pdf",
        action="store_true",
        help="只生成 Markdown，不把原 PDF 移到 data/course_books_raw/",
    )
    args = parser.parse_args(argv)
    max_part_bytes = max(1, int(args.max_part_mb)) * 1024 * 1024
    try:
        reports = extract_all_books(
            args.book_dir,
            raw_dir=args.raw_dir,
            part_count=args.part_count,
            max_part_bytes=max_part_bytes,
            move_pdf=not args.keep_pdf,
        )
    except BookExtractionError as exc:
        print(f"[失败] {exc}")
        return 1
    if not reports:
        existing = sorted(
            path for path in Path(args.book_dir).glob("*") if path.suffix.lower() in BOOK_TEXT_SUFFIXES
        )
        print(f"未找到待抽取的文字版 PDF；现有文本文件 {len(existing)} 个。")
        return 0
    for report in reports:
        print("=" * 68)
        print(f"PDF：{report.source_pdf.name}")
        print(
            f"页数：{report.page_count}，有文本页：{report.text_page_count}；"
            f"总字符：{report.total_chars}；提取段落：{report.paragraph_count}"
        )
        print(f"生成文本文件：{len(report.outputs)} 个")
        for output in report.outputs:
            print(f"  - {output.name}  {_format_size(output.stat().st_size)}")
        if report.moved_to is not None:
            print(f"原 PDF 已移到：{report.moved_to}")
        else:
            print("原 PDF 未移动（--keep-pdf）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
