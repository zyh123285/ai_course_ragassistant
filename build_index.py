"""命令行重建课程 PPT 索引：python build_index.py"""

from __future__ import annotations

import sys
import time

from src.config import INDEX_DIR, load_environment
from src.index import IndexBuildError, build_and_save_index


def _prepare_console() -> None:
    """尽量让 Windows 终端按 UTF-8 输出中文；不支持时保持原编码。"""

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass


def main() -> int:
    _prepare_console()
    load_environment()
    print("=" * 64)
    print("人工智能高级课程 PPT · RAG 知识库索引重建")
    print("=" * 64)
    started = time.perf_counter()
    try:
        index, report = build_and_save_index()
    except IndexBuildError as exc:
        print(f"[失败] {exc}")
        print("请确认 data/course_ppts/ 中至少有可解析的 .pptx 或 .pdf 文件。")
        return 1
    except Exception as exc:
        print(f"[失败] 未预期错误（{type(exc).__name__}）：{exc}")
        return 1

    stats = index.stats
    elapsed = time.perf_counter() - started
    print(f"索引目录：{INDEX_DIR}")
    print(f"向量后端：{index.embedding_backend.name.upper()}")
    print(
        f"知识库统计：{stats['file_count']} 个文件"
        f"（PPTX {stats['pptx_count']}，PDF {stats['pdf_count']}）· "
        f"{stats['page_count']} 页 · {stats['chunk_count']} 个切块"
    )
    print(
        f"切块长度：最短 {stats['chunk_chars_min']} 字，"
        f"平均 {stats['chunk_chars_avg']} 字，最长 {stats['chunk_chars_max']} 字"
    )
    print(f"含演讲者备注的页数：{stats['note_page_count']}")
    image_stats = index.image_stats
    if image_stats:
        print(
            f"配图提取总数（按哈希去重后的图片文件）：{image_stats.get('image_count', 0)} 张"
        )
        print(
            f"配图出现位置：{image_stats.get('occurrence_count', 0)} 个"
            f"（重复出现并复用同一文件 {image_stats.get('duplicate_occurrence_count', 0)} 个）"
        )
        print(
            f"配图覆盖页数：{image_stats.get('covered_page_count', 0)} 页"
            f" · 跳过小图/图标 {int(image_stats.get('skipped_small_dimension', 0)) + int(image_stats.get('skipped_small_file', 0))} 个"
            f" · 跳过非 png/jpg/jpeg {image_stats.get('skipped_unsupported_format', 0)} 个"
        )
    else:
        print("配图提取：未提取到可用课件配图（图片映射为空）。")
    print("-" * 64)
    for file_info in index.metadata.get("files", []):
        print(
            f"  {file_info['source_file']}  |  {file_info['pages']} 页"
            f"  |  {file_info['chunks']} 个切块"
        )
    print("-" * 64)

    if report.old_ppt_files:
        print("[需要转换] 检测到旧版 .ppt 文件：")
        for name in report.old_ppt_files:
            print(f"  - {name}")
        print("  python-pptx 无法读取旧版二进制 .ppt；请在 PowerPoint/WPS 中另存为 .pptx，")
        print("  再放入 data/course_ppts/ 并重新运行 python build_index.py。其余文件已继续处理。")
    for warning in report.warnings:
        if "旧版 .ppt" not in warning:
            print(f"[提示] {warning}")
    for error in report.errors:
        print(f"[解析失败] {error}")

    print(f"索引已保存，耗时 {elapsed:.2f} 秒。")
    if report.errors:
        print("注意：有文件解析失败，已跳过；当前索引仅包含成功解析的文件。")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
