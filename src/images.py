"""PPT 内嵌位图提取、哈希去重、图片映射与按引用查找。

只使用 python-pptx 已读取到的位图字节，不依赖 OCR / torch / GPU；支持 png、jpg、jpeg。
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

from .config import (
    COURSE_PPT_DIR,
    IMAGE_DIR,
    IMAGE_LOOKUP_TOP_HITS,
    IMAGE_MAP_PATH,
    IMAGE_MAX_PER_PAGE,
    IMAGE_MAX_TOTAL,
    IMAGE_NEIGHBOR_PAGE_WINDOW,
    MIN_IMAGE_BYTES,
    MIN_IMAGE_SIDE_PX,
    PROJECT_ROOT,
)
from .models import ParsedDocument, RetrievalHit, ScanReport


ALLOWED_IMAGE_EXTENSIONS = {"png", "jpg", "jpeg"}
IMAGE_MAP_VERSION = 1
_UNSAFE_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WHITESPACE_RE = re.compile(r"\s+")


def _walk_shapes(shapes: Iterable) -> Iterable:
    """递归展开组合形状，组合内的图片也能被提取。"""

    for shape in shapes:
        try:
            is_group = getattr(shape, "shape_type", None) == MSO_SHAPE_TYPE.GROUP
            if is_group:
                yield from _walk_shapes(shape.shapes)
            else:
                yield shape
        except (AttributeError, ValueError, TypeError):
            continue


def _is_picture_shape(shape) -> bool:
    """按 shape_type 或 image 属性判断是否为内嵌图片。"""

    try:
        if getattr(shape, "shape_type", None) == MSO_SHAPE_TYPE.PICTURE:
            return True
        return hasattr(shape, "image")
    except (AttributeError, ValueError, TypeError):
        return False


def _safe_source_stem(source_file: str) -> str:
    """保留中文文件名但去掉 Windows 非法字符，作为配图文件前缀。"""

    stem = _UNSAFE_FILENAME_RE.sub("_", Path(source_file).stem).strip(" .")
    return stem[:120] or "ppt"


def path_for_metadata(path: Path | str, base_dir: Path | str = PROJECT_ROOT) -> str:
    """优先写项目相对路径（便于迁移），不在基准目录下时退回绝对 POSIX 路径。"""

    target = Path(path).resolve()
    try:
        return target.relative_to(Path(base_dir).resolve()).as_posix()
    except ValueError:
        return target.as_posix()


def resolve_image_path(image_path: str | Path, base_dir: Path | str = PROJECT_ROOT) -> Path:
    """把映射表中的 image_path 解析为本地可读路径。"""

    candidate = Path(image_path)
    return candidate if candidate.is_absolute() else Path(base_dir) / candidate


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def extract_image_map(
    report: ScanReport,
    source_dir: Path | str = COURSE_PPT_DIR,
    image_dir: Path | str = IMAGE_DIR,
    image_map_path: Path | str = IMAGE_MAP_PATH,
    *,
    reset: bool = True,
    min_side_px: int = MIN_IMAGE_SIDE_PX,
    min_bytes: int = MIN_IMAGE_BYTES,
    base_dir: Path | str = PROJECT_ROOT,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    遍历已解析文档对应的 PPTX，保存合格位图并写出图片映射。

    - 过滤宽或高小于 100 像素、字节数小于 5KB、非 png/jpg/jpeg 的图片；
    - 用 SHA-256 对原始字节去重：同一图片只写一个文件，多个出现位置共享 image_path；
    - 文件名：{PPT 文件名去后缀}_slide{页码:03d}_{序号:02d}.{ext}；
    - 返回 (逐出现位置的图片记录列表, 汇总统计)，统计与映射同时写入 image_map.json。
    """

    image_directory = Path(image_dir)
    map_path = Path(image_map_path)
    if reset and image_directory.exists():
        # 这是构建产物目录，重建时清掉旧图，避免资料删除后残留失效配图。
        shutil.rmtree(image_directory)
    image_directory.mkdir(parents=True, exist_ok=True)

    source_paths: dict[str, Path] = {}
    source_root = Path(source_dir)
    if source_root.exists():
        for candidate in source_root.rglob("*"):
            if (
                candidate.is_file()
                and candidate.suffix.lower() == ".pptx"
                and not candidate.name.startswith("~$")
            ):
                source_paths[candidate.name] = candidate

    records: list[dict[str, Any]] = []
    seen_hashes: dict[str, str] = {}
    covered_pages: set[tuple[str, int]] = set()
    counters = {
        "candidate_count": 0,
        "occurrence_count": 0,
        "duplicate_occurrence_count": 0,
        "skipped_unsupported_format": 0,
        "skipped_small_dimension": 0,
        "skipped_small_file": 0,
        "skipped_error": 0,
        "skipped_file": 0,
    }
    unique_size_bytes = 0

    pptx_documents = [document for document in report.documents if document.source_type == "pptx"]
    for document in pptx_documents:
        pptx_path = source_paths.get(document.source_file, source_root / document.source_file)
        if not pptx_path.is_file():
            counters["skipped_file"] += 1
            continue
        try:
            presentation = Presentation(str(pptx_path))
        except Exception:
            counters["skipped_file"] += 1
            continue
        pages_by_number = {page.page: page for page in document.pages}
        source_file = document.source_file

        for page_number, slide in enumerate(presentation.slides, start=1):
            page = pages_by_number.get(page_number)
            slide_title = page.title if page is not None else f"第{page_number}页"
            accepted_sequence = 0
            for shape in _walk_shapes(slide.shapes):
                if not _is_picture_shape(shape):
                    continue
                counters["candidate_count"] += 1
                try:
                    image = shape.image
                    blob = image.blob
                    ext = str(image.ext).lower()
                    width, height = image.size
                except Exception:
                    counters["skipped_error"] += 1
                    continue

                if ext not in ALLOWED_IMAGE_EXTENSIONS:
                    counters["skipped_unsupported_format"] += 1
                    continue
                if int(width) < min_side_px or int(height) < min_side_px:
                    counters["skipped_small_dimension"] += 1
                    continue
                if len(blob) < min_bytes:
                    counters["skipped_small_file"] += 1
                    continue

                accepted_sequence += 1
                digest = hashlib.sha256(blob).hexdigest()
                if digest in seen_hashes:
                    relative_path = seen_hashes[digest]
                    counters["duplicate_occurrence_count"] += 1
                else:
                    stem = _safe_source_stem(source_file)
                    filename = f"{stem}_slide{page_number:03d}_{accepted_sequence:02d}.{ext}"
                    target = image_directory / filename
                    try:
                        target.write_bytes(blob)
                    except OSError:
                        counters["skipped_error"] += 1
                        continue
                    relative_path = path_for_metadata(target, base_dir=base_dir)
                    seen_hashes[digest] = relative_path
                    unique_size_bytes += len(blob)

                counters["occurrence_count"] += 1
                covered_pages.add((source_file, page_number))
                records.append(
                    {
                        "image_id": f"img_{digest[:16]}",
                        "image_path": relative_path,
                        "source_file": source_file,
                        "page": int(page_number),
                        "slide_title": slide_title,
                        "width": int(width),
                        "height": int(height),
                        "size_bytes": int(len(blob)),
                        "sha256": digest,
                        "ext": ext,
                        "sequence": int(accepted_sequence),
                    }
                )

    stats: dict[str, Any] = {
        **counters,
        "image_count": len(seen_hashes),
        "covered_page_count": len(covered_pages),
        "unique_size_bytes": unique_size_bytes,
        "min_side_px": int(min_side_px),
        "min_bytes": int(min_bytes),
    }
    payload = {
        "version": IMAGE_MAP_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "image_root": path_for_metadata(image_directory, base_dir=base_dir),
        "stats": stats,
        "images": records,
    }
    _write_json(map_path, payload)
    return records, stats


def load_image_map(
    image_map_path: Path | str = IMAGE_MAP_PATH,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """读取图片映射；旧索引没有该文件或文件损坏时返回空结构，不影响文本问答。"""

    path = Path(image_map_path)
    if not path.exists():
        return [], {}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        records = payload.get("images", [])
        stats = payload.get("stats", {})
        if not isinstance(records, list):
            return [], {}
        return [record for record in records if isinstance(record, dict)], (
            stats if isinstance(stats, dict) else {}
        )
    except (OSError, ValueError, TypeError):
        return [], {}


def find_images_for_hits(
    hits: Sequence[RetrievalHit | Mapping[str, Any]],
    image_map: Sequence[Mapping[str, Any]],
    *,
    top_hits: int = IMAGE_LOOKUP_TOP_HITS,
    page_window: int = IMAGE_NEIGHBOR_PAGE_WINDOW,
    max_per_page: int = IMAGE_MAX_PER_PAGE,
    max_total: int = IMAGE_MAX_TOTAL,
) -> list[dict[str, Any]]:
    """
    按前 top_hits 条引用查找同文件命中页 ±page_window 页的配图。

    返回的字典是映射记录的浅拷贝，并附带 hit_rank / matched_page / is_neighbor；
    同一图片路径只保留一次，同一页最多 max_per_page 张，总计最多 max_total 张。
    """

    if not image_map or top_hits <= 0 or max_total <= 0 or max_per_page <= 0:
        return []

    lookup: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for item in image_map:
        if not isinstance(item, Mapping):
            continue
        try:
            source_file = str(item.get("source_file") or "")
            page = int(item.get("page") or 0)
            image_path = str(item.get("image_path") or "")
        except (TypeError, ValueError):
            continue
        if source_file and page > 0 and image_path:
            lookup[(source_file, page)].append(dict(item))

    selected: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    page_counts: dict[tuple[str, int], int] = defaultdict(int)
    offsets = [0]
    for distance in range(1, page_window + 1):
        offsets.extend([-distance, distance])

    for hit_rank, hit in enumerate(list(hits)[:top_hits], start=1):
        if isinstance(hit, Mapping):
            source_file = str(hit.get("source_file") or "")
            raw_pages = hit.get("pages")
            if not isinstance(raw_pages, (list, tuple, set)):
                raw_pages = [hit.get("page")]
        else:
            source_file = str(getattr(hit, "source_file", "") or "")
            raw_pages = getattr(hit, "pages", None) or [getattr(hit, "page", 0)]
        primary_pages: set[int] = set()
        for value in raw_pages:
            try:
                page = int(value)
            except (TypeError, ValueError):
                continue
            if page > 0:
                primary_pages.add(page)
        if not source_file or not primary_pages:
            continue

        candidate_pages: list[int] = []
        for offset in offsets:
            for page in sorted(primary_pages):
                candidate = page + offset
                if candidate > 0 and candidate not in candidate_pages:
                    candidate_pages.append(candidate)

        for candidate in candidate_pages:
            page_key = (source_file, candidate)
            for image in lookup.get(page_key, []):
                if len(selected) >= max_total:
                    return selected
                image_path = str(image.get("image_path") or "")
                if not image_path or image_path in seen_paths:
                    continue
                if page_counts[page_key] >= max_per_page:
                    break
                copied = dict(image)
                copied["hit_rank"] = hit_rank
                copied["matched_page"] = candidate
                copied["is_neighbor"] = candidate not in primary_pages
                selected.append(copied)
                seen_paths.add(image_path)
                page_counts[page_key] += 1
    return selected
