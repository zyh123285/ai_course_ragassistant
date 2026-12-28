"""知识库索引的构建、持久化与加载。"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import joblib

from .chunking import chunk_documents
from .config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COURSE_BOOK_DIR,
    COURSE_PPT_DIR,
    IMAGE_DIR,
    IMAGE_MAP_PATH,
    INDEX_DIR,
    INDEX_VERSION,
    MAX_CHUNK_CHARS,
    MIN_CHUNK_CHARS,
)
from .documents import scan_book_files, scan_course_files
from .embeddings import (
    BGEEmbeddingBackend,
    EmbeddingBackend,
    TfidfEmbeddingBackend,
    create_embedding_backend,
)
from .images import (
    extract_image_map,
    find_images_for_hits,
    load_image_map,
    path_for_metadata,
)
from .models import Chunk, ScanReport


class IndexBuildError(RuntimeError):
    """索引构建失败（没有可解析资料、向量化失败等）时抛出。"""


class IndexLoadError(RuntimeError):
    """索引文件缺失、损坏或版本不兼容时抛出。"""


def _write_json(path: Path, payload: Any) -> None:
    """UTF-8 写入 JSON；先写同目录临时文件再替换，降低半写文件风险。"""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _load_embedding_backend(index_dir: Path, name: str) -> EmbeddingBackend:
    if name == "tfidf":
        return TfidfEmbeddingBackend.load(index_dir)
    if name == "bge":
        return BGEEmbeddingBackend.load(index_dir)
    raise IndexLoadError(f"索引使用了未知向量后端：{name}")


def _build_metadata(
    report: ScanReport,
    chunks: Sequence[Chunk],
    backend: EmbeddingBackend,
    *,
    chunk_size: int,
    overlap: int,
    min_chars: int,
    max_chars: int,
) -> dict[str, Any]:
    """汇总界面统计与构建上下文，重建索引后无需再次扫描 PPT 即可展示。"""

    lengths = [len(chunk.text) for chunk in chunks]
    note_page_count = sum(
        1 for document in report.documents for page in document.pages if page.notes.strip()
    )
    files = [
        {
            "source_file": document.source_file,
            "source_type": document.source_type,
            "pages": len(document.pages),
            "chunks": sum(1 for chunk in chunks if chunk.source_file == document.source_file),
        }
        for document in report.documents
    ]
    pptx_count = sum(1 for document in report.documents if document.source_type == "pptx")
    pdf_count = sum(1 for document in report.documents if document.source_type == "pdf")
    book_count = sum(1 for document in report.documents if document.source_type == "book")
    book_paragraph_count = sum(
        1
        for document in report.documents
        if document.source_type == "book"
        for page in document.pages
        for block in re.split(r"\n\s*\n", page.body or "")
        if block.strip()
    )
    book_chunk_count = sum(1 for chunk in chunks if chunk.source_type == "book")
    return {
        "index_version": INDEX_VERSION,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "embedding_backend": backend.name,
        "embedding_config": backend.config(),
        "chunking": {
            "chunk_size": int(chunk_size),
            "chunk_overlap": int(overlap),
            "min_chunk_chars": int(min_chars),
            "max_chunk_chars": int(max_chars),
        },
        "stats": {
            "file_count": len(report.documents),
            "pptx_count": pptx_count,
            "pdf_count": pdf_count,
            "book_count": book_count,
            "book_paragraph_count": book_paragraph_count,
            "ppt_chunk_count": len(chunks) - book_chunk_count,
            "book_chunk_count": book_chunk_count,
            "page_count": sum(len(document.pages) for document in report.documents),
            "chunk_count": len(chunks),
            "note_page_count": note_page_count,
            "chunk_chars_min": min(lengths, default=0),
            "chunk_chars_max": max(lengths, default=0),
            "chunk_chars_avg": round(sum(lengths) / len(lengths), 1) if lengths else 0.0,
            "image_count": 0,
            "image_page_count": 0,
        },
        "image_stats": {},
        "image_map_file": None,
        "files": files,
        "warnings": list(report.warnings),
        "errors": list(report.errors),
    }


class KnowledgeIndex:
    """内存中的切块、向量后端、文档向量矩阵与元数据；可保存到磁盘。"""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedding_backend: EmbeddingBackend,
        embeddings: Any,
        metadata: dict[str, Any],
        image_map: Sequence[dict[str, Any]] | None = None,
        image_stats: dict[str, Any] | None = None,
    ) -> None:
        self.chunks = list(chunks)
        self.embedding_backend = embedding_backend
        self.embeddings = embeddings
        self.metadata = dict(metadata)
        self.image_map = [dict(item) for item in (image_map or [])]
        self.image_stats = dict(image_stats or metadata.get("image_stats") or {})

    @property
    def stats(self) -> dict[str, Any]:
        return dict(self.metadata.get("stats", {}))

    def images_for_hits(self, hits: Sequence[Any]) -> list[dict[str, Any]]:
        """按前 3 条命中引用查找同文件/页（含相邻 ±1 页）的课件配图。"""

        return find_images_for_hits(hits, self.image_map)

    @classmethod
    def build(
        cls,
        source_dir: Path | str = COURSE_PPT_DIR,
        *,
        book_dir: Path | str | None = None,
        use_bge: bool | None = None,
        chunk_size: int = CHUNK_SIZE,
        overlap: int = CHUNK_OVERLAP,
        min_chars: int = MIN_CHUNK_CHARS,
        max_chars: int = MAX_CHUNK_CHARS,
    ) -> tuple["KnowledgeIndex", ScanReport]:
        """扫描资料、切块、向量化并返回索引与扫描报告（不写磁盘）。"""

        report = scan_course_files(source_dir)
        # 默认对真实课程 PPT 目录自动附带电子书目录；显式传入其他 source_dir 的
        # 单元测试/独立索引保持“目录隔离”，除非同时显式传入 book_dir。
        resolved_book_dir = book_dir
        if (
            resolved_book_dir is None
            and Path(source_dir).resolve() == Path(COURSE_PPT_DIR).resolve()
        ):
            resolved_book_dir = COURSE_BOOK_DIR
        if resolved_book_dir is not None:
            book_report = scan_book_files(resolved_book_dir)
            report.documents.extend(book_report.documents)
            report.warnings.extend(book_report.warnings)
            report.errors.extend(book_report.errors)
        if not report.documents:
            details = (
                "；".join(report.warnings + report.errors)
                or "目录中没有 .pptx/.pdf 课件或 .md/.txt/.pdf 电子书资料"
            )
            raise IndexBuildError(f"没有可用于构建索引的课程资料。{details}")
        chunks = chunk_documents(
            report.documents,
            chunk_size=chunk_size,
            overlap=overlap,
            min_chars=min_chars,
            max_chars=max_chars,
        )
        if not chunks:
            raise IndexBuildError("文档解析成功，但没有生成任何可检索切块")

        backend = create_embedding_backend(use_bge=use_bge)
        try:
            backend.fit([chunk.text for chunk in chunks])
            embeddings = backend.embed_documents([chunk.text for chunk in chunks])
        except Exception as exc:
            raise IndexBuildError(
                f"向量化失败（{backend.name}）：{type(exc).__name__}: {exc}"
            ) from exc

        metadata = _build_metadata(
            report=report,
            chunks=chunks,
            backend=backend,
            chunk_size=chunk_size,
            overlap=overlap,
            min_chars=min_chars,
            max_chars=max_chars,
        )
        return cls(chunks=chunks, embedding_backend=backend, embeddings=embeddings, metadata=metadata), report

    def save(self, index_dir: Path | str = INDEX_DIR) -> Path:
        """保存切块、向量器、文档矩阵与元数据；元数据最后写入。"""

        target = Path(index_dir)
        target.mkdir(parents=True, exist_ok=True)
        self.embedding_backend.save(target)
        joblib.dump(self.embeddings, target / "embeddings.joblib")
        _write_json(target / "chunks.json", [chunk.to_dict() for chunk in self.chunks])
        _write_json(target / "metadata.json", self.metadata)
        return target

    @classmethod
    def load(
        cls,
        index_dir: Path | str = INDEX_DIR,
        *,
        image_map_path: Path | str | None = None,
    ) -> "KnowledgeIndex":
        """加载已保存索引；配图映射缺失/损坏时退化为无图模式，不影响文本问答。"""

        directory = Path(index_dir)
        metadata_path = directory / "metadata.json"
        chunks_path = directory / "chunks.json"
        embeddings_path = directory / "embeddings.joblib"
        missing = [p.name for p in (metadata_path, chunks_path, embeddings_path) if not p.exists()]
        if missing:
            raise IndexLoadError(f"索引文件不完整（缺少 {', '.join(missing)}），请点击“重建索引”。")
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            if int(metadata.get("index_version", -1)) != INDEX_VERSION:
                raise IndexLoadError("索引版本与当前代码不一致，请重建索引。")
            raw_chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
            chunks = [Chunk.from_dict(item) for item in raw_chunks]
            backend = _load_embedding_backend(directory, str(metadata["embedding_backend"]))
            embeddings = joblib.load(embeddings_path)
            if getattr(embeddings, "shape", (0,))[0] != len(chunks):
                raise IndexLoadError("索引内文档向量数量与切块数量不一致，请重建索引。")
            directory = directory.resolve()
            map_path = (
                Path(image_map_path)
                if image_map_path is not None
                else directory.parent / "image_map.json"
            )
            image_map, map_stats = load_image_map(map_path)
            image_stats = metadata.get("image_stats")
            if not isinstance(image_stats, dict) or not image_stats:
                image_stats = map_stats
            return cls(
                chunks=chunks,
                embedding_backend=backend,
                embeddings=embeddings,
                metadata=metadata,
                image_map=image_map,
                image_stats=image_stats,
            )
        except IndexLoadError:
            raise
        except Exception as exc:
            raise IndexLoadError(
                f"索引加载失败（{type(exc).__name__}）：{exc}。请点击“重建索引”。"
            ) from exc


def build_and_save_index(
    source_dir: Path | str = COURSE_PPT_DIR,
    index_dir: Path | str = INDEX_DIR,
    *,
    book_dir: Path | str | None = None,
    image_dir: Path | str = IMAGE_DIR,
    image_map_path: Path | str = IMAGE_MAP_PATH,
    extract_images: bool = True,
    reset_images: bool = True,
) -> tuple[KnowledgeIndex, ScanReport]:
    """一步完成文本索引 + 配图提取 + 保存；脚本与 Streamlit 重建按钮共用此入口。"""

    index, report = KnowledgeIndex.build(source_dir=source_dir, book_dir=book_dir)
    if extract_images:
        try:
            records, image_stats = extract_image_map(
                report=report,
                source_dir=source_dir,
                image_dir=image_dir,
                image_map_path=image_map_path,
                reset=reset_images,
            )
        except Exception as exc:
            raise IndexBuildError(
                f"文本索引已生成，但配图提取失败（{type(exc).__name__}）：{exc}"
            ) from exc
        index.image_map = records
        index.image_stats = image_stats
        index.metadata["image_stats"] = image_stats
        index.metadata["image_map_file"] = path_for_metadata(image_map_path)
        index.metadata["stats"]["image_count"] = int(image_stats.get("image_count", 0))
        index.metadata["stats"]["image_page_count"] = int(
            image_stats.get("covered_page_count", 0)
        )
    index.save(index_dir)
    return index, report
