"""电子书抽取、Markdown/TXT 解析、混合索引与 PPT 优先召回回归测试（离线）。"""

from __future__ import annotations

import sys
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pptx import Presentation

from src.book_extraction import _clean_layout_events
from src.chunking import chunk_document
from src.config import INDEX_DIR
from src.documents import parse_book_text, scan_book_files, scan_course_files
from src.embeddings import TfidfEmbeddingBackend
from src.index import KnowledgeIndex
from src.models import Chunk, ParsedDocument, ParsedPage
from src.retrieval import RetrievalPipeline, balance_source_hits


@contextmanager
def _temporary_directory():
    root = PROJECT_ROOT / ".tmp"
    root.mkdir(parents=True, exist_ok=True)
    temporary = root / f"test-ebook-{uuid.uuid4().hex[:10]}"
    temporary.mkdir(parents=False, exist_ok=False)
    try:
        yield temporary
    finally:
        import shutil

        shutil.rmtree(temporary, ignore_errors=True)


class BookTextParsingTests(unittest.TestCase):
    def test_markdown_headings_paragraphs_and_escaped_code_comment(self) -> None:
        with _temporary_directory() as temporary:
            path = temporary / "理解深度学习_part1.md"
            path.write_text(
                "# 理解深度学习（分卷 1/1）\n\n"
                "## 第1章 引言\n\n"
                "这是第一章的第一段。\n\n"
                "第二段第一行\n第二行也在同一段。\n\n"
                "### 1.1 监督学习\n\n"
                "监督学习利用带标签数据。\n\n"
                "\\# 这是代码注释，不是标题。\n",
                encoding="utf-8",
            )
            pages = parse_book_text(path)
            self.assertEqual(len(pages), 2)
            self.assertEqual(pages[0].source_file, path.name)
            self.assertEqual(pages[0].page, 1)
            self.assertEqual(pages[0].title, "理解深度学习(分卷 1/1) / 第1章 引言")
            self.assertIn("这是第一章的第一段。", pages[0].body)
            self.assertIn("第二段第一行\n第二行也在同一段。", pages[0].body)
            self.assertNotIn("第1章 引言", pages[0].body)
            self.assertEqual(
                pages[1].title,
                "理解深度学习(分卷 1/1) / 第1章 引言 / 1.1 监督学习",
            )
            self.assertIn("# 这是代码注释", pages[1].body)
            self.assertNotIn("\\#", pages[1].body)
            self.assertIn("不是标题", pages[1].body)
            self.assertIn("监督学习利用带标签数据。", pages[1].body)

    def test_plain_text_without_headings_is_one_section_and_scan_ignores_other_formats(self) -> None:
        with _temporary_directory() as temporary:
            (temporary / "book_notes.txt").write_text(
                "第一段文本。\n\n第二段文本。", encoding="utf-8"
            )
            (temporary / "ignored.json").write_text("{}", encoding="utf-8")
            (temporary / "ignored.png").write_bytes(b"not-an-image")
            report = scan_book_files(temporary)
            self.assertEqual(len(report.documents), 1)
            document = report.documents[0]
            self.assertEqual(document.source_file, "book_notes.txt")
            self.assertEqual(document.source_type, "book")
            self.assertEqual(len(document.pages), 1)
            self.assertEqual(document.pages[0].title, "book_notes")
            self.assertIn("第二段文本", document.pages[0].body)
            # 通用扫描器对电子书目录的 md/txt 也识别为 book 来源。
            report2 = scan_course_files(temporary)
            self.assertEqual([item.source_type for item in report2.documents], ["book"])

    def test_book_chunks_carry_source_type_and_roundtrip(self) -> None:
        document = ParsedDocument(
            "book_part1.md",
            "book",
            [
                ParsedPage(
                    "book_part1.md",
                    1,
                    "第1章",
                    "深度学习的核心是表示学习。" * 30,
                )
            ],
        )
        chunks = chunk_document(document)
        self.assertTrue(chunks)
        self.assertTrue(all(chunk.source_type == "book" for chunk in chunks))
        payload = chunks[0].to_dict()
        self.assertEqual(payload["source_type"], "book")
        self.assertEqual(Chunk.from_dict(payload), chunks[0])
        ppt_document = ParsedDocument("lesson.pptx", "pptx", document.pages)
        self.assertTrue(all(chunk.source_type == "ppt" for chunk in chunk_document(ppt_document)))

    def test_layout_cleaner_drops_running_header_and_preserves_heading_paragraphs(self) -> None:
        layout = (
            "128                                   理解深度学习\n\n"
            "继续的正文。\n\n"
            "    新的段落第一行。\n"
            "新的段落第二行。\n"
        )
        events = _clean_layout_events(
            layout,
            chapter_title="第1章 引言",
            outline_titles=[],
            known_titles={"1.1监督学习"},
        )
        headings = [text for kind, text in events if kind == "heading"]
        paragraphs = [text for kind, text in events if kind == "paragraph"]
        self.assertEqual(headings, [])
        self.assertTrue(any("新的段落第一行" in text for text in paragraphs))
        self.assertTrue(all("理解深度学习128" not in text for text in paragraphs))
        self.assertNotIn("理解深度学习128", "\n".join(text for _, text in events))


class CombinedIndexAndRetrievalTests(unittest.TestCase):
    def _make_pptx(self, path: Path) -> None:
        presentation = Presentation()
        slide = presentation.slides.add_slide(presentation.slide_layouts[5])
        slide.shapes.title.text = "深度学习课件"
        textbox = slide.shapes.add_textbox(100000, 1500000, 6000000, 1500000)
        textbox.text_frame.text = "老师课程课件介绍注意力机制与 Transformer。"
        presentation.save(path)

    def test_combined_index_contains_ppt_and_book_stats(self) -> None:
        with _temporary_directory() as temporary:
            ppt_dir = temporary / "ppts"
            book_dir = temporary / "books"
            ppt_dir.mkdir()
            book_dir.mkdir()
            self._make_pptx(ppt_dir / "lesson.pptx")
            (book_dir / "ebook_part1.md").write_text(
                "# 第1章 电子书\n\n## 1.1 小节\n\n"
                + ("这是电子书的正文段落，用于验证来源类型与统计。" * 18)
                + "\n\n第二段落。\n",
                encoding="utf-8",
            )
            index, report = KnowledgeIndex.build(
                source_dir=ppt_dir,
                book_dir=book_dir,
                use_bge=False,
            )
            stats = index.stats
            self.assertEqual(stats["pptx_count"], 1)
            self.assertEqual(stats["book_count"], 1)
            self.assertGreaterEqual(stats["book_paragraph_count"], 2)
            self.assertGreaterEqual(stats["ppt_chunk_count"], 1)
            self.assertGreaterEqual(stats["book_chunk_count"], 1)
            self.assertEqual(
                stats["ppt_chunk_count"] + stats["book_chunk_count"], stats["chunk_count"]
            )
            self.assertEqual({chunk.source_type for chunk in index.chunks}, {"ppt", "book"})
            self.assertEqual({doc.source_type for doc in report.documents}, {"pptx", "book"})

            # 显式 temp source_dir 不会意外混入项目真实电子书。
            only_ppt, _ = KnowledgeIndex.build(source_dir=ppt_dir, use_bge=False)
            self.assertEqual(only_ppt.stats.get("book_count", 0), 0)
            self.assertEqual(only_ppt.stats["chunk_count"], len(only_ppt.chunks))

    def test_source_balanced_topk_keeps_ppt_quota_and_scope_filters(self) -> None:
        chunks: list[Chunk] = []
        for index in range(5):
            chunks.append(
                Chunk(
                    f"ppt-{index}",
                    f"lesson{index}.pptx",
                    index + 1,
                    f"课件片段{index}",
                    f"注意力机制是深度学习课程课件中的重要概念，用于序列建模。编号{index}。",
                    [index + 1],
                    source_type="ppt",
                )
            )
        for index in range(5):
            chunks.append(
                Chunk(
                    f"book-{index}",
                    f"ebook_part{index + 1}.md",
                    index + 1,
                    f"电子书片段{index}",
                    f"注意力机制是深度学习教材中的重要概念，用于序列建模。编号{index}。",
                    [index + 1],
                    source_type="book",
                )
            )
        chunks.append(
            Chunk(
                "book-unique",
                "ebook_unique.md",
                1,
                "电子书独有概念",
                "量子纠缠是电子书独有的补充主题，课堂上没有对应课件。",
                [1],
                source_type="book",
            )
        )
        # 降低公共查询词在整库中的文档频率，使 BM25 的 IDF 为正；
        # 这些填充课件不包含“注意力机制/深度学习”，不会改变来源配额断言。
        for index in range(12):
            chunks.append(
                Chunk(
                    f"filler-{index}",
                    f"filler{index}.pptx",
                    1,
                    f"无关课件{index}",
                    f"图像分类实验记录与数据预处理流程编号{index}。",
                    [1],
                    source_type="ppt",
                )
            )
        backend = TfidfEmbeddingBackend().fit([chunk.text for chunk in chunks])
        embeddings = backend.embed_documents([chunk.text for chunk in chunks])
        pipeline = RetrievalPipeline(chunks, backend, embeddings)

        for mode in ("bm25", "tfidf", "hybrid", "hybrid_rrf"):
            with self.subTest(mode=mode):
                hits = pipeline.search("注意力机制 深度学习", mode=mode, top_k=5)
                self.assertEqual(len(hits), 5)
                self.assertEqual([hit.rank for hit in hits], [1, 2, 3, 4, 5])
                self.assertGreaterEqual(sum(hit.source_type == "ppt" for hit in hits), 3)
                self.assertLessEqual(sum(hit.source_type == "book" for hit in hits), 2)
                self.assertTrue(any(hit.source_type == "ppt" for hit in hits))
                self.assertTrue(any(hit.source_type == "book" for hit in hits))

        for mode in ("bm25", "tfidf", "hybrid", "hybrid_rrf"):
            with self.subTest(scope_mode=mode):
                ppt_hits = pipeline.search(
                    "注意力机制 深度学习", mode=mode, top_k=5, source_scope="ppt"
                )
                book_hits = pipeline.search(
                    "注意力机制 深度学习", mode=mode, top_k=5, source_scope="book"
                )
                self.assertTrue(ppt_hits)
                self.assertTrue(book_hits)
                self.assertTrue(all(hit.source_type == "ppt" for hit in ppt_hits))
                self.assertTrue(all(hit.source_type == "book" for hit in book_hits))

        unique = pipeline.search("量子纠缠 电子书独有", mode="bm25", top_k=5)
        self.assertTrue(unique)
        self.assertTrue(all(hit.source_type == "book" for hit in unique))
        with self.assertRaises(ValueError):
            pipeline.search("注意力", source_scope="invalid")

        pooled = [
            Chunk("b1", "ebook.md", 1, "b", "x", [1], source_type="book"),
            Chunk("b2", "ebook.md", 2, "b", "x", [2], source_type="book"),
            Chunk("b3", "ebook.md", 3, "b", "x", [3], source_type="book"),
            Chunk("b4", "ebook.md", 4, "b", "x", [4], source_type="book"),
            Chunk("b5", "ebook.md", 5, "b", "x", [5], source_type="book"),
            Chunk("p1", "lesson.pptx", 1, "p", "x", [1], source_type="ppt"),
            Chunk("p2", "lesson.pptx", 2, "p", "x", [2], source_type="ppt"),
            Chunk("p3", "lesson.pptx", 3, "p", "x", [3], source_type="ppt"),
        ]
        from src.models import RetrievalHit

        hits = [
            RetrievalHit(c.chunk_id, c.source_file, c.page, c.pages, c.title, c.text, 1.0, i, {}, c.source_type)
            for i, c in enumerate(pooled, 1)
        ]
        balanced = balance_source_hits(hits, top_k=5)
        self.assertEqual([hit.rank for hit in balanced], [1, 2, 3, 4, 5])
        self.assertGreaterEqual(sum(hit.source_type == "ppt" for hit in balanced), 3)
        self.assertLessEqual(sum(hit.source_type == "book" for hit in balanced), 2)


@unittest.skipUnless((INDEX_DIR / "metadata.json").exists(), "需要先运行 build_index.py")
class ActualCombinedIndexTests(unittest.TestCase):
    def test_actual_index_has_book_sources_and_ppt_priority_results(self) -> None:
        index = KnowledgeIndex.load(INDEX_DIR)
        stats = index.stats
        self.assertGreaterEqual(stats.get("book_count", 0), 5)
        self.assertGreaterEqual(stats.get("book_paragraph_count", 0), 6000)
        self.assertGreaterEqual(stats.get("book_chunk_count", 0), 900)
        self.assertEqual(
            stats.get("ppt_chunk_count", 0) + stats.get("book_chunk_count", 0),
            stats["chunk_count"],
        )
        source_types = {chunk.source_type for chunk in index.chunks}
        self.assertEqual(source_types, {"ppt", "book"})
        self.assertGreaterEqual(stats.get("image_count", 0), 300)
        pipeline = RetrievalPipeline(
            index.chunks, index.embedding_backend, index.embeddings
        )
        hits = pipeline.search("梯度下降的标量式推导公式是什么", mode="hybrid_rrf", top_k=5)
        self.assertEqual(len(hits), 5)
        self.assertGreaterEqual(sum(hit.source_type == "ppt" for hit in hits), 3)
        self.assertLessEqual(sum(hit.source_type == "book" for hit in hits), 2)
        self.assertTrue(all(hit.title for hit in hits))


if __name__ == "__main__":
    unittest.main()
