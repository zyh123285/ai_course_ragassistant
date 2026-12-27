"""核心功能离线测试：不调用 DeepSeek API，不修改真实 PPT 与生产索引。"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import unittest
import uuid
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pptx import Presentation
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from evaluate import is_relevant, load_questions
from src.answer_format import KNOWLEDGE_SECTION_TITLES, contains_source_trace
from src.chunking import _window_ranges, chunk_document
from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
    INDEX_DIR,
    MAX_CHUNK_CHARS,
    MIN_CHUNK_CHARS,
    MISSING_ANSWER,
)
from src.documents import parse_pdf, scan_course_files
from src.embeddings import TfidfEmbeddingBackend
from src.generator import (
    DeepSeekGenerator,
    MissingAPIKeyError,
    build_messages,
    finalize_answer,
)
from src.index import KnowledgeIndex
from src.models import Chunk, ParsedDocument, ParsedPage, RetrievalHit
from src.query_log import append_query_record, load_recent_queries
from src.rerankers import RRFReranker
from src.retrieval import RetrievalPipeline
from src.text_utils import format_citation, format_page_ref, tokenize


@contextmanager
def _temporary_directory():
    """把测试临时文件放在项目 .tmp/，兼容受限的 Windows 沙箱或公司临时目录策略。"""

    temp_root = PROJECT_ROOT / ".tmp"
    temp_root.mkdir(parents=True, exist_ok=True)
    temporary = temp_root / f"test-{uuid.uuid4().hex[:10]}"
    temporary.mkdir(parents=False, exist_ok=False)
    try:
        yield temporary
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


def _make_chunk(
    chunk_id: str,
    source_file: str,
    page: int,
    title: str,
    text: str,
    extra_pages: list[int] | None = None,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        source_file=source_file,
        page=page,
        title=title,
        text=text,
        pages=[page, *(extra_pages or [])],
    )


def _make_hit(chunk: Chunk, score: float, rank: int, details: dict[str, float]) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=chunk.chunk_id,
        source_file=chunk.source_file,
        page=chunk.page,
        pages=list(chunk.pages),
        title=chunk.title,
        text=chunk.text,
        score=score,
        rank=rank,
        score_details=details,
    )


class TextAndChunkingTests(unittest.TestCase):
    def test_page_ref_formatting(self) -> None:
        self.assertEqual(format_page_ref([4]), "第4页")
        self.assertEqual(format_page_ref([5, 4, 3]), "第3–5页")
        self.assertEqual(format_page_ref([1, 2, 5, 6, 7]), "第1–2、5–7页")
        self.assertEqual(format_citation("课程.pptx", [12]), "《课程.pptx》第12页")

    def test_tokenize_keeps_domain_terms_and_normalizes_case(self) -> None:
        tokens = tokenize("什么是过拟合？Transformer 与 Q-learning 有什么关系？")
        self.assertIn("过拟合", tokens)
        self.assertIn("transformer", tokens)
        self.assertIn("q-learning", tokens)
        self.assertNotIn("什么", tokens)
        self.assertNotIn(" ", tokens)

    def test_sliding_windows_cover_text_with_overlap_and_size_limits(self) -> None:
        sentence = "人工智能课程中，注意力机制用于建立序列元素之间的关联。"
        text = (sentence * 240).strip()
        ranges = _window_ranges(
            len(text), text, CHUNK_SIZE, CHUNK_OVERLAP, MIN_CHUNK_CHARS, MAX_CHUNK_CHARS
        )
        self.assertGreater(len(ranges), 10)
        self.assertEqual(ranges[0][0], 0)
        self.assertEqual(ranges[-1][1], len(text))
        for start, end in ranges:
            self.assertLessEqual(end - start, MAX_CHUNK_CHARS)
            self.assertGreater(end, start)
        for (_, previous_end), (start, _) in zip(ranges, ranges[1:]):
            self.assertEqual(start, previous_end - CHUNK_OVERLAP)
        for start, end in ranges[:-1]:
            self.assertGreaterEqual(end - start, MIN_CHUNK_CHARS)
        self.assertGreaterEqual(ranges[-1][1] - ranges[-1][0], MIN_CHUNK_CHARS)

    def test_chunk_document_preserves_metadata_pages_and_notes(self) -> None:
        pages = [
            ParsedPage(
                "demo.pptx",
                page,
                f"第{page}节 深度学习",
                ("神经网络通过反向传播训练，梯度沿计算图传播。" * 9) + f" 第{page}页独有正文。",
                f"第{page}页教师备注，强调梯度下降。" if page % 2 else "",
            )
            for page in range(1, 6)
        ]
        document = ParsedDocument("demo.pptx", "pptx", pages)
        chunks = chunk_document(document)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(len({chunk.chunk_id for chunk in chunks}), len(chunks))
        covered_pages: set[int] = set()
        for chunk in chunks:
            self.assertEqual(chunk.source_file, "demo.pptx")
            self.assertTrue(chunk.title)
            self.assertTrue(chunk.chunk_id)
            self.assertEqual(chunk.page, min(chunk.pages))
            self.assertLessEqual(len(chunk.text), MAX_CHUNK_CHARS)
            covered_pages.update(chunk.pages)
        self.assertEqual(covered_pages, {1, 2, 3, 4, 5})
        joined = "\n".join(chunk.text for chunk in chunks)
        for page in range(1, 6):
            self.assertIn(f"第{page}页独有正文", joined)
        self.assertIn("〔备注〕", joined)
        payload = chunks[0].to_dict()
        self.assertTrue({"chunk_id", "source_file", "page", "title", "text", "pages"} <= set(payload))
        self.assertEqual(Chunk.from_dict(payload), chunks[0])


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.chunks = [
            _make_chunk(
                "cnn-1",
                "cnn.pptx",
                3,
                "卷积神经网络",
                "卷积神经网络使用卷积核提取局部特征，并通过池化层降低特征图尺寸。卷积层采用局部连接和权重共享，具有平移不变性。",
            ),
            _make_chunk(
                "lstm-1",
                "rnn.pptx",
                26,
                "LSTM",
                "循环神经网络用于处理序列数据。LSTM 通过遗忘门、输入门和输出门控制记忆单元，缓解长距离依赖和梯度消失。",
            ),
            _make_chunk(
                "gan-1",
                "gan.pptx",
                2,
                "GAN",
                "生成对抗网络包含生成器和判别器。生成器从随机噪声生成样本，判别器区分真实样本与生成样本。",
            ),
            _make_chunk(
                "dqn-1",
                "rl.pptx",
                13,
                "DQN",
                "强化学习通过智能体与环境的交互学习策略。DQN 使用卷积神经网络逼近行为值函数，并使用经验回放和目标网络。",
            ),
        ]
        cls.backend = TfidfEmbeddingBackend().fit([chunk.text for chunk in cls.chunks])
        cls.embeddings = cls.backend.embed_documents([chunk.text for chunk in cls.chunks])
        cls.pipeline = RetrievalPipeline(cls.chunks, cls.backend, cls.embeddings)

    def test_bm25_prefers_keyword_match(self) -> None:
        hits = self.pipeline.search("判别器如何区分真实样本和生成样本", mode="bm25", top_k=3)
        self.assertTrue(hits)
        self.assertEqual(hits[0].chunk_id, "gan-1")
        self.assertEqual(hits[0].source_file, "gan.pptx")
        self.assertEqual(hits[0].page, 2)
        self.assertIn("bm25", hits[0].score_details)
        self.assertEqual([hit.rank for hit in hits], list(range(1, len(hits) + 1)))

    def test_tfidf_vector_retrieval_prefers_semantic_overlap(self) -> None:
        hits = self.pipeline.search("LSTM 的遗忘门和记忆单元", mode="tfidf", top_k=3)
        self.assertTrue(hits)
        self.assertEqual(hits[0].chunk_id, "lstm-1")
        self.assertIn("tfidf_cosine", hits[0].score_details)
        self.assertGreater(hits[0].score, 0.0)

    def test_four_modes_are_sorted_and_traceable(self) -> None:
        question = "卷积神经网络怎样提取局部特征？"
        for mode in ("bm25", "tfidf", "hybrid", "hybrid_rrf"):
            with self.subTest(mode=mode):
                hits = self.pipeline.search(question, mode=mode, top_k=3)
                self.assertTrue(hits)
                scores = [hit.score for hit in hits]
                self.assertEqual(scores, sorted(scores, reverse=True))
                self.assertEqual([hit.rank for hit in hits], list(range(1, len(hits) + 1)))
                for hit in hits:
                    original = next(chunk for chunk in self.chunks if chunk.chunk_id == hit.chunk_id)
                    self.assertEqual(hit.source_file, original.source_file)
                    self.assertEqual(hit.pages, original.pages)
                    self.assertEqual(hit.title, original.title)
                    self.assertEqual(hit.text, original.text)
                    self.assertTrue(hit.score_details)
        hybrid_hits = self.pipeline.search(question, mode="hybrid", top_k=3)
        self.assertTrue(all(0.0 <= hit.score <= 1.0 for hit in hybrid_hits))
        rrf_hits = self.pipeline.search(question, mode="hybrid_rrf", top_k=3)
        self.assertIn("rrf_rank_1", rrf_hits[0].score_details)

    def test_unknown_query_and_invalid_mode(self) -> None:
        self.assertEqual(self.pipeline.search("量子色动力学胶子禁闭", mode="bm25", top_k=3), [])
        self.assertEqual(self.pipeline.search("   ", mode="tfidf", top_k=3), [])
        with self.assertRaises(ValueError):
            self.pipeline.search("卷积", mode="not-a-mode", top_k=3)
        with self.assertRaises(ValueError):
            self.pipeline.search("卷积", mode="bm25", top_k=0)

    def test_rrf_reranker_accumulates_reciprocal_ranks(self) -> None:
        a = _make_hit(self.chunks[0], 1.0, 1, {"bm25": 4.0})
        b = _make_hit(self.chunks[1], 0.8, 2, {"bm25": 3.0})
        c = _make_hit(self.chunks[2], 0.7, 3, {"bm25": 2.0})
        list_1 = [a, b, c]
        list_2 = [
            _make_hit(b, 0.9, 1, {"tfidf_cosine": 0.9}),
            _make_hit(c, 0.6, 2, {"tfidf_cosine": 0.6}),
            _make_hit(a, 0.5, 3, {"tfidf_cosine": 0.5}),
        ]
        fused = RRFReranker(k=60).rerank("问题", [list_1, list_2], top_k=2)
        self.assertEqual([hit.chunk_id for hit in fused], [b.chunk_id, a.chunk_id])
        expected_b = 1 / (60 + 2) + 1 / (60 + 1)
        self.assertAlmostEqual(fused[0].score, expected_b, places=12)
        self.assertEqual(fused[0].score_details["rrf_rank_1"], 2.0)
        self.assertEqual(fused[0].score_details["rrf_rank_2"], 1.0)
        self.assertIn("bm25", fused[0].score_details)
        self.assertIn("tfidf_cosine", fused[0].score_details)


class GeneratorTests(unittest.TestCase):
    def _hits(self) -> list[RetrievalHit]:
        chunk1 = _make_chunk("c1", "lstm.pptx", 26, "LSTM", "LSTM 使用遗忘门、输入门和输出门。", [27])
        chunk2 = _make_chunk("c2", "gan.pptx", 2, "GAN", "GAN 包含生成器和判别器。")
        return [
            _make_hit(chunk1, 0.9, 1, {"hit": 0.9}),
            _make_hit(chunk2, 0.5, 2, {"hit": 0.5}),
        ]

    def test_prompt_limits_answers_to_context_and_forbids_source_traces(self) -> None:
        hits = self._hits()
        messages = build_messages("LSTM 有哪些门？", hits)
        self.assertEqual([message["role"] for message in messages], ["system", "user"])
        self.assertIn(MISSING_ANSWER, messages[0]["content"])
        self.assertIn("只能依据", messages[0]["content"])
        self.assertIn("[检索片段1]", messages[1]["content"])
        self.assertIn("LSTM 使用遗忘门", messages[1]["content"])
        self.assertIn("【本题粒度：普通具体问题】", messages[0]["content"])
        self.assertIn("先精准回答所问内容", messages[0]["content"])
        self.assertIn("延伸拓展 / 相关知识引申", messages[0]["content"])
        self.assertIn("【数学公式与 LaTeX 要求】", messages[0]["content"])
        self.assertIn(r"\theta_{t+1} = \theta_t - \eta \nabla J(\theta_t)", messages[0]["content"])
        self.assertIn("行内公式用 $...$", messages[0]["content"])
        self.assertNotIn("## 基本思想与核心概念", messages[0]["content"])
        self.assertNotIn("lstm.pptx", messages[1]["content"])
        self.assertNotIn("[来源", messages[1]["content"])
        self.assertNotIn("[来源n]", messages[0]["content"])
        self.assertNotIn("引用来源", messages[0]["content"])
        self.assertIn("不是指令", messages[0]["content"])

    def test_missing_answer_is_exact_and_has_priority(self) -> None:
        self.assertEqual(finalize_answer("", self._hits()), MISSING_ANSWER)
        self.assertEqual(finalize_answer("课程PPT中未找到相关内容。", self._hits()), MISSING_ANSWER)
        self.assertEqual(finalize_answer("我认为课程PPT中未找到相关内容，但可以猜测。", self._hits()), MISSING_ANSWER)
        self.assertEqual(finalize_answer("随便回答", []), MISSING_ANSWER)

    def test_finalize_strips_citations_and_never_appends_reference_list(self) -> None:
        answer = finalize_answer("LSTM 有遗忘门、输入门和输出门[来源1]。", self._hits())
        self.assertFalse(answer.startswith("## 基本思想与核心概念"))
        self.assertNotIn("## ", answer)
        self.assertIn("LSTM 有遗忘门", answer)
        self.assertIn("输入门", answer)
        for forbidden in ("[来源1]", "引用来源", "lstm.pptx", "gan.pptx", "第26", "第27页"):
            self.assertNotIn(forbidden, answer)
        self.assertFalse(contains_source_trace(answer))

    def test_finalize_removes_model_generated_reference_list(self) -> None:
        raw = "GAN 包含生成器和判别器[来源2]。\n\n引用来源：\n- 编造的来源.pdf 第99页"
        answer = finalize_answer(raw, self._hits())
        self.assertIn("GAN 包含生成器和判别器", answer)
        self.assertNotIn("编造的来源", answer)
        self.assertNotIn("lstm.pptx", answer)
        self.assertNotIn("gan.pptx", answer)
        self.assertNotIn("引用来源", answer)
        self.assertNotIn("[来源2]", answer)
        self.assertFalse(contains_source_trace(answer))

    def test_finalize_without_markers_keeps_clean_content_without_sources(self) -> None:
        answer = finalize_answer("两种模型分别是 LSTM 和 GAN。", self._hits())
        self.assertIn("两种模型分别是 LSTM 和 GAN", answer)
        self.assertNotIn("[来源1]", answer)
        self.assertNotIn("lstm.pptx", answer)
        self.assertNotIn("gan.pptx", answer)
        self.assertFalse(contains_source_trace(answer))

    def test_finalize_removes_all_source_traces_and_builds_deep_knowledge_sections(self) -> None:
        raw = (
            "根据课件，LSTM 使用三个门[来源1]。资料中明确说明这句话。来自PPT《lstm.pptx》第26–27页。"
            "参考网页：https://example.org/x\n\n"
            "## 基本思想与核心概念\nLSTM 使用遗忘门、输入门和输出门[来源1]。\n\n"
            "## 数学原理与推导过程（或算法步骤）\n三个门共同控制细胞状态。\n\n"
            "## 优势与不足\n门控结构可以缓解梯度消失。\n\n"
            "## 对比与拓展 / 常见误区\n遗忘门并不等于忘记全部历史。\n\n"
            "引用来源：\n[来源1] 《lstm.pptx》第26–27页"
        )
        web_items = [
            {"title": "LSTM 官方网页", "url": "https://example.org/x", "snippet": "补充摘要"},
        ]
        answer = finalize_answer(raw, self._hits(), web_items, answer_mode="deep")
        for title in KNOWLEDGE_SECTION_TITLES:
            self.assertIn(f"## {title}", answer)
        self.assertIn("LSTM 使用三个门", answer)
        for forbidden in (
            "[来源1]", "引用来源", "根据课件", "来自PPT", "参考网页",
            "资料中明确说明", "lstm.pptx", "第26–27页", "https://example.org/x", "LSTM 官方网页",
        ):
            self.assertNotIn(forbidden, answer)
        self.assertFalse(contains_source_trace(answer))

    def test_generator_uses_deepseek_model_and_returns_clean_structured_answer(self) -> None:
        capture: dict = {}

        class FakeCompletions:
            def create(self, **kwargs):
                capture.update(kwargs)
                return SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content="## 基本思想与核心概念\nLSTM 使用三个门[来源1]。"
                            )
                        )
                    ]
                )

        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
        generator = DeepSeekGenerator(client=fake_client)
        self.assertTrue(generator.is_configured)
        answer = generator.generate("LSTM 有哪些门？", self._hits())
        self.assertEqual(capture["model"], DEEPSEEK_MODEL)
        self.assertFalse(capture["stream"])
        self.assertEqual(DEEPSEEK_BASE_URL, "https://api.deepseek.com")
        self.assertEqual(DEEPSEEK_MODEL, "deepseek-chat")
        self.assertIn("## 基本思想与核心概念", answer)
        self.assertIn("LSTM 使用三个门", answer)
        self.assertNotIn("[来源1]", answer)
        self.assertNotIn("引用来源", answer)
        self.assertNotIn("lstm.pptx", answer)
        self.assertFalse(contains_source_trace(answer))

    def test_generator_without_key_raises_before_network(self) -> None:
        with (
            patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}, clear=False),
            patch("src.config._streamlit_secret", return_value=""),
            patch("src.config._read_dotenv_values", return_value={}),
        ):
            generator = DeepSeekGenerator()
            self.assertFalse(generator.is_configured)
            with self.assertRaises(MissingAPIKeyError):
                generator.generate("LSTM 有哪些门？", self._hits())

    def test_generator_without_hits_returns_fixed_answer_even_without_key(self) -> None:
        with (
            patch.dict(os.environ, {"DEEPSEEK_API_KEY": ""}, clear=False),
            patch("src.config._streamlit_secret", return_value=""),
            patch("src.config._read_dotenv_values", return_value={}),
        ):
            self.assertEqual(DeepSeekGenerator().generate("任意问题", []), MISSING_ANSWER)


class DocumentTests(unittest.TestCase):
    def _make_text_pdf(self, path: Path, text: str) -> None:
        writer = PdfWriter()
        page = writer.add_blank_page(width=612, height=792)
        font = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        font_ref = writer._add_object(font)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        stream = DecodedStreamObject()
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream.set_data(f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("ascii"))
        page[NameObject("/Contents")] = writer._add_object(stream)
        with path.open("wb") as handle:
            writer.write(handle)

    def test_scan_warns_old_ppt_and_continues_with_pptx(self) -> None:
        with _temporary_directory() as temporary:
            root = Path(temporary)
            (root / "old_lecture.ppt").write_bytes(b"legacy-binary-ppt")
            presentation = Presentation()
            slide = presentation.slides.add_slide(presentation.slide_layouts[5])
            slide.shapes.title.text = "第三章 卷积神经网络"
            textbox = slide.shapes.add_textbox(100000, 1500000, 6000000, 1500000)
            textbox.text_frame.text = "卷积层采用局部连接与权重共享。"
            slide.notes_slide.notes_text_frame.text = "教师备注：强调感受野。"
            presentation.save(root / "chapter3.pptx")

            report = scan_course_files(root)
            self.assertEqual(report.old_ppt_files, ["old_lecture.ppt"])
            self.assertTrue(any("旧版 .ppt" in warning for warning in report.warnings))
            self.assertTrue(any("另存为 .pptx" in warning for warning in report.warnings))
            self.assertTrue(any("继续处理" in warning for warning in report.warnings))
            self.assertEqual(len(report.documents), 1)
            self.assertEqual(report.errors, [])
            document = report.documents[0]
            self.assertEqual(document.source_file, "chapter3.pptx")
            self.assertEqual(len(document.pages), 1)
            page = document.pages[0]
            self.assertEqual(page.page, 1)
            self.assertIn("卷积神经网络", page.title)
            self.assertIn("局部连接", page.body)
            self.assertIn("感受野", page.notes)

    def test_pdf_parser_extracts_page_text(self) -> None:
        with _temporary_directory() as temporary:
            pdf_path = Path(temporary) / "notes.pdf"
            self._make_text_pdf(pdf_path, "Deep learning notes for attention mechanism")
            pages = parse_pdf(pdf_path)
            self.assertEqual(len(pages), 1)
            self.assertEqual(pages[0].page, 1)
            self.assertEqual(pages[0].notes, "")
            self.assertIn("Deep learning notes", pages[0].body)
            self.assertIn("Deep learning notes", pages[0].title)
            self.assertEqual(pages[0].source_file, "notes.pdf")

    def test_scan_missing_directory_returns_warning(self) -> None:
        report = scan_course_files(Path(tempfile.gettempdir()) / "no-such-rag-course-dir-xyz")
        self.assertEqual(report.documents, [])
        self.assertTrue(any("目录不存在" in warning for warning in report.warnings))


class PersistenceAndEvaluationTests(unittest.TestCase):
    def test_query_log_roundtrip_and_corrupt_line_tolerance(self) -> None:
        with _temporary_directory() as temporary:
            path = Path(temporary) / "query_log.jsonl"
            append_query_record({"question": "第一问", "total_seconds": 0.2, "status": "ok"}, path)
            append_query_record({"question": "第二问", "total_seconds": 0.3, "mode": "bm25"}, path)
            with path.open("a", encoding="utf-8") as handle:
                handle.write("not-json\n")
            recent = load_recent_queries(limit=5, log_path=path)
            self.assertEqual([record["question"] for record in recent], ["第一问", "第二问"])
            self.assertTrue(all("timestamp" in record for record in recent))
            self.assertEqual(load_recent_queries(limit=1, log_path=path)[0]["question"], "第二问")

    def test_questions_are_valid_and_relevance_requires_both_file_and_page(self) -> None:
        questions = load_questions()
        self.assertEqual(len(questions), 25)
        self.assertEqual(len({question["id"] for question in questions}), 25)
        hit = RetrievalHit(
            chunk_id="x",
            source_file="第1章-绪论.pptx",
            page=2,
            pages=[2, 3],
            title="绪论",
            text="课程信息",
            score=1.0,
        )
        self.assertTrue(is_relevant(hit, questions[0]))
        self.assertFalse(is_relevant(replace(hit, source_file="other.pptx"), questions[0]))
        self.assertFalse(is_relevant(replace(hit, pages=[3, 4], page=3), questions[0]))

    def test_corrupt_index_load_raises_clear_error(self) -> None:
        from src.index import IndexLoadError

        with _temporary_directory() as temporary:
            with self.assertRaises(IndexLoadError):
                KnowledgeIndex.load(Path(temporary))

    @unittest.skipUnless((INDEX_DIR / "metadata.json").exists(), "需要先运行 build_index.py")
    def test_actual_index_is_consistent(self) -> None:
        index = KnowledgeIndex.load(INDEX_DIR)
        stats = index.stats
        self.assertGreaterEqual(stats["file_count"], 12)
        self.assertGreaterEqual(stats["page_count"], 618)
        self.assertEqual(stats["chunk_count"], len(index.chunks))
        self.assertEqual(len({chunk.chunk_id for chunk in index.chunks}), len(index.chunks))
        self.assertGreaterEqual(min(chunk.page for chunk in index.chunks), 1)
        self.assertTrue(all(chunk.pages and chunk.title and chunk.text for chunk in index.chunks))
        self.assertLessEqual(max(chunk.char_count for chunk in index.chunks), MAX_CHUNK_CHARS)
        self.assertTrue(all(chunk.source_file in {item["source_file"] for item in index.metadata["files"]} for chunk in index.chunks))
        # 当前真实语料应包含备注页，且切块主要落在约 300–500 字的目标区间。
        self.assertGreaterEqual(stats.get("note_page_count", 0), 100)
        in_range = [chunk for chunk in index.chunks if 300 <= chunk.char_count <= 500]
        self.assertGreaterEqual(len(in_range) / len(index.chunks), 0.85)


if __name__ == "__main__":
    unittest.main()
