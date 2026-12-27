"""配图多模态、深度推理模式、快速/深度问答评估的离线回归测试（不访问真实 API）。"""

from __future__ import annotations

import random
import shutil
import sys
import unittest
import uuid
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image
from pptx import Presentation
from streamlit.testing.v1 import AppTest

from src.answer_eval import evaluate_answer_modes
from src.answer_format import KNOWLEDGE_SECTION_TITLES, contains_source_trace
from src.config import (
    ANSWER_MODES,
    DEEPSEEK_MODEL,
    DEEPSEEK_REASONER_MODEL,
    INDEX_DIR,
    MISSING_ANSWER,
)
from src.deep_mode import (
    expand_neighbor_hits,
    fallback_subqueries,
    merge_multi_query_hits,
    parse_subquery_response,
)
from src.documents import scan_course_files
from src.embeddings import TfidfEmbeddingBackend
from src.generator import (
    DEEP_SYSTEM_PROMPT,
    DeepSeekGenerator,
    GeneratedAnswer,
    build_messages,
    finalize_answer,
)
from src.history import normalize_chat_message, normalize_recent_record
from src.images import (
    extract_image_map,
    find_images_for_hits,
    resolve_image_path,
)
from src.index import KnowledgeIndex, build_and_save_index
from src.models import AnswerResult, Chunk, RetrievalHit
from src.rag import RAGService
from src.text_utils import format_citation


@contextmanager
def _temporary_directory():
    temp_root = PROJECT_ROOT / ".tmp"
    temp_root.mkdir(parents=True, exist_ok=True)
    temporary = temp_root / f"test-upgrades-{uuid.uuid4().hex[:10]}"
    temporary.mkdir(parents=False, exist_ok=False)
    try:
        yield temporary
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


def _chunk(
    chunk_id: str,
    page: int,
    text: str,
    source_file: str = "lesson.pptx",
    pages: list[int] | None = None,
) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        source_file=source_file,
        page=page,
        title=f"第{page}页标题",
        text=text,
        pages=list(pages or [page]),
    )


def _hit(chunk: Chunk, rank: int = 1, score: float = 1.0) -> RetrievalHit:
    return RetrievalHit(
        chunk_id=chunk.chunk_id,
        source_file=chunk.source_file,
        page=chunk.page,
        pages=list(chunk.pages),
        title=chunk.title,
        text=chunk.text,
        score=score,
        rank=rank,
        score_details={"probe": score},
    )


def _noise_image(path: Path, size: tuple[int, int], fmt: str, seed: int) -> None:
    """生成高熵图片，确保 PNG/JPG 至少超过 5KB 提取门槛。"""

    rng = random.Random(seed)
    raw = bytes(rng.randrange(256) for _ in range(size[0] * size[1] * 3))
    Image.frombytes("RGB", size, raw).save(path, format=fmt)


def _solid_image(path: Path, size: tuple[int, int] = (220, 150)) -> None:
    Image.new("RGB", size, "white").save(path, format="PNG")


def _make_lesson_pptx(root: Path) -> Path:
    assets = root / "assets"
    assets.mkdir()
    big_png = assets / "diagram.png"
    big_jpg = assets / "photo.jpg"
    icon = assets / "icon.png"
    tiny_file = assets / "tiny.png"
    _noise_image(big_png, (260, 190), "PNG", 11)
    _noise_image(big_jpg, (280, 200), "JPEG", 12)
    _noise_image(icon, (60, 60), "PNG", 13)
    _solid_image(tiny_file)
    assert len(tiny_file.read_bytes()) < 5 * 1024

    presentation = Presentation()
    slide1 = presentation.slides.add_slide(presentation.slide_layouts[5])
    slide1.shapes.title.text = "图像检索示例"
    slide1.shapes.add_picture(str(big_png), 100000, 1400000, width=2200000)
    slide1.shapes.add_picture(str(icon), 3000000, 1400000, width=400000)
    slide1.shapes.add_picture(str(tiny_file), 3800000, 1400000, width=800000)
    slide1.notes_slide.notes_text_frame.text = "这是第一页备注。"

    slide2 = presentation.slides.add_slide(presentation.slide_layouts[5])
    slide2.shapes.title.text = "图像去重示例"
    slide2.shapes.add_picture(str(big_png), 100000, 1400000, width=2200000)
    slide2.shapes.add_picture(str(big_jpg), 2600000, 1400000, width=2200000)

    path = root / "lesson.pptx"
    presentation.save(path)
    return path


class ImageExtractionTests(unittest.TestCase):
    def test_extract_filter_dedupe_mapping_and_index_integration(self) -> None:
        with _temporary_directory() as temporary:
            source_dir = Path(temporary) / "course_ppts"
            source_dir.mkdir()
            _make_lesson_pptx(source_dir)
            storage_dir = Path(temporary) / "storage"
            images_dir = storage_dir / "images"
            map_path = storage_dir / "image_map.json"

            report = scan_course_files(source_dir)
            self.assertEqual(len(report.documents), 1)
            records, stats = extract_image_map(
                report,
                source_dir,
                images_dir,
                map_path,
                base_dir=temporary,
            )
            self.assertEqual(stats["candidate_count"], 5)
            self.assertEqual(stats["image_count"], 2)
            self.assertEqual(stats["occurrence_count"], 3)
            self.assertEqual(stats["duplicate_occurrence_count"], 1)
            self.assertEqual(stats["covered_page_count"], 2)
            self.assertEqual(stats["skipped_small_dimension"], 1)
            self.assertEqual(stats["skipped_small_file"], 1)
            self.assertEqual(len(records), 3)
            self.assertEqual(len({record["image_path"] for record in records}), 2)
            self.assertEqual(len(list(images_dir.iterdir())), 2)

            first = records[0]
            self.assertEqual(first["source_file"], "lesson.pptx")
            self.assertEqual(first["page"], 1)
            self.assertEqual(first["slide_title"], "图像检索示例")
            self.assertEqual(first["image_path"], "storage/images/lesson_slide001_01.png")
            self.assertEqual(first["width"], 260)
            self.assertEqual(first["height"], 190)
            self.assertGreaterEqual(first["size_bytes"], 5 * 1024)
            self.assertEqual(len(first["sha256"]), 64)
            self.assertTrue(resolve_image_path(first["image_path"], temporary).is_file())

            duplicate = records[1]
            self.assertEqual(duplicate["page"], 2)
            self.assertEqual(duplicate["image_path"], first["image_path"])
            self.assertEqual(duplicate["sha256"], first["sha256"])
            self.assertEqual(duplicate["slide_title"], "图像去重示例")
            unique_jpg = records[2]
            self.assertEqual(unique_jpg["image_path"], "storage/images/lesson_slide002_02.jpg")
            self.assertEqual(unique_jpg["ext"], "jpg")

            # 映射文件应记录每个出现位置，且共享同一哈希图片的真实文件路径。
            self.assertTrue(map_path.is_file())
            self.assertNotIn("\\", first["image_path"])

            # 通过完整的 build_and_save_index 再走一遍，校验索引加载与 images_for_hits。
            index_dir = storage_dir / "index"
            index, _report = build_and_save_index(
                source_dir=source_dir,
                index_dir=index_dir,
                image_dir=images_dir,
                image_map_path=map_path,
                reset_images=True,
            )
            self.assertEqual(index.stats["image_count"], 2)
            self.assertEqual(index.stats["image_page_count"], 2)
            self.assertEqual(len(index.image_map), 3)
            loaded = KnowledgeIndex.load(index_dir)
            self.assertEqual(loaded.metadata["index_version"], 2)
            self.assertEqual(len(loaded.image_map), 3)
            page2_hit = RetrievalHit(
                "synthetic-page2",
                "lesson.pptx",
                2,
                [2],
                "图像去重示例",
                "配图",
                1.0,
                1,
            )
            matched = loaded.images_for_hits([page2_hit])
            self.assertEqual(len(matched), 2)
            self.assertTrue(all(item["source_file"] == "lesson.pptx" for item in matched))

    def test_find_images_respects_top_hits_neighbor_window_limits_and_dedupe(self) -> None:
        image_map = [
            {"image_path": "p5_1.png", "source_file": "lesson.pptx", "page": 5, "slide_title": "p5"},
            {"image_path": "p5_2.png", "source_file": "lesson.pptx", "page": 5, "slide_title": "p5"},
            {"image_path": "p5_3.png", "source_file": "lesson.pptx", "page": 5, "slide_title": "p5"},
            {"image_path": "p4_1.png", "source_file": "lesson.pptx", "page": 4, "slide_title": "p4"},
            {"image_path": "p6_1.jpg", "source_file": "lesson.pptx", "page": 6, "slide_title": "p6"},
            {"image_path": "p5_1.png", "source_file": "lesson.pptx", "page": 5, "slide_title": "重复映射"},
            {"image_path": "p9_1.png", "source_file": "other.pptx", "page": 9, "slide_title": "p9"},
        ]
        hit_lesson = RetrievalHit("h1", "lesson.pptx", 5, [5], "标题", "文本", 1.0, 1)
        hit_other = RetrievalHit("h2", "other.pptx", 9, [9], "标题", "文本", 0.8, 2)
        found = find_images_for_hits(
            [hit_lesson, hit_other],
            image_map,
            top_hits=1,
            page_window=1,
            max_per_page=2,
            max_total=4,
        )
        self.assertEqual(
            [item["image_path"] for item in found],
            ["p5_1.png", "p5_2.png", "p4_1.png", "p6_1.jpg"],
        )
        self.assertEqual([item["is_neighbor"] for item in found], [False, False, True, True])
        self.assertEqual([item["matched_page"] for item in found], [5, 5, 4, 6])
        self.assertEqual(find_images_for_hits([hit_lesson], []), [])
        self.assertEqual(
            find_images_for_hits([hit_lesson], image_map, max_total=1)[0]["image_path"],
            "p5_1.png",
        )

    def test_actual_built_index_contains_images_and_valid_map(self) -> None:
        index = KnowledgeIndex.load()
        self.assertGreaterEqual(index.stats.get("image_count", 0), 300)
        self.assertGreaterEqual(index.stats.get("image_page_count", 0), 250)
        self.assertEqual(len(index.image_map), index.image_stats["occurrence_count"])
        self.assertEqual(
            len({item["image_path"] for item in index.image_map}),
            index.image_stats["image_count"],
        )
        self.assertTrue(all(Path(item["image_path"]).is_file() for item in index.image_map))
        self.assertTrue(all(item["source_file"].endswith(".pptx") for item in index.image_map))
        self.assertTrue(all(item["width"] >= 100 and item["height"] >= 100 for item in index.image_map))
        self.assertTrue(all(item["size_bytes"] >= 5 * 1024 for item in index.image_map))


class DeepModeUnitTests(unittest.TestCase):
    def test_subquery_parsing_json_lines_and_fallback(self) -> None:
        question = "LSTM 引入了哪三个门？"
        parsed = parse_subquery_response(
            '```json\n{"sub_queries": ["LSTM 三个门", "LSTM 遗忘门 输入门 输出门", "LSTM 门控机制"]}\n```',
            question,
        )
        self.assertEqual(parsed, ["LSTM 三个门", "LSTM 遗忘门 输入门 输出门", "LSTM 门控机制"])
        bullets = parse_subquery_response("- 卷积定义与局部连接\n- 卷积计算步骤\n", "卷积是什么？")
        self.assertEqual(bullets, ["卷积定义与局部连接", "卷积计算步骤"])
        fallback = parse_subquery_response("这不是 JSON", "注意力机制是什么？")
        self.assertTrue(2 <= len(fallback) <= 3)
        self.assertNotIn("注意力机制是什么？", fallback)
        self.assertTrue(2 <= len(fallback_subqueries("GAN 的生成器做什么？")) <= 3)

    def test_multi_query_merge_is_deduplicated_and_rrf_ranked(self) -> None:
        a = _hit(_chunk("a", 1, "A"), 1)
        b = _hit(_chunk("b", 2, "B"), 2)
        c = _hit(_chunk("c", 3, "C"), 3)
        merged = merge_multi_query_hits([[a, b], [b, c]], top_k=3)
        self.assertEqual([hit.chunk_id for hit in merged], ["b", "a", "c"])
        self.assertEqual([hit.rank for hit in merged], [1, 2, 3])
        self.assertEqual(len({hit.chunk_id for hit in merged}), 3)
        top = merged[0]
        self.assertAlmostEqual(top.score_details["multi_query_rrf"], 1 / 62 + 1 / 61, places=12)
        self.assertEqual(top.score_details["matched_queries"], 2.0)
        self.assertEqual(top.score_details["total_queries"], 2.0)
        self.assertEqual(merge_multi_query_hits([[a, b], [b, c]], top_k=1)[0].chunk_id, "b")
        self.assertEqual(merge_multi_query_hits([], top_k=3), [])

    def test_neighbor_expansion_adds_p_minus_1_p_p_plus_1_without_duplicates(self) -> None:
        chunks = [
            _chunk("p1", 1, "第1页：梯度定义"),
            _chunk("p2", 2, "第2页：梯度下降"),
            _chunk("p3", 3, "第3页：鞍点"),
            _chunk("p4", 4, "第4页：优化总结"),
            _chunk("p5", 5, "第5页：其他章节"),
        ]
        base = _hit(chunks[2], 1)
        expanded = expand_neighbor_hits([base], chunks, neighbor_window=1, max_extra_chunks=8)
        self.assertEqual([hit.chunk_id for hit in expanded], ["p3", "p2", "p4"])
        self.assertEqual([hit.rank for hit in expanded], [1, 2, 3])
        self.assertTrue(all("context_expansion" in hit.score_details for hit in expanded[1:]))
        self.assertEqual(expanded[1].score, 0.0)
        limited = expand_neighbor_hits([base], chunks, neighbor_window=1, max_extra_chunks=1)
        self.assertEqual([hit.chunk_id for hit in limited], ["p3", "p2"])

    def test_prompt_is_adaptive_by_question_granularity_and_keeps_refusal_rule(self) -> None:
        chunk = _chunk("p2", 2, "鞍点是指梯度为零但既不是极大值也不是极小值点的点。")
        hits = [_hit(chunk, 1)]
        deep_messages = build_messages("什么是鞍点？", hits, answer_mode="deep")
        self.assertIn(MISSING_ANSWER, DEEP_SYSTEM_PROMPT)
        self.assertIn("只能依据", deep_messages[0]["content"])
        self.assertIn("内部", deep_messages[0]["content"])
        self.assertIn("【本题粒度：普通具体问题】", deep_messages[0]["content"])
        self.assertIn("先精准回答所问内容", deep_messages[0]["content"])
        for title in KNOWLEDGE_SECTION_TITLES:
            self.assertNotIn(f"## {title}", DEEP_SYSTEM_PROMPT)
            self.assertNotIn(f"## {title}", deep_messages[1]["content"])
        self.assertIn("[检索片段1]", deep_messages[1]["content"])
        self.assertIn("鞍点是指梯度为零", deep_messages[1]["content"])
        self.assertNotIn("lesson.pptx", deep_messages[1]["content"])
        self.assertNotIn("第2页", deep_messages[1]["content"])
        self.assertNotIn("[来源", deep_messages[0]["content"])
        self.assertNotIn("引用来源", deep_messages[0]["content"])
        quick_system = build_messages("什么是鞍点？", hits, answer_mode="quick")[0]["content"]
        self.assertNotIn("严格按以下四个 Markdown 二级小节", quick_system)
        self.assertIn("【本题粒度：普通具体问题】", quick_system)
        overview_system = build_messages("详细讲讲鞍点", hits, answer_mode="deep")[0]["content"]
        self.assertIn("【本题粒度：总体/宏观】", overview_system)
        self.assertIn("必须全面、系统地梳理", overview_system)
        for dimension in (
            "基本思想与核心概念",
            "数学原理与公式推导",
            "算法步骤/流程",
            "主要变体/类型",
            "优势与不足",
            "典型应用/常见误区",
        ):
            self.assertIn(dimension, overview_system)
        self.assertIn("不强制固定模板", overview_system)
        self.assertIn(r"\theta_{t+1} = \theta_t - \eta \nabla J(\theta_t)", overview_system)
        with self.assertRaises(ValueError):
            build_messages("问题", hits, answer_mode="unknown")


class _QueueClient:
    """可注入的假 OpenAI 客户端：记录每次请求并返回预置响应。"""

    def __init__(self, responses: list[SimpleNamespace]) -> None:
        self.responses = list(responses)
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if not self.responses:
            raise AssertionError("fake client 没有更多响应")
        return self.responses.pop(0)


def _response(content: str, reasoning: str | None = None) -> SimpleNamespace:
    message = SimpleNamespace(content=content)
    if reasoning is not None:
        message.reasoning_content = reasoning
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class DeepGeneratorAndServiceTests(unittest.TestCase):
    def _hits(self) -> list[RetrievalHit]:
        chunk = _chunk("p2", 2, "LSTM 使用遗忘门、输入门、输出门和记忆单元。")
        return [_hit(chunk, 1)]

    def test_generator_reasoner_returns_reasoning_and_omits_temperature(self) -> None:
        client = _QueueClient(
            [
                _response('{"sub_queries": ["LSTM 三个门", "LSTM 遗忘门 输入门 输出门"]}'),
                _response(
                    "## 基本思想与核心概念\nLSTM 使用门控结构[来源1]。\n"
                    "## 数学原理与推导过程（或算法步骤）\n资料未给出完整推导[来源1]。\n"
                    "## 优势与不足\n这一方面暂未涵盖，暂不展开。\n"
                    "## 对比与拓展 / 常见误区\n不要混淆三个门[来源1]。",
                    reasoning="先识别问题[来源1]，参考课件，再核对资料，最后组织结构。",
                ),
            ]
        )
        generator = DeepSeekGenerator(client=client)
        subqueries = generator.generate_subqueries("LSTM 引入了哪三个门？", model=DEEPSEEK_REASONER_MODEL)
        self.assertEqual(len(subqueries), 2)
        detailed = generator.generate_detailed(
            "LSTM 引入了哪三个门？",
            self._hits(),
            answer_mode="deep",
            model=DEEPSEEK_REASONER_MODEL,
        )
        self.assertEqual(detailed.model, DEEPSEEK_REASONER_MODEL)
        self.assertIn("先识别问题", detailed.reasoning_content)
        self.assertNotIn("[来源1]", detailed.reasoning_content)
        self.assertNotIn("参考课件", detailed.reasoning_content)
        self.assertFalse(contains_source_trace(detailed.reasoning_content))
        for title in KNOWLEDGE_SECTION_TITLES:
            self.assertIn(f"## {title}", detailed.answer)
        self.assertNotIn("[来源1]", detailed.answer)
        self.assertFalse(contains_source_trace(detailed.answer))
        self.assertEqual(client.calls[0]["model"], DEEPSEEK_REASONER_MODEL)
        self.assertNotIn("temperature", client.calls[0])
        self.assertEqual(client.calls[1]["model"], DEEPSEEK_REASONER_MODEL)
        self.assertNotIn("temperature", client.calls[1])
        self.assertIn("【本题粒度：普通具体问题】", client.calls[1]["messages"][0]["content"])
        self.assertIn("【数学公式与 LaTeX 要求】", client.calls[1]["messages"][0]["content"])

    def test_deepseek_chat_deep_mode_uses_stepwise_prompt_without_reasoning(self) -> None:
        client = _QueueClient(
            [
                _response(
                    "## 基本思想与核心概念\nLSTM 有门控[来源1]。\n"
                    "## 数学原理与推导过程（或算法步骤）\n资料未给出[来源1]。\n"
                    "## 优势与不足\n这一方面暂未涵盖，暂不展开。\n"
                    "## 对比与拓展 / 常见误区\n注意门的作用[来源1]。",
                    reasoning="模型额外返回的字段不应在 chat 深度模式展示。",
                )
            ]
        )
        generator = DeepSeekGenerator(client=client)
        detailed = generator.generate_detailed(
            "LSTM 有哪些门？",
            self._hits(),
            answer_mode="deep",
            model=DEEPSEEK_MODEL,
        )
        self.assertEqual(detailed.reasoning_content, "")
        self.assertIn("## 基本思想与核心概念", detailed.answer)
        self.assertNotIn("[来源1]", detailed.answer)
        self.assertFalse(contains_source_trace(detailed.answer))
        self.assertEqual(client.calls[0]["model"], DEEPSEEK_MODEL)
        self.assertIn("temperature", client.calls[0])
        self.assertIn("逐步分析", client.calls[0]["messages"][1]["content"])

    def _service(self, generator) -> tuple[RAGService, list[Chunk]]:
        chunks = [
            _chunk("p1", 1, "梯度下降沿负梯度方向更新参数。"),
            _chunk("p2", 2, "鞍点是指梯度为零但既不是局部极大值也不是局部极小值点的点。"),
            _chunk("p3", 3, "随机梯度下降使用小批量估计梯度。"),
            _chunk("p4", 4, "动量法利用指数移动平均平滑梯度。"),
        ]
        backend = TfidfEmbeddingBackend().fit([chunk.text for chunk in chunks])
        embeddings = backend.embed_documents([chunk.text for chunk in chunks])
        image_map = [
            {"image_id": "i2", "image_path": "img/p2.png", "source_file": "lesson.pptx", "page": 2, "slide_title": "鞍点"},
            {"image_id": "i3", "image_path": "img/p3.png", "source_file": "lesson.pptx", "page": 3, "slide_title": "小批量"},
        ]
        index = KnowledgeIndex(chunks, backend, embeddings, {"stats": {}}, image_map=image_map)
        return RAGService(index, generator=generator), chunks

    def test_rag_service_deep_mode_runs_rewrite_merge_expand_and_images(self) -> None:
        class FakeDeepGenerator:
            def __init__(self) -> None:
                self.calls: list[tuple] = []

            def generate_subqueries(self, question: str, *, model: str) -> list[str]:
                self.calls.append(("subqueries", question, model))
                return ["鞍点 定义", "鞍点 梯度 局部极小值"]

            def generate_detailed(self, question, hits, *, answer_mode, model) -> GeneratedAnswer:
                self.calls.append(("answer", answer_mode, model, len(hits)))
                if answer_mode == "deep":
                    content = (
                        "## 基本思想与核心概念\n鞍点[来源1]。\n\n"
                        "## 数学原理与推导过程（或算法步骤）\n梯度为零且非极值[来源1]。\n\n"
                        "## 优势与不足\n这一方面暂未涵盖，暂不展开。\n\n"
                        "## 对比与拓展 / 常见误区\n不要与局部极小值混淆[来源1]。"
                    )
                else:
                    content = "## 基本思想与核心概念\n鞍点[来源1]。"
                answer = finalize_answer(content, hits, answer_mode=answer_mode)
                return GeneratedAnswer(answer=answer, reasoning_content="推理草稿", model=model)

        generator = FakeDeepGenerator()
        service, _chunks = self._service(generator)
        result = service.answer(
            "鞍点是什么？",
            mode="tfidf",
            top_k=1,
            answer_mode="deep",
            model=DEEPSEEK_REASONER_MODEL,
        )
        self.assertEqual(result.answer_mode, "deep")
        self.assertEqual(result.model, DEEPSEEK_REASONER_MODEL)
        self.assertEqual(result.subqueries, ["鞍点 定义", "鞍点 梯度 局部极小值"])
        self.assertEqual([call[0] for call in generator.calls], ["subqueries", "answer"])
        self.assertEqual(generator.calls[0][2], DEEPSEEK_REASONER_MODEL)
        self.assertEqual(generator.calls[1][3], len(result.hits))
        self.assertGreater(len(result.hits), 1)
        self.assertTrue(any("context_expansion" in hit.score_details for hit in result.hits))
        self.assertEqual(result.reasoning_content, "推理草稿")
        self.assertGreaterEqual(len(result.images), 1)
        for title in KNOWLEDGE_SECTION_TITLES:
            self.assertIn(f"## {title}", result.answer)
        self.assertNotIn("引用来源", result.answer)
        self.assertNotIn("lesson.pptx", result.answer)
        self.assertNotIn("[来源1]", result.answer)
        self.assertFalse(contains_source_trace(result.answer))
        self.assertGreaterEqual(result.query_rewrite_seconds, 0.0)
        self.assertGreaterEqual(result.total_seconds, result.retrieval_seconds + result.generation_seconds)

        # 快速模式必须维持单路检索、deepseek-chat 且不返回思考过程。
        quick = service.answer(
            "鞍点是什么？",
            mode="tfidf",
            top_k=1,
            answer_mode="quick",
            model=DEEPSEEK_REASONER_MODEL,
        )
        self.assertEqual(quick.answer_mode, "quick")
        self.assertEqual(quick.model, DEEPSEEK_MODEL)
        self.assertEqual(quick.subqueries, [])
        self.assertEqual(quick.query_rewrite_seconds, 0.0)
        self.assertEqual(quick.reasoning_content, "")
        self.assertEqual(len(quick.hits), 1)
        self.assertEqual(generator.calls[-1][1], "quick")
        self.assertEqual(generator.calls[-1][2], DEEPSEEK_MODEL)

    def test_evaluate_answer_modes_with_fake_generator_produces_comparison(self) -> None:
        class FakeGenerator:
            def generate_subqueries(self, question: str, *, model: str) -> list[str]:
                return ["鞍点 定义", "鞍点 梯度"]

            def generate_detailed(self, question, hits, *, answer_mode, model) -> GeneratedAnswer:
                if answer_mode == "deep":
                    content = (
                        "## 基本思想与核心概念\n鞍点[来源1]。\n"
                        "## 数学原理与推导过程（或算法步骤）\n资料未给出完整推导[来源1]。\n"
                        "## 优势与不足\n这一方面暂未涵盖，暂不展开。\n"
                        "## 对比与拓展 / 常见误区\n注意与局部极小值区分[来源1]。"
                    )
                else:
                    content = "鞍点[来源1]。"
                return GeneratedAnswer(
                    answer=finalize_answer(content, hits, answer_mode=answer_mode),
                    reasoning_content="",
                    model=model,
                )

        service, chunks = self._service(FakeGenerator())
        index = service.index
        questions = [
            {
                "id": "q-test",
                "chapter": "测试",
                "question": "鞍点是什么？",
                "source_file": "lesson.pptx",
                "pages": [2],
            }
        ]
        summary, details = evaluate_answer_modes(
            index,
            questions,
            limit=1,
            retrieval_mode="tfidf",
            top_k=1,
            deep_model=DEEPSEEK_MODEL,
            generator=FakeGenerator(),
        )
        self.assertEqual(len(details), 2)
        self.assertEqual(list(summary["answer_mode"]), ["quick", "deep"])
        quick_row = summary[summary["answer_mode"] == "quick"].iloc[0]
        deep_row = summary[summary["answer_mode"] == "deep"].iloc[0]
        self.assertEqual(quick_row["structured_answer_rate"], 1.0)
        self.assertEqual(deep_row["structured_answer_rate"], 1.0)
        self.assertEqual(set(details["question_granularity"]), {"normal"})
        self.assertEqual(quick_row["source_free_rate"], 1.0)
        self.assertEqual(deep_row["source_free_rate"], 1.0)
        self.assertEqual(deep_row["evidence_hit_rate"], 1.0)
        self.assertGreaterEqual(deep_row["avg_hits"], quick_row["avg_hits"])
        self.assertEqual(deep_row["reasoning_answer_count"], 0)
        self.assertTrue({"avg_total_seconds", "source_free_rate", "refusal_rate"} <= set(summary.columns))
        self.assertNotIn("citation_compliance_rate", summary.columns)

    def test_history_normalizes_deep_fields_and_images(self) -> None:
        raw = {
            "role": "assistant",
            "content": "深度回答",
            "answer_mode": "deep",
            "model": DEEPSEEK_REASONER_MODEL,
            "query_rewrite_seconds": 0.25,
            "subqueries": ["子问题一", "子问题二"],
            "reasoning_content": "先分析，再回答。",
            "images": [
                {
                    "image_id": "img1",
                    "image_path": "storage/images/demo_slide002_01.png",
                    "source_file": "demo.pptx",
                    "page": 2,
                    "slide_title": "示例",
                }
            ],
            "hits": [],
        }
        message = normalize_chat_message(raw)
        self.assertEqual(message["answer_mode"], "deep")
        self.assertEqual(message["model"], DEEPSEEK_REASONER_MODEL)
        self.assertEqual(message["query_rewrite_seconds"], 0.25)
        self.assertEqual(message["subqueries"], ["子问题一", "子问题二"])
        self.assertEqual(message["reasoning_content"], "先分析，再回答。")
        self.assertEqual(message["images"][0]["image_path"], "storage/images/demo_slide002_01.png")
        self.assertEqual(message["images"][0]["page"], 2)
        recent = normalize_recent_record(
            {
                "question": "示例问题",
                "mode": "bm25",
                "answer_mode": "deep",
                "model": DEEPSEEK_REASONER_MODEL,
                "status": "ok",
                "total_seconds": 1.2,
            }
        )
        self.assertEqual(recent["answer_mode"], "deep")
        self.assertEqual(recent["answer_mode_label"], "深度推理模式")
        self.assertEqual(recent["model"], DEEPSEEK_REASONER_MODEL)


@unittest.skipUnless(
    (INDEX_DIR / "metadata.json").exists() and (INDEX_DIR.parent / "image_map.json").exists(),
    "需要先运行新版 build_index.py 生成索引与图片映射",
)
class AppUpgradeRenderingTests(unittest.TestCase):
    def test_sidebar_switches_to_deep_mode_and_reasoner_model(self) -> None:
        app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=90)
        app.run()
        self.assertEqual([item.message for item in app.exception], [])
        self.assertTrue(any(s.label == "回答模式" for s in app.selectbox))
        answer_box = next(s for s in app.selectbox if s.label == "回答模式")
        self.assertEqual(list(answer_box.options), list(ANSWER_MODES.values()))
        self.assertEqual(answer_box.value, "quick")

        answer_box.set_value("deep").run()
        self.assertEqual([item.message for item in app.exception], [])
        model_box = next(s for s in app.selectbox if s.label == "深度模式模型")
        self.assertEqual(list(model_box.options), [DEEPSEEK_MODEL, DEEPSEEK_REASONER_MODEL])
        self.assertEqual(model_box.value, DEEPSEEK_MODEL)

        model_box.set_value(DEEPSEEK_REASONER_MODEL).run()
        self.assertEqual([item.message for item in app.exception], [])
        self.assertEqual(
            next(s for s in app.selectbox if s.label == "深度模式模型").value,
            DEEPSEEK_REASONER_MODEL,
        )

    def test_deep_history_renders_reasoning_and_related_course_images(self) -> None:
        index = KnowledgeIndex.load()
        self.assertTrue(index.image_map)
        image = dict(index.image_map[0])
        deep_message = {
            "role": "assistant",
            "content": (
                "## 基本思想与核心概念\n示例答案。\n\n"
                "## 数学原理与推导过程（或算法步骤）\n这一方面暂未涵盖，暂不展开。\n\n"
                "## 优势与不足\n示例优势。\n\n"
                "## 对比与拓展 / 常见误区\n注意区分相关概念。"
            ),
            "mode": "hybrid_rrf",
            "answer_mode": "deep",
            "model": DEEPSEEK_REASONER_MODEL,
            "top_k": 3,
            "timings": {"retrieval_seconds": 0.1, "generation_seconds": 1.2, "total_seconds": 1.4},
            "query_rewrite_seconds": 0.2,
            "subqueries": ["示例子查询一", "示例子查询二"],
            "reasoning_content": "先识别问题，再核对资料，最后组织回答。",
            "hits": [],
            "used_llm": True,
            "error": False,
            "images": [image],
        }
        app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=90)
        app.session_state["messages"] = [{"role": "user", "content": "示例问题"}, deep_message]
        app.run()
        self.assertEqual([item.message for item in app.exception], [])
        labels = [item.label for item in app.expander]
        self.assertTrue(any("🧠 推理过程" in label for label in labels))
        self.assertTrue(any("📷 相关课件图示" in label for label in labels))
        self.assertFalse(any("引用原文片段与分数" in label for label in labels))
        self.assertFalse(any("联网搜索来源" in label for label in labels))
        normalized = app.session_state["messages"][1]
        self.assertEqual(normalized["answer_mode"], "deep")
        self.assertEqual(normalized["model"], DEEPSEEK_REASONER_MODEL)
        self.assertEqual(normalized["reasoning_content"], "先识别问题，再核对资料，最后组织回答。")
        self.assertIn("## 基本思想与核心概念", normalized["content"])
        self.assertNotIn("[来源1]", normalized["content"])
        self.assertNotIn("引用来源", normalized["content"])
        self.assertNotIn("第1章-绪论.pptx", normalized["content"])
        self.assertEqual(len(normalized["images"]), 1)
        self.assertEqual(normalized["images"][0]["image_path"], image["image_path"])
        markdown_text = "\n".join(str(item.value) for item in app.markdown)
        self.assertNotIn("<details", markdown_text.lower())
        self.assertNotIn("[来源1]", markdown_text)
        self.assertNotIn("引用原文片段与分数", markdown_text)
        self.assertNotIn("来源：", "\n".join(str(item.value) for item in app.caption))


if __name__ == "__main__":
    unittest.main()
