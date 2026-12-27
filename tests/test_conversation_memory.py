"""多轮记忆、上下文查询改写、完整历史快照与回放 UI 的离线回归测试。"""

from __future__ import annotations

import json
import shutil
import sys
import uuid
from contextlib import contextmanager
from pathlib import Path

import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from streamlit.testing.v1 import AppTest

import src.query_log as query_log_module
from src.answer_format import KNOWLEDGE_SECTION_TITLES, contains_source_trace
from src.config import (
    CONTEXT_REWRITE_TIMEOUT_SECONDS,
    DEEPSEEK_MODEL,
    IMAGE_MAP_PATH,
    MISSING_ANSWER,
)
from src.conversation import (
    append_conversation_round,
    memory_from_messages,
    needs_contextual_rewrite,
    normalize_conversation_memory,
    summarize_answer,
)
from src.embeddings import TfidfEmbeddingBackend
from src.generator import DeepSeekGenerator, GeneratedAnswer, build_messages, finalize_answer
from src.history import normalize_chat_message, normalize_history_entry
from src.index import KnowledgeIndex
from src.models import Chunk, RetrievalHit
from src.query_log import append_query_record, load_recent_history_entries
from src.rag import RAGService
from src.retrieval import RetrievalPipeline
from src.web_search import build_web_query


APP_PATH = PROJECT_ROOT / "app.py"
TEST_TIME = "2026-12-27T00:00:00+00:00"


@contextmanager
def _temporary_directory():
    temp_root = PROJECT_ROOT / ".tmp"
    temp_root.mkdir(parents=True, exist_ok=True)
    temporary = temp_root / f"test-memory-{uuid.uuid4().hex[:10]}"
    temporary.mkdir(parents=False, exist_ok=False)
    try:
        yield temporary
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


def _chunk(chunk_id: str, page: int, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        source_file="optimization.pptx",
        page=page,
        title=f"优化方法 第{page}页",
        text=text,
        pages=[page],
    )


class _Response:
    def __init__(self, content: str) -> None:
        self.choices = [type("Choice", (), {"message": type("Message", (), {"content": content})()})()]


class _QueueClient:
    def __init__(self, response: _Response | Exception) -> None:
        self.response = response
        self.calls: list[dict] = []
        self.chat = type(
            "Chat",
            (),
            {"completions": type("Completions", (), {"create": self._create})()},
        )()

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


class _RecordingPipeline:
    def __init__(self, inner: RetrievalPipeline) -> None:
        self.inner = inner
        self.calls: list[str] = []

    def search(self, question: str, mode: str, top_k: int):
        self.calls.append(question)
        return self.inner.search(question, mode=mode, top_k=top_k)


class ConversationMemoryTests(unittest.TestCase):
    def test_memory_window_keeps_latest_five_rounds_and_short_summary(self) -> None:
        memory: list[dict[str, str]] = []
        for index in range(7):
            memory = append_conversation_round(
                memory,
                f"第{index}个问题",
                f"第{index}个回答的正文。\n\n引用来源：\n[来源1] 《课件.pptx》第{index + 1}页",
            )
        self.assertEqual(len(memory), 5)
        self.assertEqual([item["question"] for item in memory], [f"第{i}个问题" for i in range(2, 7)])
        self.assertTrue(all("引用来源" not in item["answer_summary"] for item in memory))
        self.assertTrue(all("课件.pptx" not in item["answer_summary"] for item in memory))
        self.assertEqual(summarize_answer("短回答\n\n引用来源：\n[来源1] 《a.pptx》第1页"), "短回答")

        rebuilt = memory_from_messages(
            [
                {"role": "user", "content": "第一问"},
                {"role": "assistant", "content": "第一答\n\n引用来源：\n[来源1] 《a.pptx》第1页"},
                {"role": "user", "content": "失败的追问"},
                {"role": "assistant", "content": "网络错误", "error": True},
                {"role": "user", "content": "第二问"},
                {"role": "assistant", "content": "第二答"},
            ]
        )
        self.assertEqual([item["question"] for item in rebuilt], ["第一问", "第二问"])
        self.assertEqual(rebuilt[0]["answer_summary"], "第一答")

    def test_contextual_reference_detection_and_image_intent_clean(self) -> None:
        memory = [{"question": "梯度下降法是什么", "answer_summary": "梯度下降法沿负梯度更新参数。"}]
        for question in (
            "那它的缺点呢",
            "再详细讲讲刚才那个",
            "配图呢",
            "那随机梯度下降和它有什么区别",
        ):
            self.assertTrue(needs_contextual_rewrite(question, memory), question)
        self.assertFalse(needs_contextual_rewrite("动量法利用什么思想？", memory))
        self.assertFalse(needs_contextual_rewrite("那它的缺点呢", []))

        self.assertEqual(
            build_web_query("请帮我讲解一下梯度下降法的配图", keep_image_intent=True),
            "梯度下降法的配图",
        )
        self.assertEqual(
            build_web_query("请帮我讲解一下2026年最新的梯度下降法配图"),
            "2026年最新的梯度下降法",
        )

    def test_generator_rewrites_context_and_builds_memory_prompt(self) -> None:
        memory = [{"question": "梯度下降法是什么", "answer_summary": "梯度下降法沿负梯度方向更新参数。"}]
        client = _QueueClient(_Response('{"query": "随机梯度下降法和梯度下降法的区别"}'))
        generator = DeepSeekGenerator(client=client)
        rewritten = generator.rewrite_contextual_query(
            "那随机梯度下降和它有什么区别",
            memory,
        )
        self.assertEqual(rewritten, "随机梯度下降法和梯度下降法的区别")
        self.assertEqual(len(client.calls), 1)
        call = client.calls[0]
        self.assertEqual(call["model"], DEEPSEEK_MODEL)
        self.assertEqual(call["timeout"], CONTEXT_REWRITE_TIMEOUT_SECONDS)
        self.assertEqual(client.calls[0]["messages"][0]["role"], "system")
        self.assertIn("【最近对话历史】", call["messages"][1]["content"])
        self.assertIn("梯度下降法是什么", call["messages"][1]["content"])

        # 改写器异常会抛出，由 RAGService 捕获并回退原问题。
        failing = DeepSeekGenerator(client=_QueueClient(TimeoutError("rewrite timeout")))
        with self.assertRaises(Exception):
            failing.rewrite_contextual_query("那它的缺点呢", memory)
        self.assertEqual(
            generator._parse_contextual_query("", "配图呢"),
            "配图呢",
        )

        hit = RetrievalHit(
            chunk_id="p1",
            source_file="optimization.pptx",
            page=1,
            pages=[1],
            title="梯度下降",
            text="梯度下降法沿负梯度方向更新参数。",
            score=1.0,
            rank=1,
        )
        messages = build_messages(
            "那它的缺点呢",
            [hit],
            answer_mode="quick",
            conversation_memory=memory,
        )
        user_prompt = messages[1]["content"]
        self.assertIn("【最近对话历史】", user_prompt)
        self.assertIn("【当前问题】\n那它的缺点呢", user_prompt)
        self.assertIn("梯度下降法是什么", user_prompt)
        self.assertIn("【检索资料】", user_prompt)
        self.assertIn(MISSING_ANSWER, messages[0]["content"])
        no_memory_prompt = build_messages("动量法是什么？", [hit])[1]["content"]
        self.assertIn("（无历史对话", no_memory_prompt)


class MultiTurnRAGServiceTests(unittest.TestCase):
    class FakeMemoryGenerator:
        def __init__(self, rewritten: str = "随机梯度下降法和梯度下降法的区别", fail: bool = False):
            self.rewritten = rewritten
            self.fail = fail
            self.rewrite_calls: list[tuple] = []
            self.answer_calls: list[dict] = []
            self.subquery_calls: list[tuple] = []

        def rewrite_contextual_query(self, question, conversation_memory, *, model=DEEPSEEK_MODEL):
            self.rewrite_calls.append((question, list(conversation_memory), model))
            if self.fail:
                raise TimeoutError("模拟上下文改写超时")
            return self.rewritten

        def generate_subqueries(self, question, *, model):
            self.subquery_calls.append((question, model))
            return ["梯度下降 随机梯度下降 区别"]

        def generate_detailed(
            self,
            question,
            hits,
            *,
            answer_mode,
            model,
            web_results=None,
            conversation_memory=None,
        ):
            self.answer_calls.append(
                {
                    "question": question,
                    "answer_mode": answer_mode,
                    "model": model,
                    "conversation_memory": list(conversation_memory or []),
                    "web_results": list(web_results or []),
                }
            )
            answer = finalize_answer(
                "## 基本思想与核心概念\n梯度下降法和随机梯度下降法通过梯度更新参数，各有适用条件。",
                hits,
                web_results or [],
                answer_mode=answer_mode,
            )
            return GeneratedAnswer(answer=answer, reasoning_content="", model=model)

    def _setup(self, generator):
        chunks = [
            _chunk("p1", 1, "梯度下降法沿负梯度方向更新参数，主要缺点是对学习率敏感、收敛可能较慢。"),
            _chunk("p2", 2, "随机梯度下降法每次使用小批量样本估计梯度，方向有噪声，但计算更快。"),
            _chunk("p3", 3, "动量法利用指数移动平均平滑梯度，减少振荡。"),
        ]
        backend = TfidfEmbeddingBackend().fit([chunk.text for chunk in chunks])
        embeddings = backend.embed_documents([chunk.text for chunk in chunks])
        index = KnowledgeIndex(chunks, backend, embeddings, {"stats": {}}, image_map=[])
        inner = RetrievalPipeline(index.chunks, index.embedding_backend, index.embeddings)
        pipeline = _RecordingPipeline(inner)
        return RAGService(index, generator=generator, pipeline=pipeline), pipeline

    def test_second_turn_rewrites_retrieval_and_passes_memory_to_generation(self) -> None:
        generator = self.FakeMemoryGenerator()
        service, pipeline = self._setup(generator)

        first = service.answer(
            "梯度下降法是什么",
            mode="tfidf",
            top_k=1,
            answer_mode="quick",
        )
        self.assertFalse(first.context_rewritten)
        self.assertEqual(first.standalone_query, "梯度下降法是什么")
        self.assertEqual(first.memory_rounds, 0)
        self.assertEqual(generator.rewrite_calls, [])
        self.assertEqual(pipeline.calls, ["梯度下降法是什么"])

        memory = append_conversation_round([], "梯度下降法是什么", first.answer)
        second = service.answer(
            "那随机梯度下降和它有什么区别",
            mode="tfidf",
            top_k=2,
            answer_mode="quick",
            conversation_memory=memory,
        )
        self.assertTrue(second.context_rewritten)
        self.assertEqual(second.standalone_query, "随机梯度下降法和梯度下降法的区别")
        self.assertEqual(second.memory_rounds, 1)
        self.assertEqual(len(generator.rewrite_calls), 1)
        self.assertEqual(generator.rewrite_calls[0][0], "那随机梯度下降和它有什么区别")
        self.assertEqual(generator.rewrite_calls[0][1], memory)
        self.assertEqual(pipeline.calls[-1], "随机梯度下降法和梯度下降法的区别")
        self.assertEqual({hit.chunk_id for hit in second.hits}, {"p1", "p2"})
        self.assertEqual(generator.answer_calls[-1]["question"], "那随机梯度下降和它有什么区别")
        self.assertEqual(generator.answer_calls[-1]["conversation_memory"], memory)
        self.assertIn("## 基本思想与核心概念", second.answer)
        self.assertNotIn("引用来源", second.answer)
        self.assertNotIn("[来源1]", second.answer)
        self.assertFalse(contains_source_trace(second.answer))

    def test_unrelated_question_skips_rewrite_and_keeps_memory_for_answer(self) -> None:
        generator = self.FakeMemoryGenerator(rewritten="不应被使用")
        service, pipeline = self._setup(generator)
        memory = [{"question": "梯度下降法是什么", "answer_summary": "梯度下降法沿负梯度更新参数。"}]
        result = service.answer(
            "动量法利用什么思想？",
            mode="tfidf",
            top_k=1,
            answer_mode="quick",
            conversation_memory=memory,
        )
        self.assertFalse(result.context_rewritten)
        self.assertEqual(result.standalone_query, "动量法利用什么思想？")
        self.assertEqual(generator.rewrite_calls, [])
        self.assertEqual(pipeline.calls, ["动量法利用什么思想？"])
        self.assertEqual(generator.answer_calls[-1]["conversation_memory"], memory)

    def test_rewrite_failure_falls_back_to_original_question(self) -> None:
        generator = self.FakeMemoryGenerator(fail=True)
        service, pipeline = self._setup(generator)
        memory = [{"question": "梯度下降法是什么", "answer_summary": "梯度下降法沿负梯度更新参数。"}]
        result = service.answer(
            "那它的缺点呢",
            mode="tfidf",
            top_k=1,
            answer_mode="quick",
            conversation_memory=memory,
        )
        self.assertEqual(len(generator.rewrite_calls), 1)
        self.assertFalse(result.context_rewritten)
        self.assertEqual(result.standalone_query, "那它的缺点呢")
        self.assertEqual(pipeline.calls, ["那它的缺点呢"])
        self.assertGreaterEqual(result.contextual_rewrite_seconds, 0.0)
        self.assertEqual(generator.answer_calls[-1]["question"], "那它的缺点呢")

    def test_rewritten_image_followup_keeps_image_marker_for_local_retrieval(self) -> None:
        generator = self.FakeMemoryGenerator(rewritten="请帮我讲解一下梯度下降法的配图")
        service, pipeline = self._setup(generator)
        memory = [{"question": "梯度下降法是什么", "answer_summary": "梯度下降法沿负梯度更新参数。"}]
        result = service.answer(
            "配图呢",
            mode="tfidf",
            top_k=1,
            answer_mode="quick",
            conversation_memory=memory,
        )
        self.assertEqual(result.standalone_query, "梯度下降法的配图")
        self.assertEqual(pipeline.calls[-1], "梯度下降法的配图")
        self.assertTrue(result.context_rewritten)

    def test_deep_subqueries_use_standalone_query_and_web_uses_cleaned_standalone(self) -> None:
        generator = self.FakeMemoryGenerator(rewritten="随机梯度下降法和梯度下降法的区别")
        service, pipeline = self._setup(generator)

        class FakeWebSearch:
            provider = "fake"

            def __init__(self) -> None:
                self.queries: list[str] = []

            def search(self, query, max_results=5):
                from src.web_search import WebSearchOutcome, WebSearchResult

                self.queries.append(query)
                return WebSearchOutcome(
                    query=query,
                    provider="fake",
                    results=[
                        WebSearchResult(
                            title="网页补充",
                            url="https://example.org/web",
                            snippet="外部摘要",
                            provider="fake",
                            rank=1,
                        )
                    ],
                )

        web = FakeWebSearch()
        service.web_search_service = web
        memory = [{"question": "梯度下降法是什么", "answer_summary": "梯度下降法沿负梯度更新参数。"}]
        result = service.answer(
            "那随机梯度下降和它有什么区别",
            mode="tfidf",
            top_k=2,
            answer_mode="deep",
            model=DEEPSEEK_MODEL,
            enable_web=True,
            conversation_memory=memory,
        )
        self.assertTrue(result.context_rewritten)
        self.assertEqual(generator.subquery_calls[0][0], "随机梯度下降法和梯度下降法的区别")
        self.assertEqual(pipeline.calls[0], "随机梯度下降法和梯度下降法的区别")
        self.assertIn("梯度下降 随机梯度下降 区别", pipeline.calls)
        self.assertEqual(web.queries, ["随机梯度下降法和梯度下降法的区别"])
        self.assertEqual(result.web_query, "随机梯度下降法和梯度下降法的区别")
        self.assertTrue(result.web_used)
        self.assertEqual(generator.answer_calls[-1]["question"], "那随机梯度下降和它有什么区别")
        self.assertEqual(generator.answer_calls[-1]["conversation_memory"], memory)

        # 改写结果中的“配图”应保留给本地检索，但发给博查/网页检索前按原清洗规则去除。
        image_gen = self.FakeMemoryGenerator(rewritten="梯度下降法的配图")
        service2, pipeline2 = self._setup(image_gen)
        web2 = FakeWebSearch()
        service2.web_search_service = web2
        result2 = service2.answer(
            "配图呢",
            mode="tfidf",
            top_k=1,
            answer_mode="deep",
            model=DEEPSEEK_MODEL,
            enable_web=True,
            conversation_memory=memory,
        )
        self.assertEqual(pipeline2.calls[0], "梯度下降法的配图")
        self.assertIn("配图", result2.standalone_query)
        self.assertEqual(web2.queries, ["梯度下降法"])


class HistorySnapshotTests(unittest.TestCase):
    def test_complete_snapshot_is_persisted_and_normalized_for_replay(self) -> None:
        structured = (
            "## 基本思想与核心概念\n梯度下降法沿负梯度方向迭代更新参数。\n\n"
            "## 数学原理与推导过程（或算法步骤）\n参数更新依赖学习率与梯度估计。\n\n"
            "## 优势与不足\n优点是思路直接；不足是对学习率敏感、收敛可能较慢。\n\n"
            "## 对比与拓展 / 常见误区\n随机梯度下降使用小批量估计，方向有噪声但计算更快。"
        )
        assistant = {
            "role": "assistant",
            "content": structured,
            "mode": "hybrid_rrf",
            "top_k": 3,
            "timings": {
                "retrieval_seconds": 0.02,
                "generation_seconds": 0.5,
                "total_seconds": 0.52,
            },
            "images": [{"image_path": "storage/images/demo.png"}],
            "used_llm": True,
            "error": False,
            "answer_mode": "deep",
            "model": DEEPSEEK_MODEL,
            "query_rewrite_seconds": 0.1,
            "subqueries": ["梯度下降 缺点", "梯度下降 收敛速度"],
            "reasoning_content": "当时的推理过程。",
            "web_enabled": True,
            "web_used": True,
            "web_search_seconds": 0.2,
            "web_provider": "bocha",
            "context_rewritten": True,
            "standalone_query": "梯度下降法的缺点",
            "contextual_rewrite_seconds": 0.15,
            "memory_rounds": 2,
        }
        with _temporary_directory() as temp_dir:
            log_path = temp_dir / "query_log.jsonl"
            append_query_record(
                {
                    "question": "梯度下降法有什么缺点？",
                    "mode": "hybrid_rrf",
                    "answer_mode": "deep",
                    "status": "ok",
                    "snapshot": {
                        "question": "梯度下降法有什么缺点？",
                        "assistant": assistant,
                    },
                },
                log_path,
            )
            append_query_record(
                {"question": "旧版本的问题", "mode": "bm25", "status": "ok"},
                log_path,
            )
            raw_first = json.loads(log_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(raw_first["snapshot"]["timestamp"], raw_first["timestamp"])
            self.assertEqual(raw_first["snapshot"]["assistant"]["content"], assistant["content"])
            self.assertEqual(raw_first["snapshot"]["assistant"]["images"][0]["image_path"], "storage/images/demo.png")
            for removed in ("citations", "web_citations", "hits", "web_results", "web_query"):
                self.assertNotIn(removed, raw_first["snapshot"]["assistant"])
            self.assertFalse(contains_source_trace(raw_first["snapshot"]["assistant"]["content"]))

            entries = load_recent_history_entries(limit=10, log_path=log_path)
            self.assertEqual(len(entries), 2)
            first, legacy = entries
            self.assertEqual(first["entry_id"], "log-000001")
            self.assertNotEqual(first["entry_id"], legacy["entry_id"])
            self.assertTrue(first["is_complete"])
            self.assertEqual(first["question"], "梯度下降法有什么缺点？")
            replay = first["assistant"]
            self.assertEqual(replay["answer_mode"], "deep")
            self.assertEqual(replay["model"], DEEPSEEK_MODEL)
            self.assertEqual(replay["mode"], "hybrid_rrf")
            self.assertEqual(replay["timings"]["total_seconds"], 0.52)
            self.assertEqual(replay["hits"], [])
            self.assertEqual(replay["web_results"], [])
            self.assertEqual(replay["citations"], [])
            for title in KNOWLEDGE_SECTION_TITLES:
                self.assertIn(f"## {title}", replay["content"])
            self.assertTrue(replay["content"].startswith("## 基本思想与核心概念"))
            self.assertFalse(contains_source_trace(replay["content"]))
            self.assertEqual(replay["images"][0]["image_path"], "storage/images/demo.png")
            self.assertTrue(replay["context_rewritten"])
            self.assertEqual(replay["standalone_query"], "梯度下降法的缺点")
            self.assertEqual(replay["memory_rounds"], 2)
            self.assertTrue(first["timestamp"])

            legacy_entry = normalize_history_entry(raw_first | {"snapshot": None})
            self.assertFalse(legacy_entry["is_complete"])
            self.assertIsNone(legacy_entry["assistant"])
            self.assertFalse(legacy["is_complete"])
            self.assertIsNone(legacy["assistant"])


def _history_entry(entry_id: str, question: str, answer: str, *, with_image: bool = False) -> dict:
    assistant = normalize_chat_message(
        {
            "role": "assistant",
            "content": f"## 基本思想与核心概念\n\n{answer}",
            "mode": "hybrid_rrf",
            "top_k": 5,
            "timings": {"retrieval_seconds": 0.02, "generation_seconds": 0.5, "total_seconds": 0.52},
            "hits": [],
            "images": [],
            "used_llm": True,
            "error": False,
            "answer_mode": "quick",
            "model": DEEPSEEK_MODEL,
            "context_rewritten": True,
            "standalone_query": "梯度下降法的缺点",
            "contextual_rewrite_seconds": 0.11,
            "memory_rounds": 1,
        }
    )
    if with_image:
        image_map = json.loads(IMAGE_MAP_PATH.read_text(encoding="utf-8"))
        images = [item for item in image_map.get("images", []) if isinstance(item, dict)]
        if images:
            assistant["images"] = [{"image_path": images[0]["image_path"]}]
    return normalize_history_entry(
        {
            "timestamp": TEST_TIME,
            "question": question,
            "snapshot": {"question": question, "assistant": assistant},
        },
        entry_id=entry_id,
    )


class ConversationUIRegressionTests(unittest.TestCase):
    def test_sidebar_is_compact_and_history_and_advanced_are_collapsed(self) -> None:
        app = AppTest.from_file(str(APP_PATH), default_timeout=90)
        app.session_state["messages"] = []
        app.session_state["conversation_memory"] = []
        app.session_state["recent_history"] = []
        app.run()
        self.assertEqual([item.message for item in app.exception], [])
        self.assertFalse(app.error)

        sidebar_markdown = "\n".join(str(item.value) for item in app.sidebar.markdown)
        all_markdown = "\n".join(str(item.value) for item in app.markdown)
        for hidden in ("课程知识库", "文件数", "总页数", "切块数", "DeepSeek API 已配置"):
            self.assertNotIn(hidden, sidebar_markdown)
        self.assertNotIn("DeepSeek API 已配置", all_markdown)
        self.assertNotIn("<details", all_markdown.lower())
        self.assertNotIn("<summary", all_markdown.lower())
        self.assertNotIn("只依据老师课程 PPT 内容回答", all_markdown)
        self.assertNotIn("不附带出处", all_markdown)
        self.assertNotIn("资料不足时明确告知", all_markdown)

        expanders = {item.label: item for item in app.expander}
        self.assertIn("🕘 最近提问", expanders)
        self.assertIn("⚙️ 高级设置", expanders)
        self.assertFalse(expanders["🕘 最近提问"].proto.expanded)
        self.assertFalse(expanders["⚙️ 高级设置"].proto.expanded)
        # 重建按钮只存在于默认折叠的高级设置里，不再占主侧栏。
        advanced_keys = [button.key for button in expanders["⚙️ 高级设置"].button]
        self.assertIn("advanced_rebuild_index", advanced_keys)
        labels = [box.label for box in app.selectbox]
        self.assertIn("检索模式", labels)
        self.assertIn("回答模式", labels)
        self.assertTrue(any("Top-K" in slider.label for slider in app.slider))
        self.assertTrue(any(toggle.key == "enable_web_search" for toggle in app.toggle))

    def test_history_replay_switches_entries_and_back_preserves_active_memory(self) -> None:
        active_answer = "## 基本思想与核心概念\n\n当前活跃回答"
        active_messages = [
            {"role": "user", "content": "当前活跃问题"},
            {
                "role": "assistant",
                "content": active_answer,
                "mode": "hybrid_rrf",
                "top_k": 5,
                "timings": {"retrieval_seconds": 0.01, "generation_seconds": 0.2, "total_seconds": 0.21},
                "used_llm": True,
                "error": False,
                "answer_mode": "quick",
                "model": DEEPSEEK_MODEL,
                "hits": [],
                "images": [],
            },
        ]
        active_memory = [{"question": "当前活跃问题", "answer_summary": "当前活跃回答"}]
        first = _history_entry("snapshot-a", "梯度下降法的缺点", "历史回答甲：缺点包括学习率敏感", with_image=True)
        second = _history_entry("snapshot-b", "梯度下降法是什么", "历史回答乙：沿负梯度更新参数")

        app = AppTest.from_file(str(APP_PATH), default_timeout=90)
        app.session_state["messages"] = active_messages
        app.session_state["conversation_memory"] = active_memory
        app.session_state["recent_history"] = [first, second]
        app.session_state["replay_active"] = False
        app.session_state["replay_entry_id"] = None
        app.run()
        self.assertEqual([item.message for item in app.exception], [])
        self.assertIn("当前活跃回答", "\n".join(str(item.value) for item in app.markdown))

        first_button = next(button for button in app.button if button.key == "recent_history_snapshot-a")
        first_button.click().run()
        self.assertEqual([item.message for item in app.exception], [])
        self.assertTrue(app.session_state["replay_active"])
        self.assertEqual(app.session_state["replay_entry_id"], "snapshot-a")
        replay_markdown = "\n".join(str(item.value) for item in app.markdown)
        self.assertIn("历史回答甲：缺点包括学习率敏感", replay_markdown)
        self.assertNotIn("当前活跃回答", replay_markdown)
        captions = "\n".join(str(item.value) for item in app.caption)
        self.assertIn("历史快照时间", captions)
        self.assertIn("检索模式：混合检索 + RRF 重排", captions)
        self.assertIn("模型：deepseek-chat", captions)
        self.assertIn("上下文改写 110.0 ms", captions)
        expander_labels = [item.label for item in app.expander]
        self.assertTrue(any("多轮上下文改写" in label for label in expander_labels))
        self.assertFalse(any("引用原文片段与分数" in label for label in expander_labels))
        self.assertFalse(any("联网搜索来源" in label for label in expander_labels))
        for forbidden in ("[来源", "引用来源", "optimization.pptx", "第1页"):
            self.assertNotIn(forbidden, replay_markdown)
        self.assertNotIn("来源：", captions)
        if first["assistant"]["images"]:
            self.assertTrue(any("相关课件图示" in label for label in expander_labels))
        # 回放绝不改动当前活跃 messages / conversation_memory。
        self.assertEqual([item["content"] for item in app.session_state["messages"]], ["当前活跃问题", active_answer])
        self.assertEqual(list(app.session_state["conversation_memory"]), active_memory)

        second_button = next(button for button in app.button if button.key == "recent_history_snapshot-b")
        second_button.click().run()
        self.assertEqual([item.message for item in app.exception], [])
        self.assertEqual(app.session_state["replay_entry_id"], "snapshot-b")
        switched_markdown = "\n".join(str(item.value) for item in app.markdown)
        self.assertIn("历史回答乙：沿负梯度更新参数", switched_markdown)
        self.assertNotIn("历史回答甲：缺点包括学习率敏感", switched_markdown)
        self.assertEqual([item["content"] for item in app.session_state["messages"]], ["当前活跃问题", active_answer])
        self.assertEqual(list(app.session_state["conversation_memory"]), active_memory)

        back_button = next(button for button in app.button if button.key == "exit_history_replay")
        back_button.click().run()
        self.assertEqual([item.message for item in app.exception], [])
        self.assertFalse(app.session_state["replay_active"])
        self.assertIsNone(app.session_state["replay_entry_id"])
        active_markdown = "\n".join(str(item.value) for item in app.markdown)
        self.assertIn("当前活跃回答", active_markdown)
        self.assertNotIn("历史回答甲：缺点包括学习率敏感", active_markdown)
        self.assertEqual([item["content"] for item in app.session_state["messages"]], ["当前活跃问题", active_answer])
        self.assertEqual(list(app.session_state["conversation_memory"]), active_memory)

    def test_old_incomplete_snapshot_replays_without_crashing(self) -> None:
        legacy = normalize_history_entry(
            {"timestamp": TEST_TIME, "question": "旧版本问题", "mode": "bm25"},
            entry_id="legacy-entry",
        )
        app = AppTest.from_file(str(APP_PATH), default_timeout=90)
        app.session_state["messages"] = []
        app.session_state["conversation_memory"] = []
        app.session_state["recent_history"] = [legacy]
        app.run()
        legacy_button = next(button for button in app.button if button.key == "recent_history_legacy-entry")
        legacy_button.click().run()
        self.assertEqual([item.message for item in app.exception], [])
        self.assertTrue(app.session_state["replay_active"])
        infos = "\n".join(str(item.value) for item in app.info)
        self.assertIn("未保存完整回答快照", infos)
        self.assertFalse(app.session_state["messages"])
        self.assertFalse(app.session_state["conversation_memory"])

    def test_legacy_cited_snapshot_is_sanitized_during_replay(self) -> None:
        raw_assistant = {
            "role": "assistant",
            "content": (
                "## 【课件依据】\n旧回答[来源1]。\n\n"
                "## 【联网补充】\n外部补充[联网1]。\n\n"
                "引用来源：\n[来源1] 《optimization.pptx》第1页\n"
                "[联网1] 旧网页 — https://example.org/old"
            ),
            "answer_mode": "deep",
            "mode": "hybrid_rrf",
            "model": DEEPSEEK_MODEL,
            "top_k": 3,
            "timings": {"retrieval_seconds": 0.1, "generation_seconds": 0.2, "total_seconds": 0.3},
            "hits": [
                {
                    "source_file": "optimization.pptx",
                    "page": 1,
                    "pages": [1],
                    "text": "旧片段",
                    "title": "旧标题",
                    "score": 1.0,
                    "rank": 1,
                }
            ],
            "web_results": [
                {
                    "title": "旧网页",
                    "url": "https://example.org/old",
                    "snippet": "旧摘要",
                    "provider": "bocha",
                }
            ],
            "images": [],
            "used_llm": True,
            "error": False,
        }
        entry = normalize_history_entry(
            {
                "timestamp": TEST_TIME,
                "question": "旧问题",
                "snapshot": {"question": "旧问题", "assistant": raw_assistant},
            },
            entry_id="legacy-cited",
        )
        normalized_content = entry["assistant"]["content"]
        self.assertIn("旧回答", normalized_content)
        self.assertIn("外部补充", normalized_content)
        self.assertFalse(contains_source_trace(normalized_content))
        for forbidden in (
            "[来源1]", "[联网1]", "引用来源", "optimization.pptx", "https://example.org",
            "旧网页", "【课件依据】", "【联网补充】",
        ):
            self.assertNotIn(forbidden, normalized_content)

        app = AppTest.from_file(str(APP_PATH), default_timeout=90)
        app.session_state["messages"] = []
        app.session_state["conversation_memory"] = []
        app.session_state["recent_history"] = [entry]
        app.run()
        next(button for button in app.button if button.key == "recent_history_legacy-cited").click().run()
        self.assertEqual([item.message for item in app.exception], [])
        self.assertTrue(app.session_state["replay_active"])
        rendered = "\n".join(str(item.value) for item in app.markdown)
        self.assertIn("旧回答", rendered)
        for forbidden in (
            "[来源1]", "[联网1]", "引用来源", "optimization.pptx", "https://example.org",
            "旧网页", "【课件依据】", "【联网补充】",
        ):
            self.assertNotIn(forbidden, rendered)
        labels = [item.label for item in app.expander]
        self.assertFalse(any("引用原文片段与分数" in label for label in labels))
        self.assertFalse(any("联网搜索来源" in label for label in labels))

    def test_two_chat_turns_update_memory_and_persist_complete_snapshots(self) -> None:
        """走真实 AppTest 提交路径，仅替换 LLM 问答函数与日志路径，不访问任何 API。"""

        from src.models import AnswerResult, RetrievalHit

        seen: list[dict] = []

        def fake_answer(
            service,
            question,
            mode="hybrid_rrf",
            top_k=5,
            answer_mode="quick",
            model=None,
            enable_web=False,
            conversation_memory=None,
        ) -> AnswerResult:
            memory = list(conversation_memory or [])
            seen.append({"question": question, "memory": memory})
            chunk = service.index.chunks[0]
            hit = RetrievalHit(
                chunk_id=chunk.chunk_id,
                source_file=chunk.source_file,
                page=chunk.page,
                pages=list(chunk.pages),
                title=chunk.title,
                text=chunk.text,
                score=0.9,
                rank=1,
                score_details={},
            )
            return AnswerResult(
                answer=f"## 基本思想与核心概念\n\n模拟回答：{question}",
                hits=[hit],
                mode=mode,
                top_k=top_k,
                retrieval_seconds=0.01,
                generation_seconds=0.02,
                total_seconds=0.03,
                used_llm=True,
                answer_mode=answer_mode,
                model=model or DEEPSEEK_MODEL,
                images=[],
                context_rewritten=bool(memory),
                standalone_query=question,
                contextual_rewrite_seconds=0.01 if memory else 0.0,
                memory_rounds=len(memory),
            )

        original_answer = RAGService.answer
        original_append = query_log_module.append_query_record
        original_load = query_log_module.load_recent_history_entries
        with _temporary_directory() as temp_dir:
            log_path = temp_dir / "query_log.jsonl"
            query_log_module.append_query_record = lambda record: original_append(record, log_path=log_path)
            query_log_module.load_recent_history_entries = lambda limit=10: original_load(
                limit=limit,
                log_path=log_path,
            )
            RAGService.answer = fake_answer
            try:
                app = AppTest.from_file(str(APP_PATH), default_timeout=90)
                app.run()
                app.chat_input[0].set_value("梯度下降法是什么").run()
                self.assertEqual([item.message for item in app.exception], [])
                self.assertEqual(len(seen), 1)
                self.assertEqual(seen[0]["memory"], [])
                self.assertEqual(
                    app.session_state["conversation_memory"][0]["question"],
                    "梯度下降法是什么",
                )
                self.assertTrue(
                    any(
                        entry["entry_id"] == "log-000001" and entry["is_complete"]
                        for entry in app.session_state["recent_history"]
                    )
                )

                app.chat_input[0].set_value("那它的缺点呢").run()
                self.assertEqual([item.message for item in app.exception], [])
                self.assertEqual(len(seen), 2)
                self.assertEqual(
                    seen[1]["memory"],
                    [
                        {
                            "question": "梯度下降法是什么",
                            "answer_summary": summarize_answer(
                                "## 基本思想与核心概念\n\n模拟回答：梯度下降法是什么"
                            ),
                        }
                    ],
                )
                self.assertEqual(
                    [item["question"] for item in app.session_state["conversation_memory"]],
                    ["梯度下降法是什么", "那它的缺点呢"],
                )
                records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(len(records), 2)
                snapshot = records[-1]["snapshot"]
                self.assertEqual(snapshot["question"], "那它的缺点呢")
                self.assertEqual(snapshot["assistant"]["content"], app.session_state["messages"][-1]["content"])
                self.assertIn("## 基本思想与核心概念", snapshot["assistant"]["content"])
                self.assertIn("模拟回答：那它的缺点呢", snapshot["assistant"]["content"])
                self.assertFalse(contains_source_trace(snapshot["assistant"]["content"]))
                for removed in ("citations", "web_citations", "hits", "web_results", "web_query"):
                    self.assertNotIn(removed, snapshot["assistant"])
                self.assertEqual(snapshot["assistant"]["timings"]["total_seconds"], 0.03)
                self.assertTrue(snapshot["timestamp"])
                self.assertTrue(
                    any(getattr(button, "label", "") == "导出本次对话" for button in app.get("download_button"))
                )

                clear_button = next(button for button in app.button if button.key == "clear_chat")
                clear_button.click().run()
                self.assertEqual([item.message for item in app.exception], [])
                self.assertEqual(app.session_state["messages"], [])
                self.assertEqual(app.session_state["conversation_memory"], [])
            finally:
                RAGService.answer = original_answer
                query_log_module.append_query_record = original_append
                query_log_module.load_recent_history_entries = original_load


if __name__ == "__main__":
    unittest.main()
