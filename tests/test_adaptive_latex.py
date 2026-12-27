"""问题粒度自适应、LaTeX 公式与历史回放公式渲染回归测试（全离线）。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from streamlit.testing.v1 import AppTest

from src.answer_format import contains_source_trace, split_latex_segments
from src.answer_style import (
    classify_question_granularity,
    style_instruction,
    wants_only_formula_or_no_extension,
)
from src.config import DEEPSEEK_MODEL, INDEX_DIR
from src.embeddings import TfidfEmbeddingBackend
from src.generator import GeneratedAnswer, build_messages, finalize_answer
from src.history import normalize_history_entry
from src.index import KnowledgeIndex
from src.models import Chunk, RetrievalHit
from src.rag import RAGService


APP_PATH = PROJECT_ROOT / "app.py"
FORMULA = r"\theta_{t+1} = \theta_t - \eta \nabla J(\theta_t)"
FORMULA_BLOCK = f"$${FORMULA}$$"
FORMULA_INLINE = r"$\eta$"


def _hit() -> RetrievalHit:
    return RetrievalHit(
        chunk_id="p1",
        source_file="lesson.pptx",
        page=1,
        pages=[1],
        title="梯度下降",
        text="梯度下降沿负梯度更新参数，学习率控制步长。",
        score=1.0,
        rank=1,
    )


class GranularityClassificationTests(unittest.TestCase):
    def test_examples_are_classified_into_three_granularities(self) -> None:
        expected = {
            "梯度下降某一步怎么推导": "local",
            "某符号什么意思": "local",
            "这个公式的某一步怎么推导": "local",
            "梯度下降的标量式推导公式是什么": "normal",
            "注意力公式怎么推导": "normal",
            "详细讲讲梯度下降": "overview",
            "系统梳理Transformer": "overview",
        }
        for question, granularity in expected.items():
            with self.subTest(question=question):
                self.assertEqual(classify_question_granularity(question), granularity)

        self.assertTrue(wants_only_formula_or_no_extension("只要公式，不要拓展"))
        self.assertTrue(wants_only_formula_or_no_extension("请给标量式，不要延伸，只要推导"))
        self.assertFalse(wants_only_formula_or_no_extension("梯度下降的标量式推导公式是什么"))

    def test_build_messages_adds_adaptive_style_and_latex_requirements(self) -> None:
        hits = [_hit()]
        local = build_messages("梯度下降某一步怎么推导", hits, answer_mode="deep")
        overview = build_messages("详细讲讲梯度下降", hits, answer_mode="deep")
        normal = build_messages("梯度下降的标量式推导公式是什么", hits, answer_mode="quick")
        only = build_messages(
            "梯度下降的标量式推导公式是什么？只要公式，不要拓展",
            hits,
            answer_mode="quick",
        )
        for messages in (local, overview, normal, only):
            system = messages[0]["content"]
            self.assertIn("【数学公式与 LaTeX 要求】", system)
            self.assertIn("行内公式用 $...$", system)
            self.assertIn("独立公式用 $$...$$", system)
            self.assertIn(FORMULA, system)
            self.assertIn("不能用纯中文语言描述代替公式", system)

        local_system = local[0]["content"]
        self.assertIn("【本题粒度：局部/细节】", local_system)
        self.assertIn("严禁附带", local_system)
        self.assertIn("优势与不足", local_system)
        self.assertNotIn("【本题粒度：总体/宏观】", local_system)

        overview_system = overview[0]["content"]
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
        self.assertNotIn("【本题粒度：局部/细节】", overview_system)

        normal_system = normal[0]["content"]
        self.assertIn("【本题粒度：普通具体问题】", normal_system)
        self.assertIn("先精准回答所问内容", normal_system)
        self.assertIn("延伸拓展 / 相关知识引申", normal_system)
        self.assertIn("不强制固定模板", normal_system)
        self.assertNotIn("【本题粒度：总体/宏观】", normal_system)
        self.assertNotIn("## 基本思想与核心概念", normal_system)

        only_system = only[0]["content"]
        self.assertIn("【用户明确要求】", only_system)
        self.assertIn("不要输出“延伸拓展 / 相关知识引申”", only_system)
        # 内部上下文只传原文/摘要，不把来源元数据交给模型。
        local_user = local[1]["content"]
        self.assertIn("梯度下降沿负梯度更新参数", local_user)
        self.assertNotIn("lesson.pptx", local_user)
        self.assertNotIn("第1页", local_user)
        self.assertNotIn("[来源", local_user)

    def test_local_answer_drops_unrelated_overview_advantages_and_extension(self) -> None:
        raw = (
            "## 推导步骤\n"
            "第二步由链式法则得到 $\\frac{\\partial J}{\\partial \\theta}$[来源1]。\n\n"
            "## 优势与不足\n梯度下降实现简单，但学习率敏感。\n\n"
            "## 总体概述\n梯度下降是一阶优化算法。\n\n"
            "## 延伸拓展 / 相关知识引申\n可以继续了解动量法与 Adam。"
        )
        answer = finalize_answer(raw, [_hit()], question_granularity="local")
        self.assertIn("第二步由链式法则", answer)
        self.assertIn(r"\frac{\partial J}{\partial \theta}", answer)
        for unrelated in ("优势与不足", "总体概述", "延伸拓展", "相关知识引申", "动量法", "Adam"):
            self.assertNotIn(unrelated, answer)
        self.assertNotIn("[来源1]", answer)
        self.assertFalse(contains_source_trace(answer))

    def test_overview_keeps_comprehensive_custom_sections_and_formula(self) -> None:
        raw = (
            "## 基本思想与核心概念\n梯度下降沿负梯度迭代更新参数。\n\n"
            "## 数学原理与公式推导\n" + FORMULA_BLOCK + "\n\n"
            "## 算法步骤\n先计算梯度，再沿负梯度更新。\n\n"
            "## 主要变体\n批量梯度下降、随机梯度下降、小批量梯度下降。\n\n"
            "## 优势与不足\n实现简单；对学习率与缩放敏感。\n\n"
            "## 典型应用\n线性回归、逻辑回归、神经网络训练。"
        )
        answer = finalize_answer(raw, [_hit()], question_granularity="overview")
        for heading in ("基本思想与核心概念", "数学原理与公式推导", "算法步骤", "主要变体", "优势与不足", "典型应用"):
            self.assertIn(f"## {heading}", answer)
        self.assertIn(FORMULA_BLOCK, answer)
        self.assertNotIn("## 对比与拓展 / 常见误区", answer)
        self.assertFalse(contains_source_trace(answer))

    def test_normal_question_answers_formula_first_then_optional_short_extension(self) -> None:
        raw = (
            "梯度下降的标量更新公式为：\n\n"
            + FORMULA_BLOCK
            + "\n\n其中 $\\eta$ 是学习率，$J(\\theta_t)$ 是目标函数。\n\n"
            "## 延伸拓展 / 相关知识引申\n向量形式为 $\\theta_{t+1}=\\theta_t-\\eta\\nabla J(\\theta_t)$；"
            "随机梯度下降用 $\\eta$ 的步长做带噪更新。"
        )
        answer = finalize_answer(raw, [_hit()], question_granularity="normal")
        self.assertIn(FORMULA_BLOCK, answer)
        self.assertIn("延伸拓展 / 相关知识引申", answer)
        self.assertTrue(answer.startswith("梯度下降的标量更新公式为"))
        self.assertNotIn("## 基本思想与核心概念", answer)
        self.assertFalse(contains_source_trace(answer))

        only = finalize_answer(
            raw,
            [_hit()],
            question_granularity="normal",
            omit_extension=True,
        )
        self.assertIn(FORMULA_BLOCK, only)
        self.assertNotIn("延伸拓展", only)
        self.assertNotIn("随机梯度下降", only)
        self.assertFalse(contains_source_trace(only))

    def test_legacy_answer_result_without_granularity_uses_question_fallback(self) -> None:
        """旧版/旧缓存 AnswerResult 没有 question_granularity 时不能抛 AttributeError。"""

        import app as app_module

        legacy = SimpleNamespace(answer="旧缓存对象")  # 没有任何 question_granularity 属性
        self.assertEqual(
            app_module._resolve_result_granularity(legacy, "梯度下降某一步怎么推导"),
            "local",
        )
        self.assertEqual(
            app_module._resolve_result_granularity(legacy, "详细讲讲梯度下降"),
            "overview",
        )
        self.assertEqual(
            app_module._resolve_result_granularity(legacy, "梯度下降的标量式推导公式是什么"),
            "normal",
        )
        self.assertEqual(
            app_module._resolve_result_granularity(
                SimpleNamespace(question_granularity="overview"), "任意问题"
            ),
            "overview",
        )
        self.assertEqual(
            app_module._resolve_result_granularity(
                SimpleNamespace(question_granularity="bogus"), "梯度下降某一步怎么推导"
            ),
            "local",
        )


class AdaptiveRAGServiceTests(unittest.TestCase):
    class FakeGenerator:
        def __init__(self) -> None:
            self.granularities: list[str | None] = []

        def generate_subqueries(self, question, *, model):
            return ["梯度下降 知识体系"]

        def generate_detailed(
            self,
            question,
            hits,
            *,
            answer_mode,
            model,
            web_results=None,
            conversation_memory=None,
            question_granularity=None,
        ) -> GeneratedAnswer:
            self.granularities.append(question_granularity)
            if question_granularity == "local":
                content = (
                    "## 推导步骤\n第二步使用链式法则，得到 " + r"$\frac{\partial J}{\partial \theta}$" + "。\n\n"
                    "## 优势与不足\n这段不应出现在局部问题的回答里。"
                )
            elif question_granularity == "overview":
                content = (
                    "## 基本思想与核心概念\n沿负梯度迭代更新参数。\n\n"
                    "## 数学原理与公式推导\n" + FORMULA_BLOCK + "\n\n"
                    "## 算法步骤\n计算梯度、更新参数。\n\n"
                    "## 主要变体\n批量、随机、小批量。\n\n"
                    "## 优势与不足\n实现简单，但依赖学习率。\n\n"
                    "## 典型应用\n回归与神经网络训练。"
                )
            else:
                content = (
                    "标量更新公式为：\n\n"
                    + FORMULA_BLOCK
                    + "\n\n其中 $\\eta$ 为学习率。\n\n"
                    "## 延伸拓展 / 相关知识引申\n向量形式与随机梯度下降。"
                )
            return GeneratedAnswer(
                answer=finalize_answer(
                    content,
                    hits,
                    web_results or [],
                    answer_mode=answer_mode,
                    question_granularity=question_granularity or "normal",
                    omit_extension=wants_only_formula_or_no_extension(question),
                ),
                model=model,
            )

    def _service(self, generator):
        chunk = _hit()
        chunks = [
            Chunk(
                chunk_id=chunk.chunk_id,
                source_file=chunk.source_file,
                page=chunk.page,
                title=chunk.title,
                text=chunk.text,
                pages=chunk.pages,
            )
        ]
        backend = TfidfEmbeddingBackend().fit([item.text for item in chunks])
        index = KnowledgeIndex(
            chunks,
            backend,
            backend.embed_documents([item.text for item in chunks]),
            {"stats": {}},
            image_map=[],
        )

        class FixedPipeline:
            def search(self, query, mode, top_k):
                return [chunk]

        return RAGService(index, generator=generator, pipeline=FixedPipeline())

    def test_service_passes_granularity_to_generator_and_returns_adaptive_answer(self) -> None:
        generator = self.FakeGenerator()
        service = self._service(generator)

        local = service.answer("梯度下降某一步怎么推导", mode="tfidf", top_k=1, answer_mode="quick")
        self.assertEqual(local.question_granularity, "local")
        self.assertIn("第二步使用链式法则", local.answer)
        self.assertNotIn("优势与不足", local.answer)

        normal = service.answer(
            "梯度下降的标量式推导公式是什么",
            mode="tfidf",
            top_k=1,
            answer_mode="quick",
        )
        self.assertEqual(normal.question_granularity, "normal")
        self.assertIn(FORMULA_BLOCK, normal.answer)
        self.assertIn("延伸拓展 / 相关知识引申", normal.answer)

        overview = service.answer(
            "详细讲讲梯度下降",
            mode="tfidf",
            top_k=1,
            answer_mode="deep",
            model=DEEPSEEK_MODEL,
        )
        self.assertEqual(overview.question_granularity, "overview")
        for heading in ("基本思想与核心概念", "数学原理与公式推导", "算法步骤", "主要变体", "优势与不足", "典型应用"):
            self.assertIn(f"## {heading}", overview.answer)
        self.assertEqual(generator.granularities, ["local", "normal", "overview"])


@unittest.skipUnless((INDEX_DIR / "metadata.json").exists(), "需要先运行 build_index.py")
class LatexUIRenderingTests(unittest.TestCase):
    def _assistant(self, content: str) -> dict:
        return {
            "role": "assistant",
            "content": content,
            "mode": "hybrid_rrf",
            "answer_mode": "quick",
            "model": DEEPSEEK_MODEL,
            "question_granularity": "normal",
            "top_k": 5,
            "timings": {"retrieval_seconds": 0.01, "generation_seconds": 0.02, "total_seconds": 0.03},
            "used_llm": True,
            "error": False,
            "images": [],
        }

    def test_latex_split_preserves_backslashes_and_inline_math(self) -> None:
        text = "行内 " + FORMULA_INLINE + "，以及块级：\n\n" + FORMULA_BLOCK + "\n\n推导完成。"
        segments = split_latex_segments(text)
        self.assertEqual(segments[0], ("markdown", "行内 " + FORMULA_INLINE + "，以及块级：\n\n"))
        self.assertEqual(segments[1], ("latex", FORMULA))
        self.assertEqual(segments[2], ("markdown", "\n\n推导完成。"))

    def test_active_and_replay_answers_render_latex_and_exports_keep_it(self) -> None:
        content = (
            "## 基本思想与核心概念\n"
            "学习率 " + FORMULA_INLINE + " 控制更新步长。\n\n"
            + FORMULA_BLOCK
            + "\n\n其中 $J(\\theta_t)$ 是目标函数。"
        )
        app = AppTest.from_file(str(APP_PATH), default_timeout=90)
        app.session_state["messages"] = [
            {"role": "user", "content": "梯度下降的标量式推导公式是什么"},
            self._assistant(content),
        ]
        app.session_state["conversation_memory"] = [{"question": "前序问题", "answer_summary": "前序回答"}]
        app.run()
        self.assertEqual([item.message for item in app.exception], [])
        self.assertEqual(len(app.latex), 1)
        self.assertIn(FORMULA, str(app.latex[0].value))
        self.assertTrue(any(FORMULA_INLINE in str(item.value) for item in app.markdown))
        self.assertFalse(any("公式渲染失败" in str(item.value) for item in app.code))

        entry = normalize_history_entry(
            {
                "timestamp": "2026-12-27T16:00:00+00:00",
                "question": "梯度下降的标量式推导公式是什么",
                "snapshot": {
                    "question": "梯度下降的标量式推导公式是什么",
                    "assistant": self._assistant(content),
                },
            },
            entry_id="formula-entry",
        )
        # 回放不得调用 API，也不得修改当前 messages / conversation_memory。
        with patch.object(RAGService, "answer", side_effect=AssertionError("回放不应调用 API")):
            app.session_state["recent_history"] = [entry]
            app.run()
            button = next(item for item in app.button if item.key == "recent_history_formula-entry")
            button.click().run()
            self.assertEqual([item.message for item in app.exception], [])
            self.assertTrue(app.session_state["replay_active"])
            self.assertEqual(len(app.latex), 1)
            self.assertIn(FORMULA, str(app.latex[0].value))
            self.assertEqual(
                [item["content"] for item in app.session_state["messages"]],
                ["梯度下降的标量式推导公式是什么", content],
            )
            self.assertEqual(
                list(app.session_state["conversation_memory"]),
                [{"question": "前序问题", "answer_summary": "前序回答"}],
            )

        # 导出 Markdown 保留原始 LaTeX（不转义、不丢反斜杠）。
        import app as app_module

        exported = app_module._messages_to_markdown(
            [{"role": "user", "content": "问题"}, self._assistant(content)]
        )
        self.assertIn(FORMULA_INLINE, exported)
        self.assertIn(FORMULA_BLOCK, exported)
        self.assertIn(r"\theta_{t+1}", exported)


if __name__ == "__main__":
    unittest.main()
