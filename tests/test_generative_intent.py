"""生成/出题/举例型问题：意图识别、上下文改写、防拒答与端到端服务回归（离线 mock）。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import DEEPSEEK_MODEL, MISSING_ANSWER
from src.conversation import append_conversation_round, needs_contextual_rewrite
from src.embeddings import TfidfEmbeddingBackend
from src.generator import (
    CONTEXT_REWRITE_SYSTEM_PROMPT,
    DeepSeekGenerator,
    GeneratedAnswer,
    build_messages,
    finalize_answer,
)
from src.index import KnowledgeIndex
from src.models import Chunk, RetrievalHit
from src.query_rewrite import (
    GENERATIVE_CLARIFICATION,
    INTENT_EXAMPLE,
    INTENT_EXERCISE,
    INTENT_FACTUAL,
    detect_query_intent,
    fallback_generative_query,
    generative_topic,
    is_generative_intent,
)
from src.rag import RAGService


def _hit() -> RetrievalHit:
    return RetrievalHit(
        chunk_id="gradient-1",
        source_file="lesson.pptx",
        page=1,
        pages=[1],
        title="梯度下降",
        text="梯度下降沿负梯度方向更新参数，学习率控制每次更新的步长。",
        score=1.0,
        rank=1,
    )


class QueryIntentTests(unittest.TestCase):
    def test_exercise_and_example_phrases_are_generative_not_factual(self) -> None:
        exercise_questions = [
            "出题",
            "给我出一道类似的题",
            "类似的题",
            "来一道变式题",
            "考考我",
            "生成练习题",
            "再出道题",
        ]
        for question in exercise_questions:
            with self.subTest(question=question):
                intent = detect_query_intent(question)
                self.assertEqual(intent.kind, INTENT_EXERCISE)
                self.assertTrue(intent.is_generative)
                self.assertTrue(is_generative_intent(question))

        for question in ("举个例子", "举一反三", "请举例说明一下"):
            with self.subTest(question=question):
                intent = detect_query_intent(question)
                self.assertEqual(intent.kind, INTENT_EXAMPLE)
                self.assertTrue(intent.is_generative)

        for question in ("梯度下降是什么", "详细讲讲梯度下降", "梯度下降的标量式推导公式是什么"):
            with self.subTest(question=question):
                self.assertEqual(detect_query_intent(question).kind, INTENT_FACTUAL)
                self.assertFalse(is_generative_intent(question))

    def test_memory_topic_rewrite_fallback_and_context_gate(self) -> None:
        memory = [{"question": "梯度下降是什么", "answer_summary": "梯度下降沿负梯度更新参数。"}]
        self.assertEqual(generative_topic("给我出一个类似的题", memory), "梯度下降")
        self.assertEqual(
            fallback_generative_query("给我出一个类似的题", memory, "exercise"),
            "基于梯度下降知识点生成一道类似练习题",
        )
        self.assertEqual(
            fallback_generative_query("再举个例子", memory, "example"),
            "用梯度下降知识点举例说明",
        )
        self.assertEqual(generative_topic("给我出一道关于梯度下降的题", None), "梯度下降")
        self.assertEqual(
            fallback_generative_query("给我出一道关于梯度下降的题", None),
            "基于梯度下降知识点生成一道类似练习题",
        )
        self.assertTrue(needs_contextual_rewrite("给我出一个类似的题", memory))
        self.assertFalse(needs_contextual_rewrite("给我出一个类似的题", []))
        self.assertIn("生成/教学型请求", CONTEXT_REWRITE_SYSTEM_PROMPT)
        self.assertIn("基于梯度下降知识点生成一道类似练习题", CONTEXT_REWRITE_SYSTEM_PROMPT)


class GenerativePromptAndFinalizeTests(unittest.TestCase):
    def test_generative_prompt_forbids_refusal_and_requires_answer_analysis_latex(self) -> None:
        hits = [_hit()]
        messages = build_messages(
            "给我出一道关于梯度下降的题",
            hits,
            answer_mode="quick",
        )
        system, user = messages[0]["content"], messages[1]["content"]
        self.assertIn("生成型/教学型任务", system)
        self.assertIn("自主生成", system)
        self.assertIn("`题干`", system)
        self.assertIn("`选项或问题要求`", system)
        self.assertIn("`标准答案`", system)
        self.assertIn("`简要解析`", system)
        self.assertIn("【数学公式与 LaTeX 要求】", system)
        self.assertIn("不得回复“未找到相关内容”", system)
        self.assertNotIn("【本题粒度：", system)
        self.assertIn("【生成任务类型】", user)
        self.assertIn("题干", user)
        self.assertNotIn(MISSING_ANSWER, system)
        self.assertNotIn(MISSING_ANSWER, user)
        self.assertIn("梯度下降沿负梯度方向更新参数", user)

        example_messages = build_messages(
            "给梯度下降举个例子",
            hits,
            answer_mode="quick",
            query_intent="example",
        )
        example_system, example_user = (
            example_messages[0]["content"],
            example_messages[1]["content"],
        )
        self.assertIn("`示例题干/情境`", example_system)
        self.assertIn("`示例解答/答案`", example_system)
        self.assertIn("`简要解析`", example_system)
        self.assertIn("举例/举一反三/教学示例生成", example_user)

    def test_generative_finalize_accepts_created_exercise_without_existing_hits(self) -> None:
        raw = (
            "### 题干\n"
            "已知学习率 $\\eta=0.1$，请写出梯度下降的标量更新公式并说明各符号含义。\n\n"
            "### 选项或问题要求\n"
            "请写出公式，并说明更新方向。\n\n"
            "### 标准答案\n"
            "$$\\theta_{t+1} = \\theta_t - \\eta \\nabla J(\\theta_t)$$\n"
            "其中 $\\eta$ 是学习率，$\\nabla J(\\theta_t)$ 是梯度。\n\n"
            "### 简要解析\n"
            "沿负梯度方向更新可以减小目标函数值。"
        )
        answer = finalize_answer(raw, [], question_granularity="normal", query_intent="exercise")
        self.assertNotEqual(answer, MISSING_ANSWER)
        self.assertNotIn(MISSING_ANSWER, answer)
        self.assertIn("题干", answer)
        self.assertIn("标准答案", answer)
        self.assertIn("简要解析", answer)
        self.assertIn(r"\theta_{t+1} = \theta_t - \eta \nabla J(\theta_t)", answer)
        self.assertFalse(finalize_answer(raw, [], question_granularity="normal") != MISSING_ANSWER)

        # 即使模型误吐固定拒答句，生成型任务也不会把它漏给用户。
        fallback = finalize_answer(MISSING_ANSWER, [], query_intent="exercise")
        self.assertEqual(fallback, GENERATIVE_CLARIFICATION)
        self.assertNotIn(MISSING_ANSWER, fallback)

    def test_generator_with_generative_no_hits_still_calls_model_with_memory(self) -> None:
        class Response:
            def __init__(self, content: str) -> None:
                self.choices = [
                    SimpleNamespace(message=SimpleNamespace(content=content, reasoning_content=""))
                ]

        class QueueClient:
            def __init__(self, response: Response) -> None:
                self.response = response
                self.calls: list[dict] = []
                self.chat = SimpleNamespace(
                    completions=SimpleNamespace(create=self._create)
                )

            def _create(self, **kwargs):
                self.calls.append(kwargs)
                return self.response

        raw = (
            "题干：写出梯度下降的更新公式。\n"
            "选项或问题要求：请给出标量形式。\n"
            "标准答案：$$\\theta_{t+1} = \\theta_t - \\eta \\nabla J(\\theta_t)$$\n"
            "简要解析：沿负梯度方向更新参数。"
        )
        client = QueueClient(Response(raw))
        generator = DeepSeekGenerator(client=client)
        memory = [{"question": "梯度下降是什么", "answer_summary": "梯度下降沿负梯度更新参数。"}]
        result = generator.generate_detailed(
            "给我出一个类似的题",
            [],
            answer_mode="quick",
            model=DEEPSEEK_MODEL,
            conversation_memory=memory,
            query_intent="exercise",
        )
        self.assertNotEqual(result.answer, MISSING_ANSWER)
        self.assertIn("题干", result.answer)
        self.assertIn("标准答案", result.answer)
        self.assertIn("简要解析", result.answer)
        self.assertEqual(len(client.calls), 1)
        prompt = "\n".join(message["content"] for message in client.calls[0]["messages"])
        self.assertIn("生成型/教学型任务", prompt)
        self.assertIn("梯度下降是什么", prompt)
        self.assertIn("自主生成", prompt)


class GenerativeRAGScenarioTests(unittest.TestCase):
    class ScenarioGenerator:
        def __init__(self, rewrite_returns_original: bool = False) -> None:
            self.rewrite_returns_original = rewrite_returns_original
            self.rewrite_calls: list[tuple[str, list]] = []
            self.calls: list[dict] = []

        def rewrite_contextual_query(self, question, conversation_memory, *, model=DEEPSEEK_MODEL):
            self.rewrite_calls.append((question, list(conversation_memory or [])))
            if self.rewrite_returns_original:
                return question
            return "基于梯度下降知识点生成一道类似练习题"

        def generate_subqueries(self, question, *, model=DEEPSEEK_MODEL):
            return ["梯度下降 练习题"]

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
            query_intent=None,
        ) -> GeneratedAnswer:
            kind = getattr(query_intent, "kind", query_intent or "factual")
            self.calls.append(
                {
                    "question": question,
                    "hit_ids": [hit.chunk_id for hit in hits],
                    "kind": kind,
                    "answer_mode": answer_mode,
                }
            )
            if kind == INTENT_EXERCISE:
                raw = (
                    "### 题干\n"
                    "已知目标函数 $J(\\theta)$，请写出梯度下降的标量更新公式。\n\n"
                    "### 选项或问题要求\n"
                    "请写出公式，并说明更新方向。\n\n"
                    "### 标准答案\n"
                    "$$\\theta_{t+1} = \\theta_t - \\eta \\nabla J(\\theta_t)$$\n\n"
                    "### 简要解析\n"
                    "沿负梯度方向更新，学习率 $\\eta$ 控制步长。"
                )
                answer = finalize_answer(
                    raw,
                    hits,
                    answer_mode=answer_mode,
                    question_granularity=question_granularity or "normal",
                    query_intent=query_intent,
                )
            else:
                answer = "梯度下降是沿负梯度方向迭代更新参数、减小目标函数的优化算法。"
            return GeneratedAnswer(answer=answer, model=model)

    class ScenarioPipeline:
        def __init__(self) -> None:
            self.queries: list[str] = []

        def search(self, query, mode, top_k):
            self.queries.append(query)
            # 完整“生成一道类似练习题”的检索故意返回空，检验生成型任务的放宽召回；
            # 仅含知识点主题词的查询可以命中。
            if "类似练习题" in query:
                return []
            if "梯度下降" in query:
                return [_hit()]
            return []

    def _service(self, generator, pipeline) -> RAGService:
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
        return RAGService(index, generator=generator, pipeline=pipeline)

    def test_two_turns_gradient_then_similar_exercise_is_generated_with_answer_and_explanation(self) -> None:
        generator = self.ScenarioGenerator()
        pipeline = self.ScenarioPipeline()
        service = self._service(generator, pipeline)

        first = service.answer("梯度下降是什么", mode="hybrid_rrf", top_k=3, answer_mode="quick")
        self.assertEqual(first.query_intent, INTENT_FACTUAL)
        self.assertFalse(is_generative_intent("梯度下降是什么"))
        memory = append_conversation_round([], "梯度下降是什么", first.answer)

        second = service.answer(
            "给我出一个类似的题",
            mode="hybrid_rrf",
            top_k=3,
            answer_mode="quick",
            conversation_memory=memory,
        )
        self.assertEqual(second.query_intent, INTENT_EXERCISE)
        self.assertTrue(second.context_rewritten)
        self.assertIn("梯度下降", second.standalone_query)
        self.assertIn("练习题", second.standalone_query)
        self.assertEqual(generator.rewrite_calls[0][0], "给我出一个类似的题")
        self.assertIn("梯度下降", generator.rewrite_calls[0][1][0]["question"])
        self.assertIn(second.standalone_query, pipeline.queries[1:])
        self.assertTrue(second.hits, "主检索为空时应放宽主题词召回，而不是直接拒答")
        self.assertNotEqual(second.answer, MISSING_ANSWER)
        self.assertNotIn(MISSING_ANSWER, second.answer)
        for label in ("题干", "选项或问题要求", "标准答案", "简要解析"):
            self.assertIn(label, second.answer)
        self.assertIn(r"\theta_{t+1} = \theta_t - \eta \nabla J(\theta_t)", second.answer)
        exercise_call = generator.calls[-1]
        self.assertEqual(exercise_call["kind"], INTENT_EXERCISE)
        self.assertTrue(exercise_call["hit_ids"])
        # 调用方传入的记忆不应被 RAGService 修改。
        self.assertEqual(memory[0]["question"], "梯度下降是什么")

    def test_llm_rewrite_failure_falls_back_to_memory_topic_and_generates(self) -> None:
        generator = self.ScenarioGenerator(rewrite_returns_original=True)
        pipeline = self.ScenarioPipeline()
        service = self._service(generator, pipeline)
        memory = [{"question": "梯度下降是什么", "answer_summary": "梯度下降沿负梯度更新参数。"}]
        result = service.answer(
            "给我出一个类似的题",
            mode="hybrid_rrf",
            top_k=3,
            answer_mode="quick",
            conversation_memory=memory,
        )
        self.assertEqual(result.query_intent, INTENT_EXERCISE)
        self.assertTrue(result.context_rewritten)
        self.assertIn("梯度下降", result.standalone_query)
        self.assertNotEqual(result.answer, MISSING_ANSWER)
        self.assertIn("标准答案", result.answer)

    def test_no_memory_and_no_topic_asks_for_topic_instead_of_not_found(self) -> None:
        generator = self.ScenarioGenerator()
        pipeline = self.ScenarioPipeline()
        service = self._service(generator, pipeline)
        result = service.answer("给我出一个类似的题", mode="hybrid_rrf", top_k=3, answer_mode="quick")
        self.assertEqual(result.query_intent, INTENT_EXERCISE)
        self.assertEqual(result.answer, GENERATIVE_CLARIFICATION)
        self.assertNotIn(MISSING_ANSWER, result.answer)
        self.assertFalse(result.used_llm)
        self.assertEqual(generator.calls, [])
        self.assertEqual(pipeline.queries, [])

    def test_explicit_topic_without_memory_and_deep_generation_are_supported(self) -> None:
        generator = self.ScenarioGenerator()
        pipeline = self.ScenarioPipeline()
        service = self._service(generator, pipeline)
        explicit = service.answer(
            "给我出一道关于梯度下降的题",
            mode="hybrid_rrf",
            top_k=3,
            answer_mode="quick",
        )
        self.assertEqual(explicit.query_intent, INTENT_EXERCISE)
        self.assertNotEqual(explicit.answer, MISSING_ANSWER)
        self.assertIn("简要解析", explicit.answer)
        self.assertTrue(explicit.hits)

        memory = [{"question": "梯度下降是什么", "answer_summary": "梯度下降沿负梯度更新参数。"}]
        deep = service.answer(
            "给我出一个类似的题",
            mode="hybrid_rrf",
            top_k=3,
            answer_mode="deep",
            model=DEEPSEEK_MODEL,
            conversation_memory=memory,
        )
        self.assertEqual(deep.query_intent, INTENT_EXERCISE)
        self.assertEqual(deep.answer_mode, "deep")
        self.assertNotEqual(deep.answer, MISSING_ANSWER)
        self.assertIn("标准答案", deep.answer)
        self.assertIn("简要解析", deep.answer)


if __name__ == "__main__":
    unittest.main()
