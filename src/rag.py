"""端到端 RAG 问答服务：快速模式、深度增强、耗时记录与配图关联。"""

from __future__ import annotations

import inspect
import time
from collections.abc import Mapping, Sequence
from typing import Any

from .config import (
    ANSWER_MODES,
    DEEP_MAX_NEIGHBOR_CHUNKS,
    DEEP_NEIGHBOR_HIT_LIMIT,
    DEEP_NEIGHBOR_PAGE_WINDOW,
    DEFAULT_ANSWER_MODE,
    DEFAULT_MODE,
    DEFAULT_TOP_K,
    DEEPSEEK_ALLOWED_MODELS,
    DEEPSEEK_MODEL,
    MISSING_ANSWER,
    WEB_SEARCH_MAX_RESULTS,
    deepseek_default_model,
)
from .conversation import needs_contextual_rewrite, normalize_conversation_memory
from .answer_style import classify_question_granularity
from .deep_mode import expand_neighbor_hits, fallback_subqueries, merge_multi_query_hits
from .generator import DeepSeekGenerator, GeneratedAnswer
from .index import KnowledgeIndex
from .models import AnswerResult, RetrievalHit
from .query_rewrite import (
    GENERATIVE_CLARIFICATION,
    QueryIntent,
    detect_query_intent,
    fallback_generative_query,
    generative_topic,
    relaxed_generative_queries,
)
from .retrieval import RetrievalPipeline, balance_source_hits
from .web_search import WebSearchOutcome, WebSearchService, build_web_query


class RAGService:
    """应用层服务；evaluate.py 可直接调用其本地检索，无需触发 DeepSeek API。"""

    def __init__(
        self,
        index: KnowledgeIndex,
        generator: Any | None = None,
        *,
        pipeline: RetrievalPipeline | None = None,
        web_search_service: Any | None = None,
    ) -> None:
        self.index = index
        self.pipeline = pipeline or RetrievalPipeline(
            index.chunks, index.embedding_backend, index.embeddings
        )
        self.generator = generator or DeepSeekGenerator()
        self.web_search_service = web_search_service

    def search(
        self,
        question: str,
        mode: str = DEFAULT_MODE,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[RetrievalHit]:
        """只执行本地检索，供界面调试、扩展或离线评估使用。"""

        return self.pipeline.search(question, mode=mode, top_k=top_k)

    def _generate_subqueries(self, question: str, model: str) -> list[str]:
        """调用生成器的查询规划能力；自定义旧生成器没有该方法时用本地关键词降级。"""

        method = getattr(self.generator, "generate_subqueries", None)
        if not callable(method):
            return fallback_subqueries(question)
        raw_values = method(question, model=model)
        original_key = question.strip().casefold()
        values: list[str] = []
        seen: set[str] = {original_key}
        if isinstance(raw_values, (list, tuple)):
            for value in raw_values:
                cleaned = str(value or "").strip()
                key = cleaned.casefold()
                if cleaned and key not in seen:
                    seen.add(key)
                    values.append(cleaned)
                if len(values) >= 3:
                    break
        for fallback in fallback_subqueries(question):
            if len(values) >= 2:
                break
            if fallback.casefold() not in seen:
                seen.add(fallback.casefold())
                values.append(fallback)
        return values[:3]

    def _generate_answer(
        self,
        question: str,
        hits: list[RetrievalHit],
        *,
        answer_mode: str,
        model: str,
        web_results: list[dict[str, Any]] | None = None,
        conversation_memory: Sequence[Mapping[str, Any]] | None = None,
        question_granularity: str = "normal",
        query_intent: QueryIntent | None = None,
    ) -> GeneratedAnswer:
        """统一处理新旧生成器接口，返回答案 + 可选推理内容。"""

        method = getattr(self.generator, "generate_detailed", None)
        if callable(method):
            kwargs: dict[str, Any] = {"answer_mode": answer_mode, "model": model}
            if web_results:
                kwargs["web_results"] = web_results
            if conversation_memory:
                kwargs["conversation_memory"] = list(conversation_memory)
            try:
                parameters = inspect.signature(method).parameters
                supports_granularity = "question_granularity" in parameters or any(
                    parameter.kind == inspect.Parameter.VAR_KEYWORD
                    for parameter in parameters.values()
                )
                supports_intent = "query_intent" in parameters or any(
                    parameter.kind == inspect.Parameter.VAR_KEYWORD
                    for parameter in parameters.values()
                )
            except (TypeError, ValueError):
                supports_granularity = False
                supports_intent = False
            if supports_granularity:
                kwargs["question_granularity"] = question_granularity
            if query_intent is not None and supports_intent:
                kwargs["query_intent"] = query_intent
            response = method(question, hits, **kwargs)
        else:
            generate_kwargs: dict[str, Any] = {}
            if conversation_memory:
                generate_kwargs["conversation_memory"] = list(conversation_memory)
            response = GeneratedAnswer(
                answer=self.generator.generate(question, hits, **generate_kwargs),
                reasoning_content="",
                model=model,
            )
        if isinstance(response, GeneratedAnswer):
            return response
        if isinstance(response, str):
            return GeneratedAnswer(answer=response, reasoning_content="", model=model)
        return GeneratedAnswer(
            answer=str(getattr(response, "answer", response)),
            reasoning_content=str(getattr(response, "reasoning_content", "") or ""),
            model=str(getattr(response, "model", model) or model),
        )

    def _search_web(self, query: str) -> WebSearchOutcome:
        """仅在深度模式启用时联网；任何异常都转成空结果，绝不阻断本地回答。"""

        if not query.strip():
            return WebSearchOutcome(query="", results=[], error="联网检索词为空")
        try:
            if self.web_search_service is None:
                self.web_search_service = WebSearchService()
            outcome = self.web_search_service.search(
                query,
                max_results=WEB_SEARCH_MAX_RESULTS,
            )
            if isinstance(outcome, WebSearchOutcome):
                return outcome
            return WebSearchOutcome(
                query=query,
                provider=str(getattr(self.web_search_service, "provider", "custom")),
                results=[],
                error="联网搜索服务返回了无法识别的结果",
            )
        except Exception as exc:
            provider = str(getattr(self.web_search_service, "provider", "") or "")
            return WebSearchOutcome(
                query=query,
                provider=provider,
                results=[],
                elapsed_seconds=0.0,
                error=f"联网搜索服务异常（{type(exc).__name__}：{str(exc)[:160]}）",
            )

    def _rewrite_contextual_query(
        self,
        question: str,
        memory: list[dict[str, str]],
    ) -> str:
        """尝试 LLM 上下文改写；旧生成器无能力、异常、空结果或未变化时回退原问题。"""

        method = getattr(self.generator, "rewrite_contextual_query", None)
        if not callable(method):
            return question
        try:
            rewritten = method(question, memory, model=DEEPSEEK_MODEL)
        except Exception:
            return question
        if not isinstance(rewritten, str):
            return question
        candidate = rewritten.strip()
        if not candidate or candidate.startswith(MISSING_ANSWER):
            return question
        if candidate.casefold() == question.strip().casefold():
            return question
        return candidate[:240].rstrip()

    @staticmethod
    def _generative_hits_are_weak(
        hits: list[RetrievalHit],
        mode: str,
        top_k: int,
    ) -> bool:
        """生成型任务主检索是否偏弱；偏弱时允许放宽主题词/候选数量。"""

        if not hits:
            return True
        if len(hits) < min(2, int(top_k)):
            return True
        top_score = float(hits[0].score)
        thresholds = {
            "tfidf": 0.04,
            "hybrid": 0.08,
            "hybrid_rrf": 0.015,
            "bm25": 1.0,
        }
        return top_score < thresholds.get(mode, 0.0)

    def _augment_generative_hits(
        self,
        *,
        hits: list[RetrievalHit],
        standalone_query: str,
        clean_question: str,
        memory: list[dict[str, str]],
        mode: str,
        top_k: int,
        query_intent: QueryIntent,
    ) -> list[RetrievalHit]:
        """
        出题/举例任务不因一次检索偏弱就直接拒答：
        用知识点主题词、上一轮问题、原问题做放宽召回（候选 Top-K 放宽到至少 8），并按 chunk_id 合并去重。
        """

        if not query_intent.is_generative:
            return hits
        if not self._generative_hits_are_weak(hits, mode, top_k):
            return hits
        relaxed_top_k = min(max(int(top_k), 8), 10)
        merged = list(hits)
        seen = {hit.chunk_id for hit in merged}
        for query in relaxed_generative_queries(
            clean_question,
            standalone_query,
            memory,
            query_intent,
        ):
            try:
                extras = self.pipeline.search(query, mode=mode, top_k=relaxed_top_k)
            except Exception:
                extras = []
            for hit in extras:
                if hit.chunk_id not in seen:
                    seen.add(hit.chunk_id)
                    merged.append(hit)
            if len(merged) >= relaxed_top_k:
                break
        return merged[:relaxed_top_k]

    def answer(
        self,
        question: str,
        mode: str = DEFAULT_MODE,
        top_k: int = DEFAULT_TOP_K,
        answer_mode: str = DEFAULT_ANSWER_MODE,
        model: str | None = None,
        enable_web: bool = False,
        conversation_memory: Sequence[Mapping[str, Any]] | None = None,
    ) -> AnswerResult:
        """
        完成一次问答并分阶段计时。

        - quick：单路检索、简洁 Prompt（固定 deepseek-chat）；
        - deep：子查询拆解 → 多查询融合 → 邻页扩展 → 按问题粒度自适应知识结构回答；
        - conversation_memory：最近 5 轮活跃摘要；指代/省略问题先用 LLM 改写为独立查询，
          改写后的查询经 build_web_query(keep_image_intent=True) 清洗并用于本地检索；
          改写失败/超时回退原问题。历史只辅助理解，生成仍必须依据本次检索资料；
        - enable_web 仅在 deep 下生效：联网结果只作补充，使用基于 standalone query 的清洗查询。
        """

        clean_question = (question or "").strip()
        if not clean_question:
            raise ValueError("问题不能为空")
        if answer_mode not in ANSWER_MODES:
            raise ValueError(f"未知回答模式：{answer_mode}")
        if answer_mode == "quick":
            selected_model = DEEPSEEK_MODEL
        else:
            selected_model = model or deepseek_default_model()
            if selected_model not in DEEPSEEK_ALLOWED_MODELS:
                raise ValueError(f"不支持的 DeepSeek 模型：{selected_model}")

        started = time.perf_counter()
        memory = normalize_conversation_memory(conversation_memory)
        query_intent = detect_query_intent(clean_question)
        generative = query_intent.is_generative
        granularity = classify_question_granularity(clean_question)
        context_rewritten = False
        standalone_query = clean_question
        contextual_rewrite_seconds = 0.0
        if memory and (generative or needs_contextual_rewrite(clean_question, memory)):
            context_started = time.perf_counter()
            candidate = self._rewrite_contextual_query(clean_question, memory)
            contextual_rewrite_seconds = time.perf_counter() - context_started
            if generative:
                # LLM 未改写/失败时用上一轮知识点生成确定性任务查询，保证“类似的题”不丢主题。
                if not candidate or candidate.strip().casefold() == clean_question.casefold():
                    candidate = fallback_generative_query(clean_question, memory, query_intent)
                if candidate.strip().casefold() != clean_question.casefold():
                    local_query = build_web_query(candidate, keep_image_intent=True).strip()
                    standalone_query = local_query or candidate.strip()
                    context_rewritten = standalone_query.casefold() != clean_question.casefold()
            elif candidate.strip().casefold() != clean_question.casefold():
                # 改写后先按原清洗规则去意图/客套词，但保留“配图”标记供本地配图意图使用。
                local_query = build_web_query(candidate, keep_image_intent=True).strip()
                standalone_query = local_query or candidate.strip()
                context_rewritten = standalone_query.casefold() != clean_question.casefold()
        context_fields: dict[str, Any] = {
            "context_rewritten": context_rewritten,
            "standalone_query": standalone_query,
            "contextual_rewrite_seconds": contextual_rewrite_seconds,
            "memory_rounds": len(memory),
            "question_granularity": granularity,
            "query_intent": query_intent.kind,
        }
        if generative and not memory and not generative_topic(clean_question, memory):
            # 没有上一轮上下文，也未指明知识点：询问想练习/举例什么，而不是回复未找到。
            finished = time.perf_counter()
            return AnswerResult(
                answer=GENERATIVE_CLARIFICATION,
                hits=[],
                mode=mode,
                top_k=int(top_k),
                retrieval_seconds=0.0,
                generation_seconds=0.0,
                total_seconds=finished - started,
                used_llm=False,
                answer_mode=answer_mode,
                model=selected_model,
                images=[],
                **context_fields,
            )
        retrieval_started = time.perf_counter()

        if answer_mode == "quick":
            hits = self.pipeline.search(standalone_query, mode=mode, top_k=top_k)
            if generative:
                hits = self._augment_generative_hits(
                    hits=hits,
                    standalone_query=standalone_query,
                    clean_question=clean_question,
                    memory=memory,
                    mode=mode,
                    top_k=top_k,
                    query_intent=query_intent,
                )
            retrieved_at = time.perf_counter()
            retrieval_seconds = retrieved_at - retrieval_started
            if not hits:
                if not generative or not memory:
                    finished = time.perf_counter()
                    return AnswerResult(
                        answer=GENERATIVE_CLARIFICATION if generative else MISSING_ANSWER,
                        hits=[],
                        mode=mode,
                        top_k=int(top_k),
                        retrieval_seconds=retrieval_seconds,
                        generation_seconds=0.0,
                        total_seconds=finished - started,
                        used_llm=False,
                        answer_mode="quick",
                        model=selected_model,
                        images=[],
                        **context_fields,
                    )
                # 生成型任务且有最近对话知识点：即使本次检索为空，也允许基于记忆摘要生成，
                # 不因没有现成题目/片段而拒答。

            generated = self._generate_answer(
                clean_question,
                hits,
                answer_mode="quick",
                model=selected_model,
                conversation_memory=memory or None,
                question_granularity=granularity,
                query_intent=query_intent,
            )
            finished = time.perf_counter()
            return AnswerResult(
                answer=generated.answer,
                hits=hits,
                mode=mode,
                top_k=int(top_k),
                retrieval_seconds=retrieval_seconds,
                generation_seconds=finished - retrieved_at,
                total_seconds=finished - started,
                used_llm=True,
                answer_mode="quick",
                model=selected_model,
                query_rewrite_seconds=0.0,
                subqueries=[],
                reasoning_content="",
                images=self.index.images_for_hits(hits),
                **context_fields,
            )

        # 深度推理模式：独立查询由 LLM 拆解子查询；该调用耗时单独计入 query_rewrite_seconds。
        subqueries = self._generate_subqueries(standalone_query, selected_model)
        rewrite_finished = time.perf_counter()
        query_rewrite_seconds = rewrite_finished - retrieval_started
        queries: list[str] = []
        seen_queries: set[str] = set()
        for candidate in [standalone_query, *subqueries]:
            key = candidate.casefold()
            if key not in seen_queries:
                seen_queries.add(key)
                queries.append(candidate)

        result_lists = [
            self.pipeline.search(query, mode=mode, top_k=top_k) for query in queries
        ]
        # 多查询 RRF 先在更大的候选集合上融合，再按来源配额重排；否则电子书
        # 可能因为多个子查询都命中而占满 Top-K，挤掉更重要的老师课件片段。
        merged_hits = merge_multi_query_hits(result_lists, top_k=max(int(top_k) * 3, int(top_k)))
        merged_hits = balance_source_hits(merged_hits, top_k=int(top_k))
        hits = (
            expand_neighbor_hits(
                merged_hits,
                self.index.chunks,
                neighbor_window=DEEP_NEIGHBOR_PAGE_WINDOW,
                max_base_hits=DEEP_NEIGHBOR_HIT_LIMIT,
                max_extra_chunks=DEEP_MAX_NEIGHBOR_CHUNKS,
            )
            if merged_hits
            else []
        )
        if generative:
            hits = self._augment_generative_hits(
                hits=hits,
                standalone_query=standalone_query,
                clean_question=clean_question,
                memory=memory,
                mode=mode,
                top_k=top_k,
                query_intent=query_intent,
            )
        local_retrieval_finished = time.perf_counter()
        retrieval_seconds = local_retrieval_finished - rewrite_finished

        web_enabled = bool(enable_web)
        web_used = False
        web_query = ""
        web_results: list[dict[str, Any]] = []
        web_search_seconds = 0.0
        web_provider = ""
        web_error = ""
        if web_enabled:
            # 使用改写后的独立查询清去意图词（配图不属于网页检索词），保留时效词。
            web_base = generative_topic(clean_question, memory) if generative else standalone_query
            web_query = build_web_query(web_base or standalone_query)
            web_started = time.perf_counter()
            outcome = self._search_web(web_query)
            web_search_seconds = time.perf_counter() - web_started
            web_provider = outcome.provider
            web_results = [
                item.to_dict()
                for item in outcome.results
                if hasattr(item, "to_dict")
            ]
            web_used = bool(web_results)
            web_error = "" if web_used else (outcome.error or "联网搜索未返回可用结果")

        if not hits and not web_results:
            if generative and memory:
                # 有最近对话知识点时，允许仅凭上下文摘要自主命题/举例，不因本次检索为空拒答。
                pass
            else:
                finished = time.perf_counter()
                return AnswerResult(
                    answer=GENERATIVE_CLARIFICATION if generative else MISSING_ANSWER,
                    hits=[],
                    mode=mode,
                    top_k=int(top_k),
                    retrieval_seconds=retrieval_seconds,
                    generation_seconds=0.0,
                    total_seconds=finished - started,
                    used_llm=True,
                    answer_mode="deep",
                    model=selected_model,
                    query_rewrite_seconds=query_rewrite_seconds,
                    subqueries=subqueries,
                    reasoning_content="",
                    images=[],
                    web_enabled=web_enabled,
                    web_used=False,
                    web_query=web_query,
                    web_results=[],
                    web_search_seconds=web_search_seconds,
                    web_provider=web_provider,
                    web_error=web_error,
                    **context_fields,
                )

        generation_started = time.perf_counter()
        generated = self._generate_answer(
            clean_question,
            hits,
            answer_mode="deep",
            model=selected_model,
            web_results=web_results or None,
            conversation_memory=memory or None,
            question_granularity=granularity,
            query_intent=query_intent,
        )
        finished = time.perf_counter()
        return AnswerResult(
            answer=generated.answer,
            hits=hits,
            mode=mode,
            top_k=int(top_k),
            retrieval_seconds=retrieval_seconds,
            generation_seconds=finished - generation_started,
            total_seconds=finished - started,
            used_llm=True,
            answer_mode="deep",
            model=generated.model or selected_model,
            query_rewrite_seconds=query_rewrite_seconds,
            subqueries=subqueries,
            reasoning_content=generated.reasoning_content,
            images=self.index.images_for_hits(hits),
            web_enabled=web_enabled,
            web_used=web_used,
            web_query=web_query,
            web_results=web_results,
            web_search_seconds=web_search_seconds,
            web_provider=web_provider,
            web_error=web_error,
            **context_fields,
        )
