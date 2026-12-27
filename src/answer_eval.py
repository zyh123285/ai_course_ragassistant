"""快速模式 vs 深度推理模式的真实问答对比评估。

该模块只会在 evaluate.py 显式传入 --compare-answer-modes 时使用，会调用真实 DeepSeek API。
默认的检索评估不导入、不执行这里的网络问答逻辑。
"""

from __future__ import annotations

import re
from typing import Any, Sequence

import pandas as pd

from .config import (
    ANSWER_MODES,
    DEFAULT_MODE,
    DEFAULT_TOP_K,
    DEEPSEEK_ALLOWED_MODELS,
    DEEPSEEK_MODEL,
    MISSING_ANSWER,
)
from .answer_format import contains_source_trace
from .answer_style import GRANULARITY_LABELS, classify_question_granularity
from .generator import DeepSeekGenerator
from .index import KnowledgeIndex
from .models import RetrievalHit
from .rag import RAGService


def has_adaptive_structure(answer: str, question: str) -> bool:
    """按问题粒度检查回答组织是否合规（拒答句不检查结构）。"""

    text = (answer or "").strip()
    if not text or text == MISSING_ANSWER:
        return False
    granularity = classify_question_granularity(question)
    if granularity == "overview":
        # 总体/宏观问题必须用清晰小节系统组织，而不是一整段只讲一小点。
        headings = [
            line for line in text.splitlines()
            if re.match(r"^\s{0,3}#{1,6}\s+\S", line)
        ]
        return len(headings) >= 2
    # 局部/普通具体问题不强制固定模板；不歧义地认为非空、非拒答即合规，
    # 局部问题不得附带无关的总体/优缺点/延伸小节。
    if granularity == "local":
        unrelated = ("优势与不足", "总体概述", "延伸拓展", "相关知识引申", "主要变体", "典型应用")
        return not any(cue in text for cue in unrelated)
    return True


def evidence_hit(hits: Sequence[RetrievalHit], question: dict[str, Any]) -> bool:
    expected_source = str(question["source_file"])
    expected_pages = {int(page) for page in question["pages"]}
    return any(
        hit.source_file == expected_source and bool(set(hit.pages) & expected_pages)
        for hit in hits
    )


def evaluate_answer_modes(
    index: KnowledgeIndex,
    questions: Sequence[dict[str, Any]],
    *,
    limit: int = 5,
    retrieval_mode: str = DEFAULT_MODE,
    top_k: int = DEFAULT_TOP_K,
    deep_model: str = DEEPSEEK_MODEL,
    generator: Any | None = None,
    web_search_service: Any | None = None,
    enable_web: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    对前 limit 道题分别运行快速与深度模式，返回 (汇总表, 逐题明细表)。

    会消耗真实 DeepSeek Token；测试可注入 generator。效果代理指标包括：
    无来源痕迹率、检索证据命中率（仅后端 hits）、自适应结构合规率与拒答率。
    """

    if limit <= 0:
        raise ValueError("limit 必须为正整数")
    if deep_model not in DEEPSEEK_ALLOWED_MODELS:
        raise ValueError(f"不支持的深度模型：{deep_model}")
    selected_questions = list(questions)[:limit]
    if not selected_questions:
        raise ValueError("没有可用于问答对比的题目")

    service = RAGService(
        index,
        generator=generator or DeepSeekGenerator(),
        web_search_service=web_search_service,
    )
    detail_rows: list[dict[str, Any]] = []
    for question in selected_questions:
        for answer_mode in ("quick", "deep"):
            selected_model = DEEPSEEK_MODEL if answer_mode == "quick" else deep_model
            result = service.answer(
                str(question["question"]),
                mode=retrieval_mode,
                top_k=top_k,
                answer_mode=answer_mode,
                model=selected_model,
                enable_web=enable_web,
            )
            answer = result.answer
            refusal = answer.strip() == MISSING_ANSWER
            result_granularity = str(
                getattr(result, "question_granularity", "") or ""
            ).strip().lower()
            if result_granularity not in GRANULARITY_LABELS:
                result_granularity = classify_question_granularity(str(question["question"]))
            detail_rows.append(
                {
                    "answer_mode": answer_mode,
                    "answer_mode_label": ANSWER_MODES[answer_mode],
                    "question_granularity": result_granularity,
                    "question_granularity_label": GRANULARITY_LABELS.get(
                        result_granularity, GRANULARITY_LABELS["normal"]
                    ),
                    "model": result.model,
                    "question_id": question["id"],
                    "expected_source_file": question["source_file"],
                    "expected_pages": ",".join(str(page) for page in question["pages"]),
                    "total_seconds": round(result.total_seconds, 4),
                    "query_rewrite_seconds": round(result.query_rewrite_seconds, 4),
                    "retrieval_seconds": round(result.retrieval_seconds, 4),
                    "generation_seconds": round(result.generation_seconds, 4),
                    "hit_count": len(result.hits),
                    "extra_context_hit_count": sum(
                        1 for hit in result.hits if "context_expansion" in hit.score_details
                    ),
                    "subquery_count": len(result.subqueries),
                    "image_count": len(result.images),
                    "used_llm": bool(result.used_llm),
                    "refusal": int(refusal),
                    "source_free": int(not contains_source_trace(answer)),
                    "structured_sections": int(
                        has_adaptive_structure(answer, str(question["question"]))
                    ),
                    "evidence_hit": int(evidence_hit(result.hits, question)),
                    "answer_chars": len(answer),
                    "has_reasoning": int(bool(result.reasoning_content)),
                    "web_enabled": int(result.web_enabled),
                    "web_used": int(result.web_used),
                    "web_result_count": len(result.web_results),
                    "web_search_seconds": round(result.web_search_seconds, 4),
                    "web_provider": result.web_provider,
                    "web_error": result.web_error,
                    "answer_preview": re.sub(r"\s+", " ", answer).strip()[:180],
                }
            )

    details = pd.DataFrame(detail_rows)
    summary_rows: list[dict[str, Any]] = []
    for answer_mode in ("quick", "deep"):
        group = details[details["answer_mode"] == answer_mode]
        answered = group[group["refusal"] == 0]
        summary_rows.append(
            {
                "answer_mode": answer_mode,
                "answer_mode_label": ANSWER_MODES[answer_mode],
                "model": "; ".join(sorted(set(group["model"].astype(str)))),
                "question_count": int(len(group)),
                "avg_total_seconds": round(float(group["total_seconds"].mean()), 6),
                "avg_query_rewrite_seconds": round(float(group["query_rewrite_seconds"].mean()), 6),
                "avg_retrieval_seconds": round(float(group["retrieval_seconds"].mean()), 6),
                "avg_generation_seconds": round(float(group["generation_seconds"].mean()), 6),
                "avg_web_search_seconds": round(float(group["web_search_seconds"].mean()), 6),
                "web_used_rate": round(float(group["web_used"].mean()), 6),
                "avg_web_results": round(float(group["web_result_count"].mean()), 2),
                "evidence_hit_rate": round(float(group["evidence_hit"].mean()), 6),
                "source_free_rate": round(float(group["source_free"].mean()), 6),
                "structured_answer_rate": round(float(answered["structured_sections"].mean()), 6)
                if len(answered)
                else 0.0,
                "refusal_rate": round(float(group["refusal"].mean()), 6),
                "avg_answer_chars": round(float(group["answer_chars"].mean()), 2),
                "avg_hits": round(float(group["hit_count"].mean()), 2),
                "avg_images": round(float(group["image_count"].mean()), 2),
                "reasoning_answer_count": int(group["has_reasoning"].sum()),
            }
        )
    return pd.DataFrame(summary_rows), details
