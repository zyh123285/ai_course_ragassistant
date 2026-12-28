"""深度推理模式的本地检索增强：子查询解析、Multi-Query 融合、上下文邻页扩展。"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any, Sequence

from .config import (
    DEEP_MAX_NEIGHBOR_CHUNKS,
    DEEP_NEIGHBOR_HIT_LIMIT,
    DEEP_NEIGHBOR_PAGE_WINDOW,
    RRF_K,
)
from .models import Chunk, RetrievalHit
from .text_utils import tokenize


_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_BULLET_PREFIX_RE = re.compile(r"^(?:[-*•·]|\d+[.、)]|[（(]\d+[)）])\s*")
_SUBQUERY_LABEL_RE = re.compile(r"^(?:子问题|子查询|检索词|查询|关键词)\s*\d*\s*[:：]\s*")
_JSON_KEYS = (
    "sub_queries",
    "subqueries",
    "queries",
    "keywords",
    "子问题",
    "子查询",
    "查询",
    "检索词",
)


def _clean_subquery(value: Any) -> str:
    text = re.sub(r"\s+", " ", str(value or "")).strip().strip("\"'“”‘’")
    text = _SUBQUERY_LABEL_RE.sub("", text).strip()
    text = _BULLET_PREFIX_RE.sub("", text).strip()
    return text[:180]


def fallback_subqueries(question: str) -> list[str]:
    """LLM 改写不可解析时的本地降级：用课程分词构造 2 个关键词检索串。"""

    clean_question = re.sub(r"\s+", " ", str(question or "")).strip()
    keywords: list[str] = []
    for token in tokenize(clean_question):
        if token not in keywords:
            keywords.append(token)
        if len(keywords) >= 7:
            break
    joined = " ".join(keywords)
    if joined and joined.lower() != clean_question.lower():
        return [f"{joined} 定义 原理", f"{joined} 步骤 对比 易错点"]
    return [
        f"{clean_question} 核心概念 定义",
        f"{clean_question} 关键步骤 易错点",
    ]


def _extract_subquery_values(payload: Any) -> list[Any]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in _JSON_KEYS:
            value = payload.get(key)
            if isinstance(value, list):
                return value
        if len(payload) == 1:
            only = next(iter(payload.values()))
            if isinstance(only, list):
                return only
    return []


def _parse_json_candidates(raw: str) -> list[Any]:
    """从纯 JSON、代码块或带解释文字的回复中提取 JSON 对象/数组。"""

    stripped = raw.strip()
    stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
    stripped = re.sub(r"\s*```$", "", stripped)
    candidates: list[str] = [stripped]
    for opening, closing in (("{", "}"), ("[", "]")):
        start = stripped.find(opening)
        end = stripped.rfind(closing)
        if start != -1 and end > start:
            candidates.append(stripped[start : end + 1])
    parsed: list[Any] = []
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
        parsed.append(value)
    return parsed


def parse_subquery_response(raw: str, original_question: str) -> list[str]:
    """
    将查询规划模型的输出解析为 2–3 个子查询。

    支持 JSON 对象/数组、代码块和逐行列表；无法解析或数量不足时用本地关键词降级补齐。
    """

    text = _THINK_BLOCK_RE.sub("", str(raw or "")).strip()
    values: list[Any] = []
    for payload in _parse_json_candidates(text):
        values = _extract_subquery_values(payload)
        if values:
            break
    if not values:
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith(("```", "{", "}", "[", "]")):
                continue
            cleaned = _clean_subquery(line)
            if cleaned:
                values.append(cleaned)

    original_key = _clean_subquery(original_question).casefold()
    result: list[str] = []
    seen: set[str] = {original_key}
    for value in values:
        cleaned = _clean_subquery(value)
        key = cleaned.casefold()
        if not cleaned or key in seen:
            continue
        result.append(cleaned)
        seen.add(key)
        if len(result) >= 3:
            break

    if len(result) < 2:
        for fallback in fallback_subqueries(original_question):
            key = fallback.casefold()
            if key not in seen:
                result.append(fallback)
                seen.add(key)
            if len(result) >= 2:
                break
    return result[:3]


def merge_multi_query_hits(
    result_lists: Sequence[Sequence[RetrievalHit]],
    top_k: int,
    *,
    rrf_k: int = RRF_K,
) -> list[RetrievalHit]:
    """把原问题与各子查询的召回列表按 RRF 合并去重，返回 Multi-Query 融合后的 Top-K。"""

    if top_k <= 0 or rrf_k <= 0:
        return []
    contributions: dict[str, float] = {}
    ranks_by_chunk: dict[str, dict[int, int]] = {}
    best_hit: dict[str, RetrievalHit] = {}
    best_rank: dict[str, int] = {}
    for query_index, ranked in enumerate(result_lists, start=1):
        seen_in_query: set[str] = set()
        for rank, hit in enumerate(ranked, start=1):
            chunk_id = hit.chunk_id
            if chunk_id in seen_in_query:
                continue
            seen_in_query.add(chunk_id)
            contributions[chunk_id] = contributions.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            ranks_by_chunk.setdefault(chunk_id, {})[query_index] = rank
            best_rank[chunk_id] = min(best_rank.get(chunk_id, rank), rank)
            best_hit.setdefault(chunk_id, hit)

    ordered_ids = sorted(
        best_hit,
        key=lambda chunk_id: (-contributions[chunk_id], best_rank[chunk_id], chunk_id),
    )[:top_k]
    merged: list[RetrievalHit] = []
    for final_rank, chunk_id in enumerate(ordered_ids, start=1):
        base = best_hit[chunk_id]
        ranks = ranks_by_chunk[chunk_id]
        details: dict[str, float] = {
            "multi_query_rrf": float(contributions[chunk_id]),
            "matched_queries": float(len(ranks)),
            "total_queries": float(len(result_lists)),
        }
        for query_index, rank in ranks.items():
            details[f"query_{query_index}_rank"] = float(rank)
        merged.append(
            RetrievalHit(
                chunk_id=base.chunk_id,
                source_file=base.source_file,
                page=base.page,
                pages=list(base.pages),
                title=base.title,
                text=base.text,
                score=float(contributions[chunk_id]),
                rank=final_rank,
                score_details=details,
                source_type=base.source_type,
            )
        )
    return merged


def expand_neighbor_hits(
    hits: Sequence[RetrievalHit],
    all_chunks: Sequence[Chunk],
    *,
    neighbor_window: int = DEEP_NEIGHBOR_PAGE_WINDOW,
    max_base_hits: int = DEEP_NEIGHBOR_HIT_LIMIT,
    max_extra_chunks: int = DEEP_MAX_NEIGHBOR_CHUNKS,
) -> list[RetrievalHit]:
    """
    为前 max_base_hits 条命中补充同文件 p-1 / p / p+1 页的相邻文本块。

    原有命中顺序与分数不变；新增块标记 context_expansion，排在原有结果之后，最多新增
    max_extra_chunks 个去重块。没有可补块时原样返回。
    """

    expanded = list(hits)
    if not expanded or neighbor_window < 0 or max_extra_chunks <= 0:
        return expanded

    chunks_by_page: dict[tuple[str, int], list[Chunk]] = defaultdict(list)
    for chunk in all_chunks:
        for page in chunk.pages:
            chunks_by_page[(chunk.source_file, int(page))].append(chunk)

    seen_ids = {hit.chunk_id for hit in expanded}
    extra_count = 0
    for base_position, base_hit in enumerate(expanded[:max_base_hits], start=1):
        # 电子书按标题/段落结构抽取，节号不是课件页码；邻页扩展只服务老师 PPT 的
        # 同文件 p±1 页上下文，避免额外电子书片段稀释课件命中。
        if getattr(base_hit, "source_type", "ppt") == "book":
            continue
        base_rank = base_hit.rank or base_position
        desired_pages = sorted(
            {
                page + offset
                for page in base_hit.pages
                for offset in range(-neighbor_window, neighbor_window + 1)
                if page + offset > 0
            }
        )
        for page in desired_pages:
            for chunk in chunks_by_page.get((base_hit.source_file, page), []):
                if extra_count >= max_extra_chunks:
                    return expanded
                if chunk.chunk_id in seen_ids:
                    continue
                expanded.append(
                    RetrievalHit(
                        chunk_id=chunk.chunk_id,
                        source_file=chunk.source_file,
                        page=chunk.page,
                        pages=list(chunk.pages),
                        title=chunk.title,
                        text=chunk.text,
                        score=0.0,
                        rank=len(expanded) + 1,
                        score_details={
                            "context_expansion": 1.0,
                            "expanded_from_rank": float(base_rank),
                        },
                        source_type=chunk.source_type,
                    )
                )
                seen_ids.add(chunk.chunk_id)
                extra_count += 1
    return expanded
