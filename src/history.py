"""会话历史与侧栏“最近提问”的数据规整工具。

Streamlit 的 session_state 可能跨热重载保留旧结构，也可能只携带了部分字段。
渲染层不应直接信任这些字典；统一在这里补齐默认值、剔除坏数据，避免 KeyError/TypeError
让整个侧栏或聊天区崩溃。
"""

from __future__ import annotations

import math
import re
import hashlib
from collections.abc import Mapping, Sequence
from typing import Any

from .answer_format import sanitize_knowledge_answer, strip_source_traces
from .answer_style import GRANULARITIES
from .query_rewrite import QUERY_INTENTS
from .config import (
    ANSWER_MODES,
    DEFAULT_ANSWER_MODE,
    DEFAULT_MODE,
    DEFAULT_TOP_K,
    DEEPSEEK_MODEL,
    MAX_TOP_K,
    RETRIEVAL_MODES,
)


_MISSING_QUESTION = "（问题内容未记录）"


def _as_float(value: Any, default: float = 0.0) -> float:
    """把旧日志/旧会话中的数字或数字字符串转成有限浮点数。"""

    if isinstance(value, bool):
        return float(value)
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float(default)
    return number if math.isfinite(number) else float(default)


def _as_int(value: Any, default: int = 0) -> int:
    """尽量解析整数；缺失或非法值使用默认值。"""

    try:
        return int(float(value))
    except (TypeError, ValueError, OverflowError):
        return int(default)


def _optional_float(value: Any) -> float | None:
    """分项分数只保留可序列化、有限的数字。"""

    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _normalize_pages(raw: Mapping[str, Any]) -> tuple[int, list[int]]:
    """兼容 list / 逗号字符串 / 只有 page 的旧格式，返回 (page, pages)。"""

    page = max(0, _as_int(raw.get("page"), 0))
    raw_pages = raw.get("pages")
    pages: list[int] = []
    if isinstance(raw_pages, Mapping):
        raw_pages = list(raw_pages.values())
    if isinstance(raw_pages, (list, tuple, set)):
        for item in raw_pages:
            value = _as_int(item, 0)
            if value > 0:
                pages.append(value)
    elif isinstance(raw_pages, str):
        pages.extend(int(match) for match in re.findall(r"\d+", raw_pages) if int(match) > 0)
    elif raw_pages is not None:
        value = _as_int(raw_pages, 0)
        if value > 0:
            pages.append(value)

    pages = sorted(set(pages))
    if page <= 0 and pages:
        page = pages[0]
    if not pages and page > 0:
        pages = [page]
    return page, pages


def normalize_hit(raw: Any, *, fallback_rank: int = 1) -> dict[str, Any] | None:
    """把一条历史引用片段补齐为当前 UI 可以安全读取的字典。"""

    if not isinstance(raw, Mapping):
        return None

    page, pages = _normalize_pages(raw)
    source_file = str(
        raw.get("source_file") or raw.get("file") or raw.get("filename") or ""
    ).strip()
    text = raw.get("text")
    if text is None:
        text = raw.get("content") or raw.get("snippet") or ""
    score_details_raw = raw.get("score_details")
    score_details: dict[str, float] = {}
    if isinstance(score_details_raw, Mapping):
        for key, value in score_details_raw.items():
            number = _optional_float(value)
            if isinstance(key, str) and number is not None:
                score_details[key] = number

    rank = _as_int(raw.get("rank"), fallback_rank)
    if rank <= 0:
        rank = fallback_rank
    chunk_id = str(raw.get("chunk_id") or raw.get("id") or f"legacy-hit-{fallback_rank}")
    return {
        "chunk_id": chunk_id,
        "source_file": source_file,
        "page": page,
        "pages": pages,
        "title": str(raw.get("title") or "").strip(),
        "text": str(text or ""),
        "score": _as_float(raw.get("score"), 0.0),
        "rank": max(1, rank),
        "score_details": score_details,
    }


def normalize_image_record(raw: Any) -> dict[str, Any] | None:
    """规整历史消息里的配图记录，只保留 UI 展示需要的可序列化字段。"""

    if not isinstance(raw, Mapping):
        return None
    image_path = str(raw.get("image_path") or raw.get("path") or "").strip()
    if not image_path:
        return None
    return {
        "image_id": str(raw.get("image_id") or ""),
        "image_path": image_path,
        "source_file": str(raw.get("source_file") or "").strip(),
        "page": max(0, _as_int(raw.get("page"), 0)),
        "slide_title": str(raw.get("slide_title") or "").strip(),
        "width": max(0, _as_int(raw.get("width"), 0)),
        "height": max(0, _as_int(raw.get("height"), 0)),
        "size_bytes": max(0, _as_int(raw.get("size_bytes"), 0)),
        "sha256": str(raw.get("sha256") or ""),
        "ext": str(raw.get("ext") or ""),
        "sequence": max(0, _as_int(raw.get("sequence"), 0)),
    }


def normalize_web_result(raw: Any) -> dict[str, Any] | None:
    """规整历史消息中的联网结果；只接受 http/https 链接。"""

    if not isinstance(raw, Mapping):
        return None
    url = str(raw.get("url") or "").strip()
    if not url.lower().startswith(("http://", "https://")):
        return None
    return {
        "title": str(raw.get("title") or "").strip() or url,
        "url": url,
        "snippet": str(raw.get("snippet") or "").strip(),
        "provider": str(raw.get("provider") or "").strip(),
        "rank": max(0, _as_int(raw.get("rank"), 0)),
        "source": str(raw.get("source") or raw.get("siteName") or "").strip(),
    }


def normalize_chat_message(raw: Any) -> dict[str, Any] | None:
    """规整一条聊天消息；用户消息只保留 role/content，回答补齐渲染所需字段。"""

    if not isinstance(raw, Mapping):
        return None
    role = str(raw.get("role") or raw.get("type") or "").strip().lower()
    role_aliases = {
        "human": "user",
        "student": "user",
        "ai": "assistant",
        "bot": "assistant",
        "model": "assistant",
    }
    role = role_aliases.get(role, role)
    if role not in {"user", "assistant"}:
        return None

    content = raw.get("content")
    if content is None:
        content = raw.get("message") or raw.get("text") or ""
    if role == "user":
        return {"role": "user", "content": str(content)}

    mode_raw = str(raw.get("mode") or "").strip()
    mode = mode_raw if mode_raw in RETRIEVAL_MODES else (mode_raw or DEFAULT_MODE)
    top_k = _as_int(raw.get("top_k"), DEFAULT_TOP_K)
    top_k = min(max(1, top_k), MAX_TOP_K)

    timings_raw = raw.get("timings")
    if not isinstance(timings_raw, Mapping):
        timings_raw = raw
    timings = {
        "retrieval_seconds": max(0.0, _as_float(timings_raw.get("retrieval_seconds"), 0.0)),
        "generation_seconds": max(0.0, _as_float(timings_raw.get("generation_seconds"), 0.0)),
        "total_seconds": max(0.0, _as_float(timings_raw.get("total_seconds"), 0.0)),
    }

    hits_raw = raw.get("hits")
    if hits_raw is None:
        hits_raw = raw.get("references") or raw.get("sources") or []
    hits: list[dict[str, Any]] = []
    if isinstance(hits_raw, Sequence) and not isinstance(hits_raw, (str, bytes, bytearray)):
        for index, item in enumerate(hits_raw, start=1):
            hit = normalize_hit(item, fallback_rank=index)
            if hit is not None:
                hits.append(hit)

    error = bool(raw.get("error", False))
    used_llm = bool(raw.get("used_llm", bool(hits) and not error))
    answer_mode_raw = str(raw.get("answer_mode") or DEFAULT_ANSWER_MODE).strip().lower()
    answer_mode = answer_mode_raw if answer_mode_raw in ANSWER_MODES else DEFAULT_ANSWER_MODE
    granularity_raw = str(
        raw.get("question_granularity") or raw.get("answer_granularity") or "normal"
    ).strip().lower()
    question_granularity = granularity_raw if granularity_raw in GRANULARITIES else "normal"
    intent_raw = str(
        raw.get("query_intent") or raw.get("intent") or "factual"
    ).strip().lower()
    query_intent = intent_raw if intent_raw in QUERY_INTENTS else "factual"
    model = str(raw.get("model") or DEEPSEEK_MODEL).strip() or DEEPSEEK_MODEL
    query_rewrite_seconds = max(0.0, _as_float(raw.get("query_rewrite_seconds"), 0.0))

    subqueries: list[str] = []
    raw_subqueries = raw.get("subqueries")
    if isinstance(raw_subqueries, Sequence) and not isinstance(raw_subqueries, (str, bytes, bytearray)):
        for value in raw_subqueries:
            cleaned = str(value or "").strip()
            if cleaned and cleaned not in subqueries:
                subqueries.append(cleaned)
    reasoning_content = str(raw.get("reasoning_content") or "").strip()

    images: list[dict[str, Any]] = []
    raw_images = raw.get("images")
    if isinstance(raw_images, Sequence) and not isinstance(raw_images, (str, bytes, bytearray)):
        for item in raw_images:
            image = normalize_image_record(item)
            if image is not None:
                images.append(image)
    web_results: list[dict[str, Any]] = []
    raw_web_results = raw.get("web_results")
    if isinstance(raw_web_results, Sequence) and not isinstance(
        raw_web_results, (str, bytes, bytearray)
    ):
        for item in raw_web_results:
            web_result = normalize_web_result(item)
            if web_result is not None:
                web_results.append(web_result)
    if reasoning_content:
        reasoning_content = strip_source_traces(
            reasoning_content,
            hits=hits,
            web_results=web_results,
        )
    web_enabled = bool(raw.get("web_enabled", bool(web_results)))
    web_used = bool(raw.get("web_used", bool(web_results)))
    web_query = str(raw.get("web_query") or "").strip()
    web_search_seconds = max(0.0, _as_float(raw.get("web_search_seconds"), 0.0))
    web_provider = str(raw.get("web_provider") or "").strip()
    web_error = str(raw.get("web_error") or "").strip()
    context_rewritten = bool(raw.get("context_rewritten", False))
    standalone_query = str(raw.get("standalone_query") or "").strip()
    contextual_rewrite_seconds = max(0.0, _as_float(raw.get("contextual_rewrite_seconds"), 0.0))
    memory_rounds = max(0, _as_int(raw.get("memory_rounds"), 0))
    citations: list[str] = []
    raw_citations = raw.get("citations")
    if isinstance(raw_citations, Sequence) and not isinstance(raw_citations, (str, bytes, bytearray)):
        for value in raw_citations:
            cleaned = str(value or "").strip()
            if cleaned and cleaned not in citations:
                citations.append(cleaned)
    web_citations: list[str] = []
    raw_web_citations = raw.get("web_citations")
    if isinstance(raw_web_citations, Sequence) and not isinstance(
        raw_web_citations, (str, bytes, bytearray)
    ):
        for value in raw_web_citations:
            cleaned = str(value or "").strip()
            if cleaned and cleaned not in web_citations:
                web_citations.append(cleaned)
    raw_content = str(content)
    if not error:
        sanitized_content = sanitize_knowledge_answer(
            raw_content,
            hits=hits,
            web_results=web_results,
            answer_mode=answer_mode,
            question_granularity=question_granularity,
        )
        if sanitized_content:
            raw_content = sanitized_content
    return {
        "role": "assistant",
        "content": raw_content,
        "mode": mode,
        "top_k": top_k,
        "timings": timings,
        "hits": hits,
        "used_llm": used_llm,
        "error": error,
        "answer_mode": answer_mode,
        "model": model,
        "query_rewrite_seconds": query_rewrite_seconds,
        "subqueries": subqueries,
        "reasoning_content": reasoning_content,
        "images": images,
        "web_enabled": web_enabled,
        "web_used": web_used,
        "web_query": web_query,
        "web_results": web_results,
        "web_search_seconds": web_search_seconds,
        "web_provider": web_provider,
        "web_error": web_error,
        "context_rewritten": context_rewritten,
        "standalone_query": standalone_query,
        "contextual_rewrite_seconds": contextual_rewrite_seconds,
        "memory_rounds": memory_rounds,
        "question_granularity": question_granularity,
        "query_intent": query_intent,
        "citations": citations,
        "web_citations": web_citations,
    }


def normalize_chat_history(raw: Any) -> list[dict[str, Any]]:
    """接受消息列表或旧版包装字典，返回全新的、结构一致的聊天列表。"""

    if isinstance(raw, Mapping):
        for key in ("messages", "history", "chat_history"):
            if key in raw:
                raw = raw.get(key)
                break
        else:
            return []
    if raw is None or isinstance(raw, (str, bytes, bytearray)):
        return []
    try:
        entries = list(raw)
    except TypeError:
        return []
    messages: list[dict[str, Any]] = []
    for item in entries:
        message = normalize_chat_message(item)
        if message is not None:
            messages.append(message)
    return messages


def normalize_recent_record(raw: Any) -> dict[str, Any] | None:
    """规整侧栏“最近提问”的一行，保证问题、模式、耗时与状态字段一定存在。"""

    if not isinstance(raw, Mapping):
        return None
    question = str(raw.get("question") or raw.get("query") or "").strip() or _MISSING_QUESTION
    mode = str(raw.get("mode") or "").strip()
    mode_label = str(raw.get("mode_label") or "").strip()
    if not mode_label:
        mode_label = RETRIEVAL_MODES.get(mode, mode or "未知模式")
    answer_mode_raw = str(raw.get("answer_mode") or DEFAULT_ANSWER_MODE).strip().lower()
    answer_mode = answer_mode_raw if answer_mode_raw in ANSWER_MODES else DEFAULT_ANSWER_MODE
    answer_mode_label = str(raw.get("answer_mode_label") or "").strip() or ANSWER_MODES[answer_mode]
    model = str(raw.get("model") or DEEPSEEK_MODEL).strip() or DEEPSEEK_MODEL
    status_raw = str(raw.get("status") or "").strip().lower()
    if status_raw == "ok":
        status = "ok"
    elif status_raw in {"error", "failed", "fail"}:
        status = "error"
    else:
        status = "unknown"
    total_seconds = max(0.0, _as_float(raw.get("total_seconds", raw.get("elapsed")), 0.0))
    raw_web_results = raw.get("web_results")
    web_result_count = _as_int(raw.get("web_result_count"), 0)
    if web_result_count <= 0 and isinstance(raw_web_results, list):
        web_result_count = len(raw_web_results)
    web_used = bool(raw.get("web_used", web_result_count > 0))
    web_enabled = bool(raw.get("web_enabled", web_used))
    return {
        "timestamp": str(raw.get("timestamp") or ""),
        "question": question,
        "mode": mode,
        "mode_label": mode_label,
        "answer_mode": answer_mode,
        "answer_mode_label": answer_mode_label,
        "model": model,
        "web_enabled": web_enabled,
        "web_used": web_used,
        "web_result_count": web_result_count,
        "status": status,
        "total_seconds": total_seconds,
    }


def normalize_recent_history(raw: Any, *, limit: int = 5) -> list[dict[str, Any]]:
    """规整最近提问列表，仅保留最后的 limit 条合法记录，顺序为旧 → 新。"""

    if raw is None or isinstance(raw, (str, bytes, bytearray)):
        return []
    try:
        entries = list(raw)
    except TypeError:
        return []
    records: list[dict[str, Any]] = []
    for item in entries:
        record = normalize_recent_record(item)
        if record is not None:
            records.append(record)
    if limit > 0:
        records = records[-limit:]
    return records


def normalize_history_entry(
    raw: Any,
    *,
    entry_id: str | None = None,
) -> dict[str, Any] | None:
    """
    把日志行中的完整快照规整为可回放的条目。

    新格式：{question, snapshot: {question, assistant, timestamp}, timestamp}
    旧格式没有 snapshot/answer 时仍返回条目，但 is_complete=False，界面只提示无法回放，
    不重新检索、不调用 DeepSeek、也不抛 KeyError。
    """

    if not isinstance(raw, Mapping):
        return None
    timestamp = str(raw.get("timestamp") or "").strip()
    top_question = str(raw.get("question") or raw.get("query") or "").strip()
    question = top_question
    assistant_raw: Any = None
    snapshot_raw = raw.get("snapshot")
    if isinstance(snapshot_raw, Mapping):
        question = str(snapshot_raw.get("question") or top_question).strip()
        assistant_raw = snapshot_raw.get("assistant")
        snapshot_timestamp = str(snapshot_raw.get("timestamp") or "").strip()
        if snapshot_timestamp:
            timestamp = timestamp or snapshot_timestamp
        elif timestamp:
            # 顶层追加时间与快照时间一致；用于回放页显示“当时”的时间。
            snapshot_timestamp = timestamp
    elif isinstance(raw.get("assistant"), Mapping):
        assistant_raw = raw.get("assistant")
    elif raw.get("answer") is not None or raw.get("content") is not None:
        candidate = dict(raw)
        candidate["role"] = "assistant"
        if raw.get("content") is None:
            candidate["content"] = raw.get("answer")
        assistant_raw = candidate

    assistant: dict[str, Any] | None = None
    if isinstance(assistant_raw, Mapping):
        candidate_message = dict(assistant_raw)
        candidate_message["role"] = "assistant"
        assistant = normalize_chat_message(candidate_message)
        if assistant is not None and assistant.get("role") != "assistant":
            assistant = None
    is_complete = bool(
        assistant is not None and str(assistant.get("content") or "").strip()
    )
    question = question or _MISSING_QUESTION
    if not entry_id:
        fingerprint = hashlib.sha1(
            f"{timestamp}|{question}|{is_complete}".encode("utf-8")
        ).hexdigest()[:16]
        entry_id = f"snap-{fingerprint}"
    return {
        "entry_id": str(entry_id),
        "timestamp": timestamp,
        "question": question,
        "assistant": assistant,
        "is_complete": is_complete,
    }
