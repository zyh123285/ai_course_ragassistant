"""Streamlit 中文界面：课程 PPT 知识库管理、四种检索模式切换与 DeepSeek 问答。"""

from __future__ import annotations

import html
import time
from datetime import datetime
from typing import Any

import streamlit as st

from src.config import (
    ANSWER_MODES,
    ANSWER_MODE_HINTS,
    DEFAULT_ANSWER_MODE,
    DEFAULT_MODE,
    DEFAULT_TOP_K,
    DEEPSEEK_ALLOWED_MODELS,
    DEEPSEEK_MODEL,
    DEEPSEEK_REASONER_MODEL,
    HYBRID_BM25_WEIGHT,
    IMAGE_DIR,
    IMAGE_MAP_PATH,
    INDEX_DIR,
    MAX_TOP_K,
    MISSING_ANSWER,
    MODE_SHORT_LABELS,
    RETRIEVAL_MODES,
    RRF_K,
    RECENT_HISTORY_LIMIT,
    WEB_FALLBACK_NOTICE,
    deepseek_default_model,
    desired_embedding_backend,
    load_environment,
    web_search_default_enabled,
)
from src.conversation import (
    append_conversation_round,
    memory_from_messages,
    normalize_conversation_memory,
)
from src.answer_format import sanitize_knowledge_answer, split_latex_segments, strip_source_traces
from src.answer_style import (
    GRANULARITIES,
    GRANULARITY_LABELS,
    classify_question_granularity,
    wants_only_formula_or_no_extension,
)
from src.generator import GenerationError, MissingAPIKeyError
from src.history import normalize_chat_history
from src.images import resolve_image_path
from src.index import IndexBuildError, KnowledgeIndex, build_and_save_index
from src.query_rewrite import (
    INTENT_LABELS,
    QUERY_INTENTS,
    detect_query_intent,
)
from src.query_log import append_query_record, load_recent_history_entries
from src.rag import RAGService
from src.text_utils import truncate_text


load_environment()

st.set_page_config(
    page_title="AI 课程 PPT 智能问答助手",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

SAMPLE_QUESTIONS = [
    "课程 PPT 中介绍了哪三种 RAG 研究范式？",
    "卷积神经网络的三个重要思想是什么？",
    "BERT 的两个预训练任务分别是什么？",
    "LSTM 引入了哪三个门？",
]

MODE_HINTS = {
    "bm25": "按关键词匹配排序，术语精确命中时更直接。",
    "tfidf": "字符 2–5-gram 与词 1–2-gram 的 TF-IDF 余弦相似度。",
    "hybrid": f"BM25 归一化分数 × {HYBRID_BM25_WEIGHT:.0%} + TF-IDF 余弦 × {1 - HYBRID_BM25_WEIGHT:.0%}。",
    "hybrid_rrf": f"两路各召回候选，再按 RRF（k={RRF_K}）融合排名。",
}


@st.cache_resource(show_spinner=False)
def _load_service(index_signature: str) -> RAGService:
    """按索引文件签名缓存服务；文件更新后签名变化会自动重新加载。"""

    del index_signature  # 仅用于让 Streamlit 缓存键随索引更新而变化
    return RAGService(KnowledgeIndex.load(INDEX_DIR))


def _index_signature() -> str:
    required = [
        INDEX_DIR / "metadata.json",
        INDEX_DIR / "chunks.json",
        INDEX_DIR / "embeddings.joblib",
    ]
    if any(not path.exists() for path in required):
        return ""
    backend_config = INDEX_DIR / "tfidf.joblib"
    if not backend_config.exists():
        backend_config = INDEX_DIR / "bge_config.json"
    if not backend_config.exists():
        return ""
    parts: list[str] = []
    for path in [*required, backend_config, IMAGE_MAP_PATH]:
        try:
            stat = path.stat()
        except OSError:
            return ""
        parts.append(f"{stat.st_mtime_ns}:{stat.st_size}")
    return "|".join(parts)


def _runtime_assets_missing() -> bool:
    """首次云端启动或 storage/index、storage/images、image_map.json 缺失时需要构建。"""

    if not _index_signature():
        return True
    return not IMAGE_DIR.exists()


def _refresh_recent_history(limit: int = 10) -> None:
    """从日志读取最近的可回放快照，始终以安全的新列表写回 session_state。"""

    try:
        entries = load_recent_history_entries(limit=limit)
    except Exception:
        entries = []
    st.session_state["recent_history"] = [
        entry
        for entry in entries
        if isinstance(entry, dict) and str(entry.get("entry_id") or "")
    ]


def _initialize_history_state() -> list[dict[str, Any]]:
    """
    在渲染侧栏/主聊天区之前初始化会话历史与最近提问。

    - 优先读取现行 `messages`；兼容旧的 `chat_history` / `history` 键；
    - 旧消息可能缺少 hits、timings、page 等字段，一律经 normalize 后再交给渲染层；
    - 最近提问默认只保留在默认折叠的入口中；若 session_state 尚无摘要则读日志补齐。
    - 活跃多轮记忆与回放状态独立：回放不读写 conversation_memory / messages。
    """

    raw_messages: Any = st.session_state.get("messages")
    if raw_messages is None:
        for legacy_key in ("chat_history", "history"):
            legacy = st.session_state.get(legacy_key)
            if legacy is not None:
                raw_messages = legacy
                break
    messages = normalize_chat_history(raw_messages)
    st.session_state["messages"] = messages
    if "conversation_memory" not in st.session_state:
        st.session_state["conversation_memory"] = memory_from_messages(messages)
    else:
        st.session_state["conversation_memory"] = normalize_conversation_memory(
            st.session_state.get("conversation_memory")
        )
    if not isinstance(st.session_state.get("recent_history"), list):
        _refresh_recent_history(limit=RECENT_HISTORY_LIMIT)
    else:
        st.session_state["recent_history"] = [
            entry
            for entry in st.session_state.get("recent_history", [])
            if isinstance(entry, dict) and str(entry.get("entry_id") or "")
        ]
    st.session_state.setdefault("replay_active", False)
    st.session_state.setdefault("replay_entry_id", None)
    return messages


def _rebuild_index_files() -> tuple[bool, str]:
    """执行真实重建并保存；成功返回统计摘要，失败返回可展示的错误。"""

    try:
        index, report = build_and_save_index()
    except IndexBuildError as exc:
        return False, str(exc)
    except Exception as exc:
        return False, f"重建索引失败（{type(exc).__name__}）：{exc}"
    stats = index.stats
    warning_note = f"，另有 {len(report.warnings)} 条提示请查看侧栏" if report.warnings else ""
    message = (
        f"索引重建完成：{stats.get('file_count', 0)} 个文件、"
        f"{stats.get('page_count', 0)} 页、{stats.get('chunk_count', 0)} 个切块、"
        f"{stats.get('image_count', 0)} 张配图（覆盖 {stats.get('image_page_count', 0)} 页）{warning_note}。"
    )
    return True, message


def _format_duration_label(message: dict[str, Any]) -> str:
    timings = message.get("timings")
    if not isinstance(timings, dict):
        timings = {}
    mode_label = RETRIEVAL_MODES.get(str(message.get("mode", "")), str(message.get("mode", "")))
    answer_mode = str(message.get("answer_mode") or "quick")
    answer_mode_label = ANSWER_MODES.get(answer_mode, answer_mode)
    model = str(message.get("model") or DEEPSEEK_MODEL)
    granularity = str(message.get("question_granularity") or "normal").strip().lower()
    if granularity not in GRANULARITIES:
        granularity = "normal"
    intent_kind = str(message.get("query_intent") or "factual").strip().lower()
    if intent_kind not in QUERY_INTENTS:
        intent_kind = "factual"
    rewrite_ms = float(message.get("query_rewrite_seconds", 0.0)) * 1000.0
    retr_ms = float(timings.get("retrieval_seconds", 0.0)) * 1000.0
    gen_ms = float(timings.get("generation_seconds", 0.0)) * 1000.0
    total_s = float(timings.get("total_seconds", 0.0))
    suffix = "" if message.get("used_llm") else " · 未调用大模型"
    parts = [
        f"回答模式：{answer_mode_label}",
        f"检索模式：{mode_label}",
        f"模型：{model}",
        f"Top-{message.get('top_k', DEFAULT_TOP_K)}",
        f"回答粒度：{GRANULARITY_LABELS.get(granularity, GRANULARITY_LABELS['normal'])}",
    ]
    if intent_kind != "factual":
        parts.append(f"任务意图：{INTENT_LABELS.get(intent_kind, intent_kind)}")
    context_ms = float(message.get("contextual_rewrite_seconds", 0.0)) * 1000.0
    if message.get("context_rewritten") or context_ms > 0:
        parts.append(f"上下文改写 {context_ms:.1f} ms")
    if answer_mode == "deep":
        parts.append(f"查询改写 {rewrite_ms:.1f} ms")
    web_enabled = bool(message.get("web_enabled"))
    web_used = bool(message.get("web_used"))
    web_ms = float(message.get("web_search_seconds", 0.0)) * 1000.0
    if web_enabled:
        if web_used:
            provider = str(message.get("web_provider") or "web")
            parts.append(f"联网增强：{provider} · 联网耗时 {web_ms:.1f} ms")
        else:
            parts.append("联网未使用（已回退本地课件）")
    else:
        parts.append("联网未启用")
    parts.extend(
        [
            f"检索 {retr_ms:.1f} ms",
            f"生成 {gen_ms:.1f} ms",
            f"总耗时 {total_s:.2f} s{suffix}",
        ]
    )
    return " · ".join(parts)


def _render_reasoning(message: dict[str, Any]) -> None:
    """将 deepseek-reasoner 返回的 reasoning_content 放入独立折叠区，不混入正文。"""

    reasoning = str(message.get("reasoning_content") or "").strip()
    if not reasoning:
        return
    with st.expander("🧠 推理过程", expanded=False):
        st.caption("以下为所选推理模型返回的 reasoning_content，仅用于检查思路，不作为课程依据。")
        _render_markdown_with_math(reasoning)


def _render_subqueries(message: dict[str, Any]) -> None:
    """折叠展示深度模式的查询拆解结果，便于检查多查询检索的召回依据。"""

    raw_subqueries = message.get("subqueries")
    subqueries = [
        str(value).strip()
        for value in (raw_subqueries if isinstance(raw_subqueries, list) else [])
        if str(value).strip()
    ]
    if not subqueries:
        return
    with st.expander(f"🔎 深度模式子查询（{len(subqueries)} 个）", expanded=False):
        st.caption("由 LLM 拆解或关键词降级得到；原问题与这些子查询分别检索后再融合去重。")
        for index_in_list, subquery in enumerate(subqueries, start=1):
            st.markdown(f"{index_in_list}. {subquery}")


def _related_images_for_message(
    message: dict[str, Any],
    service: RAGService,
) -> list[dict[str, Any]]:
    """优先使用回答时已关联的配图；旧消息没有 images 字段时按 hits 现查映射表。"""

    raw_images = message.get("images")
    if isinstance(raw_images, list):
        cached = [dict(image) for image in raw_images if isinstance(image, dict) and image.get("image_path")]
        if cached:
            return cached
    raw_hits = message.get("hits")
    if isinstance(raw_hits, list):
        try:
            return service.index.images_for_hits(raw_hits)
        except Exception:
            return []
    return []


def _render_related_images(message: dict[str, Any], service: RAGService) -> None:
    """用原生 expander + st.image 展示相关课件配图；没有图片或文件缺失时安静跳过。"""

    if str(message.get("content", "")).strip() == MISSING_ANSWER:
        return
    displayable: list[tuple[dict[str, Any], Any]] = []
    for image in _related_images_for_message(message, service):
        raw_path = str(image.get("image_path") or "").strip()
        if not raw_path:
            continue
        try:
            path = resolve_image_path(raw_path)
        except (OSError, ValueError):
            continue
        if path.is_file():
            displayable.append((image, path))
    if not displayable:
        return
    with st.expander(f"📷 相关课件图示（{len(displayable)} 张）", expanded=False):
        st.caption("展示与本次回答相关的课程配图；同一页最多 2 张，最多 6 张。")
        for image_index, (_image, path) in enumerate(displayable, start=1):
            st.image(
                str(path),
                caption=f"相关课件配图 {image_index}",
                use_container_width=True,
            )


def _render_web_fallback(message: dict[str, Any]) -> None:
    """联网开启但搜索失败/无结果时给出固定降级提示，不影响本地课件回答。"""

    if not message.get("web_enabled") or message.get("web_used"):
        return
    st.warning(WEB_FALLBACK_NOTICE)
    detail = str(message.get("web_error") or "").strip()
    if detail:
        st.caption(f"联网检索详情：{detail}")


def _render_context_rewrite(message: dict[str, Any]) -> None:
    """展示多轮上下文改写结果（原生展开区，默认折叠）。"""

    if not message.get("context_rewritten"):
        return
    with st.expander("🧭 多轮上下文改写", expanded=False):
        st.caption("本轮问题含指代或省略；以下为用于本地检索的独立查询，回答仍必须依据本次检索到的内容。")
        st.markdown(f"**独立检索查询：** {str(message.get('standalone_query') or '')}")
        memory_rounds = int(message.get("memory_rounds") or 0)
        if memory_rounds > 0:
            st.caption(f"参考了最近 {memory_rounds} 轮活跃对话记忆（仅用于理解指代，不作为事实依据）。")


def _render_markdown_with_math(text: str) -> None:
    """
    安全渲染混合 Markdown + LaTeX：
    - 普通段落交给 st.markdown（其 KaTeX 支持行内 $...$）；
    - 块级 $$...$$ 交给 st.latex，避免被二次转义或当普通文本显示；
    - 单个公式渲染失败时降级显示原始 LaTeX 文本，不抛异常到界面。
    """

    for kind, content in split_latex_segments(text):
        if not content.strip():
            continue
        if kind == "latex":
            try:
                st.latex(content)
            except Exception:
                st.caption("公式渲染失败，以下为原始 LaTeX 文本：")
                st.code(f"$${content}$$", language="latex")
        else:
            try:
                st.markdown(content)
            except Exception:
                st.text(content)


def _render_assistant_message(message: dict[str, Any], service: RAGService) -> None:
    """当前对话与历史快照共用原生渲染：纯知识回答、耗时、配图、推理等。"""

    if message.get("error"):
        st.error(str(message.get("content", "请求失败")))
        st.caption(f"耗时 {float(message.get('timings', {}).get('total_seconds', 0.0)):.2f} s")
        return
    _render_markdown_with_math(str(message.get("content", "")))
    st.caption(f"⏱️ {_format_duration_label(message)}")
    _render_context_rewrite(message)
    _render_web_fallback(message)
    _render_subqueries(message)
    _render_reasoning(message)
    _render_related_images(message, service)


def _format_snapshot_timestamp(timestamp: Any) -> str:
    raw = str(timestamp or "").strip()
    if not raw:
        return "时间未知"
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if parsed.tzinfo is not None:
            parsed = parsed.astimezone()
        return parsed.strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, TypeError, OSError):
        return raw


def _get_replay_entry() -> dict[str, Any] | None:
    """读取 session_state 的回放状态；失效 id 自动清除，不触碰活跃消息/记忆。"""

    if not bool(st.session_state.get("replay_active")):
        return None
    entry_id = str(st.session_state.get("replay_entry_id") or "")
    entries = st.session_state.get("recent_history")
    if not isinstance(entries, list):
        entries = []
    for entry in entries:
        if isinstance(entry, dict) and str(entry.get("entry_id") or "") == entry_id:
            return entry
    # 会话态可能早于日志刷新：最多再读一次磁盘，仍找不到就安全退出回放。
    _refresh_recent_history(limit=RECENT_HISTORY_LIMIT)
    for entry in st.session_state.get("recent_history", []):
        if isinstance(entry, dict) and str(entry.get("entry_id") or "") == entry_id:
            return entry
    st.session_state["replay_active"] = False
    st.session_state["replay_entry_id"] = None
    return None


def _render_replay_entry(entry: dict[str, Any], service: RAGService) -> None:
    """回放已持久化快照：只渲染，不调用检索器、DeepSeek 或追问服务。"""

    timestamp = _format_snapshot_timestamp(entry.get("timestamp"))
    st.caption(
        f"历史快照时间：{timestamp} · 仅展示当时保存的问题、回答、配图、模式/耗时；"
        "不重新检索、不调用 DeepSeek、不修改当前活跃对话记忆。"
    )
    question = str(entry.get("question") or "（问题内容未记录）")
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(question)
    assistant = entry.get("assistant")
    if not entry.get("is_complete") or not isinstance(assistant, dict):
        with st.chat_message("assistant", avatar="🤖"):
            st.info("这条历史记录生成于旧版本，只保存了问题摘要，未保存完整回答快照，无法回放回答内容。")
        return
    with st.chat_message("assistant", avatar="🤖"):
        _render_assistant_message(assistant, service)


def _messages_to_markdown(messages: list[dict[str, Any]]) -> str:
    """把本次活跃对话导出为 Markdown，包含纯知识回答、模式、耗时与配图。"""

    lines = ["# AI 课程 PPT 智能问答 · 对话记录", ""]
    for message in messages:
        if message.get("role") == "user":
            lines.extend([f"## 学生提问", "", str(message.get("content", "")), ""])
            continue
        lines.extend(["## 助手回答", "", str(message.get("content", "")), ""])
        if message.get("error"):
            continue
        lines.extend([f"> {_format_duration_label(message)}", ""])
        if message.get("context_rewritten"):
            lines.extend(
                [
                    "### 🧭 多轮上下文改写",
                    f"- 独立检索查询：{str(message.get('standalone_query') or '')}",
                    "",
                ]
            )
        subqueries = message.get("subqueries")
        if isinstance(subqueries, list) and subqueries:
            lines.append("### 深度模式子查询")
            lines.extend(f"- {subquery}" for subquery in subqueries)
            lines.append("")
        reasoning = str(message.get("reasoning_content") or "").strip()
        if reasoning:
            lines.extend(["### 🧠 推理过程", "", reasoning, ""])
        raw_images = message.get("images")
        images = [image for image in raw_images if isinstance(image, dict)] if isinstance(raw_images, list) else []
        if images:
            lines.append("### 📷 相关课件图示")
            for image_index in range(len(images)):
                lines.append(f"- 配图 {image_index + 1}")
            lines.append("")
        if message.get("web_enabled") and not message.get("web_used"):
            lines.extend([f"> {WEB_FALLBACK_NOTICE}", ""])
    return "\n".join(lines).strip() + "\n"


def _append_log_safely(record: dict[str, Any]) -> None:
    """日志写失败不影响正常问答；写成功后立即刷新侧栏使用的会话历史。"""

    try:
        append_query_record(record)
        _refresh_recent_history(limit=10)
    except Exception:
        pass


def _resolve_result_granularity(result: Any, question: str) -> str:
    """兼容旧版 AnswerResult / 旧缓存对象：缺少属性时按当前问题重新判断。"""

    fallback = classify_question_granularity(question)
    raw = getattr(result, "question_granularity", "")
    value = str(raw or "").strip().lower()
    return value if value in GRANULARITIES else fallback


def _resolve_result_intent(result: Any, question: str) -> str:
    """兼容旧版 AnswerResult：缺少 query_intent 时按当前问题重新识别。"""

    fallback = detect_query_intent(question).kind
    raw = str(getattr(result, "query_intent", "") or "").strip().lower()
    return raw if raw in QUERY_INTENTS else fallback


def _handle_prompt(
    prompt: str,
    service: RAGService,
    mode: str,
    top_k: int,
    answer_mode: str = DEFAULT_ANSWER_MODE,
    model: str | None = None,
    enable_web: bool = False,
) -> None:
    """追加用户消息、调用问答服务并记录回答模式/耗时/思考过程，随后 rerun 渲染历史。"""

    messages: list[dict[str, Any]] = st.session_state.messages
    clean_prompt = prompt.strip()
    question_granularity = classify_question_granularity(clean_prompt)
    question_intent = detect_query_intent(clean_prompt).kind
    prior_memory = normalize_conversation_memory(st.session_state.get("conversation_memory", []))
    selected_model = DEEPSEEK_MODEL if answer_mode == "quick" else (model or deepseek_default_model())
    effective_web = bool(enable_web and answer_mode == "deep")
    messages.append({"role": "user", "content": clean_prompt})
    started = time.perf_counter()
    try:
        if answer_mode == "deep" and effective_web:
            spinner_text = "正在检索本地课件与联网资料，并请 DeepSeek 深度思考…"
        elif answer_mode == "deep":
            spinner_text = "正在拆解子问题、扩展邻页上下文并请 DeepSeek 深度思考…"
        else:
            spinner_text = "正在检索课程 PPT 并请 DeepSeek 生成回答…"
        with st.spinner(spinner_text):
            result = service.answer(
                clean_prompt,
                mode=mode,
                top_k=top_k,
                answer_mode=answer_mode,
                model=selected_model,
                enable_web=effective_web,
                conversation_memory=prior_memory or None,
            )
        result_granularity = _resolve_result_granularity(result, clean_prompt)
        result_intent = _resolve_result_intent(result, clean_prompt)
        clean_answer = sanitize_knowledge_answer(
            result.answer,
            hits=result.hits,
            web_results=result.web_results,
            answer_mode=result.answer_mode,
            question_granularity=result_granularity,
            omit_extension=wants_only_formula_or_no_extension(clean_prompt),
        ) or MISSING_ANSWER
        snapshot_images = [
            {"image_path": str(image.get("image_path") or "").strip()}
            for image in result.images
            if isinstance(image, dict) and str(image.get("image_path") or "").strip()
        ]
        assistant_message: dict[str, Any] = {
            "role": "assistant",
            "content": clean_answer,
            "mode": result.mode,
            "top_k": result.top_k,
            "timings": {
                "retrieval_seconds": result.retrieval_seconds,
                "generation_seconds": result.generation_seconds,
                "total_seconds": result.total_seconds,
            },
            "used_llm": result.used_llm,
            "error": False,
            "answer_mode": result.answer_mode,
            "model": result.model,
            "query_rewrite_seconds": result.query_rewrite_seconds,
            "subqueries": list(result.subqueries),
            "reasoning_content": strip_source_traces(result.reasoning_content),
            "images": snapshot_images,
            "web_enabled": result.web_enabled,
            "web_used": result.web_used,
            "web_search_seconds": result.web_search_seconds,
            "web_provider": result.web_provider,
            "web_error": result.web_error,
            "context_rewritten": result.context_rewritten,
            "standalone_query": result.standalone_query,
            "contextual_rewrite_seconds": result.contextual_rewrite_seconds,
            "memory_rounds": result.memory_rounds,
            "question_granularity": result_granularity,
            "query_intent": result_intent,
        }
        messages.append(assistant_message)
        st.session_state["conversation_memory"] = append_conversation_round(
            prior_memory,
            clean_prompt,
            clean_answer,
        )
        _append_log_safely(
            {
                "question": clean_prompt,
                "answer": clean_answer,
                "mode": mode,
                "mode_label": RETRIEVAL_MODES.get(mode, mode),
                "top_k": top_k,
                "answer_mode": result.answer_mode,
                "answer_mode_label": ANSWER_MODES.get(result.answer_mode, result.answer_mode),
                "model": result.model,
                "retrieval_seconds": result.retrieval_seconds,
                "generation_seconds": result.generation_seconds,
                "query_rewrite_seconds": result.query_rewrite_seconds,
                "contextual_rewrite_seconds": result.contextual_rewrite_seconds,
                "context_rewritten": result.context_rewritten,
                "standalone_query": result.standalone_query,
                "memory_rounds": result.memory_rounds,
                "question_granularity": result_granularity,
                "query_intent": result_intent,
                "total_seconds": result.total_seconds,
                "hit_count": len(result.hits),
                "subquery_count": len(result.subqueries),
                "image_count": len(result.images),
                "has_reasoning": bool(strip_source_traces(result.reasoning_content)),
                "web_enabled": result.web_enabled,
                "web_used": result.web_used,
                "web_provider": result.web_provider,
                "web_result_count": len(result.web_results),
                "web_search_seconds": result.web_search_seconds,
                "used_llm": result.used_llm,
                "status": "ok",
                "missing_answer": clean_answer == MISSING_ANSWER,
                "snapshot": {"question": clean_prompt, "assistant": assistant_message},
            }
        )
    except (MissingAPIKeyError, GenerationError, ValueError) as exc:
        elapsed = time.perf_counter() - started
        error_text = str(exc)
        messages.append(
            {
                "role": "assistant",
                "content": error_text,
                "mode": mode,
                "top_k": top_k,
                "timings": {"retrieval_seconds": 0.0, "generation_seconds": 0.0, "total_seconds": elapsed},
                "used_llm": False,
                "error": True,
                "answer_mode": answer_mode,
                "model": selected_model,
                "query_rewrite_seconds": 0.0,
                "subqueries": [],
                "reasoning_content": "",
                "images": [],
                "web_enabled": effective_web,
                "web_used": False,
                "web_search_seconds": 0.0,
                "web_provider": "",
                "web_error": "",
                "context_rewritten": False,
                "standalone_query": "",
                "contextual_rewrite_seconds": 0.0,
                "memory_rounds": len(prior_memory),
                "question_granularity": question_granularity,
                "query_intent": question_intent,
            }
        )
        _append_log_safely(
            {
                "question": clean_prompt,
                "mode": mode,
                "top_k": top_k,
                "answer_mode": answer_mode,
                "answer_mode_label": ANSWER_MODES.get(answer_mode, answer_mode),
                "model": selected_model,
                "web_enabled": effective_web,
                "web_used": False,
                "total_seconds": elapsed,
                "question_granularity": question_granularity,
                "query_intent": question_intent,
                "status": "error",
                "error_type": type(exc).__name__,
                "error": error_text[:300],
                "snapshot": {"question": clean_prompt, "assistant": messages[-1]},
            }
        )
    except Exception as exc:  # 防御性兜底：界面展示错误，不让整个 Streamlit 会话崩溃
        elapsed = time.perf_counter() - started
        error_text = f"处理问题时发生错误（{type(exc).__name__}）：{exc}"
        messages.append(
            {
                "role": "assistant",
                "content": error_text,
                "mode": mode,
                "top_k": top_k,
                "timings": {"retrieval_seconds": 0.0, "generation_seconds": 0.0, "total_seconds": elapsed},
                "used_llm": False,
                "error": True,
                "answer_mode": answer_mode,
                "model": selected_model,
                "query_rewrite_seconds": 0.0,
                "subqueries": [],
                "reasoning_content": "",
                "images": [],
                "web_enabled": effective_web,
                "web_used": False,
                "web_search_seconds": 0.0,
                "web_provider": "",
                "web_error": "",
                "context_rewritten": False,
                "standalone_query": "",
                "contextual_rewrite_seconds": 0.0,
                "memory_rounds": len(prior_memory),
                "question_granularity": question_granularity,
                "query_intent": question_intent,
            }
        )
        _append_log_safely(
            {
                "question": clean_prompt,
                "mode": mode,
                "top_k": top_k,
                "answer_mode": answer_mode,
                "answer_mode_label": ANSWER_MODES.get(answer_mode, answer_mode),
                "model": selected_model,
                "web_enabled": effective_web,
                "web_used": False,
                "total_seconds": elapsed,
                "question_granularity": question_granularity,
                "query_intent": question_intent,
                "status": "error",
                "error_type": type(exc).__name__,
                "error": error_text[:300],
                "snapshot": {"question": clean_prompt, "assistant": messages[-1]},
            }
        )
    st.rerun()


def _inject_style() -> None:
    st.markdown(
        """
        <style>
        :root { --ink:#17233d; --muted:#66758f; --line:#e4ebf5; --blue:#2563eb; --navy:#102a5e; }
        .stApp { background: linear-gradient(180deg, #f4f7fc 0%, #f8fafc 45%, #f4f7fc 100%); }
        [data-testid="stSidebar"] { background: rgba(255,255,255,.93); border-right: 1px solid var(--line); }
        [data-testid="stSidebar"] > div:first-child { padding-top: 1.35rem; }
        .block-container { max-width: 1220px; padding-top: 1.6rem; padding-bottom: 5rem; }
        .hero {
          position: relative; overflow: hidden; color: white; border-radius: 26px;
          padding: 31px 34px 28px; margin-bottom: 16px;
          background: radial-gradient(circle at 88% 10%, rgba(125,180,255,.48), transparent 32%),
                      linear-gradient(128deg, #0d2352 0%, #1947a8 55%, #3778e8 100%);
          box-shadow: 0 18px 46px rgba(28,73,158,.20);
        }
        .hero:after {
          content:""; position:absolute; right:-55px; bottom:-105px; width:260px; height:260px;
          border:34px solid rgba(255,255,255,.09); border-radius:50%;
        }
        .hero-kicker { font-size:.78rem; font-weight:700; letter-spacing:.14em; text-transform:uppercase; opacity:.76; margin-bottom:9px; }
        .hero h1 { color:white !important; font-size:clamp(1.65rem, 2.7vw, 2.35rem) !important; line-height:1.28 !important; margin:0 0 10px !important; font-weight:800 !important; padding:0 !important; }
        .hero p { margin:0; max-width:720px; font-size:.98rem; line-height:1.75; color:rgba(255,255,255,.88); }
        .hero-chips { display:flex; flex-wrap:wrap; gap:8px; margin-top:17px; position:relative; z-index:1; }
        .chip { display:inline-flex; align-items:center; gap:6px; padding:5px 11px; border:1px solid rgba(255,255,255,.22); border-radius:999px; background:rgba(255,255,255,.11); font-size:.78rem; color:#f3f7ff; backdrop-filter: blur(8px); }
        .sidebar-brand { font-size:1.12rem; font-weight:800; color:var(--ink); margin-bottom:2px; }
        .sidebar-sub { color:var(--muted); font-size:.78rem; margin-bottom:14px; }
        .welcome { background:rgba(255,255,255,.80); border:1px solid var(--line); border-radius:22px; padding:25px 28px 18px; margin:10px 0 16px; box-shadow:0 8px 30px rgba(31,59,113,.05); }
        .welcome h3 { color:var(--ink); margin:0 0 7px; font-size:1.15rem; }
        .welcome p { color:var(--muted); margin:0; font-size:.91rem; line-height:1.75; }
        .welcome .tiny { margin-top:11px; color:#8290a6; font-size:.79rem; }
        [data-testid="stChatMessage"] { background:rgba(255,255,255,.88); border:1px solid var(--line); border-radius:18px; padding:16px 18px 13px; margin-bottom:11px; box-shadow:0 5px 22px rgba(35,69,128,.04); }
        [data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) { background:linear-gradient(135deg,#edf5ff,#f8fbff); border-color:#d9e7fc; }
        [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p { line-height:1.82; }
        [data-testid="stChatMessage"] [data-testid="stCaptionContainer"] { color:#63738d; line-height:1.65; }
        .stButton > button { border-radius:12px; font-weight:650; }
        .stDownloadButton > button { border-radius:12px; }
        [data-testid="stExpander"] { border-radius:14px; border-color:#e1e9f4; background:rgba(255,255,255,.64); }
        [data-testid="stChatInput"] { border-radius:18px; }
        .small-note { color:#7b8aa1; font-size:.78rem; line-height:1.65; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _render_index_load_error(error: Exception) -> None:
    """索引缺失或损坏时，给用户可点击的恢复路径而不是堆栈。"""

    st.markdown(
        '<div class="hero"><div class="hero-kicker">AI COURSE RAG</div><h1>AI 课程 PPT 智能问答助手</h1>'
        "<p>索引需要重新生成。请确认 data/course_ppts/ 中有 .pptx/.pdf 课件，或 data/course_books/ 中有 .md/.txt/.pdf 电子书资料。</p></div>",
        unsafe_allow_html=True,
    )
    st.error(f"索引加载失败：{error}")
    if st.button("🔄 重建索引", type="primary", key="recover_rebuild"):
        with st.spinner("正在重新解析课程资料并构建索引…"):
            ok, message = _rebuild_index_files()
        if ok:
            _load_service.clear()
            st.session_state["index_flash"] = {"level": "success", "message": message}
            st.rerun()
        st.error(message)
    st.stop()


def main() -> None:
    _inject_style()
    # 必须先于侧栏和聊天区渲染完成初始化/兼容规整，保证历史结构稳定。
    messages = _initialize_history_state()

    # 首次运行若尚无索引/配图资源则自动构建；之后的提问完全使用持久化索引。
    # 索引损坏但文件存在时由下面的 _load_service 捕获并给出“一键重建”按钮。
    if _runtime_assets_missing():
        first_run = not _index_signature()
        spinner_text = (
            "首次运行：正在扫描课程 PPT 与电子书、切块并构建索引，请稍候…"
            if first_run
            else "检测到索引或配图资源不完整，正在重建索引与配图，请稍候…"
        )
        with st.spinner(spinner_text):
            ok, message = _rebuild_index_files()
        if not ok:
            st.error(f"自动构建索引失败：{message}")
            st.info("请确认 data/course_ppts/ 中有可解析的 .pptx/.pdf，或 data/course_books/ 中有 .md/.txt/.pdf。旧版 .ppt 请先另存为 .pptx。")
            st.stop()
        st.session_state["index_flash"] = {"level": "success", "message": message}

    try:
        service = _load_service(_index_signature())
    except Exception as exc:  # 包含索引损坏、BGE 可选依赖缺失等加载期错误
        _render_index_load_error(exc)
        return

    index = service.index
    metadata = index.metadata
    warnings = [str(item) for item in metadata.get("warnings", [])]
    errors = [str(item) for item in metadata.get("errors", [])]
    actual_backend = index.embedding_backend.name
    desired_backend = desired_embedding_backend()

    # ------------------------------ 左侧栏 ------------------------------
    with st.sidebar:
        st.markdown('<div class="sidebar-brand">📚 课程问答助手</div>', unsafe_allow_html=True)
        st.markdown('<div class="sidebar-sub">人工智能高级 · 课程 PPT RAG</div>', unsafe_allow_html=True)

        for warning in warnings:
            if "旧版 .ppt" in warning:
                st.warning(warning)
        if errors:
            with st.expander(f"⚠️ 解析失败的文件（{len(errors)}）", expanded=False):
                for error in errors:
                    st.error(error)
        other_warnings = [item for item in warnings if "旧版 .ppt" not in item]
        if other_warnings:
            with st.expander(f"ℹ️ 解析提示（{len(other_warnings)}）", expanded=False):
                for warning in other_warnings:
                    st.info(warning)

        st.divider()
        st.markdown("#### 🔎 检索设置")
        if "mode_select" not in st.session_state:
            st.session_state["mode_select"] = DEFAULT_MODE
        mode = st.selectbox(
            "检索模式",
            options=list(RETRIEVAL_MODES.keys()),
            format_func=lambda key: RETRIEVAL_MODES[key],
            key="mode_select",
        )
        st.caption(MODE_HINTS[mode])
        if "top_k_slider" not in st.session_state:
            st.session_state["top_k_slider"] = DEFAULT_TOP_K
        top_k = st.slider("Top-K（参与回答的片段数）", 1, MAX_TOP_K, key="top_k_slider")
        st.caption(f"当前将结合最相关的前 {top_k} 个切块；问答时会记录检索、生成与总耗时。")

        st.divider()
        st.markdown("#### 🧠 回答模式 / 思考深度")
        if st.session_state.get("answer_mode_select") not in ANSWER_MODES:
            st.session_state["answer_mode_select"] = DEFAULT_ANSWER_MODE
        answer_mode = st.selectbox(
            "回答模式",
            options=list(ANSWER_MODES.keys()),
            format_func=lambda key: ANSWER_MODES[key],
            key="answer_mode_select",
        )
        st.caption(ANSWER_MODE_HINTS[answer_mode])
        if answer_mode == "deep":
            if st.session_state.get("deep_model_select") not in DEEPSEEK_ALLOWED_MODELS:
                st.session_state["deep_model_select"] = deepseek_default_model()
            deep_model = st.selectbox(
                "深度模式模型",
                options=list(DEEPSEEK_ALLOWED_MODELS),
                key="deep_model_select",
            )
            st.caption(
                "deepseek-chat：用显式分步分析提示词引导四维知识结构讲解；"
                "deepseek-reasoner：使用推理模型，并在回答下方折叠展示 reasoning_content。"
            )
        else:
            deep_model = DEEPSEEK_MODEL
        active_model = DEEPSEEK_MODEL if answer_mode == "quick" else deep_model
        if answer_mode == "deep":
            st.caption(
                "深度模式会额外调用 1 次 LLM 做查询拆解，再对独立查询和子查询分别检索；"
                "多轮追问含指代时还会先做 1 次上下文改写（失败自动回退原问题）。"
            )

        st.divider()
        st.markdown("#### 🌐 联网搜索增强")
        if "enable_web_search" not in st.session_state:
            st.session_state["enable_web_search"] = web_search_default_enabled()
        web_toggle = st.toggle(
            "启用联网搜索增强（可选）",
            key="enable_web_search",
            disabled=(answer_mode != "deep"),
            help="仅深度推理模式生效。开启后仍以本地 PPT 为主，网页结果只作明确标注的补充；搜索失败自动回退本地课件。",
        )
        enable_web = bool(answer_mode == "deep" and web_toggle)
        if answer_mode == "deep":
            if enable_web:
                st.caption(
                    "已开启：先检索本地 PPT；联网结果只作补充并单独标注为外部网页。"
                    "联网首选博查（BOCHA_API_KEY），没有博查 Key 时回退 ddgs。"
                )
            else:
                st.caption("关闭：保持纯本地 PPT 深度问答，不发起任何联网搜索。")
        else:
            st.caption("仅深度推理模式可用；快速模式始终纯本地 PPT，不会调用联网搜索。")

        st.divider()
        # 最近提问默认折叠：只有手动展开后才显示可点击的历史快照按钮。
        with st.expander("🕘 最近提问", expanded=False):
            recent_entries = st.session_state.get("recent_history", [])
            if not isinstance(recent_entries, list) or not recent_entries:
                st.caption("还没有提问记录。")
            else:
                st.caption("点击任意一条回放当时保存的完整回答；回放不会重新检索或调用 DeepSeek。")
                for entry in reversed(recent_entries[-RECENT_HISTORY_LIMIT:]):
                    if not isinstance(entry, dict):
                        continue
                    entry_id = str(entry.get("entry_id") or "").strip()
                    if not entry_id:
                        continue
                    ts_display = _format_snapshot_timestamp(entry.get("timestamp"))
                    short_time = ts_display[5:16] if len(ts_display) >= 16 and ts_display[:2].isdigit() else ts_display
                    question = truncate_text(str(entry.get("question") or "（问题内容未记录）"), 24)
                    label = f"🕰️ {short_time} · {question}"
                    if bool(st.session_state.get("replay_active")) and st.session_state.get("replay_entry_id") == entry_id:
                        label = f"▶ {label}"
                    if st.button(
                        label,
                        key=f"recent_history_{entry_id}",
                        use_container_width=True,
                    ):
                        # 只改变回放指针；绝不读写 messages / conversation_memory。
                        st.session_state["replay_active"] = True
                        st.session_state["replay_entry_id"] = entry_id
                        st.rerun()

        # 重建索引不再占用主侧栏，只放在默认折叠的“高级设置”里。
        with st.expander("⚙️ 高级设置", expanded=False):
            st.caption("仅更新课程 PPT 或索引异常时需要重建；会重新解析资料并更新索引与配图映射。")
            if st.button(
                "🔄 重建索引",
                key="advanced_rebuild_index",
                use_container_width=True,
            help="重新扫描 data/course_ppts/ 与 data/course_books/，解析、切块、向量化并提取 PPT 配图",
            ):
                with st.spinner("正在重新解析课程资料并构建索引…"):
                    ok, message = _rebuild_index_files()
                if ok:
                    _load_service.clear()
                    st.session_state["index_flash"] = {"level": "success", "message": message}
                else:
                    st.session_state["index_flash"] = {"level": "error", "message": message}
                st.rerun()

    # ------------------------------ 主区域 ------------------------------
    flash = st.session_state.pop("index_flash", None)
    if flash:
        level = flash.get("level", "info")
        if level == "success":
            st.success(flash.get("message", ""))
        elif level == "error":
            st.error(flash.get("message", ""))
        else:
            st.info(flash.get("message", ""))

    if actual_backend != desired_backend:
        st.warning(
            f"当前索引使用 {actual_backend.upper()} 向量后端，但 .env 当前希望使用 {desired_backend.upper()}。"
            "请在左侧“高级设置”中点击“重建索引”让设置生效。"
        )

    replay_entry = _get_replay_entry()
    if replay_entry is not None:
        back_col, title_col = st.columns([0.26, 0.74])
        with back_col:
            if st.button(
                "↩️ 返回当前对话",
                key="exit_history_replay",
                use_container_width=True,
                type="primary",
            ):
                st.session_state["replay_active"] = False
                st.session_state["replay_entry_id"] = None
                st.rerun()
        with title_col:
            st.markdown("### 🕰️ 最近提问 · 历史快照回放")
        _render_replay_entry(replay_entry, service)
        return

    mode_label = RETRIEVAL_MODES[mode]
    answer_mode_label = ANSWER_MODES[answer_mode]
    st.markdown(
        f"""
        <div class="hero">
          <div class="hero-kicker">AI COURSE RAG · 人工智能高级</div>
          <h1>基于 RAG 的垂直领域智能问答助手</h1>
          <div class="hero-chips">
            <span class="chip">🎯 {html.escape(mode_label)}</span>
            <span class="chip">🧠 {html.escape(answer_mode_label)} · {html.escape(active_model)}</span>
            <span class="chip">{'🌐 联网增强开启' if enable_web else '🏫 纯本地课件'}</span>
            <span class="chip">📄 Top-{top_k}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    action_left, action_right = st.columns([0.78, 0.22])
    with action_left:
        st.caption(
            f"历史消息 {len(messages)} 条 · 当前：{answer_mode_label} / {mode_label} / {active_model} · "
            f"{'联网增强开启' if enable_web else '纯本地课件'} · 本次会话的耗时、推理过程与配图随回答保存"
        )
    with action_right:
        if messages:
            st.download_button(
                "导出本次对话",
                data=_messages_to_markdown(messages),
                file_name="ai_course_rag_chat.md",
                mime="text/markdown",
                use_container_width=True,
                key="download_chat",
            )
            if st.button("清空当前对话", use_container_width=True, key="clear_chat"):
                st.session_state["messages"] = []
                st.session_state["conversation_memory"] = []
                st.session_state["replay_active"] = False
                st.session_state["replay_entry_id"] = None
                st.rerun()

    if not messages:
        st.markdown(
            """
            <div class="welcome">
              <h3>👋 开始你的课程答疑</h3>
              <p>在下方输入问题，或点选一个示例问题。系统会先从课程 PPT 中检索相关内容，组织成清晰的知识讲解，并展示相关课件配图。</p>
              <div class="tiny">提示：左侧可选“快速模式”或“深度推理模式”；深度模式支持子问题拆解、邻页上下文、知识结构讲解与 deepseek-reasoner 思考过程展示，还可按需开启“联网搜索增强”（默认关闭）。系统会记住最近 5 轮活跃对话，支持“那它的缺点呢”等上下文追问。</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        sample_columns = st.columns(2)
        sample_clicked: str | None = None
        for index_in_grid, sample in enumerate(SAMPLE_QUESTIONS):
            with sample_columns[index_in_grid % 2]:
                if st.button(
                    f"💡 {sample}",
                    key=f"sample_{index_in_grid}",
                    use_container_width=True,
                ):
                    sample_clicked = sample
    else:
        sample_clicked = None
        for message in messages:
            if message.get("role") == "user":
                with st.chat_message("user", avatar="🧑‍🎓"):
                    st.markdown(str(message.get("content", "")))
                continue
            with st.chat_message("assistant", avatar="🤖"):
                _render_assistant_message(message, service)

    typed_prompt = st.chat_input("输入你的课程问题，例如：位置编码为什么是必要的？")
    prompt = typed_prompt or sample_clicked
    if prompt:
        _handle_prompt(
            prompt,
            service,
            mode,
            top_k,
            answer_mode=answer_mode,
            model=active_model,
            enable_web=enable_web,
        )


if __name__ == "__main__":
    main()
