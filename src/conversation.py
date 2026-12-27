"""多轮对话的活跃记忆、上下文指代判断与回答摘要。

这里只处理 session_state 内的短记忆（最近 5 轮用户问题 + AI 回答摘要），
不读写磁盘、不调用检索或大模型。完整回答快照由 query_log 持久化。
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from .config import CONVERSATION_MEMORY_ROUNDS, CONVERSATION_SUMMARY_MAX_CHARS
from .query_rewrite import detect_query_intent


_WHITESPACE_RE = re.compile(r"\s+")
_REFERENCE_SPLIT_RE = re.compile(
    r"(?m)^\s*(?:#{1,6}\s*)?(?:\*\*)?(?:引用来源|参考来源|资料来源|参考文件|引用文献|联网来源|网页来源|参考链接)(?:\*\*)?\s*[:：]?"
)


def summarize_answer(answer: Any, *, max_chars: int = CONVERSATION_SUMMARY_MAX_CHARS) -> str:
    """把完整回答压缩成可放入 Prompt 的摘要：去掉系统追加的引用列表并限制长度。"""

    text = str(answer or "").replace("\r\n", "\n").strip()
    if not text:
        return ""
    # 兼容旧版回答末尾的参考列表；记忆里不回灌全部原文与链接，节省 Token。
    cleaned = _REFERENCE_SPLIT_RE.split(text, maxsplit=1)[0]
    cleaned = re.sub(r"`{1,3}|\*{1,3}|(^|\n)#{1,6}\s*", r"\1", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    limit = max(20, int(max_chars))
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 1].rstrip() + "…"


def normalize_conversation_memory(raw: Any) -> list[dict[str, str]]:
    """规整活跃记忆，只保留最近若干轮的 question / answer_summary。"""

    if isinstance(raw, Mapping):
        raw = raw.get("rounds") or raw.get("memory") or raw.get("history") or []
    if raw is None or isinstance(raw, (str, bytes, bytearray)):
        return []
    try:
        items = list(raw)
    except TypeError:
        return []
    rounds: list[dict[str, str]] = []
    for item in items:
        question = ""
        summary = ""
        if isinstance(item, Mapping):
            question = str(item.get("question") or item.get("query") or "").strip()
            summary = str(item.get("answer_summary") or item.get("answer") or "").strip()
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            question = str(item[0] or "").strip()
            summary = str(item[1] or "").strip()
        if not question:
            continue
        rounds.append(
            {
                "question": question[:500],
                "answer_summary": summarize_answer(summary),
            }
        )
    return rounds[-CONVERSATION_MEMORY_ROUNDS:]


def append_conversation_round(
    memory: Any,
    question: str,
    answer: str,
) -> list[dict[str, str]]:
    """追加一轮成功问答并只保留最近 5 轮；不修改传入对象。"""

    rounds = normalize_conversation_memory(memory)
    clean_question = _WHITESPACE_RE.sub(" ", str(question or "")).strip()
    if not clean_question:
        return rounds
    rounds.append(
        {
            "question": clean_question[:500],
            "answer_summary": summarize_answer(answer),
        }
    )
    return rounds[-CONVERSATION_MEMORY_ROUNDS:]


def memory_from_messages(messages: Any) -> list[dict[str, str]]:
    """在旧会话缺少 conversation_memory 时，从当前活跃消息重建最近 5 轮记忆。"""

    if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes, bytearray)):
        return []
    rounds: list[dict[str, str]] = []
    last_question = ""
    for item in messages:
        if not isinstance(item, Mapping):
            continue
        role = str(item.get("role") or "").strip().lower()
        content = str(item.get("content") or "")
        if role == "user":
            last_question = _WHITESPACE_RE.sub(" ", content).strip()
        elif role == "assistant" and last_question and not item.get("error"):
            rounds.append(
                {
                    "question": last_question,
                    "answer_summary": summarize_answer(content),
                }
            )
            last_question = ""
    return normalize_conversation_memory(rounds)


def format_conversation_history(memory: Any) -> str:
    """供生成 Prompt 使用的【最近对话历史】文本（旧 → 新）。"""

    rounds = normalize_conversation_memory(memory)
    if not rounds:
        return "（无历史对话，这是当前会话的第一轮或记忆已清空）"
    lines: list[str] = []
    for index, item in enumerate(rounds, start=1):
        lines.append(f"第{index}轮 用户：{item['question']}")
        lines.append(f"助手回答摘要：{item['answer_summary'] or '（摘要为空）'}")
    return "\n".join(lines)


_LEADING_CONTEXT_RE = re.compile(
    r"^(?:那|那么|还有|再|继续|接着|另外|然后|所以|但是|可是|不过|具体|详细|举例|例如|为什么|怎么|如何|配图)"
)
_CONTEXT_CUES = (
    "它",
    "它们",
    "这个",
    "那个",
    "这些",
    "那些",
    "这种",
    "那种",
    "上述",
    "前面",
    "刚才",
    "刚刚",
    "上面",
    "上一轮",
    "前面提到",
    "继续讲",
    "接着讲",
    "再详细",
    "详细讲",
    "展开讲",
    "具体讲",
    "举个例子",
    "例子呢",
    "还有呢",
    "还有什么",
    "然后呢",
    "为什么呢",
    "怎么用",
    "区别呢",
    "缺点呢",
    "优点呢",
    "配图呢",
    "该模型",
    "该方法",
    "该算法",
    "此方法",
    "此算法",
)


def needs_contextual_rewrite(
    question: str,
    memory: Any | None = None,
) -> bool:
    """
    判断当前问题是否明显依赖上一轮（指代/省略/继续追问）。

    若传入 memory 且为空，返回 False。该判断只是触发门槛；真正的改写由 LLM
    结合历史完成，独立问题即使误触发也会由改写器原样返回，不会强行拼接旧上下文。
    """

    if memory is not None and not normalize_conversation_memory(memory):
        return False
    compact = _WHITESPACE_RE.sub("", str(question or ""))
    if not compact:
        return False
    # “给我出一个类似的题/考考我/举个例子”等生成型请求需要承接上一轮知识点，
    # 即使没有“它/刚才”等指代词也要触发上下文改写。
    if detect_query_intent(question).is_generative:
        return True
    if len(compact) <= 24 and compact.rstrip("？?！!。.").endswith("呢"):
        return True
    if _LEADING_CONTEXT_RE.search(compact):
        return True
    return any(cue in compact for cue in _CONTEXT_CUES)
