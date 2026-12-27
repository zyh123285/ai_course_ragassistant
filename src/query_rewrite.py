"""查询意图识别与生成型/教学型任务改写辅助。

出题、类似题、变式题、举例、举一反三、考考我等属于“生成/教学型任务”：
它们不要求 PPT 中存在现成题目，允许模型基于检索到的课程知识点自主命题/举例。
普通事实问答仍走防幻觉检索与拒答逻辑。
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any


INTENT_FACTUAL = "factual"
INTENT_EXERCISE = "exercise"
INTENT_EXAMPLE = "example"
QUERY_INTENTS: tuple[str, ...] = (INTENT_FACTUAL, INTENT_EXERCISE, INTENT_EXAMPLE)
GENERATIVE_INTENTS: frozenset[str] = frozenset({INTENT_EXERCISE, INTENT_EXAMPLE})
INTENT_LABELS: dict[str, str] = {
    INTENT_FACTUAL: "知识问答",
    INTENT_EXERCISE: "出题/练习题",
    INTENT_EXAMPLE: "举例/教学示例",
}
GENERATIVE_CLARIFICATION = (
    "请告诉我你想练习或举例的具体知识点，例如“梯度下降”，"
    "我就可以围绕它生成一道练习题或示例。"
)


@dataclass(frozen=True, slots=True)
class QueryIntent:
    """一次用户问题的意图分类。"""

    kind: str = INTENT_FACTUAL

    @property
    def label(self) -> str:
        return INTENT_LABELS.get(self.kind, INTENT_LABELS[INTENT_FACTUAL])

    @property
    def is_generative(self) -> bool:
        return self.kind in GENERATIVE_INTENTS

    @property
    def is_exercise(self) -> bool:
        return self.kind == INTENT_EXERCISE

    @property
    def is_example(self) -> bool:
        return self.kind == INTENT_EXAMPLE


_EXERCISE_CUES = (
    "出题",
    "出一道",
    "出一道题",
    "出个题",
    "出一题",
    "给我出题",
    "来道题",
    "来一道题",
    "类似的题",
    "类似题",
    "变式题",
    "变式训练",
    "考考我",
    "考一考",
    "生成练习题",
    "生成一道题",
    "生成题目",
    "再出道题",
    "再出一题",
    "再出一道",
    "再来一道题",
    "再来一题",
    "练习题",
    "出几道题",
)
_EXAMPLE_CUES = (
    "举个例子",
    "举一个例子",
    "举个例",
    "举例说明",
    "举例",
    "举一反三",
    "用例子说明",
    "给个例子",
    "给一个例子",
    "实例说明",
)

_LEADING_POLITE_RE = re.compile(
    r"^(?:(?:请|请你|麻烦|老师)?(?:帮我|给我|我想|想)?(?:详细|简单|系统|全面|深入)?"
    r"(?:讲讲|讲解|介绍|说说|解释|梳理|分析|聊聊|学习)?)"
)
_LEADING_WHAT_RE = re.compile(r"^(?:什么是|何为|什么叫)")
_TRAILING_QUESTION_RE = re.compile(
    r"(?:(?:是什么意思|是什么|是啥|什么意思|的含义|的定义|怎么理解|如何理解|"
    r"的公式是什么|公式是什么|的推导|的优缺点|有哪些|包括哪些|怎么推导|如何推导|呢|吗|吧)+[？?。.!！\s]*)$"
)
_TOPIC_PATTERNS = (
    re.compile(r"关于(.+?)的(?:类似|变式|相关)?(?:练习)?(?:题|练习|例子|示例|问题)"),
    re.compile(r"(?:围绕|针对|基于|以)(.+?)(?:知识点|内容|主题)?(?:来|再)?(?:出|生成|举|考)"),
    re.compile(r"(?:用|拿)(.+?)(?:来)?(?:举例|出题|考考|说明|举例说明)"),
)


def _compact(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or ""))


def detect_query_intent(question: Any) -> QueryIntent:
    """识别生成/出题意图；优先级：出题练习 > 举例教学 > 普通事实问答。"""

    text = _compact(question)
    if not text:
        return QueryIntent(INTENT_FACTUAL)
    if any(cue in text for cue in _EXERCISE_CUES):
        return QueryIntent(INTENT_EXERCISE)
    if any(cue in text for cue in _EXAMPLE_CUES):
        return QueryIntent(INTENT_EXAMPLE)
    return QueryIntent(INTENT_FACTUAL)


def is_generative_intent(question: Any) -> bool:
    return detect_query_intent(question).is_generative


def coerce_query_intent(value: QueryIntent | str | None) -> QueryIntent:
    """接受 QueryIntent、kind 字符串或自然问题文本，统一成 QueryIntent。"""

    if isinstance(value, QueryIntent):
        return value if value.kind in QUERY_INTENTS else QueryIntent(INTENT_FACTUAL)
    text = str(value or "").strip().lower()
    if text in QUERY_INTENTS:
        return QueryIntent(text)
    if value:
        return detect_query_intent(value)
    return QueryIntent(INTENT_FACTUAL)


def _clean_topic_text(value: Any) -> str:
    text = str(value or "").strip()
    text = _LEADING_POLITE_RE.sub("", text).strip()
    text = _LEADING_WHAT_RE.sub("", text).strip()
    text = _TRAILING_QUESTION_RE.sub("", text).strip()
    text = re.sub(r"^(?:的|了|关于|有关|对于)\s*", "", text).strip()
    return text.strip(" \t\r\n，,。；;：:、！!？?\"'“”‘’《》")


def extract_topic_from_question(question: Any) -> str:
    """从“给我出一道关于梯度下降的题/用梯度下降举例”等文本提取明确知识点。"""

    text = str(question or "").strip()
    for pattern in _TOPIC_PATTERNS:
        match = pattern.search(text)
        if match:
            topic = _clean_topic_text(match.group(1))
            topic = re.sub(r"(?:这个|那个|上述|刚才的?|上一轮的?)?知识点?$", "", topic).strip()
            if topic:
                return topic
    return ""


def extract_topic_hint(memory: Any) -> str:
    """从最近对话的问题中提取知识点主题，供“再出一道类似的题”等承接任务。"""

    if memory is None or isinstance(memory, (str, bytes, bytearray)):
        return ""
    try:
        rounds = list(memory)
    except TypeError:
        return ""
    for item in reversed(rounds):
        if isinstance(item, Mapping):
            raw_question = str(item.get("question") or item.get("query") or "").strip()
        elif isinstance(item, (list, tuple)) and item:
            raw_question = str(item[0] or "").strip()
        else:
            continue
        if not raw_question:
            continue
        explicit = extract_topic_from_question(raw_question)
        if explicit:
            return explicit
        intent = detect_query_intent(raw_question)
        if intent.is_generative:
            continue
        topic = _clean_topic_text(raw_question)
        if topic:
            return topic[:120]
    return ""


def generative_topic(question: Any, memory: Any = None) -> str:
    """优先当前问题明确写的知识点，否则从最近上下文提取。"""

    explicit = extract_topic_from_question(question)
    if explicit:
        return explicit
    return extract_topic_hint(memory)


def fallback_generative_query(
    question: Any,
    memory: Any = None,
    intent: QueryIntent | str | None = None,
) -> str:
    """LLM 上下文改写失败时的确定性回退：生成基于明确知识点的任务查询。"""

    original = str(question or "").strip()
    resolved = coerce_query_intent(intent) if intent is not None else detect_query_intent(original)
    if not resolved.is_generative:
        return original
    topic = generative_topic(original, memory)
    if not topic:
        return original
    if resolved.is_example:
        return f"用{topic}知识点举例说明"
    return f"基于{topic}知识点生成一道类似练习题"


def relaxed_generative_queries(
    question: Any,
    standalone_query: Any,
    memory: Any = None,
    intent: QueryIntent | str | None = None,
) -> list[str]:
    """当生成型任务主检索偏弱时，用主题词/历史问题/原问题放宽召回。"""

    resolved = coerce_query_intent(intent) if intent is not None else detect_query_intent(question)
    if not resolved.is_generative:
        return []
    candidates: list[str] = []
    topic = generative_topic(question, memory)
    if topic:
        candidates.extend([topic, f"{topic} 概念 原理 公式 示例"])
    if memory is not None and not isinstance(memory, (str, bytes, bytearray)):
        try:
            rounds = list(memory)
        except TypeError:
            rounds = []
        for item in reversed(rounds[-2:]):
            if isinstance(item, Mapping):
                raw = str(item.get("question") or "").strip()
            elif isinstance(item, (list, tuple)) and item:
                raw = str(item[0] or "").strip()
            else:
                raw = ""
            if raw:
                candidates.append(raw)
    candidates.extend([str(standalone_query or "").strip(), str(question or "").strip()])
    unique: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = candidate.casefold()
        if candidate and key not in seen:
            seen.add(key)
            unique.append(candidate)
    return unique[:6]
