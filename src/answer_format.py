"""纯知识结构化回答：来源痕迹清理、结构归一化与检测。

后端仍执行 PPT 检索并保存检索证据；本模块确保进入回答/历史快照的内容不含
引用编号、文件名、页码、网页 URL/标题或来源说明，并把回答整理为知识小节。
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from .answer_style import GRANULARITIES
from .config import ANSWER_MODES, MISSING_ANSWER


KNOWLEDGE_SECTION_TITLES: tuple[str, ...] = (
    "基本思想与核心概念",
    "数学原理与推导过程（或算法步骤）",
    "优势与不足",
    "对比与拓展 / 常见误区",
)
DEEP_HEADINGS = KNOWLEDGE_SECTION_TITLES

_MISSING_PATTERN = re.compile(r"课程\s*PPT\s*中未找到相关内容")
_CITATION_TOKEN_RE = re.compile(
    r"[\[【(（]\s*(?:来源|参考|引用|出处|联网|网页|WEB|S)\s*[A-Za-z]*\s*\d*\s*[\]】)）]",
    re.IGNORECASE,
)
_PAREN_SOURCE_RE = re.compile(
    r"[（(][^（）()\n]{0,80}(?:来源|引自|出处|参考|课件|PPT|网页|URL)[^（）()\n]{0,160}[）)]",
    re.IGNORECASE,
)
_MARKDOWN_LINK_RE = re.compile(r"!?\[[^\]\n]*\]\(https?://[^)\s]+\)", re.IGNORECASE)
_URL_RE = re.compile(r"https?://[^\s)\]}>，。；;、]+", re.IGNORECASE)
_FILENAME_RE = re.compile(
    r"[《【]?[^\s，。；、！？：:<>《》【】\n]{1,120}\.(?:pptx?|pdf)[》】]?",
    re.IGNORECASE,
)
_PAGE_REF_RE = re.compile(r"第\s*\d+(?:\s*[–—~～\-至、,，]\s*\d+)*\s*页")
_PAGE_LABEL_RE = re.compile(r"(?:页码|幻灯片编号|slide)\s*[:：#]?\s*\d+(?:\s*[-–—~～]\s*\d+)?", re.IGNORECASE)
_SOURCE_ATTRIBUTION_RE = re.compile(
    r"(?:根据|依据|按照|参考|来自|源自|出自|结合|从)\s*(?:老师(?:的)?\s*)?(?:课程\s*)?"
    r"(?:PPT|ppt|课件|教案|幻灯片|网页|网络(?:资料|信息)?|搜索结果|联网(?:搜索)?(?:结果|内容)?|"
    r"检索(?:结果|资料|内容)?|参考资料|资料|原文)\s*(?:内容|资料|原文|结果|中的内容)?\s*"
    r"(?:显示|所示|可知|提到|指出|给出|所述|中|里)?\s*[，,：:、]?",
    re.IGNORECASE,
)
_SOURCE_VERB_RE = re.compile(
    r"(?:课程\s*)?(?:PPT|课件|幻灯片|网页|联网(?:搜索)?(?:结果|内容)?|检索(?:资料|内容|结果)|资料)"
    r"\s*(?:中|里|上)?\s*(?:明确地?|清楚地?|具体地?|还|也|曾)?\s*"
    r"(?:显示|提到|指出|所述|称|认为|给出|说明|表明|可(?:知|见))\s*[，,：:、]?",
    re.IGNORECASE,
)
_REFERENCE_HEADINGS = (
    "引用来源",
    "参考来源",
    "资料来源",
    "参考文件",
    "引用文献",
    "联网来源",
    "网页来源",
    "参考链接",
    "参考资料",
    "参考网页",
    "来源说明",
    "出处",
    "引用出处",
    "图片来源",
)
_LEGACY_HEADING_MAP = {
    "核心原理/定义": KNOWLEDGE_SECTION_TITLES[0],
    "推导过程或关键步骤": KNOWLEDGE_SECTION_TITLES[1],
    "易错点/对比总结": KNOWLEDGE_SECTION_TITLES[3],
}
_LEGACY_SOURCE_HEADINGS = {"课件依据", "联网补充", "底层原理解析/知识拓展", "参考网页", "联网来源"}
_BLOCK_MATH_RE = re.compile(r"\$\$(.+?)\$\$", re.DOTALL)


def _value(item: Any, key: str) -> str:
    if isinstance(item, Mapping):
        return str(item.get(key) or "").strip()
    return str(getattr(item, key, "") or "").strip()


def split_latex_segments(text: Any) -> list[tuple[str, str]]:
    """把文本拆为 Markdown 段与块级 LaTeX 段；不修改反斜杠或公式内容。"""

    value = str(text or "")
    parts: list[tuple[str, str]] = []
    last = 0
    for match in _BLOCK_MATH_RE.finditer(value):
        if match.start() > last:
            parts.append(("markdown", value[last:match.start()]))
        formula = match.group(1).strip()
        if formula:
            parts.append(("latex", formula))
        last = match.end()
    if last < len(value):
        parts.append(("markdown", value[last:]))
    return parts


def _strip_reference_section(answer: str) -> str:
    lines = answer.replace("\r\n", "\n").splitlines()
    for index in range(len(lines) - 1, -1, -1):
        stripped = lines[index].strip()
        normalized = re.sub(r"^[#>*\-\s]+", "", stripped)
        normalized = re.sub(r"^\*+|\*+$", "", normalized).strip()
        if any(normalized.startswith(heading) for heading in _REFERENCE_HEADINGS):
            return "\n".join(lines[:index]).rstrip()
    return answer.strip()


def _normalized_heading(line: str) -> str:
    value = line.strip()
    if not value:
        return ""
    value = re.sub(r"^#{1,6}\s*", "", value).strip()
    if value.startswith("**") and value.endswith("**"):
        value = value[2:-2].strip()
    value = value.strip("【】[]#* ").strip()
    return re.sub(r"\s+", "", value)


def _canonical_heading(line: str) -> str | None:
    compact = _normalized_heading(line)
    if not compact:
        return None
    for title in KNOWLEDGE_SECTION_TITLES:
        if compact == re.sub(r"\s+", "", title):
            return title
    if compact.startswith("基本思想与核心概念"):
        return KNOWLEDGE_SECTION_TITLES[0]
    if compact.startswith("数学原理与推导过程"):
        return KNOWLEDGE_SECTION_TITLES[1]
    if compact.startswith("优势与不足") or compact in {"优势与局限", "优点与不足", "优缺点"}:
        return KNOWLEDGE_SECTION_TITLES[2]
    if compact.startswith("对比与拓展") or compact in {"常见误区", "对比与拓展与常见误区"}:
        return KNOWLEDGE_SECTION_TITLES[3]
    return None


def _normalize_legacy_headings(body: str) -> str:
    output: list[str] = []
    for line in body.splitlines():
        stripped = line.strip()
        if stripped.startswith("#") or (stripped.startswith("【") and stripped.endswith("】")):
            compact = _normalized_heading(stripped)
            if compact in _LEGACY_HEADING_MAP:
                output.append(f"## {_LEGACY_HEADING_MAP[compact]}")
                continue
            if compact in _LEGACY_SOURCE_HEADINGS:
                # 旧版“课件依据/联网补充”等按来源分类的小节标题不再展示，内容保留。
                continue
        output.append(line)
    return "\n".join(output)


def _split_sections(body: str) -> tuple[str, dict[str, str]]:
    preamble: list[str] = []
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in body.splitlines():
        title = _canonical_heading(line)
        if title is not None:
            current = title
            sections.setdefault(current, [])
            continue
        if current is None:
            preamble.append(line)
        else:
            sections[current].append(line)
    return (
        "\n".join(preamble).strip(),
        {key: "\n".join(value).strip() for key, value in sections.items()},
    )


_MARKDOWN_HEADING_LINE_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*$")
_LOCAL_DISALLOWED_HEADING_CUES = (
    "基本思想与核心概念",
    "优势与不足",
    "优势与局限",
    "优点与不足",
    "优缺点",
    "总体概述",
    "总体介绍",
    "总体概括",
    "概述",
    "总结",
    "延伸拓展",
    "相关知识引申",
    "相关知识拓展",
    "拓展延伸",
    "相关拓展",
    "延伸",
    "主要变体",
    "变体",
    "典型应用",
    "应用场景",
    "常见误区",
    "对比与拓展",
)
_EXTENSION_HEADING_CUES = (
    "延伸拓展",
    "相关知识引申",
    "相关知识拓展",
    "拓展延伸",
    "相关拓展",
    "延伸",
    "知识引申",
)


def _split_markdown_sections(body: str) -> list[tuple[str | None, str | None, list[str]]]:
    """按 Markdown 标题拆段，保留原始标题行；用于局部问题的无关小节过滤。"""

    segments: list[tuple[str | None, str | None, list[str]]] = []
    current_title: str | None = None
    current_heading_line: str | None = None
    current_lines: list[str] = []
    for line in body.splitlines():
        match = _MARKDOWN_HEADING_LINE_RE.match(line)
        if match:
            if current_title is not None or any(item.strip() for item in current_lines):
                segments.append((current_title, current_heading_line, current_lines))
            current_title = match.group(2).strip().strip("*【】[]# ").strip()
            current_heading_line = line
            current_lines = []
        else:
            current_lines.append(line)
    if current_title is not None or any(item.strip() for item in current_lines):
        segments.append((current_title, current_heading_line, current_lines))
    return segments


def _is_local_disallowed_heading(heading: str) -> bool:
    compact = re.sub(r"\s+", "", heading).strip("【】[]#* ")
    return any(cue in compact for cue in _LOCAL_DISALLOWED_HEADING_CUES)


def _strip_local_unrelated_sections(body: str) -> str:
    kept: list[str] = []
    for title, heading_line, lines in _split_markdown_sections(body):
        if title is not None and _is_local_disallowed_heading(title):
            continue
        if heading_line is not None:
            kept.append(heading_line)
        kept.extend(lines)
    text = "\n".join(kept)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _strip_extension_sections(body: str) -> str:
    kept: list[str] = []
    for title, heading_line, lines in _split_markdown_sections(body):
        if title is not None:
            compact = re.sub(r"\s+", "", title).strip("【】[]#* ")
            if any(cue in compact for cue in _EXTENSION_HEADING_CUES):
                continue
        if heading_line is not None:
            kept.append(heading_line)
        kept.extend(lines)
    text = "\n".join(kept)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_answer_structure(
    body: str,
    question_granularity: str = "normal",
    *,
    omit_extension: bool = False,
) -> str:
    """按问题粒度归一化：局部过滤无关小节；普通/总体不强制固定模板。"""

    text = (body or "").strip()
    if not text or text == MISSING_ANSWER:
        return text
    granularity = question_granularity if question_granularity in GRANULARITIES else "normal"
    normalized = _normalize_legacy_headings(text)
    if granularity == "local":
        return _strip_local_unrelated_sections(normalized)
    if omit_extension:
        return _strip_extension_sections(normalized)
    return normalized.strip()


def ensure_knowledge_structure(
    body: str,
    question_granularity: str = "normal",
    *,
    answer_mode: str | None = None,
) -> str:
    """兼容旧调用的别名：不再强制固定模板，统一委托给粒度自适应归一化。"""

    if answer_mode is not None and question_granularity in {"quick", "deep"}:
        question_granularity = "normal"
    if question_granularity in {"quick", "deep"}:
        question_granularity = "normal"
    return normalize_answer_structure(body, question_granularity)


def _remove_known_sources(
    body: str,
    hits: Sequence[Any],
    web_results: Sequence[Any],
) -> str:
    for hit in hits:
        source_file = _value(hit, "source_file")
        # 只移除带扩展名的完整文件名，避免把 "lstm.pptx" 的 stem "LSTM"
        # 误当成来源痕迹而从知识正文中删掉技术术语。
        if len(source_file) >= 3:
            body = re.sub(re.escape(source_file), "", body, flags=re.IGNORECASE)
    for item in web_results:
        title = _value(item, "title")
        url = _value(item, "url")
        source = _value(item, "source")
        for token in (title, url, source):
            if len(token) >= 2:
                body = re.sub(re.escape(token), "", body, flags=re.IGNORECASE)
    return body


def sanitize_knowledge_answer(
    raw_answer: str,
    *,
    hits: Sequence[Any] = (),
    web_results: Sequence[Any] = (),
    answer_mode: str = "quick",
    question_granularity: str = "normal",
    omit_extension: bool = False,
) -> str:
    """移除来源痕迹，并按问题粒度做自适应整理（不再强制固定小节）。"""

    if answer_mode not in ANSWER_MODES:
        raise ValueError(f"未知回答模式：{answer_mode}")
    body = strip_source_traces(raw_answer, hits=hits, web_results=web_results)
    if not body or body == MISSING_ANSWER:
        return body
    return normalize_answer_structure(
        body,
        question_granularity,
        omit_extension=omit_extension,
    )


def strip_source_traces(
    raw_answer: str,
    *,
    hits: Sequence[Any] = (),
    web_results: Sequence[Any] = (),
) -> str:
    """只移除来源痕迹，不整理小节结构；供回答、推理内容与历史内容复用。"""

    raw = (raw_answer or "").replace("\r\n", "\n").strip()
    if not raw:
        return ""
    if _MISSING_PATTERN.search(raw):
        return MISSING_ANSWER
    body = _strip_reference_section(raw)
    if not body:
        return ""
    # 先按本次真实来源清理已知文件名/标题/URL，再清理通用引用痕迹。
    body = _remove_known_sources(body, hits, web_results)
    body = _MARKDOWN_LINK_RE.sub("", body)
    body = _URL_RE.sub("", body)
    body = _PAREN_SOURCE_RE.sub("", body)
    body = _CITATION_TOKEN_RE.sub("", body)
    body = _FILENAME_RE.sub("", body)
    body = _PAGE_REF_RE.sub("", body)
    body = _PAGE_LABEL_RE.sub("", body)
    body = _SOURCE_ATTRIBUTION_RE.sub("", body)
    body = _SOURCE_VERB_RE.sub("", body)
    # 清理删除痕迹后留下的空白、空括号与重复标点。
    body = re.sub(r"[ \t]+", " ", body)
    body = re.sub(r"[ \t]+([，。；：、,.!?！？])", r"\1", body)
    body = re.sub(r"([，；：、])(?:\s*[，；：、])+", r"\1", body)
    body = re.sub(r"[（(]\s*[）)]", "", body)
    body = re.sub(r"《\s*》", "", body)
    body = re.sub(r"\n{3,}", "\n\n", body)
    body = "\n".join(line.rstrip() for line in body.splitlines()).strip()
    return body


def contains_source_trace(text: str) -> bool:
    """供单元测试/评估检查最终回答是否仍带来源痕迹。"""

    value = str(text or "").strip()
    if not value:
        return False
    if _CITATION_TOKEN_RE.search(value) or _PAREN_SOURCE_RE.search(value):
        return True
    if _MARKDOWN_LINK_RE.search(value) or _URL_RE.search(value):
        return True
    if _FILENAME_RE.search(value) or _PAGE_REF_RE.search(value) or _PAGE_LABEL_RE.search(value):
        return True
    if _SOURCE_ATTRIBUTION_RE.search(value) or _SOURCE_VERB_RE.search(value):
        return True
    return any(
        phrase in value
        for phrase in (
            "引用来源",
            "参考来源",
            "参考资料",
            "参考网页",
            "网页来源",
            "联网来源",
            "来源站点",
            "来自PPT",
            "来自课件",
            "根据课件",
            "根据课程PPT",
            "检索资料显示",
            "搜索结果",
        )
    )
