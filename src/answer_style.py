"""按问题粒度自适应回答风格：局部细节 / 总体宏观 / 普通具体问题。

仅根据用户问题文本做轻量规则判断（不调用模型）；回答仍然必须依据检索内容。
"""

from __future__ import annotations

import re
from typing import Any


GRANULARITIES: tuple[str, ...] = ("local", "overview", "normal")
GRANULARITY_LABELS: dict[str, str] = {
    "local": "局部细节",
    "overview": "总体宏观",
    "normal": "普通具体问题",
}

_OVERVIEW_CUES = (
    "详细讲讲",
    "详细讲解",
    "详细解释",
    "详细介绍",
    "详细说明",
    "详细梳理",
    "系统性讲解",
    "系统梳理",
    "系统总结",
    "系统讲讲",
    "系统讲解",
    "系统介绍",
    "系统学习",
    "全面讲讲",
    "全面讲解",
    "全面介绍",
    "全面梳理",
    "全面总结",
    "全面掌握",
    "整体讲讲",
    "整体介绍",
    "完整讲解",
    "完整梳理",
    "从头讲讲",
    "深入讲讲",
    "深入讲解",
    "深入介绍",
    "综述",
    "知识体系",
    "知识框架",
    "全貌",
    "全景",
)
_OVERVIEW_PATTERNS = (
    re.compile(r"(?:详细|系统|全面|整体|完整|深入).{0,4}(?:讲|介绍|梳理|说明|总结)"),
    re.compile(r"(?:主要|核心)(?:内容|模块|组成|组成部分|原理|思想).{0,8}(?:有哪些|是什么|包括)"),
)

_LOCAL_PATTERNS = (
    re.compile(r"(?:某|这|那|此|第[一二三四五六七八九十\d]+)\s*一?步"),
    re.compile(r"(?:某|这|那|此|该|这个|那个)\s*(?:一?个)?\s*(?:符号|字母|变量|下标|上标|参数|项)"),
    re.compile(r"(?:这个|那个|该|此|某)(?:公式|式子|算式|等式).{0,12}(?:某一步|这一步|怎么推导|如何推导|怎么来的|怎么得到|怎么算)"),
    re.compile(r"(?:某一步|这一步|这一步的|这个公式).{0,12}(?:怎么|如何|为什么|为何)"),
    re.compile(r"(?:下标|上标|符号|字母|变量|系数|项).{0,10}(?:什么意思|含义|代表什么|表示什么|是什么)"),
    re.compile(r"(?:某|这|那|此|该|这个|那个)(?:个)?(?:公式|等式|方程|符号|步骤|推导).{0,8}(?:怎么|如何|为什么|为何)"),
)

_ONLY_CUES = (
    "只要公式",
    "只要结果",
    "只要答案",
    "只要推导",
    "只给公式",
    "只给推导",
    "只给结果",
    "只输出公式",
    "只输出推导",
    "只讲公式",
    "只讲推导",
    "只要公式和推导",
    "不要拓展",
    "不要延伸",
    "不要引申",
    "不用拓展",
    "不用延伸",
    "不需要拓展",
    "不需要延伸",
    "不需要引申",
    "无需拓展",
    "无需展开",
    "不要展开",
    "别拓展",
    "别延伸",
    "不要多讲",
    "只给必要的公式",
)


def classify_question_granularity(question: Any) -> str:
    """按问题文本判断回答粒度；未知/空问题默认 normal。"""

    text = re.sub(r"\s+", "", str(question or ""))
    if not text:
        return "normal"
    if any(cue in text for cue in _OVERVIEW_CUES) or any(pattern.search(text) for pattern in _OVERVIEW_PATTERNS):
        return "overview"
    if any(pattern.search(text) for pattern in _LOCAL_PATTERNS):
        return "local"
    return "normal"


def wants_only_formula_or_no_extension(question: Any) -> bool:
    """识别“只要公式/不要拓展/无需展开”等明确要求，用于省略可选引申。"""

    text = re.sub(r"\s+", "", str(question or ""))
    if not text:
        return False
    if any(cue in text for cue in _ONLY_CUES):
        return True
    return bool(
        re.search(r"(?:只|仅)(?:要|需|给|输出|保留|需要)?(?:公式|推导|结果|答案)", text)
        and re.search(r"(?:不要|无需|不用|不需要|别)(?:拓展|延伸|引申|展开|多讲|额外)", text)
    )


def style_instruction(granularity: str, *, only_requested: bool = False) -> str:
    """返回追加到 system prompt 的自适应回答风格说明。"""

    if granularity not in GRANULARITIES:
        granularity = "normal"
    if granularity == "local":
        return (
            "【本题粒度：局部/细节】\n"
            "本题只问某个步骤、符号或局部细节。只精准回答所问步骤/细节的推导或解释，"
            "简短直接、聚焦。严禁附带“优势与不足”“总体概述”“延伸拓展/相关知识引申”“主要变体”“典型应用”等无关内容；"
            "不要展开整个知识点，不强制使用整套模板或固定小节。"
        )
    if granularity == "overview":
        return (
            "【本题粒度：总体/宏观】\n"
            "必须全面、系统地梳理该知识点，结构清晰、条理分明、覆盖完整，不能只讲一小点或只给定义。"
            "结合资料实际，全面覆盖所有核心内容：基本思想与核心概念、数学原理与公式推导、算法步骤/流程、"
            "主要变体/类型、优势与不足、典型应用/常见误区等；与问题相关的核心维度不可遗漏。"
            "使用清晰的中文小标题；可按知识点特点组织小节，不强制固定模板。资料不足的维度如实说明“这一方面暂未涵盖，暂不展开”，不得编造。"
        )
    text = (
        "【本题粒度：普通具体问题】\n"
        "先精准回答所问内容：若问公式/推导，先直接给公式与推导步骤；先给直接答案，不要一上来罗列该主题的全部知识。"
        "核心答案完整后，可以增加一个简短的小节“延伸拓展 / 相关知识引申”，自然联想 1–3 个相关点，"
        "点到为止、不喧宾夺主；不是必选项。按问题需要决定小节，不强制固定模板。"
    )
    if only_requested:
        text += (
            "\n【用户明确要求】只给所问公式/推导或结果，不要输出“延伸拓展 / 相关知识引申”或其它额外相关知识；"
            "必要的公式和推导步骤不要省略。"
        )
    return text
