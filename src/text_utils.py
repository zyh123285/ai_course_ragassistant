"""文本清洗、中英文分词、来源页码格式化与引用展示辅助函数。"""

from __future__ import annotations

import logging
import re
import threading
import unicodedata

import jieba


_JIEBA_LOCK = threading.Lock()
_JIEBA_READY = False

# 领域词加入 jieba 词典，避免“过拟合”“多头注意力”等被切得过碎。
_DOMAIN_WORDS = (
    "人工智能",
    "机器学习",
    "深度学习",
    "神经网络",
    "全连接网络",
    "多层感知机",
    "感知机",
    "激活函数",
    "损失函数",
    "反向传播",
    "梯度下降",
    "随机梯度下降",
    "批量规范化",
    "层规范化",
    "过拟合",
    "欠拟合",
    "正则化",
    "数据增强",
    "迁移学习",
    "卷积神经网络",
    "卷积核",
    "感受野",
    "池化层",
    "残差网络",
    "循环神经网络",
    "长短时记忆网络",
    "门控循环单元",
    "记忆单元",
    "遗忘门",
    "输入门",
    "输出门",
    "词嵌入",
    "词向量",
    "注意力机制",
    "自注意力机制",
    "多头注意力",
    "位置编码",
    "编码器",
    "解码器",
    "生成对抗网络",
    "生成器",
    "判别器",
    "模式崩溃",
    "扩散模型",
    "变分自编码器",
    "图神经网络",
    "图卷积神经网络",
    "图注意力网络",
    "节点嵌入",
    "强化学习",
    "深度强化学习",
    "马尔科夫决策过程",
    "马尔可夫决策过程",
    "值函数",
    "策略梯度",
    "经验回放",
    "目标网络",
    "自然语言处理",
    "自然语言理解",
    "自然语言生成",
    "词袋模型",
    "跳字模型",
    "连续词袋模型",
    "负采样",
    "大语言模型",
    "大模型",
    "提示学习",
    "前缀调优",
    "指令微调",
    "检索增强生成",
    "思维链",
    "多模态",
    "目标检测",
    "语义分割",
    "图像分类",
    "评价指标",
    "精确率",
    "召回率",
)

# 仅过滤高频虚词与泛化提问词，保留“课程”“模型”等可能承载主题的词。
_STOPWORDS = {
    "的",
    "了",
    "和",
    "与",
    "及",
    "或",
    "是",
    "在",
    "有",
    "为",
    "对",
    "中",
    "上",
    "下",
    "什么",
    "怎么",
    "怎样",
    "如何",
    "为什么",
    "哪些",
    "哪个",
    "是否",
    "请",
    "问",
    "介绍",
    "说明",
    "一下",
    "分别",
    "主要",
    "可以",
    "能够",
    "需要",
    "关于",
    "以及",
    "一个",
    "一种",
    "通过",
    "进行",
    "我们",
    "它",
    "其",
    "这",
    "那",
    "吗",
    "呢",
    "啊",
    "吧",
    "把",
    "被",
    "由",
    "从",
    "到",
    "等",
    "所",
    "以",
    "而",
    "也",
    "都",
    "就",
    "还",
    "要",
    "会",
    "能",
    "将",
    "于",
    "之",
    "者",
    "时",
    "如果",
    "那么",
    "因为",
    "所以",
    "是指",
    "哪",
    "何",
    "简述",
    "试述",
    "谈谈",
}

_ASCII_OR_CHINESE_RE = re.compile(
    r"[a-zA-Z][a-zA-Z0-9]*(?:[._+\-][a-zA-Z0-9]+)*|\d+(?:\.\d+)?|[\u4e00-\u9fff]+"
)
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")
_MULTI_BLANK_RE = re.compile(r"[ \t\f\v\u3000\xa0]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_PAGE_REF_SEPARATOR = "、"


def _ensure_jieba() -> None:
    """线程安全地初始化 jieba 和领域词典（只在首次使用时付出加载成本）。"""

    global _JIEBA_READY
    if _JIEBA_READY:
        return
    with _JIEBA_LOCK:
        if _JIEBA_READY:
            return
        jieba.setLogLevel(logging.ERROR)
        jieba.initialize()
        for word in _DOMAIN_WORDS:
            jieba.add_word(word, freq=200000)
        _JIEBA_READY = True


def clean_text(text: str) -> str:
    """统一全角/兼容字符和 PPT 中的软换行，压缩多余空白但保留段落。"""

    if not text:
        return ""
    normalized = unicodedata.normalize("NFKC", str(text))
    normalized = (
        normalized.replace("\r\n", "\n")
        .replace("\r", "\n")
        .replace("\x0b", "\n")
        .replace("\u2028", "\n")
        .replace("\u2029", "\n")
    )
    lines = [_MULTI_BLANK_RE.sub(" ", line).strip() for line in normalized.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def tokenize(text: str) -> list[str]:
    """BM25 与词级 TF-IDF 共用的分词器：中文 jieba，英文/数字保留为整词。"""

    _ensure_jieba()
    normalized = unicodedata.normalize("NFKC", text or "").lower()
    tokens: list[str] = []
    for match in _ASCII_OR_CHINESE_RE.finditer(normalized):
        piece = match.group(0)
        if _CJK_RE.search(piece):
            for token in jieba.lcut(piece, cut_all=False):
                token = token.strip()
                if len(token) <= 1 or token in _STOPWORDS:
                    continue
                if _CJK_RE.search(token) or token.isalnum():
                    tokens.append(token)
        else:
            # 英文大小写已在上面归一；单字母保留，便于 Q-learning、L2 等术语匹配。
            token = piece.strip("._-+")
            if token and token not in _STOPWORDS:
                tokens.append(token)
    return tokens


def format_page_ref(pages: list[int] | tuple[int, ...]) -> str:
    """把页码列表格式化为“第 3 页”“第 3–4 页”“第 2、5 页”。"""

    ordered = sorted({int(p) for p in pages if int(p) > 0})
    if not ordered:
        return ""
    ranges: list[tuple[int, int]] = []
    start = previous = ordered[0]
    for page in ordered[1:]:
        if page == previous + 1:
            previous = page
            continue
        ranges.append((start, previous))
        start = previous = page
    ranges.append((start, previous))
    rendered: list[str] = []
    for first, last in ranges:
        rendered.append(str(first) if first == last else f"{first}–{last}")
    return f"第{_PAGE_REF_SEPARATOR.join(rendered)}页"


def format_citation(source_file: str, pages: list[int] | tuple[int, ...]) -> str:
    """生成统一的引用格式：文件名 + 第几页。"""

    return f"《{source_file}》{format_page_ref(pages)}"


def truncate_text(text: str, max_chars: int = 80) -> str:
    """用于界面标题的短文本截断，不改变索引中的原文。"""

    compact = re.sub(r"\s+", " ", text or "").strip()
    if len(compact) <= max_chars:
        return compact
    return compact[: max(1, max_chars - 1)].rstrip() + "…"
