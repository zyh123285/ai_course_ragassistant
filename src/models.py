"""跨模块共享的数据结构，所有检索结果都携带可追溯的来源元数据。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ParsedPage:
    """一页 PPT（slide）或 PDF 页码解析后的原始内容。"""

    source_file: str
    page: int
    title: str
    body: str
    notes: str = ""


@dataclass(slots=True)
class ParsedDocument:
    """一个成功解析的课程文件。"""

    source_file: str
    source_type: str
    pages: list[ParsedPage]


@dataclass(slots=True)
class ScanReport:
    """知识库扫描报告；单个文件失败不会中断其他文件。"""

    documents: list[ParsedDocument] = field(default_factory=list)
    old_ppt_files: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


@dataclass(slots=True)
class Chunk:
    """可检索文本块；page 为首个来源页，pages 为块实际覆盖的全部页码。"""

    chunk_id: str
    source_file: str
    page: int
    title: str
    text: str
    pages: list[int] = field(default_factory=list)
    source_type: str = "ppt"

    def __post_init__(self) -> None:
        if not self.pages:
            self.pages = [self.page]

    @property
    def char_count(self) -> int:
        return len(self.text)

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "source_file": self.source_file,
            "page": self.page,
            "title": self.title,
            "text": self.text,
            "pages": list(self.pages),
            "source_type": self.source_type,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Chunk":
        return cls(
            chunk_id=str(data["chunk_id"]),
            source_file=str(data["source_file"]),
            page=int(data["page"]),
            title=str(data["title"]),
            text=str(data["text"]),
            pages=[int(p) for p in data.get("pages", [data["page"]])],
            source_type=str(data.get("source_type") or "ppt"),
        )


@dataclass(slots=True)
class RetrievalHit:
    """一条带分数的召回/重排结果。"""

    chunk_id: str
    source_file: str
    page: int
    pages: list[int]
    title: str
    text: str
    score: float
    rank: int = 0
    score_details: dict[str, float] = field(default_factory=dict)
    source_type: str = "ppt"

    def to_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "source_file": self.source_file,
            "page": self.page,
            "pages": list(self.pages),
            "title": self.title,
            "text": self.text,
            "score": float(self.score),
            "rank": int(self.rank),
            "score_details": {k: float(v) for k, v in self.score_details.items()},
            "source_type": self.source_type,
        }


@dataclass(slots=True)
class AnswerResult:
    """一次问答的完整结果，包含分段耗时、命中片段和是否实际调用了大模型。"""

    answer: str
    hits: list[RetrievalHit]
    mode: str
    top_k: int
    retrieval_seconds: float
    generation_seconds: float
    total_seconds: float
    used_llm: bool
    answer_mode: str = "quick"
    model: str = "deepseek-chat"
    query_rewrite_seconds: float = 0.0
    subqueries: list[str] = field(default_factory=list)
    reasoning_content: str = ""
    images: list[dict[str, Any]] = field(default_factory=list)
    web_enabled: bool = False
    web_used: bool = False
    web_query: str = ""
    web_results: list[dict[str, Any]] = field(default_factory=list)
    web_search_seconds: float = 0.0
    web_provider: str = ""
    web_error: str = ""
    # 多轮记忆与上下文改写：仅当启用活跃记忆且当前问题存在指代/省略时改写。
    context_rewritten: bool = False
    standalone_query: str = ""
    contextual_rewrite_seconds: float = 0.0
    memory_rounds: int = 0
    # 按问题粒度自适应：local（局部细节）/ overview（总体宏观）/ normal（普通具体问题）。
    question_granularity: str = "normal"
    # 查询意图：factual（普通知识问答）/ exercise（出题/练习题）/ example（举例/教学示例）。
    query_intent: str = "factual"
