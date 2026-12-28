"""召回器抽象与两种基础召回实现：BM25 关键词召回、TF-IDF 余弦向量召回。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.metrics.pairwise import cosine_similarity

from .models import Chunk, RetrievalHit
from .text_utils import tokenize


def hit_from_chunk(
    chunk: Chunk,
    score: float,
    rank: int,
    score_details: dict[str, float] | None = None,
) -> RetrievalHit:
    """把内部 Chunk 转成带分数和完整来源信息的检索结果。"""

    return RetrievalHit(
        chunk_id=chunk.chunk_id,
        source_file=chunk.source_file,
        page=chunk.page,
        pages=list(chunk.pages),
        title=chunk.title,
        text=chunk.text,
        score=float(score),
        rank=int(rank),
        score_details=dict(score_details or {}),
        source_type=chunk.source_type,
    )


class Retriever(ABC):
    """基础召回器扩展接口；新增召回方式只需实现 retrieve。"""

    @abstractmethod
    def retrieve(self, query: str, top_k: int) -> list[RetrievalHit]:
        """返回按相关性降序排列的 top_k 条结果。"""


class BM25Retriever(Retriever):
    """BM25Okapi 关键词召回，复用 jieba 分词结果并过滤无匹配的零分文档。"""

    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)
        if not self.chunks:
            raise ValueError("BM25 召回器至少需要一个切块")
        self._tokenized_corpus = [tokenize(chunk.text) for chunk in self.chunks]
        # 空文档会让 BM25Okapi 的平均长度除零；当前真实语料不存在，但这里做防御。
        if all(not tokens for tokens in self._tokenized_corpus):
            raise ValueError("所有切块分词结果均为空，无法构建 BM25 索引")
        self._bm25 = BM25Okapi(self._tokenized_corpus)

    def retrieve(self, query: str, top_k: int) -> list[RetrievalHit]:
        """按 BM25 分数取正分文档；没有任何词项命中时返回空列表。"""

        if top_k <= 0 or not query or not query.strip():
            return []
        query_tokens = tokenize(query)
        if not query_tokens:
            return []
        scores = np.asarray(self._bm25.get_scores(query_tokens), dtype=np.float64)
        positive = np.flatnonzero(scores > 1e-12)
        if positive.size == 0:
            return []
        order = sorted(positive.tolist(), key=lambda index: (-float(scores[index]), index))[:top_k]
        return [
            hit_from_chunk(
                self.chunks[index],
                float(scores[index]),
                rank,
                {"bm25": float(scores[index])},
            )
            for rank, index in enumerate(order, start=1)
        ]


class TfidfVectorRetriever(Retriever):
    """余弦相似度向量召回；后端可替换为 BGE 或其他 EmbeddingBackend。"""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedding_backend: Any,
        embeddings: Any,
    ) -> None:
        self.chunks = list(chunks)
        self.embedding_backend = embedding_backend
        self.embeddings = embeddings
        if not self.chunks:
            raise ValueError("向量召回器至少需要一个切块")
        if getattr(embeddings, "shape", (0,))[0] != len(self.chunks):
            raise ValueError("文档向量数量与切块数量不一致")

    def retrieve(self, query: str, top_k: int) -> list[RetrievalHit]:
        """计算查询向量与全部文档向量的余弦相似度，过滤零分项并降序返回。"""

        if top_k <= 0 or not query or not query.strip():
            return []
        query_vector = np.asarray(self.embedding_backend.embed_query(query), dtype=np.float32)
        if query_vector.ndim != 1:
            query_vector = query_vector.reshape(-1)
        query_norm = float(np.linalg.norm(query_vector))
        if query_norm <= 1e-12:
            return []
        query_vector = query_vector / query_norm
        scores = cosine_similarity(query_vector.reshape(1, -1), self.embeddings).ravel()
        positive = np.flatnonzero(scores > 1e-9)
        if positive.size == 0:
            return []
        order = sorted(positive.tolist(), key=lambda index: (-float(scores[index]), index))[:top_k]
        return [
            hit_from_chunk(
                self.chunks[index],
                float(scores[index]),
                rank,
                {"tfidf_cosine": float(scores[index])},
            )
            for rank, index in enumerate(order, start=1)
        ]
