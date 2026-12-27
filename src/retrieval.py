"""检索流水线：统一调度 BM25、向量召回、归一化分数融合与 RRF 重排。"""

from __future__ import annotations

from typing import Any, Sequence

from .config import (
    DEFAULT_MODE,
    HYBRID_BM25_WEIGHT,
    RETRIEVAL_MODES,
    RRF_CANDIDATE_MULTIPLIER,
    RRF_K,
    RRF_MIN_CANDIDATES,
)
from .models import Chunk, RetrievalHit
from .rerankers import RRFReranker, Reranker
from .retrievers import BM25Retriever, TfidfVectorRetriever, hit_from_chunk


class RetrievalPipeline:
    """封装四种检索模式的离线检索入口，评估脚本与 Streamlit 共用同一实现。"""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedding_backend: Any,
        embeddings: Any,
        *,
        reranker: Reranker | None = None,
        hybrid_bm25_weight: float = HYBRID_BM25_WEIGHT,
        rrf_k: int = RRF_K,
    ) -> None:
        self.chunks = list(chunks)
        if not self.chunks:
            raise ValueError("检索流水线至少需要一个切块")
        if not 0.0 <= hybrid_bm25_weight <= 1.0:
            raise ValueError("hybrid_bm25_weight 必须位于 [0, 1]")
        self.hybrid_bm25_weight = float(hybrid_bm25_weight)
        self.rrf_k = int(rrf_k)
        self.bm25_retriever = BM25Retriever(self.chunks)
        self._chunk_positions = {
            chunk.chunk_id: index for index, chunk in enumerate(self.chunks)
        }
        self.vector_retriever = TfidfVectorRetriever(
            self.chunks, embedding_backend, embeddings
        )
        # 默认重排器就是 RRF；外部可传入任何实现 Reranker 接口的新重排器。
        self.reranker: Reranker = reranker or RRFReranker(k=self.rrf_k)

    def _candidate_pool_size(self, top_k: int) -> int:
        return min(
            len(self.chunks),
            max(RRF_MIN_CANDIDATES, top_k * RRF_CANDIDATE_MULTIPLIER),
        )

    def _score_fusion(self, query: str, top_k: int) -> list[RetrievalHit]:
        """混合检索（分数融合）：BM25 除以本路最高分归一化，再与余弦分数加权求和。"""

        pool_size = self._candidate_pool_size(top_k)
        bm25_hits = self.bm25_retriever.retrieve(query, pool_size)
        vector_hits = self.vector_retriever.retrieve(query, pool_size)
        if not bm25_hits and not vector_hits:
            return []

        bm25_max = max((hit.score for hit in bm25_hits), default=1.0)
        entries: dict[str, dict[str, Any]] = {}
        for hit in bm25_hits:
            normalized = hit.score / bm25_max if bm25_max > 0 else 0.0
            entries[hit.chunk_id] = {
                "chunk": self.chunks[self._locate(hit.chunk_id)],
                "bm25": float(hit.score),
                "bm25_normalized": float(normalized),
                "tfidf_cosine": 0.0,
            }
        for hit in vector_hits:
            entry = entries.setdefault(
                hit.chunk_id,
                {
                    "chunk": self.chunks[self._locate(hit.chunk_id)],
                    "bm25": 0.0,
                    "bm25_normalized": 0.0,
                    "tfidf_cosine": 0.0,
                },
            )
            entry["tfidf_cosine"] = max(float(hit.score), 0.0)

        vector_weight = 1.0 - self.hybrid_bm25_weight
        scored: list[tuple[Chunk, float, dict[str, float]]] = []
        for chunk_id, entry in entries.items():
            score = (
                self.hybrid_bm25_weight * entry["bm25_normalized"]
                + vector_weight * entry["tfidf_cosine"]
            )
            details = {
                "bm25": float(entry["bm25"]),
                "bm25_normalized": float(entry["bm25_normalized"]),
                "tfidf_cosine": float(entry["tfidf_cosine"]),
            }
            scored.append((entry["chunk"], float(score), details))
        scored = [item for item in scored if item[1] > 1e-12]
        scored.sort(key=lambda item: (-item[1], item[0].chunk_id))
        return [
            hit_from_chunk(chunk, score, rank, details)
            for rank, (chunk, score, details) in enumerate(scored[:top_k], start=1)
        ]

    def _locate(self, chunk_id: str) -> int:
        """用块 ID 反查原始切块；避免依赖召回器返回顺序或额外拷贝。"""

        try:
            return self._chunk_positions[chunk_id]
        except KeyError as exc:
            raise KeyError(f"召回结果包含未知 chunk_id：{chunk_id}") from exc

    def search(
        self,
        query: str,
        mode: str = DEFAULT_MODE,
        top_k: int = 5,
    ) -> list[RetrievalHit]:
        """按指定模式返回带分数、来源文件和页码的 Top-K 检索结果。"""

        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"未知检索模式：{mode}；可选 {list(RETRIEVAL_MODES)}")
        if not query or not query.strip():
            return []
        top_k = int(top_k)
        if top_k <= 0:
            raise ValueError("top_k 必须为正整数")
        top_k = min(top_k, len(self.chunks))
        if top_k == 0:
            return []

        if mode == "bm25":
            return self.bm25_retriever.retrieve(query, top_k)
        if mode == "tfidf":
            return self.vector_retriever.retrieve(query, top_k)
        if mode == "hybrid":
            return self._score_fusion(query, top_k)

        # hybrid_rrf：先扩大候选池做两路召回，再交给可替换的 Reranker 做 RRF。
        pool_size = self._candidate_pool_size(top_k)
        bm25_hits = self.bm25_retriever.retrieve(query, pool_size)
        vector_hits = self.vector_retriever.retrieve(query, pool_size)
        if not bm25_hits and not vector_hits:
            return []
        return self.reranker.rerank(
            query=query,
            ranked_lists=[bm25_hits, vector_hits],
            top_k=top_k,
        )
