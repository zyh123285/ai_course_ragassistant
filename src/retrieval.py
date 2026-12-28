"""检索流水线：统一调度 BM25、向量召回、源内排序与源感知融合。"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Any, Sequence

from .config import (
    DEFAULT_MODE,
    DEFAULT_SOURCE_SCOPE,
    HYBRID_BM25_WEIGHT,
    KNOWLEDGE_SOURCE_SCOPES,
    PPT_SOURCE_MIN_SHARE,
    RETRIEVAL_MODES,
    RRF_CANDIDATE_MULTIPLIER,
    RRF_K,
    RRF_MIN_CANDIDATES,
)
from .models import Chunk, RetrievalHit
from .rerankers import RRFReranker, Reranker
from .retrievers import BM25Retriever, TfidfVectorRetriever, hit_from_chunk


def _source_group(item: Any) -> str:
    """把 Chunk/RetrievalHit 的来源归为 ppt 或 book；旧对象默认是 PPT。"""

    return "book" if str(getattr(item, "source_type", "ppt") or "ppt") == "book" else "ppt"


def _select_balanced_hits(
    raw_hits: Sequence[RetrievalHit],
    top_k: int,
    *,
    extra_ppt: Sequence[RetrievalHit] = (),
    extra_book: Sequence[RetrievalHit] = (),
) -> list[RetrievalHit]:
    """
    保留原始跨来源排序，同时给 PPT 设置最低约 60% 的 Top-K 名额上限保护：
    - 若原 Top-K 中电子书不超过约 40%，不强行插入电子书、不改变原顺序；
    - 若电子书超过上限，保留上限数量，缺失名额从来源内候选（优先 PPT）补满；
    - 仅单一来源有命中时直接使用该来源结果，不强行混入另一来源。
    只调整顺序/入选集合与名次；原始分数与 score_details 保留在命中中。
    """

    if top_k <= 0:
        return []
    min_ppt = max(1, math.ceil(top_k * PPT_SOURCE_MIN_SHARE))
    book_cap = max(0, top_k - min_ppt)
    selected: list[RetrievalHit] = []
    used: set[str] = set()
    for hit in raw_hits:
        if len(selected) >= top_k:
            break
        if hit.chunk_id in used:
            continue
        if _source_group(hit) == "book":
            if sum(_source_group(item) == "book" for item in selected) >= book_cap:
                continue
        selected.append(hit)
        used.add(hit.chunk_id)

    # 若原始 Top-K 被电子书占满、配额筛选后不足 top_k，先用来源内候选补位；
    # 优先 PPT，再电子书，最后才允许超过电子书的软上限以填满明确请求的 top_k。
    if len(selected) < top_k:
        for hit in [*extra_ppt, *extra_book, *raw_hits]:
            if len(selected) >= top_k:
                break
            if hit.chunk_id in used:
                continue
            selected.append(hit)
            used.add(hit.chunk_id)
    return [replace(hit, rank=rank) for rank, hit in enumerate(selected[:top_k], 1)]


def balance_source_hits(
    hits: Sequence[RetrievalHit],
    top_k: int,
) -> list[RetrievalHit]:
    """对任意已排序命中列表做来源配额重排；供深度多查询融合后复用。"""

    if top_k <= 0:
        return []
    ppt_hits = [hit for hit in hits if _source_group(hit) == "ppt"]
    book_hits = [hit for hit in hits if _source_group(hit) == "book"]
    return _select_balanced_hits(hits, top_k)


class _RetrievalView:
    """某个来源子集（全部/PPT/电子书）上的四模式检索器集合。"""

    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedding_backend: Any,
        embeddings: Any,
        *,
        reranker: Reranker,
        hybrid_bm25_weight: float,
        rrf_k: int,
    ) -> None:
        self.chunks = list(chunks)
        self.reranker = reranker
        self.hybrid_bm25_weight = float(hybrid_bm25_weight)
        self.rrf_k = int(rrf_k)
        self.bm25_retriever = BM25Retriever(self.chunks)
        self._chunk_positions = {
            chunk.chunk_id: index for index, chunk in enumerate(self.chunks)
        }
        self.vector_retriever = TfidfVectorRetriever(
            self.chunks, embedding_backend, embeddings
        )

    def candidate_pool_size(self, top_k: int) -> int:
        return min(
            len(self.chunks),
            max(RRF_MIN_CANDIDATES, top_k * RRF_CANDIDATE_MULTIPLIER),
        )

    def _locate(self, chunk_id: str) -> int:
        try:
            return self._chunk_positions[chunk_id]
        except KeyError as exc:
            raise KeyError(f"召回结果包含未知 chunk_id：{chunk_id}") from exc

    def score_fusion(self, query: str, top_k: int) -> list[RetrievalHit]:
        """混合检索（分数融合）：BM25 除以本路最高分归一化，再与余弦分数加权求和。"""

        pool_size = self.candidate_pool_size(top_k)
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

    def raw_search(self, query: str, mode: str, top_k: int) -> list[RetrievalHit]:
        """在当前来源子集内执行指定检索模式的原始排序（不跨来源调权）。"""

        if top_k <= 0:
            return []
        if mode == "bm25":
            return self.bm25_retriever.retrieve(query, top_k)
        if mode == "tfidf":
            return self.vector_retriever.retrieve(query, top_k)
        if mode == "hybrid":
            return self.score_fusion(query, top_k)
        pool_size = self.candidate_pool_size(top_k)
        bm25_hits = self.bm25_retriever.retrieve(query, pool_size)
        vector_hits = self.vector_retriever.retrieve(query, pool_size)
        if not bm25_hits and not vector_hits:
            return []
        return self.reranker.rerank(
            query=query,
            ranked_lists=[bm25_hits, vector_hits],
            top_k=top_k,
        )


class RetrievalPipeline:
    """封装四种检索模式；同时支持 PPT 与电子书，并保持老师课件的结果优先级。"""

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
        # 默认重排器就是 RRF；外部可传入任何实现 Reranker 接口的新重排器。
        self.reranker: Reranker = reranker or RRFReranker(k=self.rrf_k)
        self._full_view = _RetrievalView(
            self.chunks,
            embedding_backend,
            embeddings,
            reranker=self.reranker,
            hybrid_bm25_weight=self.hybrid_bm25_weight,
            rrf_k=self.rrf_k,
        )
        # 兼容外部调试/旧扩展代码对公共内部分量的访问。
        self.bm25_retriever = self._full_view.bm25_retriever
        self.vector_retriever = self._full_view.vector_retriever
        self._chunk_positions = self._full_view._chunk_positions

        self._source_views: dict[str, _RetrievalView] = {}
        groups: dict[str, list[int]] = {"ppt": [], "book": []}
        for index, chunk in enumerate(self.chunks):
            groups[_source_group(chunk)].append(index)
        for group_name, indices in groups.items():
            if not indices:
                continue
            try:
                subset_chunks = [self.chunks[index] for index in indices]
                if hasattr(embeddings, "shape"):
                    subset_embeddings = embeddings[indices]
                else:
                    subset_embeddings = [embeddings[index] for index in indices]
                self._source_views[group_name] = _RetrievalView(
                    subset_chunks,
                    embedding_backend,
                    subset_embeddings,
                    reranker=self.reranker,
                    hybrid_bm25_weight=self.hybrid_bm25_weight,
                    rrf_k=self.rrf_k,
                )
            except Exception:
                # 个别自定义 embedding 容器不支持切片时，仍保留全量检索能力。
                self._source_views.pop(group_name, None)
        self._has_mixed_sources = {"ppt", "book"} <= set(self._source_views)

    def _candidate_pool_size(self, top_k: int) -> int:
        return self._full_view.candidate_pool_size(top_k)

    def _score_fusion(self, query: str, top_k: int) -> list[RetrievalHit]:
        return self._full_view.score_fusion(query, top_k)

    def _locate(self, chunk_id: str) -> int:
        return self._full_view._locate(chunk_id)

    def search(
        self,
        query: str,
        mode: str = DEFAULT_MODE,
        top_k: int = 5,
        *,
        source_scope: str = DEFAULT_SOURCE_SCOPE,
    ) -> list[RetrievalHit]:
        """
        按指定模式返回 Top-K。

        source_scope:
        - all：默认；PPT 与电子书都有命中时保证 PPT 至少约 60% 名额，防止电子书稀释课件；
        - ppt：只在课程 PPT 召回；
        - book：只在电子书召回。
        """

        if mode not in RETRIEVAL_MODES:
            raise ValueError(f"未知检索模式：{mode}；可选 {list(RETRIEVAL_MODES)}")
        if source_scope not in KNOWLEDGE_SOURCE_SCOPES:
            raise ValueError(
                f"未知知识源范围：{source_scope}；可选 {list(KNOWLEDGE_SOURCE_SCOPES)}"
            )
        if not query or not query.strip():
            return []
        top_k = int(top_k)
        if top_k <= 0:
            raise ValueError("top_k 必须为正整数")
        top_k = min(top_k, len(self.chunks))
        if top_k == 0:
            return []

        if source_scope in {"ppt", "book"}:
            view = self._source_views.get(source_scope)
            return view.raw_search(query, mode, top_k) if view is not None else []
        if not self._has_mixed_sources:
            return self._full_view.raw_search(query, mode, top_k)
        ppt_view = self._source_views.get("ppt")
        book_view = self._source_views.get("book")
        ppt_hits = ppt_view.raw_search(query, mode, top_k) if ppt_view is not None else []
        book_hits = book_view.raw_search(query, mode, top_k) if book_view is not None else []
        raw_hits = self._full_view.raw_search(query, mode, top_k)
        return _select_balanced_hits(
            raw_hits,
            top_k,
            extra_ppt=ppt_hits,
            extra_book=book_hits,
        )
