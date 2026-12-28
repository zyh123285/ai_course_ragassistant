"""重排序器抽象与默认的倒数排名融合（RRF）实现。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Sequence

from .config import RRF_K
from .models import RetrievalHit


class Reranker(ABC):
    """
    多路召回结果的重排扩展接口。

    ranked_lists 约定第 1 路为 BM25、第 2 路为向量召回（顺序与 RetrievalPipeline 中一致）。
    未来的交叉编码器重排器可在此处用 query 对候选重新打分。
    """

    @abstractmethod
    def rerank(
        self,
        query: str,
        ranked_lists: Sequence[Sequence[RetrievalHit]],
        top_k: int,
    ) -> list[RetrievalHit]:
        """融合多路有序候选并返回最终 top_k。"""


class RRFReranker(Reranker):
    """Reciprocal Rank Fusion：score(d) = Σ weight_i / (k + rank_i(d))。"""

    def __init__(
        self,
        k: int = RRF_K,
        weights: Sequence[float] | None = None,
    ) -> None:
        if k <= 0:
            raise ValueError("RRF 的 k 必须为正整数")
        self.k = int(k)
        self.weights = list(weights) if weights is not None else None

    def rerank(
        self,
        query: str,
        ranked_lists: Sequence[Sequence[RetrievalHit]],
        top_k: int,
    ) -> list[RetrievalHit]:
        """融合多路排名；同一块在多路出现时累加分数并保留原始子分数。"""

        del query  # RRF 仅依赖各路名次，保留 query 参数供后续可学习重排器复用。
        if top_k <= 0 or not ranked_lists:
            return []
        if self.weights is not None and len(self.weights) != len(ranked_lists):
            raise ValueError("RRF 权重数量必须与召回列表数量一致")
        weights = list(self.weights) if self.weights is not None else [1.0] * len(ranked_lists)
        if any(weight < 0 for weight in weights) or not any(weight > 0 for weight in weights):
            raise ValueError("RRF 权重必须非负且至少有一路权重为正")

        fused: dict[str, RetrievalHit] = {}
        contributions: dict[str, float] = {}
        details: dict[str, dict[str, float]] = {}
        best_rank: dict[str, int] = {}

        for list_index, ranked in enumerate(ranked_lists, start=1):
            seen_in_this_list: set[str] = set()
            weight = float(weights[list_index - 1])
            for rank, hit in enumerate(ranked, start=1):
                if hit.chunk_id in seen_in_this_list:
                    continue
                seen_in_this_list.add(hit.chunk_id)
                contribution = weight / (self.k + rank) if weight > 0 else 0.0
                contributions[hit.chunk_id] = contributions.get(hit.chunk_id, 0.0) + contribution
                if hit.chunk_id not in fused:
                    fused[hit.chunk_id] = hit
                    details[hit.chunk_id] = {}
                    best_rank[hit.chunk_id] = rank
                details[hit.chunk_id].update(hit.score_details)
                details[hit.chunk_id][f"rrf_rank_{list_index}"] = float(rank)
                details[hit.chunk_id][f"rrf_contribution_{list_index}"] = float(contribution)
                best_rank[hit.chunk_id] = min(best_rank[hit.chunk_id], rank)

        ordered_ids = sorted(
            fused,
            key=lambda chunk_id: (-contributions[chunk_id], best_rank[chunk_id], chunk_id),
        )[:top_k]
        results: list[RetrievalHit] = []
        for final_rank, chunk_id in enumerate(ordered_ids, start=1):
            base = fused[chunk_id]
            results.append(
                RetrievalHit(
                    chunk_id=base.chunk_id,
                    source_file=base.source_file,
                    page=base.page,
                    pages=list(base.pages),
                    title=base.title,
                    text=base.text,
                    score=float(contributions[chunk_id]),
                    rank=final_rank,
                    score_details=details[chunk_id],
                    source_type=base.source_type,
                )
            )
        return results
