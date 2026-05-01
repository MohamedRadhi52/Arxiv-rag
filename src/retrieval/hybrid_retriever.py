# Retriever hybride : dense (Chroma) + lexical (BM25), fusionnés par RRF.
from __future__ import annotations

import logging
from typing import Optional

from src.config import settings
from src.indexing.vector_store import ChromaStore
from src.retrieval.bm25_index import BM25Index
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.models import RetrievalResult

logger = logging.getLogger(__name__)


class HybridRetriever:
    # Trois modes:
    #         - 'hybrid'   : sémantique + BM25 + RRF (défaut)
    #         - 'semantic' : dense uniquement
    #         - 'bm25'     : lexical uniquement
    #

    def __init__(
        self,
        chroma: Optional[ChromaStore] = None,
        bm25: Optional[BM25Index] = None,
        mode: str = "hybrid",
    ):
        if mode not in {"hybrid", "semantic", "bm25"}:
            raise ValueError(f"Mode inconnu : {mode!r}")
        self.mode = mode
        self.chroma = chroma if chroma is not None else ChromaStore()

        # Ne construit BM25 que si le mode choisi en a besoin.
        self._bm25 = bm25
        if mode in {"hybrid", "bm25"} and self._bm25 is None:
            self._bm25 = BM25Index.from_chroma(self.chroma)

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        domain: Optional[str] = None,
        section: Optional[str] = None,
    ) -> list[RetrievalResult]:
        top_k = top_k or settings.top_k_semantic

        if self.mode == "semantic":
            return self._semantic_search(query, top_k, domain, section)
        if self.mode == "bm25":
            return self._bm25.search(query, top_k=top_k, domain=domain, section=section)
        return self._hybrid_search(query, top_k, domain, section)

    def _semantic_search(
        self,
        query: str,
        top_k: int,
        domain: Optional[str],
        section: Optional[str],
    ) -> list[RetrievalResult]:
        raw = self.chroma.search(query, top_k=top_k, domain=domain, section=section)
        return [
            RetrievalResult(
                chunk_id=r["chunk_id"],
                text=r["text"],
                metadata=r["metadata"],
                score=r["score"],
                semantic_score=r["score"],
                semantic_rank=rank,
                sources=["semantic"],
            )
            for rank, r in enumerate(raw, start=1)
        ]

    def _hybrid_search(
        self,
        query: str,
        top_k: int,
        domain: Optional[str],
        section: Optional[str],
    ) -> list[RetrievalResult]:
        # Récupère plus que top_k pour laisser de la marge à RRF.
        k_sem = settings.top_k_semantic
        k_bm25 = settings.top_k_bm25

        sem_results = self._semantic_search(query, k_sem, domain, section)
        bm25_results = self._bm25.search(query, top_k=k_bm25, domain=domain, section=section)

        sem_by_id = {r.chunk_id: r for r in sem_results}
        bm25_by_id = {r.chunk_id: r for r in bm25_results}

        rankings = [
            [r.chunk_id for r in sem_results],
            [r.chunk_id for r in bm25_results],
        ]
        fused = reciprocal_rank_fusion(rankings)

        merged: list[RetrievalResult] = []
        for chunk_id, rrf_score in fused:
            sem = sem_by_id.get(chunk_id)
            bm = bm25_by_id.get(chunk_id)

            base = sem or bm
            sources: list[str] = []
            if sem:
                sources.append("semantic")
            if bm:
                sources.append("bm25")

            merged.append(RetrievalResult(
                chunk_id=chunk_id,
                text=base.text,
                metadata=base.metadata,
                score=rrf_score,
                semantic_score=sem.semantic_score if sem else None,
                bm25_score=bm.bm25_score if bm else None,
                semantic_rank=sem.semantic_rank if sem else None,
                bm25_rank=bm.bm25_rank if bm else None,
                sources=sources,
            ))

        logger.info(
            "Recherche hybride : %d sémantiques + %d BM25 -> %d fusionnés -> top %d",
            len(sem_results), len(bm25_results), len(merged), top_k,
        )
        return merged[:top_k]
