# Pipeline complet de recherche (hybride + reranking optionnel).
#
# Trois configurations principales peuvent être comparées pendant l'évaluation:
#
#     config="semantic"      : Chroma uniquement                    (base 1)
#     config="hybrid"        : Chroma + BM25 + RRF                  (base 2)
#     config="hybrid_rerank" : Chroma + BM25 + RRF + CrossEncoder   (production)
from __future__ import annotations

import logging
from typing import Optional

from src.config import settings
from src.indexing.vector_store import ChromaStore
from src.retrieval.bm25_index import BM25Index
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.models import RetrievalResult
from src.retrieval.reranker import Reranker

logger = logging.getLogger(__name__)

CONFIGS = {
    "semantic":      {"retriever_mode": "semantic", "rerank": False},
    "bm25":          {"retriever_mode": "bm25",     "rerank": False},
    "hybrid":        {"retriever_mode": "hybrid",   "rerank": False},
    "hybrid_rerank": {"retriever_mode": "hybrid",   "rerank": True},
}


class RetrievalPipeline:
    def __init__(
        self,
        config: str = "hybrid_rerank",
        chroma: Optional[ChromaStore] = None,
        bm25: Optional[BM25Index] = None,
        reranker: Optional[Reranker] = None,
        n_retrieve: Optional[int] = None,
    ):
        if config not in CONFIGS:
            raise ValueError(
                f"Configuration inconnue {config!r}. "
                f"Disponibles : {list(CONFIGS.keys())}"
            )
        self.config = config
        spec = CONFIGS[config]
        self.do_rerank: bool = spec["rerank"]

        # Avec le reranking, on récupère plus de candidats pour laisser de la
        # marge au CrossEncoder.
        if n_retrieve is None:
            n_retrieve = settings.top_k_semantic if self.do_rerank else settings.top_k_reranked
        self.n_retrieve = n_retrieve

        self.retriever = HybridRetriever(
            chroma=chroma,
            bm25=bm25,
            mode=spec["retriever_mode"],
        )
        # Le reranker est chargé à la demande pour éviter ce coût aux configs
        # qui n'en ont pas besoin.
        self._reranker = reranker

    @property
    def reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = Reranker.get()
        return self._reranker

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        domain: Optional[str] = None,
        section: Optional[str] = None,
    ) -> list[RetrievalResult]:
        top_k = top_k or settings.top_k_reranked

        candidates = self.retriever.retrieve(
            query, top_k=self.n_retrieve, domain=domain, section=section,
        )
        logger.info("Étape 1 (%s) : %d candidats", self.retriever.mode, len(candidates))

        if self.do_rerank and candidates:
            candidates = self.reranker.rerank(query, candidates, top_k=top_k)
            logger.info("Étape 2 (rerank) : %d résultats finaux", len(candidates))
        else:
            candidates = candidates[:top_k]

        return candidates


def compare_configs(
    query: str,
    configs: list[str] = ("semantic", "hybrid", "hybrid_rerank"),
    top_k: int = 5,
    domain: Optional[str] = None,
    chroma: Optional[ChromaStore] = None,
    reranker: Optional[Reranker] = None,
) -> dict[str, list[RetrievalResult]]:
    # Lance la même requête avec plusieurs configs et renvoie {config: résultats}.
    #
    #     Réutilise un seul Chroma et un seul BM25 pour économiser temps et mémoire.
    #
    chroma = chroma or ChromaStore()
    bm25 = BM25Index.from_chroma(chroma)
    needs_rerank = any(CONFIGS[c]["rerank"] for c in configs)
    if needs_rerank and reranker is None:
        reranker = Reranker.get()

    out: dict[str, list[RetrievalResult]] = {}
    for cfg in configs:
        pipeline = RetrievalPipeline(
            config=cfg, chroma=chroma, bm25=bm25, reranker=reranker,
        )
        out[cfg] = pipeline.retrieve(query, top_k=top_k, domain=domain)
    return out
