# Index BM25 en mémoire, reconstruit depuis ChromaDB à la demande.
#
# Chroma reste la source de vérité pour les passages et les métadonnées. L'index
# BM25 est reconstruit en mémoire au lieu d'être persisté sur disque, ce qui évite
# les divergences et reste rapide pour les tailles de corpus visées.
from __future__ import annotations

import logging
import re
from typing import Any, Optional

from rank_bm25 import BM25Okapi

from src.indexing.vector_store import ChromaStore
from src.retrieval.models import RetrievalResult

logger = logging.getLogger(__name__)

# Petite liste de stopwords anglais. Les articles arXiv du corpus sont surtout en anglais.
ENGLISH_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
    "have", "he", "in", "is", "it", "its", "of", "on", "or", "that", "the",
    "this", "these", "those", "to", "was", "were", "will", "with", "we",
    "our", "their", "they", "i", "you", "your", "but", "not", "no", "do",
    "does", "did", "can", "could", "would", "should", "may", "might", "if",
    "than", "then", "so", "such", "also", "which", "who", "whom", "what",
    "when", "where", "how", "why", "been", "being", "had", "having",
}

_TOKEN_RE = re.compile(r"\b[a-z0-9][a-z0-9_-]+\b")


def tokenize(text: str, remove_stopwords: bool = True) -> list[str]:
    tokens = _TOKEN_RE.findall(text.lower())
    if remove_stopwords:
        tokens = [t for t in tokens if t not in ENGLISH_STOPWORDS]
    return tokens


class BM25Index:
    def __init__(
        self,
        chunk_ids: list[str],
        documents: list[str],
        metadatas: list[dict[str, Any]],
    ):
        if not chunk_ids:
            raise ValueError("Impossible de construire BM25 sur un corpus vide")

        self.chunk_ids = chunk_ids
        self.documents = documents
        self.metadatas = metadatas

        logger.info("Tokenisation de %d documents pour BM25...", len(documents))
        self._tokenized = [tokenize(doc) for doc in documents]
        self._bm25 = BM25Okapi(self._tokenized)

        self._id_to_idx = {cid: i for i, cid in enumerate(chunk_ids)}

        vocab = len({t for d in self._tokenized for t in d})
        logger.info("Index BM25 prêt (%d passages, vocab=%d)", len(chunk_ids), vocab)

    @classmethod
    def from_chroma(cls, chroma: ChromaStore) -> "BM25Index":
        # Reconstruit l'index BM25 depuis tous les passages présents dans Chroma.
        result = chroma.collection.get(include=["documents", "metadatas"])
        ids = result["ids"]
        docs = result["documents"]
        metas = result["metadatas"]
        if not ids:
            raise ValueError(
                "La collection Chroma est vide. Lancez d'abord le pipeline d'indexation."
            )
        return cls(chunk_ids=ids, documents=docs, metadatas=metas)

    def search(
        self,
        query: str,
        top_k: int = 20,
        domain: Optional[str] = None,
        section: Optional[str] = None,
    ) -> list[RetrievalResult]:
        # Renvoie les top_k passages classés par score BM25.
        #
        #         Les filtres sont appliqués après le scoring ; avec un filtre actif, on
        #         élargit le pool de candidats pour éviter de perdre des passages pertinents.
        #
        query_tokens = tokenize(query)
        if not query_tokens:
            logger.warning("Requête vide après tokenisation : %r", query)
            return []

        scores = self._bm25.get_scores(query_tokens)

        candidates_n = top_k * 5 if (domain or section) else top_k
        scored = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:candidates_n]

        results: list[RetrievalResult] = []
        for rank, (idx, score) in enumerate(scored, start=1):
            meta = self.metadatas[idx]

            if domain and meta.get("paper_ingested_domain") != domain:
                continue
            if section and meta.get("section") != section:
                continue

            results.append(RetrievalResult(
                chunk_id=self.chunk_ids[idx],
                text=self.documents[idx],
                metadata=meta,
                score=float(score),
                bm25_score=float(score),
                bm25_rank=rank,
                sources=["bm25"],
            ))
            if len(results) >= top_k:
                break

        return results

    @property
    def size(self) -> int:
        return len(self.chunk_ids)
